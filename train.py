"""Train MCAR U-Net on pre-cropped 10-cm ROI images."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from mcar_unet.dataset import AugmentationConfig, PatchDataset
from mcar_unet.losses import (
    CORTEX,
    MEDULLA,
    dice_score,
    inner_prior_loss,
    medulla_dice_loss,
    outside_cortex_loss,
    pair_consistency_loss,
    soft_dice_loss,
)
from mcar_unet.model import UNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--samples-per-image", type=int, default=8)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--disable-source-extra-augmentations",
        action="store_true",
        help="Disable occlusion-bar and cortex-thickness perturbations.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_images(
    image_dir: Path,
    validation_fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    image_names = sorted(path.name for path in image_dir.glob("*.nrrd"))
    if len(image_names) < 2:
        raise ValueError("At least two .nrrd images are required for a train/validation split.")
    random.Random(seed).shuffle(image_names)
    validation_count = max(1, round(len(image_names) * validation_fraction))
    return image_names[validation_count:], image_names[:validation_count]


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    cross_entropy: nn.Module,
    include_training_constraints: bool,
) -> torch.Tensor:
    loss = (
        cross_entropy(logits, target)
        + 0.7 * soft_dice_loss(logits, target, [1.0, 2.0, 1.0])
        + 0.5 * medulla_dice_loss(logits, target)
        + 0.2 * inner_prior_loss(logits, target)
    )
    if include_training_constraints:
        loss = (
            loss
            + outside_cortex_loss(logits, target, cortex_id=CORTEX, dilation_radius=7)
            + 0.05 * pair_consistency_loss(logits, target, cortex_id=CORTEX)
        )
    return loss


def append_log(path: Path, row: dict[str, float | int]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    image_dir = args.data_root / "images"
    label_dir = args.data_root / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError("Expected DATA_ROOT/images and DATA_ROOT/labels directories.")

    train_names, validation_names = split_images(
        image_dir,
        args.validation_fraction,
        args.seed,
    )
    print(f"Training images: {len(train_names)}; validation images: {len(validation_names)}")
    print(f"Device: {device}")

    train_augmentation = AugmentationConfig(
        enabled=True,
        include_source_extras=not args.disable_source_extra_augmentations,
    )
    train_dataset = PatchDataset(
        image_dir,
        label_dir,
        train_names,
        patch_size=args.patch_size,
        samples_per_image=args.samples_per_image,
        augmentation=train_augmentation,
    )
    validation_dataset = PatchDataset(
        image_dir,
        label_dir,
        validation_names,
        patch_size=args.patch_size,
        samples_per_image=args.samples_per_image,
        augmentation=AugmentationConfig(enabled=False),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = UNet().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )
    cross_entropy = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, 5.0, 2.0], device=device)
    )
    start_epoch = 0
    best_validation_loss = float("inf")

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_validation_loss = float(checkpoint.get("best_vl", float("inf")))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = args.output_dir / "checkpoint_dual.pth"
    best_path = args.output_dir / "best_unet_dual.pth"
    log_path = args.output_dir / "training_log.csv"

    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_losses = []
        train_medulla_dice = []
        train_cortex_dice = []
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = segmentation_loss(
                logits,
                labels,
                cross_entropy,
                include_training_constraints=True,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            train_medulla_dice.append(dice_score(logits, labels, MEDULLA).item())
            train_cortex_dice.append(dice_score(logits, labels, CORTEX).item())

        model.eval()
        validation_losses = []
        validation_medulla_dice = []
        validation_cortex_dice = []
        with torch.no_grad():
            for images, labels in validation_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                validation_losses.append(
                    segmentation_loss(
                        logits,
                        labels,
                        cross_entropy,
                        include_training_constraints=False,
                    ).item()
                )
                validation_medulla_dice.append(
                    dice_score(logits, labels, MEDULLA).item()
                )
                validation_cortex_dice.append(
                    dice_score(logits, labels, CORTEX).item()
                )

        train_loss = float(np.mean(train_losses))
        validation_loss = float(np.mean(validation_losses))
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "train_medulla_dice": float(np.nanmean(train_medulla_dice)),
            "validation_medulla_dice": float(np.nanmean(validation_medulla_dice)),
            "train_cortex_dice": float(np.nanmean(train_cortex_dice)),
            "validation_cortex_dice": float(np.nanmean(validation_cortex_dice)),
        }
        append_log(log_path, row)
        print(
            f"Epoch {epoch:03d} | train={train_loss:.4f} "
            f"validation={validation_loss:.4f} | "
            f"medulla Dice={row['validation_medulla_dice']:.3f} | "
            f"cortex Dice={row['validation_cortex_dice']:.3f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_vl": best_validation_loss,
            "args": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
        }
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            checkpoint["best_vl"] = best_validation_loss
            torch.save(checkpoint, best_path)
            print(f"Saved best checkpoint: {best_path}")
        torch.save(checkpoint, latest_path)


if __name__ == "__main__":
    main()

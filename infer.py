"""Run MCAR U-Net inference on pre-cropped 10-cm ROI images."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from mcar_unet.inference import sliding_window_predict
from mcar_unet.model import UNet
from mcar_unet.postprocessing import (
    anatomy_constrained_postprocess,
    compute_mcar,
    compute_section_mcar,
)
from mcar_unet.preprocessing import read_image, write_label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument(
        "--closing-radius",
        type=int,
        default=10,
        help="Disk radius in pixels for manuscript post-processing.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-postprocessing", action="store_true")
    return parser.parse_args()


def load_model(weights: Path, device: torch.device) -> UNet:
    model = UNet().to(device)
    checkpoint = torch.load(weights, map_location=device)
    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model = load_model(args.weights, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(args.input_dir.glob("*.nrrd"))
    if not image_paths:
        raise FileNotFoundError(f"No .nrrd files found in {args.input_dir}")

    rows = []
    for image_path in image_paths:
        image, reference = read_image(image_path)
        prediction = sliding_window_predict(
            image,
            model,
            device,
            patch_size=args.patch_size,
            stride=args.stride,
        )
        if not args.skip_postprocessing:
            prediction = anatomy_constrained_postprocess(
                prediction,
                image,
                closing_radius=args.closing_radius,
            )

        output_path = args.output_dir / f"{image_path.stem}_pred.nrrd"
        write_label(output_path, prediction, reference)
        mcar = compute_mcar(prediction)
        section_values = compute_section_mcar(prediction, sections=4)
        rows.append(
            {
                "image": image_path.name,
                "prediction": output_path.name,
                "mcar": mcar,
                **{
                    f"section_{index}_mcar": value
                    for index, value in enumerate(section_values, start=1)
                },
            }
        )
        print(f"{image_path.name} -> {output_path.name}; MCAR={mcar:.6f}")

    with (args.output_dir / "mcar_results.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image",
                "prediction",
                "mcar",
                "section_1_mcar",
                "section_2_mcar",
                "section_3_mcar",
                "section_4_mcar",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

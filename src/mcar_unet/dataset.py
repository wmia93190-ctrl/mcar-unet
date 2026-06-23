"""Patch sampling and augmentation for pre-cropped 10-cm ROIs."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import make_dual_channel, read_image, read_label

CORTEX = 2


@dataclass
class AugmentationConfig:
    enabled: bool = True
    affine_probability: float = 0.7
    one_side_gamma_probability: float = 0.5
    cortex_thickness_probability: float = 0.4
    occlusion_probability: float = 0.3
    include_source_extras: bool = True


def crop_with_padding(
    image: np.ndarray,
    label: np.ndarray,
    y0: int,
    x0: int,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape
    y1, x1 = y0 + size, x0 + size
    top, left = max(0, -y0), max(0, -x0)
    bottom, right = max(0, y1 - height), max(0, x1 - width)
    if top or left or bottom or right:
        image = np.pad(image, ((top, bottom), (left, right)), mode="reflect")
        label = np.pad(label, ((top, bottom), (left, right)), mode="constant")
        y0 += top
        x0 += left
    return image[y0 : y0 + size, x0 : x0 + size], label[y0 : y0 + size, x0 : x0 + size]


def sample_patch(
    image: np.ndarray,
    label_map: np.ndarray,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = label_map.shape
    max_y = max(0, height - patch_size)
    max_x = max(0, width - patch_size)
    mode = random.random()

    if mode < 0.6:
        _, x_coordinates = np.where(label_map > 0)
        center_x = x_coordinates.mean() if len(x_coordinates) else None
        y0 = random.randint(0, max_y)
        x0 = (
            random.randint(0, max_x)
            if center_x is None
            else int(center_x - patch_size // 2 + random.randint(-30, 30))
        )
    elif mode < 0.8:
        y0 = random.randint(0, max_y)
        edge_band = min(20, max_x)
        x0 = (
            random.randint(0, edge_band)
            if random.random() < 0.5
            else random.randint(max(0, max_x - edge_band), max_x)
        )
    else:
        y0 = random.randint(0, max_y)
        x0 = random.randint(0, max_x)

    return crop_with_padding(image, label_map, y0, x0, patch_size)


def augment_patch(
    image: np.ndarray,
    label_map: np.ndarray,
    config: AugmentationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if not config.enabled:
        return image, label_map

    patch_size = image.shape[0]
    if random.random() < config.affine_probability:
        angle = random.uniform(-35, 35)
        shear = random.uniform(-15, 15)
        transform = cv2.getRotationMatrix2D(
            (patch_size // 2, patch_size // 2),
            angle,
            1.0,
        )
        transform[0, 1] += np.tan(np.deg2rad(shear))
        image = cv2.warpAffine(
            image,
            transform,
            (patch_size, patch_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        label_map = cv2.warpAffine(
            label_map,
            transform,
            (patch_size, patch_size),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )

    if random.random() < config.one_side_gamma_probability:
        gamma = random.uniform(0.6, 1.6)
        midpoint = patch_size // 2
        region = slice(0, midpoint) if random.random() < 0.5 else slice(midpoint, None)
        image[:, region] = np.power(np.clip(image[:, region], 0, None), gamma)

    if config.include_source_extras and random.random() < config.occlusion_probability:
        bar_width = random.randint(10, min(30, patch_size))
        x0 = random.randint(0, patch_size - bar_width)
        image[:, x0 : x0 + bar_width] = random.uniform(0.0, 1.0)

    if (
        config.include_source_extras
        and random.random() < config.cortex_thickness_probability
    ):
        cortex = (label_map == CORTEX).astype(np.uint8)
        if cortex.sum() > 50:
            kernel_size = random.randint(3, 9)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (kernel_size, kernel_size),
            )
            cortex = (
                cv2.erode(cortex, kernel)
                if random.random() < 0.5
                else cv2.dilate(cortex, kernel)
            )
            label_map[label_map == CORTEX] = 0
            label_map[cortex == 1] = CORTEX

    return image, label_map


class PatchDataset(Dataset):
    def __init__(
        self,
        image_dir: str | Path,
        label_dir: str | Path,
        image_names: Sequence[str],
        patch_size: int = 256,
        samples_per_image: int = 8,
        augmentation: AugmentationConfig | None = None,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.image_names = list(image_names)
        self.patch_size = patch_size
        self.samples_per_image = samples_per_image
        self.augmentation = augmentation or AugmentationConfig(enabled=False)

    def __len__(self) -> int:
        return len(self.image_names) * self.samples_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_name = self.image_names[index // self.samples_per_image]
        image, _ = read_image(self.image_dir / image_name)
        label_name = f"{Path(image_name).stem}_label.nrrd"
        label_map = read_label(self.label_dir / label_name)
        if image.shape != label_map.shape:
            raise ValueError(
                f"Image/label shape mismatch for {image_name}: "
                f"{image.shape} vs {label_map.shape}"
            )

        background_threshold = np.percentile(image, 5)
        image, label_map = sample_patch(image, label_map, self.patch_size)
        image = image * (image > background_threshold).astype(np.float32)
        image, label_map = augment_patch(image, label_map, self.augmentation)
        channels = make_dual_channel(image)
        return torch.from_numpy(channels).float(), torch.from_numpy(label_map).long()


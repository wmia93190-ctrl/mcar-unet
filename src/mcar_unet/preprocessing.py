"""Image loading and dual-channel radiographic preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import SimpleITK as sitk


def _to_2d(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array).squeeze()
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D ROI after squeezing, got shape {array.shape}.")
    return array


def read_image(path: str | Path) -> Tuple[np.ndarray, sitk.Image]:
    image = sitk.ReadImage(str(path))
    array = _to_2d(sitk.GetArrayFromImage(image)).astype(np.float32)
    return array, image


def read_label(path: str | Path) -> np.ndarray:
    image = sitk.ReadImage(str(path))
    return _to_2d(sitk.GetArrayFromImage(image)).astype(np.int64)


def _percentile_scale(image: np.ndarray) -> np.ndarray:
    low, high = np.percentile(image, [1, 99])
    image = np.clip(image, low, high)
    return (image - low) / (high - low + 1e-6)


def intensity_raw(image: np.ndarray) -> np.ndarray:
    image = _percentile_scale(image)
    image = image**1.2
    image = (image - image.mean()) / (image.std() + 1e-5)
    return image.astype(np.float32)


def intensity_clahe(image: np.ndarray) -> np.ndarray:
    image = _percentile_scale(image)
    image_u8 = np.uint8(np.clip(image * 255.0, 0, 255))
    image_u8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image_u8)
    image = image_u8.astype(np.float32) / 255.0
    image = image**0.9
    image = (image - image.mean()) / (image.std() + 1e-5)
    return image.astype(np.float32)


def make_dual_channel(image: np.ndarray) -> np.ndarray:
    return np.stack([intensity_raw(image), intensity_clahe(image)], axis=0)


def write_label(
    path: str | Path,
    label: np.ndarray,
    reference: sitk.Image | None = None,
) -> None:
    output = sitk.GetImageFromArray(label.astype(np.uint8))
    if reference is not None and output.GetDimension() == reference.GetDimension():
        output.CopyInformation(reference)
    sitk.WriteImage(output, str(path))

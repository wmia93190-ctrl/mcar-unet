"""Gaussian-weighted sliding-window inference."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .preprocessing import make_dual_channel


def gaussian_weight(size: int) -> np.ndarray:
    axis = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(axis, axis)
    sigma = size / 6.0
    return np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2)).astype(np.float32)


@torch.no_grad()
def sliding_window_predict(
    image: np.ndarray,
    model: nn.Module,
    device: torch.device,
    patch_size: int = 256,
    stride: int = 128,
    num_classes: int = 3,
) -> np.ndarray:
    height, width = image.shape
    padding = patch_size // 2
    padded = np.pad(image, ((padding, padding), (padding, padding)), mode="reflect")
    padded_height, padded_width = padded.shape
    scores = np.zeros((num_classes, padded_height, padded_width), dtype=np.float32)
    counts = np.zeros((padded_height, padded_width), dtype=np.float32)
    weight = gaussian_weight(patch_size)

    y_positions = list(range(0, padded_height - patch_size + 1, stride))
    x_positions = list(range(0, padded_width - patch_size + 1, stride))
    if y_positions[-1] != padded_height - patch_size:
        y_positions.append(padded_height - patch_size)
    if x_positions[-1] != padded_width - patch_size:
        x_positions.append(padded_width - patch_size)

    for y0 in y_positions:
        for x0 in x_positions:
            patch = padded[y0 : y0 + patch_size, x0 : x0 + patch_size]
            channels = make_dual_channel(patch)
            tensor = torch.from_numpy(channels).float().unsqueeze(0).to(device)
            probability = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
            scores[:, y0 : y0 + patch_size, x0 : x0 + patch_size] += probability * weight
            counts[y0 : y0 + patch_size, x0 : x0 + patch_size] += weight

    scores = scores[:, padding : padding + height, padding : padding + width]
    counts = counts[padding : padding + height, padding : padding + width]
    return np.argmax(scores / (counts + 1e-6), axis=0).astype(np.uint8)


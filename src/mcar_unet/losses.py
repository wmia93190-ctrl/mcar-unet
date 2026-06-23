"""Losses retained from the source implementation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_fill_holes
from torch import Tensor

BACKGROUND = 0
MEDULLA = 1
CORTEX = 2
NUM_CLASSES = 3


def soft_dice_loss(
    logits: Tensor,
    target: Tensor,
    class_weights: Sequence[float] | None = None,
    eps: float = 1e-6,
) -> Tensor:
    probability = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).float()
    dimensions = (0, 2, 3)
    intersection = (probability * one_hot).sum(dimensions)
    denominator = (probability + one_hot).sum(dimensions)
    dice = (2.0 * intersection + eps) / (denominator + eps)

    if class_weights is not None:
        # Kept exactly compatible with the source training script.
        weights = torch.as_tensor(class_weights, device=logits.device, dtype=torch.float32)
        dice = dice * weights / (weights.sum() + eps)
    return 1.0 - dice.mean()


def medulla_dice_loss(logits: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    probability = torch.softmax(logits, dim=1)[:, MEDULLA]
    truth = (target == MEDULLA).float()
    intersection = (probability * truth).sum()
    denominator = probability.sum() + truth.sum()
    if denominator.item() < eps:
        return logits.sum() * 0.0
    return 1.0 - (2.0 * intersection + eps) / (denominator + eps)


def inner_prior_loss(logits: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    masks = []
    for sample in target.detach().cpu().numpy():
        cortex = (sample == CORTEX).astype(np.uint8)
        if cortex.sum() < 20:
            masks.append(np.zeros_like(cortex, dtype=np.float32))
            continue
        filled = binary_fill_holes(cortex)
        masks.append(((filled == 1) & (cortex == 0)).astype(np.float32))

    inner = torch.from_numpy(np.stack(masks)).to(logits.device)
    background_probability = torch.softmax(logits, dim=1)[:, BACKGROUND]
    return (background_probability * inner).sum() / (inner.sum() + eps)


def outside_cortex_loss(
    logits: Tensor,
    target: Tensor,
    cortex_id: int = CORTEX,
    dilation_radius: int = 7,
) -> Tensor:
    cortex_probability = torch.softmax(logits, dim=1)[:, cortex_id]
    bone = (target > BACKGROUND).float()
    if dilation_radius > 0:
        size = 2 * dilation_radius + 1
        kernel = torch.ones(1, 1, size, size, device=bone.device)
        allowed = F.conv2d(bone.unsqueeze(1), kernel, padding=dilation_radius)
        allowed = (allowed > 0).float().squeeze(1)
    else:
        allowed = bone
    return (cortex_probability * (1.0 - allowed)).mean()


def pair_consistency_loss(
    logits: Tensor,
    target: Tensor,
    cortex_id: int = CORTEX,
    eps: float = 1e-6,
) -> Tensor:
    cortex_probability = torch.softmax(logits, dim=1)[:, cortex_id]
    bone = (target > BACKGROUND).float()
    losses = []

    for index in range(cortex_probability.shape[0]):
        bone_mask = bone[index]
        if bone_mask.sum() < 50:
            continue
        x_coordinates = torch.where(bone_mask > 0)[1]
        center = int(x_coordinates.float().mean().item())
        left = bone_mask[:, :center] > 0
        right = bone_mask[:, center:] > 0
        if left.sum() < 20 or right.sum() < 20:
            continue
        left_mass = (cortex_probability[index, :, :center] * left).sum()
        right_mass = (cortex_probability[index, :, center:] * right).sum()
        losses.append(torch.abs(left_mass - right_mass) / (left_mass + right_mass + eps))

    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def dice_score(logits: Tensor, target: Tensor, class_id: int, eps: float = 1e-6) -> Tensor:
    prediction = torch.argmax(logits, dim=1)
    predicted_class = (prediction == class_id).float()
    true_class = (target == class_id).float()
    intersection = (predicted_class * true_class).sum()
    denominator = predicted_class.sum() + true_class.sum()
    if denominator.item() == 0:
        return torch.tensor(float("nan"), device=logits.device)
    return (2.0 * intersection + eps) / (denominator + eps)

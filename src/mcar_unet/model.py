"""Compact two-input U-Net used in the MCAR segmentation pipeline."""

import torch
from torch import Tensor, nn


class Conv(nn.Module):
    """Name-compatible block for checkpoints produced by the source script."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.n = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.n(x)


class UNet(nn.Module):
    """Two-channel, three-class U-Net matching the released training code."""

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 3,
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        self.d1 = Conv(in_channels, base_channels)
        self.d2 = Conv(base_channels, base_channels * 2)
        self.d3 = Conv(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.u2 = Conv(base_channels * 6, base_channels * 2)
        self.u1 = Conv(base_channels * 3, base_channels)
        self.out = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        skip1 = self.d1(x)
        skip2 = self.d2(self.pool(skip1))
        x = self.d3(self.pool(skip2))
        x = self.up(x)
        x = self.u2(torch.cat([x, skip2], dim=1))
        x = self.up(x)
        x = self.u1(torch.cat([x, skip1], dim=1))
        return self.out(x)

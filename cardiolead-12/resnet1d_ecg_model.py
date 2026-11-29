"""1D ResNet architecture for 12-lead ECG multi-label classification."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class ResidualBlock1D(nn.Module):
    """1D residual block with two convolutions, BatchNorm1d, ReLU, and optional stride-2 skip."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 9,
        stride: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet1DECG(nn.Module):
    """4-stage 1D ResNet with global average + max pooling and independent multi-label logits."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 12,
        base_channels: int = 64,
        blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
        kernel_size: int = 9,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if len(blocks_per_stage) != 4:
            raise ValueError("blocks_per_stage must have length 4.")
        if kernel_size < 7 or kernel_size > 15 or kernel_size % 2 == 0:
            raise ValueError("kernel_size should be an odd integer between 7 and 15.")

        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels,
                base_channels,
                kernel_size=kernel_size,
                stride=2,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        )

        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        stages = []
        curr_c = base_channels
        for stage_idx, (out_c, n_blocks) in enumerate(zip(channels, blocks_per_stage)):
            stride = 1 if stage_idx == 0 else 2
            layers = [
                ResidualBlock1D(curr_c, out_c, kernel_size=kernel_size, stride=stride, dropout=dropout)
            ]
            for _ in range(1, n_blocks):
                layers.append(
                    ResidualBlock1D(out_c, out_c, kernel_size=kernel_size, stride=1, dropout=dropout)
                )
            stages.append(nn.Sequential(*layers))
            curr_c = out_c

        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(curr_c * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw multi-label logits of shape [B, num_classes] (no softmax)."""
        feat = self.stem(x)
        feat = self.stages(feat)
        avg_pool = feat.mean(dim=-1)
        max_pool = feat.amax(dim=-1)
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        return self.head(pooled)

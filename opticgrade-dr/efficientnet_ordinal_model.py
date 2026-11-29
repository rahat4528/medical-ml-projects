"""Pretrained EfficientNet with cumulative ordinal or regression heads for DR grading."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import timm
import torch
import torch.nn as nn


def encode_ordinal_targets(grades: torch.Tensor, num_classes: int = 5) -> torch.Tensor:
    """Encode integer grades {0..4} into 4 cumulative binary targets [>=1, >=2, >=3, >=4]."""
    thresholds = torch.arange(1, num_classes, device=grades.device).unsqueeze(0)
    return (grades.unsqueeze(1) >= thresholds).float()


def decode_ordinal_probabilities(probs: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Decode cumulative probabilities [B, 4] into integer grades {0..4}."""
    return (probs >= threshold).sum(dim=1).long()


class EfficientNetOrdinal(nn.Module):
    """timm EfficientNet backbone with `cumulative` (4 sigmoids) or `regression` (1 output) head."""

    def __init__(
        self,
        backbone_name: str = "efficientnet_b3",
        head_type: str = "cumulative",
        pretrained: bool = True,
        local_weights_path: Optional[str] = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if head_type not in ("cumulative", "regression"):
            raise ValueError(f"Unsupported head_type '{head_type}'. Choose 'cumulative' or 'regression'.")

        self.head_type = head_type
        use_pretrained = pretrained and (local_weights_path is None)
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=use_pretrained,
            num_classes=0,
            drop_rate=dropout,
        )
        if local_weights_path is not None:
            state = torch.load(Path(local_weights_path), map_location="cpu", weights_only=True)
            if "state_dict" in state:
                state = state["state_dict"]
            self.backbone.load_state_dict(state, strict=False)

        in_features = self.backbone.num_features
        out_dim = 4 if head_type == "cumulative" else 1
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, out_dim),
        )

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters for Stage A head-only transfer learning."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters for Stage B full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

"""Soft Dice loss, optional Dice+BCE ablation, and hard-threshold segmentation metrics."""

from __future__ import annotations

import torch
import torch.nn as nn


class SoftDiceLoss(nn.Module):
    """Soft Dice loss computed on sigmoid probabilities over each sample."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets_f = targets.float()

        dims = tuple(range(1, probs.ndim))
        intersection = (probs * targets_f).sum(dim=dims)
        union = probs.sum(dim=dims) + targets_f.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class DiceBCELoss(nn.Module):
    """Optional ablation loss combining Soft Dice Loss and BCEWithLogitsLoss."""

    def __init__(self, smooth: float = 1.0, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.dice = SoftDiceLoss(smooth=smooth)
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return (1.0 - self.bce_weight) * self.dice(logits, targets) + self.bce_weight * self.bce(
            logits, targets.float()
        )


def build_loss(loss_name: str = "dice") -> nn.Module:
    """Build segmentation loss; `dice` is default, `dice_bce` is optional ablation."""
    if loss_name == "dice":
        return SoftDiceLoss()
    if loss_name == "dice_bce":
        return DiceBCELoss()
    raise ValueError(f"Unsupported loss '{loss_name}'. Choose 'dice' or 'dice_bce'.")


@torch.no_grad()
def compute_dice_score(
    probs: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    empty_score: float = 1.0,
) -> torch.Tensor:
    """Compute per-sample hard-threshold Dice score.

    Empty-mask rule: if both prediction and ground truth have zero foreground pixels,
    the slice receives `empty_score` (default 1.0). If only one is empty, Dice is 0.0.
    """
    preds = (probs >= threshold).float()
    t = (targets > 0.5).float()

    dims = tuple(range(1, preds.ndim))
    inter = (preds * t).sum(dim=dims)
    pred_sum = preds.sum(dim=dims)
    targ_sum = t.sum(dim=dims)
    denom = pred_sum + targ_sum

    both_empty = (pred_sum == 0) & (targ_sum == 0)
    dice = torch.where(
        both_empty,
        torch.full_like(denom, empty_score),
        torch.where(denom > 0, (2.0 * inter) / denom.clamp_min(1e-8), torch.zeros_like(denom)),
    )
    return dice


@torch.no_grad()
def compute_iou_score(
    probs: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    empty_score: float = 1.0,
) -> torch.Tensor:
    """Compute per-sample hard-threshold IoU (Jaccard) score with the same empty rule."""
    preds = (probs >= threshold).float()
    t = (targets > 0.5).float()

    dims = tuple(range(1, preds.ndim))
    inter = (preds * t).sum(dim=dims)
    union = preds.sum(dim=dims) + t.sum(dim=dims) - inter

    both_empty = (preds.sum(dim=dims) == 0) & (t.sum(dim=dims) == 0)
    iou = torch.where(
        both_empty,
        torch.full_like(union, empty_score),
        torch.where(union > 0, inter / union.clamp_min(1e-8), torch.zeros_like(union)),
    )
    return iou

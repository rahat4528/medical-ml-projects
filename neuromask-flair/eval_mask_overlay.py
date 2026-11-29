"""Evaluation metrics, validation threshold tuning, and contour overlay plotting for neuromask-flair."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dice_loss import compute_dice_score, compute_iou_score


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[str], torch.Tensor]:
    """Run inference on a DataLoader and return probabilities, targets, patient IDs, and images."""
    model.eval()
    all_probs: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    all_patients: List[str] = []
    all_images: List[torch.Tensor] = []

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu()
        all_probs.append(probs)
        all_targets.append(masks.cpu())
        all_images.append(images.cpu())
        all_patients.extend(list(batch["patient_id"]))

    return (
        torch.cat(all_probs, dim=0),
        torch.cat(all_targets, dim=0),
        all_patients,
        torch.cat(all_images, dim=0),
    )


def tune_threshold_on_val(
    val_probs: torch.Tensor,
    val_targets: torch.Tensor,
    threshold_grid: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7),
    empty_score: float = 1.0,
) -> float:
    """Select the probability threshold maximizing mean validation Dice."""
    best_thr = float(threshold_grid[0])
    best_dice = -1.0
    for thr in threshold_grid:
        score = float(
            compute_dice_score(
                val_probs, val_targets, threshold=float(thr), empty_score=empty_score
            ).mean()
        )
        if score > best_dice:
            best_dice = score
            best_thr = float(thr)
    return best_thr


def evaluate_segmentation(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    empty_score: float = 1.0,
    overlays_dir: Path | None = None,
) -> Dict[str, Any]:
    """Evaluate Dice (all slices, tumor-positive slices, per-patient) and IoU, plus overlays."""
    probs, targets, patient_ids, images = collect_predictions(model, loader, device)
    dice_per_slice = compute_dice_score(
        probs, targets, threshold=threshold, empty_score=empty_score
    )
    iou_per_slice = compute_iou_score(
        probs, targets, threshold=threshold, empty_score=empty_score
    )

    pos_mask = targets.sum(dim=(1, 2, 3)) > 0
    if pos_mask.any():
        pos_dice = float(dice_per_slice[pos_mask].mean())
        pos_iou = float(iou_per_slice[pos_mask].mean())
    else:
        pos_dice = float(dice_per_slice.mean())
        pos_iou = float(iou_per_slice.mean())

    patient_scores: Dict[str, List[float]] = {}
    for pid, d in zip(patient_ids, dice_per_slice.tolist()):
        patient_scores.setdefault(pid, []).append(float(d))
    mean_patient_dice = float(
        np.mean([np.mean(scores) for scores in patient_scores.values()])
    )

    metrics: Dict[str, Any] = {
        "threshold": float(threshold),
        "empty_slice_perfect_score": float(empty_score),
        "all_slices_dice": float(dice_per_slice.mean()),
        "tumor_positive_dice": pos_dice,
        "mean_patient_dice": mean_patient_dice,
        "all_slices_iou": float(iou_per_slice.mean()),
        "tumor_positive_iou": pos_iou,
        "num_slices": int(len(dice_per_slice)),
        "num_positive_slices": int(pos_mask.sum().item()),
        "num_patients": int(len(patient_scores)),
    }

    if overlays_dir is not None:
        save_overlay_panels(
            images=images,
            targets=targets,
            probs=probs,
            dice_scores=dice_per_slice,
            threshold=threshold,
            overlays_dir=overlays_dir,
        )

    return metrics


def _save_single_panel(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    dice_val: float,
    label: str,
    out_path: Path,
) -> None:
    """Save a 4-panel figure: MRI | Ground Truth | Prediction | Contour Overlay."""
    img_vis = image[0]  # First channel (grayscale FLAIR)
    img_vis = (img_vis - img_vis.min()) / max(float(img_vis.max() - img_vis.min()), 1e-6)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    axes[0].imshow(img_vis, cmap="gray")
    axes[0].set_title("MRI (FLAIR)")

    axes[1].imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground Truth")

    axes[2].imshow(pred_mask, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"Prediction (Dice={dice_val:.3f})")

    axes[3].imshow(img_vis, cmap="gray")
    if gt_mask.max() > 0:
        axes[3].contour(gt_mask, levels=[0.5], colors=["lime"], linewidths=1.5)
    if pred_mask.max() > 0:
        axes[3].contour(pred_mask, levels=[0.5], colors=["red"], linewidths=1.5)
    axes[3].set_title("Contour (GT=Green, Pred=Red)")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"Neuromask FLAIR — {label.capitalize()} Case", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_overlay_panels(
    images: torch.Tensor,
    targets: torch.Tensor,
    probs: torch.Tensor,
    dice_scores: torch.Tensor,
    threshold: float,
    overlays_dir: Path,
) -> Dict[str, str]:
    """Save best, median, and worst case 4-panel contour overlays to `overlays_dir`."""
    overlays_dir = Path(overlays_dir)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    pos_indices = torch.where(targets.sum(dim=(1, 2, 3)) > 0)[0]
    candidate_indices = pos_indices if len(pos_indices) >= 3 else torch.arange(len(dice_scores))

    cand_scores = dice_scores[candidate_indices]
    order = torch.argsort(cand_scores)

    worst_idx = int(candidate_indices[order[0]].item())
    median_idx = int(candidate_indices[order[len(order) // 2]].item())
    best_idx = int(candidate_indices[order[-1]].item())

    selected = {"best": best_idx, "median": median_idx, "worst": worst_idx}
    saved: Dict[str, str] = {}

    for name, idx in selected.items():
        out_file = overlays_dir / f"{name}_overlay.png"
        _save_single_panel(
            image=images[idx].numpy(),
            gt_mask=targets[idx, 0].numpy(),
            pred_mask=(probs[idx, 0].numpy() >= threshold).astype(np.float32),
            dice_val=float(dice_scores[idx].item()),
            label=name,
            out_path=out_file,
        )
        saved[name] = str(out_file)

    return saved

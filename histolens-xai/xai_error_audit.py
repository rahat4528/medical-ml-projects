"""XAI error audit grids and center 32x32 Grad-CAM energy share CSV."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from gradcam_explainer import GradCAMExplainer, compute_center_energy_share


def build_audit_buckets(
    probs: Sequence[float],
    labels: Sequence[int],
    max_per_bucket: int = 4,
) -> Dict[str, List[int]]:
    """Select indices for confident correct, most uncertain, and worst misclassified buckets."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    preds = (p >= 0.5).astype(int)

    correct_idx = np.where(preds == y)[0]
    if len(correct_idx) > 0:
        conf_scores = np.abs(p[correct_idx] - 0.5)
        conf_order = correct_idx[np.argsort(-conf_scores)]
        confident_correct = conf_order[:max_per_bucket].tolist()
    else:
        confident_correct = np.argsort(-np.abs(p - 0.5))[:max_per_bucket].tolist()

    uncertain_order = np.argsort(np.abs(p - 0.5))
    most_uncertain = uncertain_order[:max_per_bucket].tolist()

    err_idx = np.where(preds != y)[0]
    if len(err_idx) > 0:
        err_mag = np.abs(p[err_idx] - y[err_idx])
        worst_misclassified = err_idx[np.argsort(-err_mag)][:max_per_bucket].tolist()
    else:
        worst_misclassified = np.argsort(-np.abs(p - y))[:max_per_bucket].tolist()

    return {
        "confident_correct": confident_correct,
        "most_uncertain": most_uncertain,
        "worst_misclassified": worst_misclassified,
    }


def _save_bucket_grid(
    bucket_name: str,
    indices: Sequence[int],
    raw_images: Sequence[np.ndarray],
    cams: Sequence[np.ndarray],
    labels: Sequence[int],
    probs: Sequence[float],
    out_path: Path,
) -> None:
    """Save a grid of Grad-CAM overlays with center 32x32 box, true label, and probability."""
    n = max(len(indices), 1)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.8))
    if n == 1:
        axes = [axes]

    for ax, img_np, cam, lbl, prob in zip(axes, raw_images, cams, labels, probs):
        ax.imshow(img_np)
        ax.imshow(cam, cmap="jet", alpha=0.4, vmin=0.0, vmax=1.0)
        rect = patches.Rectangle((32, 32), 32, 32, linewidth=1.8, edgecolor="lime", facecolor="none")
        ax.add_patch(rect)
        ax.set_title(f"y={lbl} | p={prob:.2f}", fontsize=10)
        ax.axis("off")

    fig.suptitle(f"Histolens XAI Audit — {bucket_name.replace('_', ' ').title()}", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_xai_audit(
    model: torch.nn.Module,
    dataset: Dataset,
    probs: Sequence[float],
    labels: Sequence[int],
    device: torch.device,
    audit_dir: Path,
    max_per_bucket: int = 4,
) -> Dict[str, Any]:
    """Generate Grad-CAM audit grids and save per-bucket center 32x32 energy share CSV."""
    audit_dir = Path(audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    buckets = build_audit_buckets(probs, labels, max_per_bucket=max_per_bucket)

    target_layer = model.get_target_layer()  # type: ignore[operator]
    energy_rows: List[Dict[str, Any]] = []
    grid_paths: Dict[str, str] = {}

    with GradCAMExplainer(model, target_layer) as explainer:
        for bucket_name, idx_list in buckets.items():
            raw_imgs, cams, b_labels, b_probs = [], [], [], []
            energies = []
            for idx in idx_list:
                sample = dataset[int(idx)]
                x_in = sample["image"].unsqueeze(0).to(device)
                raw_np = sample["raw_image"].permute(1, 2, 0).numpy()
                cam_np, pred_p = explainer.generate(x_in, output_size=(96, 96))
                share = compute_center_energy_share(cam_np, box_size=32)

                raw_imgs.append(raw_np)
                cams.append(cam_np)
                b_labels.append(int(labels[int(idx)]))
                b_probs.append(float(pred_p))
                energies.append(share)

            grid_file = audit_dir / f"{bucket_name}_grid.png"
            _save_bucket_grid(bucket_name, idx_list, raw_imgs, cams, b_labels, b_probs, grid_file)
            grid_paths[bucket_name] = str(grid_file)

            energy_rows.append(
                {
                    "bucket": bucket_name,
                    "n_samples": len(idx_list),
                    "mean_center_32x32_energy_share": float(np.mean(energies)) if energies else 0.0,
                    "min_center_32x32_energy_share": float(np.min(energies)) if energies else 0.0,
                    "max_center_32x32_energy_share": float(np.max(energies)) if energies else 0.0,
                }
            )

    csv_path = audit_dir / "center_energy_share.csv"
    pd.DataFrame(energy_rows).to_csv(csv_path, index=False)
    return {"grid_paths": grid_paths, "energy_csv": str(csv_path), "buckets": energy_rows}

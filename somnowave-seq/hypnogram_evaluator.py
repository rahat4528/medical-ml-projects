"""Sleep staging metrics, hypnogram plots, and CNN-only vs CNN+LSTM ablation table."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score


def compute_sleep_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    stage_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute accuracy, macro-F1, Cohen's kappa, per-stage F1, and confusion matrix."""
    labels = list(range(len(stage_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y_true, y_pred, labels=labels))
    per_stage = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_stage_f1 = {name: float(val) for name, val in zip(stage_names, per_stage)}
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "cohens_kappa": kappa,
        "per_stage_f1": per_stage_f1,
        "confusion_matrix": cm,
    }


def plot_hypnograms(
    night_predictions: Sequence[Dict[str, Any]],
    stage_names: Sequence[str],
    out_dir: Path,
) -> Dict[str, str]:
    """Plot true vs predicted hypnograms for best, median, and worst test nights."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not night_predictions:
        return {}

    sorted_nights = sorted(night_predictions, key=lambda d: float(d["accuracy"]))
    selected = {
        "worst": sorted_nights[0],
        "median": sorted_nights[len(sorted_nights) // 2],
        "best": sorted_nights[-1],
    }

    saved: Dict[str, str] = {}
    for rank_label, item in selected.items():
        y_t = np.asarray(item["y_true"])
        y_p = np.asarray(item["y_pred"])
        epochs_x = np.arange(len(y_t)) * 0.5  # minutes (30s per epoch)

        fig, ax = plt.subplots(figsize=(12, 3.5))
        ax.step(epochs_x, y_t, where="post", label="True Stage", linewidth=1.6, color="navy")
        ax.step(epochs_x, y_p, where="post", label="Predicted Stage", linewidth=1.2, linestyle="--", color="crimson")
        ax.set_yticks(range(len(stage_names)))
        ax.set_yticklabels(list(stage_names))
        ax.set_xlabel("Time (minutes)")
        ax.set_title(
            f"{rank_label.capitalize()} Test Night ({item['night_id']}) — Acc={item['accuracy']:.3f}"
        )
        ax.legend(loc="upper right")
        fig.tight_layout()

        out_path = out_dir / f"{rank_label}_hypnogram.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        saved[rank_label] = str(out_path)

    return saved


def format_ablation_table(
    cnn_only_metrics: Dict[str, Any],
    cnn_lstm_metrics: Dict[str, Any],
) -> str:
    """Format a markdown ablation table comparing CNN-only vs CNN + LSTM."""
    lines = [
        "| Model | Accuracy | Macro-F1 | Cohen's Kappa |",
        "| :--- | :---: | :---: | :---: |",
        (
            f"| CNN-only (epoch-level) | {cnn_only_metrics['accuracy']:.4f} | "
            f"{cnn_only_metrics['macro_f1']:.4f} | {cnn_only_metrics['cohens_kappa']:.4f} |"
        ),
        (
            f"| CNN + BiLSTM (sequence) | {cnn_lstm_metrics['accuracy']:.4f} | "
            f"{cnn_lstm_metrics['macro_f1']:.4f} | {cnn_lstm_metrics['cohens_kappa']:.4f} |"
        ),
    ]
    return "\n".join(lines)

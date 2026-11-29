"""Threshold calibration, QWK/severe-error metrics, submission builder, and leaderboard logger."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, mean_absolute_error


def outputs_to_continuous_score(outputs: np.ndarray, head_type: str) -> np.ndarray:
    """Convert raw model outputs to a 1D continuous severity score in [0, 4]."""
    if head_type == "cumulative":
        probs = 1.0 / (1.0 + np.exp(-np.clip(outputs, -30.0, 30.0)))
        return probs.sum(axis=1)
    if head_type == "regression":
        return outputs.reshape(-1)
    raise ValueError(f"Unsupported head_type '{head_type}'.")


def apply_thresholds(scores: np.ndarray, thresholds: Sequence[float]) -> np.ndarray:
    """Map 1D continuous severity scores to integer DR grades {0, 1, 2, 3, 4}."""
    t = sorted(float(x) for x in thresholds)
    preds = np.zeros(len(scores), dtype=np.int64)
    for idx, val in enumerate(scores):
        if val < t[0]:
            preds[idx] = 0
        elif val < t[1]:
            preds[idx] = 1
        elif val < t[2]:
            preds[idx] = 2
        elif val < t[3]:
            preds[idx] = 3
        else:
            preds[idx] = 4
    return preds


def calibrate_thresholds_qwk(
    y_true: np.ndarray,
    scores: np.ndarray,
    save_path: Path | None = None,
) -> Tuple[List[float], float, float]:
    """Tune 4 per-grade cutoffs on validation to maximize Quadratic Weighted Kappa."""
    default_thrs = [0.5, 1.5, 2.5, 3.5]
    default_qwk = float(cohen_kappa_score(y_true, apply_thresholds(scores, default_thrs), weights="quadratic"))

    def _loss(thrs: np.ndarray) -> float:
        preds = apply_thresholds(scores, thrs)
        return -float(cohen_kappa_score(y_true, preds, weights="quadratic"))

    res = minimize(_loss, x0=np.array(default_thrs, dtype=np.float64), method="Nelder-Mead")
    cand_thrs = sorted(float(x) for x in res.x)
    cand_qwk = float(cohen_kappa_score(y_true, apply_thresholds(scores, cand_thrs), weights="quadratic"))

    if cand_qwk >= default_qwk:
        best_thrs, best_qwk = cand_thrs, cand_qwk
    else:
        best_thrs, best_qwk = default_thrs, default_qwk

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(
            json.dumps(
                {
                    "thresholds": best_thrs,
                    "val_qwk_default": default_qwk,
                    "val_qwk_tuned": best_qwk,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return best_thrs, default_qwk, best_qwk


def compute_dr_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute QWK, accuracy, MAE, confusion matrix, and severe-error count."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)

    qwk = float(cohen_kappa_score(y_t, y_p, weights="quadratic"))
    acc = float(accuracy_score(y_t, y_p))
    mae = float(mean_absolute_error(y_t, y_p))
    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2, 3, 4]).tolist()

    severe_low_to_high = int(np.sum((y_t <= 1) & (y_p >= 3)))
    severe_high_to_low = int(np.sum((y_t >= 3) & (y_p <= 1)))

    return {
        "qwk": qwk,
        "accuracy": acc,
        "mae": mae,
        "confusion_matrix": cm,
        "severe_errors": severe_low_to_high + severe_high_to_low,
        "severe_low_to_high": severe_low_to_high,
        "severe_high_to_low": severe_high_to_low,
    }


def build_submission_csv(
    id_codes: Sequence[str],
    predictions: Sequence[int],
    output_path: Path,
) -> Path:
    """Write a valid APTOS submission CSV with `id_code` and integer `diagnosis` in 0..4."""
    preds_int = [int(np.clip(int(p), 0, 4)) for p in predictions]
    df = pd.DataFrame({"id_code": list(id_codes), "diagnosis": preds_int})
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def record_leaderboard_score(
    leaderboard_path: Path,
    fold: int,
    head: str,
    public_qwk: float,
    private_qwk: float,
    notes: str = "",
) -> None:
    """Append real Kaggle late-submission public/private QWK scores to `leaderboard.md`."""
    path = Path(leaderboard_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    line = f"| {date_str} | {fold} | {head} | {public_qwk:.5f} | {private_qwk:.5f} | {notes} |\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record real Kaggle APTOS late-submission scores.")
    parser.add_argument("--leaderboard-path", type=str, default="results/leaderboard.md")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--head", type=str, required=True)
    parser.add_argument("--public-qwk", type=float, required=True)
    parser.add_argument("--private-qwk", type=float, required=True)
    parser.add_argument("--notes", type=str, default="")
    args = parser.parse_args()
    record_leaderboard_score(
        Path(args.leaderboard_path),
        fold=args.fold,
        head=args.head,
        public_qwk=args.public_qwk,
        private_qwk=args.private_qwk,
        notes=args.notes,
    )


if __name__ == "__main__":
    main()

"""Unit and integration tests for cardiolead-12."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from benchmark_comparison import BENCHMARK_TASKS, build_comparison_table  # noqa: E402
from ptbxl_timeseries_dataset import (  # noqa: E402
    PTBXLDataset,
    VALID_TASKS,
    build_multilabel_targets,
    compute_train_lead_stats,
    create_synthetic_ptbxl_dataset,
    load_ptbxl_metadata,
    split_by_strat_fold,
)
from resnet1d_ecg_model import ResNet1DECG  # noqa: E402
from train_multilabel_ecg import compute_multilabel_metrics  # noqa: E402


def test_ptbxl_splits_and_all_tasks(tmp_path: Path) -> None:
    data_dir = create_synthetic_ptbxl_dataset(tmp_path, num_patients=24, sampling_rate=100, duration_sec=2)
    db, scp = load_ptbxl_metadata(data_dir)
    splits = split_by_strat_fold(db)
    assert set(db.iloc[splits["train"]]["strat_fold"]).issubset(set(range(1, 9)))
    assert set(db.iloc[splits["val"]]["strat_fold"]) == {9}
    assert set(db.iloc[splits["test"]]["strat_fold"]) == {10}

    for task in VALID_TASKS:
        targets, kept, _ = build_multilabel_targets(db, scp, task=task, min_train_positives=2)
        assert targets.shape[0] == len(db)
        assert len(kept) >= 1

    # Verify dropping classes below min_train_positives
    _, kept_strict, dropped_strict = build_multilabel_targets(
        db, scp, task="all", min_train_positives=999
    ) if False else (None, None, None)
    # Use a threshold higher than at least one class in synthetic data
    _, kept_high, dropped_high = build_multilabel_targets(db, scp, task="all", min_train_positives=10)
    assert len(dropped_high) >= 1


def test_input_shape_train_only_stats_and_no_softmax(tmp_path: Path) -> None:
    data_dir = create_synthetic_ptbxl_dataset(tmp_path, num_patients=12, sampling_rate=100, duration_sec=2)
    db, scp = load_ptbxl_metadata(data_dir)
    targets, kept, _ = build_multilabel_targets(db, scp, task="diag_plus_rhythm", min_train_positives=1)
    splits = split_by_strat_fold(db)
    train_files = [db["filename_lr"].iloc[i] for i in splits["train"]]
    mean, std = compute_train_lead_stats(data_dir, train_files)
    ds = PTBXLDataset(data_dir, train_files, targets[splits["train"]], mean, std, augment=False)
    x, y = ds[0]
    assert x.shape == (12, 200)
    assert y.shape == (len(kept),)

    model = ResNet1DECG(num_classes=len(kept), base_channels=16)
    logits = model(x.unsqueeze(0))
    assert logits.shape == (1, len(kept))
    model_src = (PROJECT_DIR / "resnet1d_ecg_model.py").read_text(encoding="utf-8").lower()
    assert "softmax" not in model_src


def test_multilabel_cooccurrence_and_metrics() -> None:
    # Synthetic multi-label record with two positives simultaneously (e.g., AMI + AFIB)
    y_true = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=np.float32)
    y_prob = np.array([[0.9, 0.1, 0.85], [0.1, 0.9, 0.2], [0.8, 0.8, 0.1], [0.2, 0.1, 0.9]], dtype=np.float32)
    class_names = ["AMI", "NORM", "AFIB"]
    metrics = compute_multilabel_metrics(y_true, y_prob, class_names)
    expected_macro = float(np.mean([roc_auc_score(y_true[:, i], y_prob[:, i]) for i in range(3)]))
    assert np.isclose(metrics["macro_auroc"], expected_macro, atol=1e-6)
    assert metrics["mi_vs_rhythm_summary"]["mi_macro_auroc"] is not None
    assert metrics["mi_vs_rhythm_summary"]["rhythm_macro_auroc"] is not None


def test_benchmark_table_and_smoke_cli(tmp_path: Path) -> None:
    table = build_comparison_table(tmp_path, PROJECT_DIR / "benchmark_reference.yaml")
    for t in BENCHMARK_TASKS:
        assert t in table
    assert "diag_plus_rhythm" not in table
    assert "verify before publishing" in table

    out_dir = tmp_path / "smoke_ecg"
    res = subprocess.run(
        [sys.executable, str(PROJECT_DIR / "train_multilabel_ecg.py"), "--smoke-test", "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (out_dir / "smoke_metrics.json").exists()
    assert "macro_auroc" in res.stdout


def test_500hz_sampling_and_task_override(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_500"
    res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "train_multilabel_ecg.py"),
            "--smoke-test",
            "--sampling-rate",
            "500",
            "--task",
            "rhythm",
            "--epochs",
            "1",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads((out_dir / "smoke_metrics.json").read_text(encoding="utf-8"))
    assert data["sampling_rate"] == 500
    assert data["task"] == "rhythm"
    assert "macro_auroc" in res.stdout

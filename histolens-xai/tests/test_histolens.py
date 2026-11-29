"""Unit and integration tests for histolens-xai."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from gradcam_explainer import (  # noqa: E402
    GradCAMExplainer,
    compute_center_energy_share,
    sanity_check_randomization,
)
from patchcamelyon_loader import (  # noqa: E402
    LazyPCamH5Dataset,
    create_synthetic_pcam_h5,
)
from transfer_binary_classifier import HistolensClassifier  # noqa: E402


def test_lazy_h5_loader_and_num_workers(tmp_path: Path) -> None:
    root = create_synthetic_pcam_h5(tmp_path, n_train=8, n_val=4, n_test=4)
    ds = LazyPCamH5Dataset(
        root / "camelyonpatch_level_2_split_train_x.h5",
        root / "camelyonpatch_level_2_split_train_y.h5",
        input_size=224,
        augment=True,
    )
    assert ds._x_file is None and ds._y_file is None
    loader = DataLoader(ds, batch_size=4, num_workers=1)
    batch = next(iter(loader))
    assert batch["image"].shape == (4, 3, 224, 224)
    assert batch["raw_image"].shape == (4, 3, 96, 96)


def test_target_layer_7x7_gradcam_and_hooks() -> None:
    model = HistolensClassifier(backbone="resnet50", pretrained=False)
    target_layer = model.get_target_layer()
    captured = {}

    def _check_shape(_mod, _inp, out):
        captured["shape"] = tuple(out.shape)

    h = target_layer.register_forward_hook(_check_shape)
    x = torch.randn(1, 3, 224, 224)
    _ = model(x)
    h.remove()
    assert captured["shape"][-2:] == (7, 7)

    with GradCAMExplainer(model, target_layer) as explainer:
        cam, prob = explainer.generate(x, output_size=(96, 96))
        assert cam.shape == (96, 96)
        assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0
        assert 0.0 <= prob <= 1.0
    assert len(target_layer._forward_hooks) == 0

    corr = sanity_check_randomization(model, target_layer, model.get_classifier_head(), x)
    assert corr < 0.999
    share = compute_center_energy_share(cam, box_size=32)
    assert 0.0 <= share <= 1.0


def test_smoke_cli_and_audit_outputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_histo"
    subprocess.run(
        [sys.executable, str(PROJECT_DIR / "train_histolens.py"), "--smoke-test", "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (out_dir / "smoke_metrics.json").exists()
    audit_dir = out_dir / "xai_audit"
    assert (audit_dir / "confident_correct_grid.png").exists()
    assert (audit_dir / "most_uncertain_grid.png").exists()
    assert (audit_dir / "worst_misclassified_grid.png").exists()
    df = pd.read_csv(audit_dir / "center_energy_share.csv")
    assert (df["mean_center_32x32_energy_share"] >= 0.0).all()
    assert (df["mean_center_32x32_energy_share"] <= 1.0).all()


def test_densenet121_7x7_and_val_threshold() -> None:
    from train_histolens import choose_operating_threshold, compute_clinical_metrics

    model = HistolensClassifier(backbone="densenet121", pretrained=False)
    target_layer = model.get_target_layer()
    captured = {}

    def _hook(_m, _i, out):
        captured["shape"] = tuple(out.shape)

    h = target_layer.register_forward_hook(_hook)
    _ = model(torch.randn(1, 3, 224, 224))
    h.remove()
    assert captured["shape"][-2:] == (7, 7)

    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    thr = choose_operating_threshold(y_true, y_prob)
    m = compute_clinical_metrics(y_true, y_prob, thr)
    assert m["auroc"] == 1.0
    assert m["false_negatives"] == 0 and m["false_positives"] == 0

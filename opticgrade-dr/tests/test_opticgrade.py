"""Unit and integration tests for opticgrade-dr."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from sklearn.metrics import cohen_kappa_score
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from efficientnet_ordinal_model import (  # noqa: E402
    EfficientNetOrdinal,
    decode_ordinal_probabilities,
    encode_ordinal_targets,
)
from fundus_augmentation_pipeline import (  # noqa: E402
    crop_black_borders,
    create_synthetic_aptos_dataset,
    detect_duplicate_hashes,
    preprocess_fundus_image,
)
from kaggle_score_evaluator import (  # noqa: E402
    calibrate_thresholds_qwk,
    compute_dr_metrics,
)
from transfer_learning_trainer import compute_loss, make_stratified_folds  # noqa: E402


def test_preprocessing_crop_ben_graham_and_duplicates(tmp_path: Path) -> None:
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[20:80, 20:80] = 150
    cropped = crop_black_borders(arr)
    assert cropped.shape == (60, 60, 3)

    p1 = tmp_path / "img1.png"
    p2 = tmp_path / "img2.png"
    Image.fromarray(arr).save(p1)
    Image.fromarray(arr).save(p2)

    out_bg = preprocess_fundus_image(p1, image_size=64, ben_graham=True)
    out_raw = preprocess_fundus_image(p1, image_size=64, ben_graham=False)
    assert out_bg.shape == (64, 64, 3)
    assert not np.array_equal(out_bg, out_raw)

    dups = detect_duplicate_hashes([p1, p2])
    assert len(dups) == 1


def test_ordinal_encoding_decoding_and_distance_penalty() -> None:
    grades = torch.tensor([0, 2, 4])
    encoded = encode_ordinal_targets(grades)
    assert encoded.tolist() == [[0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]]
    decoded = decode_ordinal_probabilities(encoded)
    assert decoded.tolist() == [0, 2, 4]

    # Predicting grade 0 for true grade 4 must cost more than predicting grade 3
    true_4 = torch.tensor([4])
    pred_0_logits = torch.tensor([[-8.0, -8.0, -8.0, -8.0]])
    pred_3_logits = torch.tensor([[8.0, 8.0, 8.0, -8.0]])
    loss_0 = compute_loss(pred_0_logits, true_4, "cumulative").item()
    loss_3 = compute_loss(pred_3_logits, true_4, "cumulative").item()
    assert loss_0 > loss_3


def test_two_stage_freeze_and_lr_groups() -> None:
    model = EfficientNetOrdinal(backbone_name="efficientnet_b0", head_type="cumulative", pretrained=False)
    model.freeze_backbone()
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())

    before_bb = [p.clone().detach() for p in model.backbone.parameters()]
    before_hd = [p.clone().detach() for p in model.head.parameters()]

    opt_a = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-2)
    x = torch.randn(2, 3, 64, 64)
    y = torch.tensor([0, 4])
    loss = compute_loss(model(x), y, "cumulative")
    loss.backward()
    opt_a.step()

    assert all(torch.equal(a, b) for a, b in zip(before_bb, model.backbone.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(before_hd, model.head.parameters()))

    model.unfreeze_backbone()
    assert all(p.requires_grad for p in model.backbone.parameters())


def test_stratified_folds_qwk_calibration_and_metrics(tmp_path: Path) -> None:
    df = pd.DataFrame({"id_code": [f"id_{i}" for i in range(25)], "diagnosis": [i % 5 for i in range(25)]})
    folded = make_stratified_folds(df, n_splits=5, seed=42)
    assert set(folded["fold"]) == {0, 1, 2, 3, 4}

    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 4, 4])
    scores = np.array([0.2, 0.4, 1.1, 1.3, 2.0, 2.2, 2.9, 3.7, 3.9])
    thrs, def_qwk, tuned_qwk = calibrate_thresholds_qwk(y_true, scores, save_path=tmp_path / "thr.json")
    assert tuned_qwk >= def_qwk
    assert (tmp_path / "thr.json").exists()

    y_pred = np.array([0, 4, 1, 1, 2, 2, 3, 0, 4])
    m = compute_dr_metrics(y_true, y_pred)
    assert np.isclose(m["qwk"], cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    assert m["severe_errors"] == 2  # one 0->4 and one 4->0


def test_smoke_cli_and_submission(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_dr"
    subprocess.run(
        [sys.executable, str(PROJECT_DIR / "transfer_learning_trainer.py"), "--smoke-test", "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    sub = pd.read_csv(out_dir / "submission.csv")
    assert list(sub.columns) == ["id_code", "diagnosis"]
    assert len(sub) == 6
    assert sub["diagnosis"].isin([0, 1, 2, 3, 4]).all()
    assert (out_dir / "oof_predictions.csv").exists()
    assert (out_dir / "thresholds.json").exists()


def test_regression_head_and_fold_override(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_reg"
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "transfer_learning_trainer.py"),
            "--smoke-test",
            "--head",
            "regression",
            "--fold",
            "1",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads((out_dir / "smoke_metrics.json").read_text(encoding="utf-8"))
    assert data["head"] == "regression"
    assert data["fold"] == 1

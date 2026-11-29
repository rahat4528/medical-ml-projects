"""Unit and integration tests for neuromask-flair."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from dataset_mri_loader import (  # noqa: E402
    MRISegmentationDataset,
    compute_train_zscore_stats,
    create_synthetic_mri_dataset,
    discover_mri_pairs,
    extract_patient_id,
    split_by_patient,
)
from dice_loss import SoftDiceLoss, build_loss, compute_dice_score  # noqa: E402
from eval_mask_overlay import save_overlay_panels  # noqa: E402
from unet_architecture import UNet2D  # noqa: E402


def test_pairing_and_orphan_detection(tmp_path: Path) -> None:
    data_dir = create_synthetic_mri_dataset(tmp_path, num_patients=3, slices_per_patient=2, image_size=32)
    # Create an orphan image and an orphan mask
    first_folder = sorted(data_dir.iterdir())[0]
    tifffile.imwrite(first_folder / "orphan_img.tif", np.zeros((32, 32, 3), dtype=np.uint8))
    tifffile.imwrite(first_folder / "orphan_only_mask.tif", np.zeros((32, 32), dtype=np.uint8))

    records, orphans = discover_mri_pairs(data_dir)
    assert len(records) == 6
    assert len(orphans["orphan_images"]) == 1
    assert len(orphans["orphan_masks"]) == 1
    assert extract_patient_id("TCGA_CS_4941_19960909") == "TCGA_CS_4941"


def test_patient_split_disjoint_and_deterministic(tmp_path: Path) -> None:
    data_dir = create_synthetic_mri_dataset(tmp_path, num_patients=6, slices_per_patient=2, image_size=32)
    records, _ = discover_mri_pairs(data_dir)
    s1 = split_by_patient(records, seed=42, splits_path=tmp_path / "splits1.json")
    s2 = split_by_patient(records, seed=42, splits_path=tmp_path / "splits2.json")

    p_train = {r.patient_id for r in s1["train"]}
    p_val = {r.patient_id for r in s1["val"]}
    p_test = {r.patient_id for r in s1["test"]}
    assert p_train.isdisjoint(p_val)
    assert p_train.isdisjoint(p_test)
    assert p_val.isdisjoint(p_test)
    assert p_train == {r.patient_id for r in s2["train"]}
    assert (tmp_path / "splits1.json").exists()


def test_train_only_zscore_and_joint_augmentation(tmp_path: Path) -> None:
    data_dir = create_synthetic_mri_dataset(tmp_path, num_patients=4, slices_per_patient=2, image_size=32)
    records, _ = discover_mri_pairs(data_dir)
    splits = split_by_patient(records, seed=7)
    mean, std = compute_train_zscore_stats(splits["train"], image_size=32)
    assert len(mean) == 3 and all(s > 0 for s in std)

    # Create asymmetric L-shaped mask & image to verify joint transform alignment
    asym_dir = tmp_path / "TCGA_SYN_9999_20200101"
    asym_dir.mkdir()
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    msk = np.zeros((32, 32), dtype=np.uint8)
    img[2:14, 2:6] = 200
    msk[2:14, 2:6] = 255
    tifffile.imwrite(asym_dir / "asym.tif", img)
    tifffile.imwrite(asym_dir / "asym_mask.tif", msk)

    asym_rec, _ = discover_mri_pairs(tmp_path)
    asym_only = [r for r in asym_rec if "9999" in r.patient_id]
    ds = MRISegmentationDataset(asym_only, mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0], image_size=32, augment=True, seed=123)
    sample = ds[0]
    # Foreground pixels in image and mask should remain spatially correlated
    mask_bool = sample["mask"][0] > 0.5
    assert mask_bool.any()
    assert sample["image"][0][mask_bool].mean() > sample["image"][0][~mask_bool].mean()


def test_unet_shape_and_dice_loss() -> None:
    model = UNet2D(in_channels=3, out_channels=1, base_channels=8)
    x = torch.randn(2, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 1, 64, 64)

    loss_fn = SoftDiceLoss()
    target = torch.zeros(2, 1, 64, 64)
    target[:, :, 16:48, 16:48] = 1.0

    perfect_logits = torch.where(target > 0.5, torch.tensor(12.0), torch.tensor(-12.0))
    disjoint_logits = torch.where(target > 0.5, torch.tensor(-12.0), torch.tensor(12.0))

    assert loss_fn(perfect_logits, target).item() < 0.01
    assert loss_fn(disjoint_logits, target).item() > 0.95

    empty_target = torch.zeros(2, 1, 64, 64)
    empty_loss = loss_fn(torch.full((2, 1, 64, 64), -10.0), empty_target)
    assert not torch.isnan(empty_loss)

    logits_req = model(x)
    loss_grad = loss_fn(logits_req, target)
    loss_grad.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert isinstance(build_loss("dice"), SoftDiceLoss)
    assert build_loss("dice_bce") is not None


def test_tiny_overfit_and_overlays(tmp_path: Path) -> None:
    torch.manual_seed(42)
    data_dir = create_synthetic_mri_dataset(tmp_path / "data", num_patients=3, slices_per_patient=2, image_size=32)
    records, _ = discover_mri_pairs(data_dir)
    ds = MRISegmentationDataset(records[:2], mean=[0.3, 0.3, 0.3], std=[0.2, 0.2, 0.2], image_size=32, augment=False)
    loader = DataLoader(ds, batch_size=2)
    batch = next(iter(loader))

    model = UNet2D(in_channels=3, out_channels=1, base_channels=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_fn = SoftDiceLoss()

    with torch.no_grad():
        init_dice = compute_dice_score(torch.sigmoid(model(batch["image"])), batch["mask"]).mean().item()

    for _ in range(15):
        opt.zero_grad()
        loss = loss_fn(model(batch["image"]), batch["mask"])
        loss.backward()
        opt.step()

    with torch.no_grad():
        final_probs = torch.sigmoid(model(batch["image"]))
        final_dice = compute_dice_score(final_probs, batch["mask"]).mean().item()

    assert final_dice >= init_dice

    saved = save_overlay_panels(
        images=batch["image"],
        targets=batch["mask"],
        probs=final_probs,
        dice_scores=compute_dice_score(final_probs, batch["mask"]),
        threshold=0.5,
        overlays_dir=tmp_path / "overlays",
    )
    assert set(saved.keys()) == {"best", "median", "worst"}
    for p in saved.values():
        assert Path(p).exists()


def test_notebook_valid_json_and_smoke_cli(tmp_path: Path) -> None:
    nb = json.loads((PROJECT_DIR / "neuromask_kaggle_pipeline.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 2

    out_dir = tmp_path / "smoke_out"
    res = subprocess.run(
        [sys.executable, str(PROJECT_DIR / "train_unet.py"), "--smoke-test", "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (out_dir / "smoke_metrics.json").exists()
    assert (out_dir / "overlays" / "best_overlay.png").exists()
    assert "all_slices_dice" in res.stdout


def test_cli_overrides_and_dice_bce_ablation(tmp_path: Path) -> None:
    out_dir = tmp_path / "ablation_out"
    res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "train_unet.py"),
            "--smoke-test",
            "--loss",
            "dice_bce",
            "--epochs",
            "1",
            "--base-channels",
            "4",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "all_slices_dice" in res.stdout

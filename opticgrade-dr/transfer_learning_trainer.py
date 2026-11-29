"""Two-stage transfer learning trainer for opticgrade-dr."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import yaml

from efficientnet_ordinal_model import EfficientNetOrdinal, encode_ordinal_targets
from fundus_augmentation_pipeline import (
    FundusDataset,
    create_synthetic_aptos_dataset,
    detect_duplicate_hashes,
    resolve_image_path,
)
from kaggle_score_evaluator import (
    apply_thresholds,
    build_submission_csv,
    calibrate_thresholds_qwk,
    compute_dr_metrics,
    outputs_to_continuous_score,
)


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_stratified_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign stratified 5-fold indices on `diagnosis`."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = df.copy().reset_index(drop=True)
    out["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(out, out["diagnosis"])):
        out.loc[val_idx, "fold"] = fold_idx
    return out


def build_class_balanced_sampler(grades: np.ndarray) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler inversely proportional to class frequency."""
    counts = np.bincount(grades, minlength=5).astype(np.float64)
    class_weights = np.where(counts > 0, 1.0 / np.maximum(counts, 1.0), 0.0)
    sample_weights = torch.tensor(class_weights[grades], dtype=torch.double)
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(grades), replacement=True)


def compute_loss(
    logits: torch.Tensor,
    grades: torch.Tensor,
    head_type: str,
) -> torch.Tensor:
    """Compute BCEWithLogitsLoss on cumulative targets or SmoothL1Loss for regression."""
    if head_type == "cumulative":
        targets = encode_ordinal_targets(grades)
        return nn.functional.binary_cross_entropy_with_logits(logits, targets)
    return nn.functional.smooth_l1_loss(logits.squeeze(1), grades.float())


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    head_type: str,
) -> Tuple[np.ndarray, List[str]]:
    """Run inference and return 1D continuous scores and `id_code` list."""
    model.eval()
    scores_list: List[np.ndarray] = []
    ids: List[str] = []
    for batch in loader:
        x = batch["image"].to(device)
        out = model(x).cpu().numpy()
        scores_list.append(outputs_to_continuous_score(out, head_type))
        ids.extend(list(batch["id_code"]))
    return np.concatenate(scores_list, axis=0), ids


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute preprocessing, stratified split, Stage A + B training, calibration, and submission."""
    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else int(cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["amp"]) and device.type == "cuda"

    output_dir = Path(args.output_dir or cfg["output"]["results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "best_efficientnet.pt"
    thresholds_path = output_dir / "thresholds.json"
    oof_path = output_dir / "oof_predictions.csv"
    sub_path = output_dir / "submission.csv"

    fold = args.fold if args.fold is not None else int(cfg["data"]["fold"])
    head_type = args.head or str(cfg["model"]["head"])
    backbone_name = args.backbone or str(cfg["model"]["backbone"])
    pretrained = bool(cfg["model"]["pretrained"])
    local_weights_path = args.local_weights_path or cfg["model"]["local_weights_path"]
    image_size = int(cfg["data"]["image_size"])
    ben_graham = bool(cfg["data"]["ben_graham"])
    ben_graham_sigma = float(cfg["data"]["ben_graham_sigma"])
    stage_a_epochs = args.stage_a_epochs if args.stage_a_epochs is not None else int(cfg["training"]["stage_a_epochs"])
    stage_b_epochs = args.stage_b_epochs if args.stage_b_epochs is not None else int(cfg["training"]["stage_b_epochs"])
    batch_size = args.batch_size or int(cfg["training"]["batch_size"])
    num_workers = int(cfg["data"]["num_workers"])

    temp_dir = None
    if args.smoke_test:
        temp_dir = tempfile.TemporaryDirectory()
        data_dir = create_synthetic_aptos_dataset(
            Path(temp_dir.name), num_train=30, num_test=6, image_size=96, seed=seed
        )
        backbone_name = "efficientnet_b0"
        pretrained = False
        image_size = 96
        stage_a_epochs = 1
        stage_b_epochs = 1
        batch_size = 8
        num_workers = 0
    else:
        data_dir = Path(args.data_dir or cfg["data"]["data_dir"])

    try:
        train_csv = data_dir / "train.csv"
        if not train_csv.exists():
            raise FileNotFoundError(f"APTOS train.csv not found in {data_dir}.")

        train_df = pd.read_csv(train_csv)
        if not {"id_code", "diagnosis"}.issubset(train_df.columns):
            raise ValueError("train.csv must contain 'id_code' and 'diagnosis' columns.")

        train_images_dir = data_dir / "train_images"
        img_paths = [resolve_image_path(train_images_dir, str(c)) for c in train_df["id_code"]]
        duplicates = detect_duplicate_hashes(img_paths)

        folded_df = make_stratified_folds(train_df, n_splits=int(cfg["data"]["n_splits"]), seed=seed)
        tr_df = folded_df[folded_df["fold"] != fold].reset_index(drop=True)
        va_df = folded_df[folded_df["fold"] == fold].reset_index(drop=True)

        tr_ds = FundusDataset(
            tr_df, train_images_dir, image_size, ben_graham, ben_graham_sigma, augment=True, has_labels=True, seed=seed
        )
        va_ds = FundusDataset(
            va_df, train_images_dir, image_size, ben_graham, ben_graham_sigma, augment=False, has_labels=True, seed=seed
        )

        sampler = (
            build_class_balanced_sampler(tr_df["diagnosis"].to_numpy())
            if bool(cfg["training"]["use_class_balanced_sampler"])
            else None
        )
        tr_loader = DataLoader(
            tr_ds,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            num_workers=num_workers,
        )
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        model = EfficientNetOrdinal(
            backbone_name=backbone_name,
            head_type=head_type,
            pretrained=pretrained,
            local_weights_path=local_weights_path,
            dropout=float(cfg["model"]["dropout"]),
        ).to(device)

        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        # Stage A: Freeze backbone, train head only
        model.freeze_backbone()
        opt_a = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=float(cfg["training"]["stage_a_lr"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
        )
        for _ in range(stage_a_epochs):
            model.train()
            for batch in tr_loader:
                x = batch["image"].to(device)
                y = batch["diagnosis"].to(device)
                opt_a.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = compute_loss(model(x), y, head_type)
                scaler.scale(loss).backward()
                scaler.step(opt_a)
                scaler.update()

        # Stage B: Unfreeze full network with lower backbone LR
        model.unfreeze_backbone()
        opt_b = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": float(cfg["training"]["stage_b_backbone_lr"])},
                {"params": model.head.parameters(), "lr": float(cfg["training"]["stage_b_head_lr"])},
            ],
            weight_decay=float(cfg["training"]["weight_decay"]),
        )
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(stage_b_epochs, 1))

        best_val_qwk = -1.0
        final_train_loss = 0.0
        for _ in range(stage_b_epochs):
            model.train()
            running_loss = 0.0
            for batch in tr_loader:
                x = batch["image"].to(device)
                y = batch["diagnosis"].to(device)
                opt_b.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = compute_loss(model(x), y, head_type)
                scaler.scale(loss).backward()
                scaler.step(opt_b)
                scaler.update()
                running_loss += float(loss.item()) * x.size(0)
            sched_b.step()
            final_train_loss = running_loss / max(len(tr_ds), 1)

            val_scores, _ = predict_dataset(model, va_loader, device, head_type)
            val_preds_def = apply_thresholds(val_scores, [0.5, 1.5, 2.5, 3.5])
            qwk = compute_dr_metrics(va_df["diagnosis"].to_numpy(), val_preds_def)["qwk"]
            if qwk >= best_val_qwk:
                best_val_qwk = qwk
                torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

        val_scores, val_ids = predict_dataset(model, va_loader, device, head_type)
        y_val = va_df["diagnosis"].to_numpy()
        best_thrs, def_qwk, tuned_qwk = calibrate_thresholds_qwk(y_val, val_scores, save_path=thresholds_path)
        val_preds = apply_thresholds(val_scores, best_thrs)
        metrics = compute_dr_metrics(y_val, val_preds)
        metrics["val_qwk_default"] = def_qwk
        metrics["val_qwk_tuned"] = tuned_qwk
        metrics["duplicate_hash_groups"] = len(duplicates)
        metrics["fold"] = fold
        metrics["head"] = head_type
        metrics["final_train_loss"] = final_train_loss
        metrics["device"] = str(device)
        metrics["smoke_test"] = bool(args.smoke_test)

        oof_df = pd.DataFrame(
            {
                "id_code": val_ids,
                "fold": fold,
                "diagnosis": y_val,
                "raw_score": val_scores,
                "pred_grade": val_preds,
            }
        )
        oof_df.to_csv(oof_path, index=False)

        test_csv = data_dir / "test.csv"
        test_images_dir = data_dir / "test_images"
        if test_csv.exists() and test_images_dir.exists():
            test_df = pd.read_csv(test_csv)
            test_ds = FundusDataset(
                test_df, test_images_dir, image_size, ben_graham, ben_graham_sigma, augment=False, has_labels=False
            )
            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            test_scores, test_ids = predict_dataset(model, test_loader, device, head_type)
            test_preds = apply_thresholds(test_scores, best_thrs)
            build_submission_csv(test_ids, test_preds, sub_path)

        out_file = output_dir / ("smoke_metrics.json" if args.smoke_test else f"val_metrics_fold{fold}.json")
        out_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientNet for opticgrade-dr.")
    parser.add_argument("--config", type=str, default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--head", type=str, choices=["cumulative", "regression"], default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--local-weights-path", type=str, default=None)
    parser.add_argument("--stage-a-epochs", type=int, default=None)
    parser.add_argument("--stage-b-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    res = run_pipeline(parse_args())
    print(json.dumps(res, indent=2))

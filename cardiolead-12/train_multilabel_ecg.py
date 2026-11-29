"""Training and evaluation entry point for cardiolead-12 1D ResNet on PTB-XL."""

from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from ptbxl_timeseries_dataset import (
    PTBXLDataset,
    VALID_TASKS,
    build_multilabel_targets,
    compute_train_lead_stats,
    create_synthetic_ptbxl_dataset,
    load_ptbxl_metadata,
    split_by_strat_fold,
)
from resnet1d_ecg_model import ResNet1DECG

MI_CLASSES = {"MI", "AMI", "IMI", "LMI", "PMI"}
RHYTHM_CLASSES = {
    "AFIB", "AFLT", "SR", "SARRH", "SBRAD", "STACH",
    "SVARR", "SVTAC", "PSVT", "BIGU", "TRIGU", "PACE",
}


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_pos_weight(targets: np.ndarray, max_weight: float = 20.0) -> torch.Tensor:
    """Compute per-class positive weights (neg/pos) from train targets."""
    pos = targets.sum(axis=0)
    neg = len(targets) - pos
    weights = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    return torch.tensor(np.clip(weights, 1.0, max_weight), dtype=torch.float32)


def tune_per_class_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: Sequence[float] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
) -> np.ndarray:
    """Tune per-class F1 thresholds on validation predictions."""
    n_classes = y_true.shape[1]
    best_thrs = np.full(n_classes, 0.5, dtype=np.float32)
    for c in range(n_classes):
        if len(np.unique(y_true[:, c])) < 2:
            continue
        best_f1 = -1.0
        for thr in grid:
            f1 = f1_score(y_true[:, c], (y_prob[:, c] >= thr).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thrs[c] = float(thr)
    return best_thrs


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute macro AUROC, per-class AUROC, per-class F1, and MI vs rhythm summary."""
    if thresholds is None:
        thresholds = np.full(len(class_names), 0.5, dtype=np.float32)

    per_class_auroc: Dict[str, Optional[float]] = {}
    per_class_f1: Dict[str, float] = {}
    valid_aurocs: List[float] = []

    for idx, cls in enumerate(class_names):
        if len(np.unique(y_true[:, idx])) >= 2:
            auc = float(roc_auc_score(y_true[:, idx], y_prob[:, idx]))
            per_class_auroc[cls] = auc
            valid_aurocs.append(auc)
        else:
            per_class_auroc[cls] = None

        preds = (y_prob[:, idx] >= thresholds[idx]).astype(int)
        per_class_f1[cls] = float(f1_score(y_true[:, idx], preds, zero_division=0))

    macro_auroc = float(np.mean(valid_aurocs)) if valid_aurocs else 0.0

    mi_scores = [v for k, v in per_class_auroc.items() if k in MI_CLASSES and v is not None]
    rhythm_scores = [v for k, v in per_class_auroc.items() if k in RHYTHM_CLASSES and v is not None]

    return {
        "macro_auroc": macro_auroc,
        "per_class_auroc": per_class_auroc,
        "per_class_f1": per_class_f1,
        "mi_vs_rhythm_summary": {
            "mi_macro_auroc": float(np.mean(mi_scores)) if mi_scores else None,
            "rhythm_macro_auroc": float(np.mean(rhythm_scores)) if rhythm_scores else None,
            "mi_classes_present": [k for k in class_names if k in MI_CLASSES],
            "rhythm_classes_present": [k for k in class_names if k in RHYTHM_CLASSES],
        },
    }


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference and return (y_true, y_prob) arrays."""
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ys.append(y.numpy())
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(ys, axis=0), np.concatenate(probs, axis=0)


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute PTB-XL loading, 1D ResNet training, threshold tuning, and fold-10 evaluation."""
    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else int(cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["amp"]) and device.type == "cuda"

    output_dir = Path(args.output_dir or cfg["output"]["results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "best_resnet1d.pt"
    log_csv = output_dir / "train_log.csv"

    sampling_rate = args.sampling_rate or int(cfg["data"]["sampling_rate"])
    task = args.task or str(cfg["data"]["task"])
    min_pos = int(cfg["data"]["min_train_positives"])
    epochs = args.epochs or int(cfg["training"]["epochs"])
    batch_size = args.batch_size or int(cfg["training"]["batch_size"])
    max_lr = float(cfg["training"]["max_lr"])
    base_channels = int(cfg["model"]["base_channels"])
    num_workers = int(cfg["data"]["num_workers"])

    temp_dir = None
    if args.smoke_test:
        temp_dir = tempfile.TemporaryDirectory()
        data_dir = create_synthetic_ptbxl_dataset(
            Path(temp_dir.name), num_patients=30, sampling_rate=sampling_rate, duration_sec=2, seed=seed
        )
        min_pos = 2
        epochs = args.epochs or 2
        batch_size = 8
        base_channels = 16
        num_workers = 0
    else:
        data_dir = Path(args.data_dir or cfg["data"]["data_dir"])

    try:
        db, scp = load_ptbxl_metadata(data_dir)
        targets, class_names, dropped_classes = build_multilabel_targets(
            db, scp, task=task, min_train_positives=min_pos
        )
        splits = split_by_strat_fold(db)

        fn_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
        if fn_col not in db.columns:
            raise ValueError(f"Column '{fn_col}' missing from ptbxl_database.csv.")

        all_files = db[fn_col].tolist()
        train_files = [all_files[i] for i in splits["train"]]
        val_files = [all_files[i] for i in splits["val"]]
        test_files = [all_files[i] for i in splits["test"]]

        lead_mean, lead_std = compute_train_lead_stats(data_dir, train_files)

        train_ds = PTBXLDataset(
            data_dir, train_files, targets[splits["train"]], lead_mean, lead_std, augment=True, seed=seed
        )
        val_ds = PTBXLDataset(
            data_dir, val_files, targets[splits["val"]], lead_mean, lead_std, augment=False, seed=seed
        )
        test_ds = PTBXLDataset(
            data_dir, test_files, targets[splits["test"]], lead_mean, lead_std, augment=False, seed=seed
        )

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        model = ResNet1DECG(
            num_classes=len(class_names),
            in_channels=int(cfg["model"]["in_channels"]),
            base_channels=base_channels,
            blocks_per_stage=cfg["model"]["blocks_per_stage"],
            kernel_size=int(cfg["model"]["kernel_size"]),
            dropout=float(cfg["model"]["dropout"]),
        ).to(device)

        pos_weight = (
            compute_pos_weight(targets[splits["train"]]).to(device)
            if bool(cfg["training"]["use_pos_weight"])
            else None
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=max_lr, weight_decay=float(cfg["training"]["weight_decay"])
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=max(epochs, 1),
            steps_per_epoch=max(len(train_loader), 1),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_auroc = -1.0
        patience = int(cfg["training"]["early_stopping_patience"])
        no_improve = 0
        final_train_loss = 0.0

        with log_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_macro_auroc"])
            writer.writeheader()

            for epoch in range(1, epochs + 1):
                model.train()
                total_loss = 0.0
                for x, y in train_loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(x)
                        loss = criterion(logits, y)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    total_loss += float(loss.item()) * x.size(0)

                final_train_loss = total_loss / max(len(train_ds), 1)
                val_y, val_p = predict_loader(model, val_loader, device)
                val_metrics = compute_multilabel_metrics(val_y, val_p, class_names)
                val_auroc = val_metrics["macro_auroc"]

                writer.writerow(
                    {
                        "epoch": epoch,
                        "train_loss": round(final_train_loss, 6),
                        "val_macro_auroc": round(val_auroc, 6),
                    }
                )

                if val_auroc >= best_val_auroc:
                    best_val_auroc = val_auroc
                    no_improve = 0
                    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

        val_y, val_p = predict_loader(model, val_loader, device)
        thresholds = tune_per_class_thresholds(val_y, val_p)

        test_y, test_p = predict_loader(model, test_loader, device)
        test_metrics = compute_multilabel_metrics(test_y, test_p, class_names, thresholds=thresholds)
        test_metrics["task"] = task
        test_metrics["sampling_rate"] = sampling_rate
        test_metrics["kept_classes"] = class_names
        test_metrics["dropped_classes"] = dropped_classes
        test_metrics["final_train_loss"] = final_train_loss
        test_metrics["device"] = str(device)
        test_metrics["smoke_test"] = bool(args.smoke_test)

        out_file = output_dir / ("smoke_metrics.json" if args.smoke_test else f"test_metrics_{task}.json")
        out_file.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        return test_metrics
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 1D ResNet on PTB-XL.")
    parser.add_argument("--config", type=str, default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--sampling-rate", type=int, choices=[100, 500], default=None)
    parser.add_argument("--task", type=str, choices=VALID_TASKS, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    res = run_pipeline(parse_args())
    print(json.dumps(res, indent=2))

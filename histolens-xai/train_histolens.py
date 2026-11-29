"""Two-stage fine-tuning, clinical evaluation, and Grad-CAM audit for histolens-xai."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from gradcam_explainer import sanity_check_randomization
from patchcamelyon_loader import create_synthetic_pcam_h5, load_pcam_datasets
from transfer_binary_classifier import HistolensClassifier
from xai_error_audit import run_xai_audit


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_operating_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose operating threshold on validation split maximizing Youden's J (sens + spec - 1)."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    thr = float(thresholds[best_idx])
    return float(np.clip(thr, 0.05, 0.95))


def compute_clinical_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute AUROC, accuracy, sensitivity, specificity, sensitivity@95%spec, FN, FP, CM."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = (np.asarray(y_prob) >= threshold).astype(np.int64)

    auroc = float(roc_auc_score(y_t, y_prob)) if len(np.unique(y_t)) >= 2 else 0.5
    acc = float(accuracy_score(y_t, y_p))
    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    sensitivity = float(tp / max(tp + fn, 1))
    specificity = float(tn / max(tn + fp, 1))

    if len(np.unique(y_t)) >= 2:
        fpr, tpr, _ = roc_curve(y_t, y_prob)
        spec_arr = 1.0 - fpr
        valid = spec_arr >= 0.95
        sens_at_95spec = float(np.max(tpr[valid])) if np.any(valid) else 0.0
    else:
        sens_at_95spec = 0.0

    return {
        "threshold": float(threshold),
        "auroc": auroc,
        "accuracy": acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "sensitivity_at_95_specificity": sens_at_95spec,
        "false_negatives": fn,
        "false_positives": fp,
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference and return `(labels, probabilities)`."""
    model.eval()
    ys, probs = [], []
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["label"].numpy()
        p = torch.sigmoid(model(x)).cpu().numpy()
        ys.append(y)
        probs.append(p)
    return np.concatenate(ys, axis=0), np.concatenate(probs, axis=0)


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute lazy PCam loading, two-stage fine-tuning, clinical eval, and Grad-CAM audit."""
    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else int(cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["amp"]) and device.type == "cuda"

    output_dir = Path(args.output_dir or cfg["output"]["results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "best_histolens.pt"
    audit_dir = output_dir / "xai_audit"

    backbone = args.backbone or str(cfg["model"]["backbone"])
    pretrained = bool(cfg["model"]["pretrained"])
    input_size = int(cfg["data"]["input_size"])
    stage_a_epochs = int(cfg["training"]["stage_a_epochs"])
    stage_b_epochs = int(cfg["training"]["stage_b_epochs"])
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(cfg["data"]["num_workers"])

    temp_dir = None
    if args.smoke_test:
        temp_dir = tempfile.TemporaryDirectory()
        data_dir = create_synthetic_pcam_h5(Path(temp_dir.name), n_train=24, n_val=12, n_test=12, seed=seed)
        pretrained = False
        stage_a_epochs = 1
        stage_b_epochs = 1
        batch_size = 8
        num_workers = 0
    else:
        data_dir = Path(args.data_dir) if args.data_dir else (Path(cfg["data"]["data_dir"]) if cfg["data"]["data_dir"] else None)

    try:
        tr_ds, va_ds, te_ds = load_pcam_datasets(data_dir=data_dir, input_size=input_size, seed=seed)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        model = HistolensClassifier(
            backbone=backbone, pretrained=pretrained, dropout=float(cfg["model"]["dropout"])
        ).to(device)
        criterion = nn.BCEWithLogitsLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        # Stage A: head only
        model.freeze_backbone()
        opt_a = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=float(cfg["training"]["stage_a_lr"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
        )
        for _ in range(stage_a_epochs):
            model.train()
            for batch in tr_loader:
                x, y = batch["image"].to(device), batch["label"].to(device)
                opt_a.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt_a)
                scaler.update()

        # Stage B: full network
        model.unfreeze_backbone()
        opt_b = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["training"]["stage_b_lr"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
        )
        best_val_auc = -1.0
        final_train_loss = 0.0
        for _ in range(stage_b_epochs):
            model.train()
            running = 0.0
            for batch in tr_loader:
                x, y = batch["image"].to(device), batch["label"].to(device)
                opt_b.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt_b)
                scaler.update()
                running += float(loss.item()) * x.size(0)
            final_train_loss = running / max(len(tr_ds), 1)

            va_y, va_p = predict_loader(model, va_loader, device)
            auc = float(roc_auc_score(va_y, va_p)) if len(np.unique(va_y)) >= 2 else 0.5
            if auc >= best_val_auc:
                best_val_auc = auc
                torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

        va_y, va_p = predict_loader(model, va_loader, device)
        thr = choose_operating_threshold(va_y, va_p)

        te_y, te_p = predict_loader(model, te_loader, device)
        metrics = compute_clinical_metrics(te_y, te_p, threshold=thr)

        sample_in = te_ds[0]["image"].unsqueeze(0).to(device)
        rand_corr = sanity_check_randomization(
            model, model.get_target_layer(), model.get_classifier_head(), sample_in
        )
        audit_summary = run_xai_audit(
            model, te_ds, te_p, te_y.astype(int).tolist(), device, audit_dir=audit_dir
        )

        metrics["gradcam_randomization_corr"] = rand_corr
        metrics["xai_audit"] = audit_summary
        metrics["backbone"] = backbone
        metrics["final_train_loss"] = final_train_loss
        metrics["device"] = str(device)
        metrics["smoke_test"] = bool(args.smoke_test)

        out_file = output_dir / ("smoke_metrics.json" if args.smoke_test else "test_metrics.json")
        out_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics
    finally:
        for ds in (locals().get("tr_ds"), locals().get("va_ds"), locals().get("te_ds")):
            if ds is not None and hasattr(ds, "close"):
                ds.close()
        if temp_dir is not None:
            temp_dir.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train histolens-xai on PatchCamelyon.")
    parser.add_argument("--config", type=str, default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--backbone", type=str, choices=["resnet50", "densenet121"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    res = run_pipeline(parse_args())
    print(json.dumps(res, indent=2))

"""Training entry point for neuromask-flair 2D U-Net brain MRI segmentation."""

from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from dataset_mri_loader import (
    MRISegmentationDataset,
    compute_train_zscore_stats,
    create_synthetic_mri_dataset,
    discover_mri_pairs,
    split_by_patient,
)
from dice_loss import build_loss, compute_dice_score
from eval_mask_overlay import collect_predictions, evaluate_segmentation, tune_threshold_on_val
from unet_architecture import UNet2D


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML configuration."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.item()) * images.size(0)
    return total_loss / max(len(loader.dataset), 1)


@torch.no_grad()
def validate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    empty_score: float = 1.0,
) -> Dict[str, float]:
    """Compute validation loss and mean Dice at threshold 0.5."""
    model.eval()
    total_loss = 0.0
    dice_scores = []
    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += float(loss.item()) * images.size(0)
        probs = torch.sigmoid(logits)
        dice_scores.append(compute_dice_score(probs, masks, threshold=0.5, empty_score=empty_score))

    all_dice = torch.cat(dice_scores, dim=0)
    return {
        "val_loss": total_loss / max(len(loader.dataset), 1),
        "val_dice": float(all_dice.mean().item()),
    }


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute full data loading, training, threshold tuning, and test evaluation."""
    cfg = load_config(Path(args.config))
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["amp"]) and device.type == "cuda"

    output_dir = Path(args.output_dir or cfg["output"]["results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = output_dir / "overlays"
    splits_path = output_dir / "splits.json"
    ckpt_path = output_dir / "best_unet.pt"
    log_csv_path = output_dir / "train_log.csv"

    image_size = int(cfg["data"]["image_size"])
    base_channels = args.base_channels or int(cfg["model"]["base_channels"])
    epochs = args.epochs or int(cfg["training"]["epochs"])
    batch_size = args.batch_size or int(cfg["training"]["batch_size"])
    lr = args.lr or float(cfg["training"]["lr"])
    loss_name = args.loss or str(cfg["training"]["loss"])
    patience = int(cfg["training"]["early_stopping_patience"])
    num_workers = int(cfg["data"]["num_workers"])

    temp_dir_obj = None
    if args.smoke_test:
        temp_dir_obj = tempfile.TemporaryDirectory()
        data_dir = create_synthetic_mri_dataset(
            Path(temp_dir_obj.name), num_patients=6, slices_per_patient=4, image_size=64, seed=seed
        )
        image_size = 64
        base_channels = 8
        epochs = args.epochs or 2
        batch_size = 4
        num_workers = 0
    else:
        data_dir = Path(args.data_dir or cfg["data"]["data_dir"])

    try:
        records, orphans = discover_mri_pairs(data_dir)
        splits = split_by_patient(
            records,
            train_ratio=float(cfg["data"]["train_ratio"]),
            val_ratio=float(cfg["data"]["val_ratio"]),
            test_ratio=float(cfg["data"]["test_ratio"]),
            seed=seed,
            splits_path=splits_path,
        )

        # Compute z-score statistics strictly on the train split
        mean, std = compute_train_zscore_stats(splits["train"], image_size=image_size)

        train_ds = MRISegmentationDataset(
            splits["train"], mean=mean, std=std, image_size=image_size, augment=True, seed=seed
        )
        val_ds = MRISegmentationDataset(
            splits["val"], mean=mean, std=std, image_size=image_size, augment=False, seed=seed
        )
        test_ds = MRISegmentationDataset(
            splits["test"], mean=mean, std=std, image_size=image_size, augment=False, seed=seed
        )

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        model = UNet2D(
            in_channels=int(cfg["model"]["in_channels"]),
            out_channels=int(cfg["model"]["out_channels"]),
            base_channels=base_channels,
        ).to(device)

        criterion = build_loss(loss_name)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=float(cfg["training"]["weight_decay"])
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_dice = -1.0
        epochs_no_improve = 0
        empty_score = float(cfg["evaluation"]["empty_slice_perfect_score"])

        with log_csv_path.open("w", newline="", encoding="utf-8") as csv_f:
            writer = csv.DictWriter(csv_f, fieldnames=["epoch", "train_loss", "val_loss", "val_dice", "lr"])
            writer.writeheader()

            for epoch in range(1, epochs + 1):
                train_loss = train_one_epoch(
                    model, train_loader, optimizer, criterion, scaler, device, use_amp
                )
                val_stats = validate_epoch(model, val_loader, criterion, device, empty_score=empty_score)
                scheduler.step()

                current_lr = float(optimizer.param_groups[0]["lr"])
                writer.writerow(
                    {
                        "epoch": epoch,
                        "train_loss": round(train_loss, 6),
                        "val_loss": round(val_stats["val_loss"], 6),
                        "val_dice": round(val_stats["val_dice"], 6),
                        "lr": current_lr,
                    }
                )

                if val_stats["val_dice"] > best_val_dice:
                    best_val_dice = val_stats["val_dice"]
                    epochs_no_improve = 0
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "mean": mean,
                            "std": std,
                            "base_channels": base_channels,
                            "image_size": image_size,
                        },
                        ckpt_path,
                    )
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= patience:
                        break

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

        val_probs, val_targets, _, _ = collect_predictions(model, val_loader, device)
        tuned_thr = tune_threshold_on_val(
            val_probs,
            val_targets,
            threshold_grid=cfg["evaluation"]["threshold_grid"],
            empty_score=empty_score,
        )

        test_metrics = evaluate_segmentation(
            model,
            test_loader,
            device,
            threshold=tuned_thr,
            empty_score=empty_score,
            overlays_dir=overlays_dir,
        )
        test_metrics["orphans"] = {k: len(v) for k, v in orphans.items()}
        test_metrics["final_train_loss"] = float(train_loss)
        test_metrics["device"] = str(device)
        test_metrics["smoke_test"] = bool(args.smoke_test)

        metrics_path = output_dir / ("smoke_metrics.json" if args.smoke_test else "test_metrics.json")
        metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        return test_metrics
    finally:
        if temp_dir_obj is not None:
            temp_dir_obj.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 2D U-Net for neuromask-flair.")
    parser.add_argument("--config", type=str, default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--loss", type=str, default=None, choices=["dice", "dice_bce"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="Run fast synthetic CPU smoke test.")
    return parser.parse_args()


if __name__ == "__main__":
    results = run_pipeline(parse_args())
    print(json.dumps(results, indent=2))

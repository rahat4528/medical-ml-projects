"""Two-step training (epoch CNN pretraining -> end-to-end CNN+BiLSTM) for somnowave-seq."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml

from cnn_lstm_sleep_model import CNNEpochEncoder, CNNLSTMSleepModel, CNNOnlySleepClassifier
from fourier_spectral_features import (
    compute_night_features,
    compute_train_spec_stats,
    load_night_npz,
    save_night_npz,
)
from hypnogram_evaluator import compute_sleep_metrics, format_ablation_table, plot_hypnograms
from mne_eeg_epoching import (
    NightRecord,
    STAGE_NAMES_4,
    STAGE_NAMES_5,
    create_synthetic_mne_raw,
    discover_sleep_edf_nights,
    epoch_raw_object,
    load_and_epoch_night,
    split_subjects,
)


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for imbalanced sleep stages."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    total = float(counts.sum())
    weights = np.where(counts > 0, total / (num_classes * np.maximum(counts, 1.0)), 1.0)
    return torch.tensor(weights, dtype=torch.float32)


class EpochDataset(Dataset):
    """Epoch-level dataset `[C, F, T]` for CNN pretraining and CNN-only evaluation."""

    def __init__(self, specs: np.ndarray, labels: np.ndarray, mean: np.ndarray, std: np.ndarray) -> None:
        self.specs = ((specs - mean) / std).astype(np.float32)
        self.labels = labels.astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.specs[idx]), torch.tensor(self.labels[idx], dtype=torch.long)


class SequenceDataset(Dataset):
    """Non-overlapping or sliding sequences of `L` consecutive epochs `[L, C, F, T]`."""

    def __init__(
        self,
        nights_specs: Sequence[np.ndarray],
        nights_labels: Sequence[np.ndarray],
        mean: np.ndarray,
        std: np.ndarray,
        seq_len: int = 20,
    ) -> None:
        self.seqs: List[np.ndarray] = []
        self.seq_labels: List[np.ndarray] = []
        for sp, lb in zip(nights_specs, nights_labels):
            norm_sp = ((sp - mean) / std).astype(np.float32)
            n_ep = len(lb)
            if n_ep < seq_len:
                pad_n = seq_len - n_ep
                norm_sp = np.concatenate([norm_sp, np.repeat(norm_sp[-1:], pad_n, axis=0)], axis=0)
                lb = np.concatenate([lb, np.repeat(lb[-1:], pad_n, axis=0)], axis=0)
                self.seqs.append(norm_sp)
                self.seq_labels.append(lb.astype(np.int64))
            else:
                for start in range(0, n_ep - seq_len + 1, seq_len):
                    self.seqs.append(norm_sp[start : start + seq_len])
                    self.seq_labels.append(lb[start : start + seq_len].astype(np.int64))

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.seqs[idx]), torch.from_numpy(self.seq_labels[idx])


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute epoching, STFT feature caching, CNN pretraining, CNN+BiLSTM training, and evaluation."""
    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else int(cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["amp"]) and device.type == "cuda"

    output_dir = Path(args.output_dir or cfg["output"]["results_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_path = output_dir / "splits.json"
    hypno_dir = output_dir / "hypnograms"
    cache_dir = output_dir / "cache"

    five_class = bool(args.five_class) if args.five_class is not None else bool(cfg["data"]["five_class"])
    stage_names = STAGE_NAMES_5 if five_class else STAGE_NAMES_4
    num_classes = len(stage_names)

    seq_len = int(cfg["model"]["seq_len"])
    cnn_epochs = args.cnn_epochs or int(cfg["training"]["cnn_pretrain_epochs"])
    seq_epochs = args.seq_epochs or int(cfg["training"]["seq_epochs"])
    batch_size = int(cfg["training"]["batch_size"])
    lr = float(cfg["training"]["lr"])

    temp_dir = None
    night_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    if args.smoke_test:
        temp_dir = tempfile.TemporaryDirectory()
        cache_dir = Path(temp_dir.name) / "cache"
        seq_len = 8
        cnn_epochs = 2
        seq_epochs = 2
        batch_size = 4

        nights: List[NightRecord] = []
        for s_idx in range(6):
            sub_id = f"SC4{s_idx:02d}"
            for n_idx in (1, 2):
                night_id = f"{sub_id}E{n_idx}"
                nights.append(NightRecord(sub_id, night_id, "syn", "syn"))
                raw = create_synthetic_mne_raw(sfreq=100.0, n_epochs=18, seed=seed + s_idx * 10 + n_idx)
                ep_data, ep_lbl = epoch_raw_object(raw, five_class=five_class)
                specs, bands = compute_night_features(ep_data, sfreq=100.0)
                npz_path = save_night_npz(cache_dir / f"{night_id}.npz", specs, bands, ep_lbl)
                night_arrays[night_id] = load_night_npz(npz_path)
    else:
        data_dir = Path(args.data_dir) if args.data_dir else (Path(cfg["data"]["data_dir"]) if cfg["data"]["data_dir"] else None)
        nights = discover_sleep_edf_nights(data_dir=data_dir, subjects=int(cfg["data"]["subjects"]))
        for rec in nights:
            npz_path = cache_dir / f"{rec.night_id}.npz"
            if npz_path.exists():
                night_arrays[rec.night_id] = load_night_npz(npz_path)
            else:
                ep_data, ep_lbl = load_and_epoch_night(
                    Path(rec.psg_path),
                    Path(rec.hypno_path),
                    channels=cfg["data"]["channels"],
                    l_freq=float(cfg["data"]["l_freq"]),
                    h_freq=float(cfg["data"]["h_freq"]),
                    epoch_sec=float(cfg["data"]["epoch_sec"]),
                    max_wake_minutes=float(cfg["data"]["max_wake_minutes"]),
                    five_class=five_class,
                )
                specs, bands = compute_night_features(ep_data, sfreq=float(cfg["data"]["sfreq"]))
                save_night_npz(npz_path, specs, bands, ep_lbl)
                night_arrays[rec.night_id] = (specs, bands, ep_lbl)

    try:
        splits = split_subjects(
            nights,
            train_ratio=float(cfg["data"]["train_ratio"]),
            val_ratio=float(cfg["data"]["val_ratio"]),
            test_ratio=float(cfg["data"]["test_ratio"]),
            seed=seed,
            splits_path=splits_path,
        )

        train_specs = [night_arrays[r.night_id][0] for r in splits["train"]]
        train_labels = [night_arrays[r.night_id][2] for r in splits["train"]]
        spec_mean, spec_std = compute_train_spec_stats(train_specs)

        tr_ep_ds = EpochDataset(
            np.concatenate(train_specs, axis=0), np.concatenate(train_labels, axis=0), spec_mean, spec_std
        )
        te_specs = [night_arrays[r.night_id][0] for r in splits["test"]]
        te_labels = [night_arrays[r.night_id][2] for r in splits["test"]]
        te_ep_ds = EpochDataset(
            np.concatenate(te_specs, axis=0), np.concatenate(te_labels, axis=0), spec_mean, spec_std
        )

        class_weights = compute_class_weights(np.concatenate(train_labels, axis=0), num_classes).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        in_channels = train_specs[0].shape[1]
        embed_dim = int(cfg["model"]["embed_dim"])
        encoder = CNNEpochEncoder(in_channels=in_channels, embed_dim=embed_dim, dropout=float(cfg["model"]["dropout"]))
        cnn_model = CNNOnlySleepClassifier(encoder, num_classes=num_classes, embed_dim=embed_dim).to(device)

        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        # Step (a): Epoch-level CNN pretraining
        tr_ep_loader = DataLoader(tr_ep_ds, batch_size=batch_size, shuffle=True)
        opt_cnn = torch.optim.AdamW(cnn_model.parameters(), lr=lr, weight_decay=float(cfg["training"]["weight_decay"]))
        for _ in range(cnn_epochs):
            cnn_model.train()
            for x, y in tr_ep_loader:
                x, y = x.to(device), y.to(device)
                opt_cnn.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(cnn_model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt_cnn)
                scaler.update()

        # Evaluate CNN-only baseline on test epochs
        cnn_model.eval()
        cnn_preds, cnn_trues = [], []
        with torch.no_grad():
            for x, y in DataLoader(te_ep_ds, batch_size=batch_size, shuffle=False):
                cnn_preds.append(cnn_model(x.to(device)).argmax(dim=1).cpu().numpy())
                cnn_trues.append(y.numpy())
        cnn_only_metrics = compute_sleep_metrics(
            np.concatenate(cnn_trues), np.concatenate(cnn_preds), stage_names
        )

        # Step (b): End-to-end CNN + BiLSTM on sequences
        seq_model = CNNLSTMSleepModel(
            encoder=encoder,
            num_classes=num_classes,
            embed_dim=embed_dim,
            lstm_hidden=int(cfg["model"]["lstm_hidden"]),
            lstm_layers=int(cfg["model"]["lstm_layers"]),
            dropout=float(cfg["model"]["dropout"]),
        ).to(device)

        tr_seq_ds = SequenceDataset(train_specs, train_labels, spec_mean, spec_std, seq_len=seq_len)
        tr_seq_loader = DataLoader(tr_seq_ds, batch_size=batch_size, shuffle=True)
        opt_seq = torch.optim.AdamW(seq_model.parameters(), lr=lr, weight_decay=float(cfg["training"]["weight_decay"]))

        final_seq_loss = 0.0
        for _ in range(seq_epochs):
            seq_model.train()
            total_loss = 0.0
            for x_seq, y_seq in tr_seq_loader:
                x_seq, y_seq = x_seq.to(device), y_seq.to(device)
                opt_seq.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = seq_model(x_seq)  # [B, L, C]
                    loss = criterion(logits.view(-1, num_classes), y_seq.view(-1))
                scaler.scale(loss).backward()
                scaler.step(opt_seq)
                scaler.update()
                total_loss += float(loss.item()) * x_seq.size(0)
            final_seq_loss = total_loss / max(len(tr_seq_ds), 1)

        # Per-night evaluation on test subjects
        seq_model.eval()
        all_seq_trues, all_seq_preds = [], []
        night_evals: List[Dict[str, Any]] = []
        with torch.no_grad():
            for rec in splits["test"]:
                sp, _, lb = night_arrays[rec.night_id]
                norm_sp = ((sp - spec_mean) / spec_std).astype(np.float32)
                x_in = torch.from_numpy(norm_sp).unsqueeze(0).to(device)  # [1, N_epochs, C, F, T]
                preds = seq_model(x_in).argmax(dim=-1).squeeze(0).cpu().numpy()
                acc_n = float((preds == lb).mean())
                night_evals.append(
                    {"night_id": rec.night_id, "y_true": lb.tolist(), "y_pred": preds.tolist(), "accuracy": acc_n}
                )
                all_seq_trues.append(lb)
                all_seq_preds.append(preds)

        cnn_lstm_metrics = compute_sleep_metrics(
            np.concatenate(all_seq_trues), np.concatenate(all_seq_preds), stage_names
        )
        hypno_files = plot_hypnograms(night_evals, stage_names, hypno_dir)
        ablation_md = format_ablation_table(cnn_only_metrics, cnn_lstm_metrics)
        (output_dir / "ablation.md").write_text(ablation_md + "\n", encoding="utf-8")

        result = {
            "cnn_only": cnn_only_metrics,
            "cnn_lstm": cnn_lstm_metrics,
            "hypnogram_plots": hypno_files,
            "final_seq_loss": final_seq_loss,
            "five_class": five_class,
            "device": str(device),
            "smoke_test": bool(args.smoke_test),
        }
        out_file = output_dir / ("smoke_metrics.json" if args.smoke_test else "test_metrics.json")
        out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN + BiLSTM for somnowave-seq.")
    parser.add_argument("--config", type=str, default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--five-class", action="store_true", default=None)
    parser.add_argument("--cnn-epochs", type=int, default=None)
    parser.add_argument("--seq-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    res = run_pipeline(parse_args())
    print(json.dumps(res, indent=2))

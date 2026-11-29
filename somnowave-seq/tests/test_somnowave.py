"""Unit and integration tests for somnowave-seq."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import mne
import numpy as np
import pytest
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from cnn_lstm_sleep_model import CNNEpochEncoder, CNNLSTMSleepModel  # noqa: E402
from fourier_spectral_features import (  # noqa: E402
    compute_epoch_spectrogram,
    load_night_npz,
    save_night_npz,
)
from mne_eeg_epoching import (  # noqa: E402
    NightRecord,
    create_synthetic_mne_raw,
    epoch_raw_object,
    split_subjects,
    trim_wake_epochs,
)


def test_mne_epoching_wake_trim_and_five_class() -> None:
    raw = create_synthetic_mne_raw(sfreq=100.0, n_epochs=20, epoch_sec=30.0)
    data4, lbl4 = epoch_raw_object(raw, max_wake_minutes=1.0, five_class=False)
    assert data4.shape[1:] == (2, 3000)
    assert set(lbl4.tolist()).issubset({0, 1, 2, 3})

    data5, lbl5 = epoch_raw_object(raw, max_wake_minutes=1.0, five_class=True)
    assert set(lbl5.tolist()).issubset({0, 1, 2, 3, 4})

    # Verify wake trimming keeps at most max_wake_epochs at both ends
    long_labels = np.array([0] * 100 + [1, 2, 3] + [0] * 100)
    long_data = np.zeros((len(long_labels), 2, 10))
    trimmed_d, trimmed_l = trim_wake_epochs(long_data, long_labels, max_wake_epochs=5, wake_label=0)
    assert len(trimmed_l) == 5 + 3 + 5


def test_fourier_alpha_peak_and_npz_cache(tmp_path: Path) -> None:
    sfreq = 100.0
    t = np.arange(3000) / sfreq
    # 10 Hz sine wave -> should peak in alpha band (index 2: 8-12 Hz)
    sig = np.vstack([np.sin(2.0 * np.pi * 10.0 * t), np.sin(2.0 * np.pi * 10.0 * t)])
    spec, bands = compute_epoch_spectrogram(sig, sfreq=sfreq)
    assert spec.ndim == 3 and spec.shape[0] == 2
    assert bands.shape == (2, 5)
    assert np.argmax(bands[0]) == 2  # alpha band

    npz_file = save_night_npz(tmp_path / "night.npz", spec[None], bands[None], np.array([1]))
    s2, b2, l2 = load_night_npz(npz_file)
    assert np.allclose(s2[0], spec)
    assert l2.tolist() == [1]


def test_subject_split_and_cnn_lstm_shape(tmp_path: Path) -> None:
    nights = [
        NightRecord("SC400", "SC400E1", "a", "b"),
        NightRecord("SC400", "SC400E2", "a", "b"),
        NightRecord("SC401", "SC401E1", "a", "b"),
        NightRecord("SC401", "SC401E2", "a", "b"),
        NightRecord("SC402", "SC402E1", "a", "b"),
        NightRecord("SC402", "SC402E2", "a", "b"),
    ]
    splits = split_subjects(nights, seed=42, splits_path=tmp_path / "splits.json")
    s_tr = {n.subject_id for n in splits["train"]}
    s_va = {n.subject_id for n in splits["val"]}
    s_te = {n.subject_id for n in splits["test"]}
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)
    assert (tmp_path / "splits.json").exists()

    enc = CNNEpochEncoder(in_channels=2, embed_dim=32)
    seq_model = CNNLSTMSleepModel(enc, num_classes=4, embed_dim=32, lstm_hidden=32, lstm_layers=1)
    x = torch.randn(2, 10, 2, 60, 29)
    out = seq_model(x)
    assert out.shape == (2, 10, 4)


def test_smoke_cli_and_outputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_sleep"
    subprocess.run(
        [sys.executable, str(PROJECT_DIR / "train_sleep_model.py"), "--smoke-test", "--output-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (out_dir / "smoke_metrics.json").exists()
    assert (out_dir / "ablation.md").exists()
    assert (out_dir / "hypnograms" / "best_hypnogram.png").exists()
    assert (out_dir / "hypnograms" / "median_hypnogram.png").exists()
    assert (out_dir / "hypnograms" / "worst_hypnogram.png").exists()


def test_five_class_flag_and_class_weights(tmp_path: Path) -> None:
    import json
    from train_sleep_model import compute_class_weights

    w = compute_class_weights(np.array([0, 1, 1, 1, 2, 3]), num_classes=4)
    assert w[1] < w[0]

    out_dir = tmp_path / "smoke_5cls"
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "train_sleep_model.py"),
            "--smoke-test",
            "--five-class",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads((out_dir / "smoke_metrics.json").read_text(encoding="utf-8"))
    assert data["five_class"] is True
    assert len(data["cnn_lstm"]["per_stage_f1"]) == 5

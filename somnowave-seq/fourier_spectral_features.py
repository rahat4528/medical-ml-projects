"""Fourier STFT log-power spectrograms, EEG band powers, train-only normalization, and .npz caching."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.signal import stft

EEG_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}


def compute_epoch_spectrogram(
    epoch_data: np.ndarray,
    sfreq: float = 100.0,
    nperseg: int = 200,
    noverlap: int = 100,
    fmin: float = 0.5,
    fmax: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute log-power STFT spectrogram `[C, F, T]` and 5 EEG band powers `[C, 5]`."""
    n_channels = epoch_data.shape[0]
    specs = []
    band_powers = np.zeros((n_channels, len(EEG_BANDS)), dtype=np.float32)

    for ch in range(n_channels):
        freqs, _, zxx = stft(epoch_data[ch], fs=sfreq, nperseg=nperseg, noverlap=noverlap)
        power = np.abs(zxx) ** 2
        freq_mask = (freqs >= fmin) & (freqs <= fmax)
        sel_freqs = freqs[freq_mask]
        sel_power = power[freq_mask, :]
        log_spec = np.log1p(sel_power).astype(np.float32)
        specs.append(log_spec)

        mean_psd = sel_power.mean(axis=1)
        for b_idx, (lo, hi) in enumerate(EEG_BANDS.values()):
            b_mask = (sel_freqs >= lo) & (sel_freqs <= hi)
            band_powers[ch, b_idx] = float(np.log1p(mean_psd[b_mask].sum())) if b_mask.any() else 0.0

    return np.stack(specs, axis=0), band_powers


def compute_night_features(
    epochs_data: np.ndarray,
    sfreq: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute spectrograms `[N, C, F, T]` and band powers `[N, C, 5]` for a full night."""
    specs = []
    bands = []
    for ep in epochs_data:
        s, b = compute_epoch_spectrogram(ep, sfreq=sfreq)
        specs.append(s)
        bands.append(b)
    return np.stack(specs, axis=0), np.stack(bands, axis=0)


def compute_train_spec_stats(train_specs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std strictly across train-subject spectrograms."""
    concat = np.concatenate(train_specs, axis=0)  # [N_total, C, F, T]
    mean = concat.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    std = np.maximum(concat.std(axis=(0, 2, 3), keepdims=True), 1e-6).astype(np.float32)
    return mean, std


def save_night_npz(
    cache_path: Path,
    specs: np.ndarray,
    bands: np.ndarray,
    labels: np.ndarray,
) -> Path:
    """Cache extracted night features and labels to compressed `.npz`."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, specs=specs, bands=bands, labels=labels)
    return path


def load_night_npz(cache_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load cached night features and labels from `.npz`."""
    data = np.load(Path(cache_path))
    return data["specs"], data["bands"], data["labels"]

"""MNE-Python EDF loading, bandpass filtering, 30s epoching, wake trimming, and subject splitting."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np

mne.set_log_level("WARNING")

STAGE_NAMES_4 = ["Awake", "Light", "Deep", "REM"]
STAGE_NAMES_5 = ["W", "N1", "N2", "N3", "REM"]

ANNOTATION_TO_4CLASS = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 1,
    "Sleep stage 3": 2,
    "Sleep stage 4": 2,
    "Sleep stage R": 3,
}

ANNOTATION_TO_5CLASS = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}


@dataclass(frozen=True)
class NightRecord:
    """Metadata for one full-night PSG + Hypnogram recording."""

    subject_id: str
    night_id: str
    psg_path: str
    hypno_path: str


def extract_subject_id(filename: str) -> str:
    """Extract Sleep-EDF subject ID (e.g., SC4001E0-PSG.edf -> SC400)."""
    m = re.match(r"^(S[CT]\d{3})", Path(filename).name.upper())
    if m:
        return m.group(1)
    return Path(filename).stem.split("-")[0]


def discover_sleep_edf_nights(
    data_dir: Optional[Path] = None,
    subjects: int = 20,
) -> List[NightRecord]:
    """Discover Sleep-EDF PSG/Hypnogram pairs from `--data-dir` or MNE PhysioNet fetcher."""
    records: List[NightRecord] = []
    if data_dir is not None:
        root = Path(data_dir)
        if not root.exists():
            raise FileNotFoundError(f"Sleep-EDF data_dir not found: {root}")
        psg_files = sorted(root.rglob("*-PSG.edf"))
        hyp_files = sorted(root.rglob("*-Hypnogram.edf"))
        hyp_by_prefix = {p.name[:7]: p for p in hyp_files}
        for psg in psg_files:
            prefix = psg.name[:7]
            if prefix in hyp_by_prefix:
                records.append(
                    NightRecord(
                        subject_id=extract_subject_id(psg.name),
                        night_id=psg.stem,
                        psg_path=str(psg),
                        hypno_path=str(hyp_by_prefix[prefix]),
                    )
                )
        if not records:
            raise RuntimeError(f"No *-PSG.edf / *-Hypnogram.edf pairs found in {root}.")
        return records

    # Fetch from PhysioNet via MNE
    fetched = mne.datasets.sleep_physionet.age.fetch_data(
        subjects=list(range(subjects)), recording=[1, 2], on_missing="ignore"
    )
    for pair in fetched:
        psg_p, hyp_p = str(pair[0]), str(pair[1])
        records.append(
            NightRecord(
                subject_id=extract_subject_id(psg_p),
                night_id=Path(psg_p).stem,
                psg_path=psg_p,
                hypno_path=hyp_p,
            )
        )
    if not records:
        raise RuntimeError("MNE Sleep-EDF fetch returned no recordings.")
    return records


def trim_wake_epochs(
    data: np.ndarray,
    labels: np.ndarray,
    max_wake_epochs: int = 60,
    wake_label: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep at most `max_wake_epochs` (default 30 min = 60 x 30s) before first and after last sleep."""
    sleep_idx = np.where(labels != wake_label)[0]
    if len(sleep_idx) == 0:
        return data[:max_wake_epochs], labels[:max_wake_epochs]
    start = max(0, int(sleep_idx[0]) - max_wake_epochs)
    end = min(len(labels), int(sleep_idx[-1]) + max_wake_epochs + 1)
    return data[start:end], labels[start:end]


def epoch_raw_object(
    raw: mne.io.BaseRaw,
    channels: Sequence[str] = ("EEG Fpz-Cz", "EEG Pz-Oz"),
    l_freq: float = 0.5,
    h_freq: float = 30.0,
    epoch_sec: float = 30.0,
    max_wake_minutes: float = 30.0,
    five_class: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Filter, map annotations, cut 30s epochs with `mne.Epochs`, drop unscored, and trim wake."""
    avail = [ch for ch in channels if ch in raw.ch_names]
    if not avail:
        avail = raw.ch_names[:2]
    raw = raw.copy().pick(avail)
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)

    stage_map = ANNOTATION_TO_5CLASS if five_class else ANNOTATION_TO_4CLASS
    events, event_id = mne.events_from_annotations(
        raw, event_id=stage_map, chunk_duration=epoch_sec, verbose=False
    )
    if len(events) == 0:
        raise RuntimeError("No valid sleep stage events found after annotation mapping.")

    sfreq = float(raw.info["sfreq"])
    tmax = epoch_sec - 1.0 / sfreq
    epochs = mne.Epochs(
        raw,
        events=events,
        event_id=event_id,
        tmin=0.0,
        tmax=tmax,
        baseline=None,
        preload=True,
        verbose=False,
    )
    data = epochs.get_data(copy=True).astype(np.float32)
    labels = epochs.events[:, 2].astype(np.int64)

    max_wake_epochs = max(1, int(round((max_wake_minutes * 60.0) / epoch_sec)))
    return trim_wake_epochs(data, labels, max_wake_epochs=max_wake_epochs, wake_label=0)


def load_and_epoch_night(
    psg_path: Path,
    hypno_path: Path,
    channels: Sequence[str] = ("EEG Fpz-Cz", "EEG Pz-Oz"),
    l_freq: float = 0.5,
    h_freq: float = 30.0,
    epoch_sec: float = 30.0,
    max_wake_minutes: float = 30.0,
    five_class: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load EDF + hypnogram annotations from disk and return epoched EEG & labels."""
    raw = mne.io.read_raw_edf(str(psg_path), preload=True, verbose=False)
    annot = mne.read_annotations(str(hypno_path))
    raw.set_annotations(annot, emit_warning=False)
    return epoch_raw_object(
        raw,
        channels=channels,
        l_freq=l_freq,
        h_freq=h_freq,
        epoch_sec=epoch_sec,
        max_wake_minutes=max_wake_minutes,
        five_class=five_class,
    )


def split_subjects(
    nights: Sequence[NightRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    splits_path: Optional[Path] = None,
) -> Dict[str, List[NightRecord]]:
    """Split nights by SUBJECT so both nights of one person stay in the same split."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-5):
        raise ValueError("Split ratios must sum to 1.0.")

    subjects = sorted({n.subject_id for n in nights})
    if len(subjects) < 3:
        raise ValueError(f"Need at least 3 subjects to split, found {len(subjects)}.")

    rng = random.Random(seed)
    shuffled = list(subjects)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    tr_sub = set(shuffled[:n_train])
    va_sub = set(shuffled[n_train : n_train + n_val])
    te_sub = set(shuffled[n_train + n_val :])

    assert tr_sub.isdisjoint(va_sub)
    assert tr_sub.isdisjoint(te_sub)
    assert va_sub.isdisjoint(te_sub)

    splits = {
        "train": [rec for rec in nights if rec.subject_id in tr_sub],
        "val": [rec for rec in nights if rec.subject_id in va_sub],
        "test": [rec for rec in nights if rec.subject_id in te_sub],
    }

    if splits_path is not None:
        splits_path = Path(splits_path)
        splits_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": seed,
            "subjects": {
                "train": sorted(tr_sub),
                "val": sorted(va_sub),
                "test": sorted(te_sub),
            },
            "night_counts": {k: len(v) for k, v in splits.items()},
        }
        splits_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return splits


def create_synthetic_mne_raw(
    sfreq: float = 100.0,
    n_epochs: int = 24,
    epoch_sec: float = 30.0,
    seed: int = 42,
) -> mne.io.RawArray:
    """Create a synthetic MNE RawArray with sleep-stage annotations (including unscored)."""
    rng = np.random.default_rng(seed)
    n_samples = int(n_epochs * epoch_sec * sfreq)
    t = np.arange(n_samples) / sfreq
    ch1 = 20e-6 * np.sin(2 * np.pi * 10.0 * t) + 5e-6 * rng.normal(size=n_samples)
    ch2 = 20e-6 * np.sin(2 * np.pi * 3.0 * t) + 5e-6 * rng.normal(size=n_samples)
    info = mne.create_info(["EEG Fpz-Cz", "EEG Pz-Oz"], sfreq=sfreq, ch_types=["eeg", "eeg"])
    raw = mne.io.RawArray(np.vstack([ch1, ch2]), info, verbose=False)

    descriptions = []
    for i in range(n_epochs):
        if i in (0, 1, n_epochs - 1):
            descriptions.append("Sleep stage W")
        elif i == 2:
            descriptions.append("Sleep stage ?")
        elif i % 4 == 0:
            descriptions.append("Sleep stage R")
        elif i % 3 == 0:
            descriptions.append("Sleep stage 3")
        else:
            descriptions.append("Sleep stage 2")

    onsets = [i * epoch_sec for i in range(n_epochs)]
    durations = [epoch_sec] * n_epochs
    raw.set_annotations(mne.Annotations(onset=onsets, duration=durations, description=descriptions))
    return raw

"""PTB-XL 12-lead ECG dataset loader, multi-label aggregation, and train-only standardization."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import wfdb

logger = logging.getLogger(__name__)

VALID_TASKS = ("superdiagnostic", "subdiagnostic", "rhythm", "diag_plus_rhythm", "all")


def load_ptbxl_metadata(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate `ptbxl_database.csv` and `scp_statements.csv`."""
    root = Path(data_dir)
    db_path = root / "ptbxl_database.csv"
    scp_path = root / "scp_statements.csv"
    if not db_path.exists() or not scp_path.exists():
        raise FileNotFoundError(
            f"PTB-XL metadata not found in {root}. Expected ptbxl_database.csv and scp_statements.csv."
        )

    db = pd.read_csv(db_path)
    scp = pd.read_csv(scp_path, index_col=0)

    required_db_cols = {"patient_id", "strat_fold", "scp_codes", "filename_lr"}
    missing = required_db_cols - set(db.columns)
    if missing:
        raise ValueError(f"ptbxl_database.csv missing required columns: {sorted(missing)}")

    db["scp_codes_dict"] = db["scp_codes"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else dict(x)
    )
    return db, scp


def _aggregate_labels_for_row(
    scp_dict: Dict[str, float],
    scp_statements: pd.DataFrame,
    task: str,
) -> List[str]:
    """Map raw SCP codes of a single ECG to target label names for `task`."""
    if task not in VALID_TASKS:
        raise ValueError(f"Invalid task '{task}'. Choose from {VALID_TASKS}.")

    labels: List[str] = []
    for code, likelihood in scp_dict.items():
        if float(likelihood) <= 0.0 or code not in scp_statements.index:
            continue
        row = scp_statements.loc[code]
        is_diag = float(row.get("diagnostic", 0) or 0) == 1.0
        is_rhythm = float(row.get("rhythm", 0) or 0) == 1.0

        if task == "superdiagnostic" and is_diag:
            val = row.get("diagnostic_class")
            if pd.notna(val):
                labels.append(str(val))
        elif task == "subdiagnostic" and is_diag:
            val = row.get("diagnostic_subclass")
            if pd.notna(val):
                labels.append(str(val))
        elif task == "rhythm" and is_rhythm:
            labels.append(str(code))
        elif task == "diag_plus_rhythm":
            if is_diag:
                val = row.get("diagnostic_subclass")
                if pd.notna(val):
                    labels.append(str(val))
            if is_rhythm:
                labels.append(str(code))
        elif task == "all":
            labels.append(str(code))

    return sorted(set(labels))


def build_multilabel_targets(
    db: pd.DataFrame,
    scp_statements: pd.DataFrame,
    task: str = "diag_plus_rhythm",
    min_train_positives: int = 50,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Build multi-hot label matrix and drop classes with < `min_train_positives` in train folds."""
    raw_lists = db["scp_codes_dict"].apply(
        lambda d: _aggregate_labels_for_row(d, scp_statements, task=task)
    )

    train_mask = db["strat_fold"].isin(range(1, 9)).to_numpy()
    candidate_classes = sorted({lbl for lst in raw_lists for lbl in lst})

    kept_classes: List[str] = []
    dropped_classes: List[str] = []
    for cls in candidate_classes:
        train_pos = sum(1 for is_tr, lst in zip(train_mask, raw_lists) if is_tr and cls in lst)
        if train_pos >= min_train_positives:
            kept_classes.append(cls)
        else:
            dropped_classes.append(cls)

    if dropped_classes:
        logger.info(
            "Dropped %d classes with < %d train positives: %s",
            len(dropped_classes),
            min_train_positives,
            dropped_classes,
        )

    if not kept_classes:
        raise RuntimeError(
            f"No classes remained for task='{task}' with min_train_positives={min_train_positives}."
        )

    cls_to_idx = {c: i for i, c in enumerate(kept_classes)}
    targets = np.zeros((len(db), len(kept_classes)), dtype=np.float32)
    for row_idx, lst in enumerate(raw_lists):
        for lbl in lst:
            if lbl in cls_to_idx:
                targets[row_idx, cls_to_idx[lbl]] = 1.0

    return targets, kept_classes, dropped_classes


def split_by_strat_fold(db: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Split indices using official PTB-XL `strat_fold`: 1..8 train, 9 val, 10 test."""
    folds = db["strat_fold"].to_numpy()
    train_idx = np.where((folds >= 1) & (folds <= 8))[0]
    val_idx = np.where(folds == 9)[0]
    test_idx = np.where(folds == 10)[0]

    train_patients = set(db.iloc[train_idx]["patient_id"].tolist())
    val_patients = set(db.iloc[val_idx]["patient_id"].tolist())
    test_patients = set(db.iloc[test_idx]["patient_id"].tolist())

    assert train_patients.isdisjoint(val_patients), "Patient leakage between train and val!"
    assert train_patients.isdisjoint(test_patients), "Patient leakage between train and test!"
    assert val_patients.isdisjoint(test_patients), "Patient leakage between val and test!"

    return {"train": train_idx, "val": val_idx, "test": test_idx}


def _read_wfdb_signal(record_path: Path) -> np.ndarray:
    """Read a WFDB record and return float32 array of shape [12, T]."""
    sig, _ = wfdb.rdsamp(str(record_path))
    arr = np.asarray(sig, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D ECG signal at {record_path}, got shape {arr.shape}")
    if arr.shape[1] == 12:
        arr = arr.T
    elif arr.shape[0] != 12:
        raise ValueError(f"Expected 12 ECG leads at {record_path}, got shape {arr.shape}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def compute_train_lead_stats(
    data_dir: Path,
    filenames: Sequence[str],
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-lead mean and std strictly from train-split ECGs."""
    root = Path(data_dir)
    selected = list(filenames[:max_samples]) if max_samples else list(filenames)
    if not selected:
        raise ValueError("Cannot compute train lead stats from empty filename list.")

    lead_sum = np.zeros(12, dtype=np.float64)
    lead_sq_sum = np.zeros(12, dtype=np.float64)
    total_steps = 0

    for rel in selected:
        sig = _read_wfdb_signal(root / rel)
        lead_sum += sig.sum(axis=1)
        lead_sq_sum += (sig.astype(np.float64) ** 2).sum(axis=1)
        total_steps += sig.shape[1]

    mean = (lead_sum / max(total_steps, 1)).astype(np.float32)
    var = np.maximum(lead_sq_sum / max(total_steps, 1) - mean.astype(np.float64) ** 2, 1e-8)
    std = np.sqrt(var).astype(np.float32)
    return mean, std


class PTBXLDataset(Dataset):
    """PyTorch Dataset for 12-lead PTB-XL ECGs with train-only standardization."""

    def __init__(
        self,
        data_dir: Path,
        filenames: Sequence[str],
        targets: np.ndarray,
        lead_mean: np.ndarray,
        lead_std: np.ndarray,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.filenames = list(filenames)
        self.targets = targets.astype(np.float32)
        self.lead_mean = lead_mean.reshape(12, 1)
        self.lead_std = lead_std.reshape(12, 1)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.filenames)

    def _augment_signal(self, sig: np.ndarray) -> np.ndarray:
        """Apply light time-series augmentations: random shift, amplitude scale, Gaussian noise."""
        t_len = sig.shape[1]
        max_shift = max(1, int(0.05 * t_len))
        shift = int(self.rng.integers(-max_shift, max_shift + 1))
        if shift != 0:
            sig = np.roll(sig, shift=shift, axis=1)

        scale = float(self.rng.uniform(0.9, 1.1))
        sig = sig * scale

        noise = self.rng.normal(0.0, 0.02, size=sig.shape).astype(np.float32)
        return sig + noise

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sig = _read_wfdb_signal(self.data_dir / self.filenames[idx])
        sig = (sig - self.lead_mean) / (self.lead_std + 1e-6)
        if self.augment:
            sig = self._augment_signal(sig)
        return torch.from_numpy(sig.copy()), torch.from_numpy(self.targets[idx])


def create_synthetic_ptbxl_dataset(
    root_dir: Path,
    num_patients: int = 30,
    sampling_rate: int = 100,
    duration_sec: int = 2,
    seed: int = 42,
) -> Path:
    """Create a synthetic PTB-XL-compatible WFDB directory for smoke tests and pytest."""
    rng = np.random.default_rng(seed)
    root = Path(root_dir)
    rec_dir = root / f"records{sampling_rate}" / "00000"
    rec_dir.mkdir(parents=True, exist_ok=True)

    scp_rows = [
        ("NORM", 1.0, 0.0, "NORM", "NORM"),
        ("AMI", 1.0, 0.0, "MI", "AMI"),
        ("IMI", 1.0, 0.0, "MI", "IMI"),
        ("AFIB", 0.0, 1.0, np.nan, np.nan),
        ("SR", 0.0, 1.0, np.nan, np.nan),
    ]
    scp_df = pd.DataFrame(
        scp_rows,
        columns=["code", "diagnostic", "rhythm", "diagnostic_class", "diagnostic_subclass"],
    ).set_index("code")
    scp_df.to_csv(root / "scp_statements.csv")

    t_steps = sampling_rate * duration_sec
    t = np.linspace(0.0, float(duration_sec), t_steps, dtype=np.float32)
    rows: List[Dict[str, Any]] = []

    for i in range(num_patients):
        # Assign folds 1..8 train (24), 9 val (3), 10 test (3)
        if i < int(num_patients * 0.8):
            fold = (i % 8) + 1
        elif i < int(num_patients * 0.9):
            fold = 9
        else:
            fold = 10

        has_mi = (i % 2) == 0
        has_afib = (i % 3) == 0
        codes: Dict[str, float] = {}
        if has_mi:
            codes["AMI" if i % 4 == 0 else "IMI"] = 100.0
        else:
            codes["NORM"] = 100.0
        if has_afib:
            codes["AFIB"] = 100.0
        else:
            codes["SR"] = 100.0

        sig = rng.normal(0.0, 0.1, size=(t_steps, 12)).astype(np.float32)
        if has_mi:
            sig += 0.6 * np.sin(2.0 * np.pi * 3.0 * t)[:, None]
        if has_afib:
            sig += 0.5 * np.cos(2.0 * np.pi * 7.0 * t)[:, None]

        rec_name = f"{i + 1:05d}_lr"
        wfdb.wrsamp(
            record_name=rec_name,
            fs=sampling_rate,
            units=["mV"] * 12,
            sig_name=[f"L{k}" for k in range(12)],
            p_signal=sig,
            write_dir=str(rec_dir),
        )

        rel = f"records{sampling_rate}/00000/{rec_name}"
        rows.append(
            {
                "ecg_id": i + 1,
                "patient_id": 10000 + i,
                "strat_fold": fold,
                "scp_codes": repr(codes),
                "filename_lr": rel,
                "filename_hr": rel,
            }
        )

    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)
    return root

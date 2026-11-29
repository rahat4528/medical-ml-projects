"""Lazy HDF5 PatchCamelyon (PCam) loader with torchvision and Kaggle fallback support."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

logger = logging.getLogger(__name__)


class LazyPCamH5Dataset(Dataset):
    """Lazy HDF5 Dataset opening `h5py.File` inside each DataLoader worker (not in `__init__`)."""

    def __init__(
        self,
        x_h5_path: Path,
        y_h5_path: Path,
        input_size: int = 224,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.x_h5_path = str(x_h5_path)
        self.y_h5_path = str(y_h5_path)
        self.input_size = input_size
        self.augment = augment
        self.seed = seed
        self._x_file: Optional[h5py.File] = None
        self._y_file: Optional[h5py.File] = None

        with h5py.File(self.x_h5_path, "r") as f:
            self._length = int(f["x"].shape[0])

        self.color_jitter = T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.03)
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return self._length

    def _ensure_open(self) -> None:
        if self._x_file is None:
            self._x_file = h5py.File(self.x_h5_path, "r")
        if self._y_file is None:
            self._y_file = h5py.File(self.y_h5_path, "r")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        self._ensure_open()
        assert self._x_file is not None and self._y_file is not None

        patch = np.asarray(self._x_file["x"][idx], dtype=np.uint8)
        label = int(np.asarray(self._y_file["y"][idx]).reshape(-1)[0])
        pil_raw = Image.fromarray(patch)

        if self.augment:
            rng = random.Random(self.seed + idx)
            if rng.random() < 0.5:
                pil_raw = TF.hflip(pil_raw)
            if rng.random() < 0.5:
                pil_raw = TF.vflip(pil_raw)
            k = rng.randint(0, 3)
            if k > 0:
                pil_raw = pil_raw.rotate(90 * k)
            pil_raw = self.color_jitter(pil_raw)

        pil_resized = pil_raw.resize((self.input_size, self.input_size), Image.BILINEAR)
        tensor = TF.to_tensor(pil_resized)
        tensor = (tensor - self.mean) / self.std
        raw_tensor = TF.to_tensor(pil_raw)  # 96x96 in [0, 1] for Grad-CAM overlay
        return {
            "image": tensor,
            "raw_image": raw_tensor,
            "label": torch.tensor(label, dtype=torch.float32),
        }

    def close(self) -> None:
        """Close open HDF5 file handles."""
        if getattr(self, "_x_file", None) is not None:
            self._x_file.close()
            self._x_file = None
        if getattr(self, "_y_file", None) is not None:
            self._y_file.close()
            self._y_file = None

    def __del__(self) -> None:
        self.close()


class KaggleHistopathDataset(Dataset):
    """Fallback loader for Kaggle `histopathologic-cancer-detection` (non-official splits)."""

    def __init__(
        self,
        df: pd.DataFrame,
        images_dir: Path,
        input_size: int = 224,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.input_size = input_size
        self.augment = augment
        self.seed = seed
        self.color_jitter = T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.03)
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = self.images_dir / f"{row['id']}.tif"
        with Image.open(img_path) as img:
            pil_raw = img.convert("RGB")
        if self.augment:
            rng = random.Random(self.seed + idx)
            if rng.random() < 0.5:
                pil_raw = TF.hflip(pil_raw)
            if rng.random() < 0.5:
                pil_raw = TF.vflip(pil_raw)
            k = rng.randint(0, 3)
            if k > 0:
                pil_raw = pil_raw.rotate(90 * k)
            pil_raw = self.color_jitter(pil_raw)
        pil_resized = pil_raw.resize((self.input_size, self.input_size), Image.BILINEAR)
        tensor = (TF.to_tensor(pil_resized) - self.mean) / self.std
        return {
            "image": tensor,
            "raw_image": TF.to_tensor(pil_raw),
            "label": torch.tensor(int(row["label"]), dtype=torch.float32),
        }


def load_pcam_datasets(
    data_dir: Optional[Path] = None,
    input_size: int = 224,
    seed: int = 42,
) -> Tuple[Dataset, Dataset, Dataset]:
    """Load PCam splits via torchvision.datasets.PCAM, local HDF5, or Kaggle fallback."""
    root = Path(data_dir) if data_dir is not None else Path("./data/pcam")

    # 1. Try local official PCam HDF5 files
    h5_pairs = {
        "train": (
            root / "camelyonpatch_level_2_split_train_x.h5",
            root / "camelyonpatch_level_2_split_train_y.h5",
        ),
        "valid": (
            root / "camelyonpatch_level_2_split_valid_x.h5",
            root / "camelyonpatch_level_2_split_valid_y.h5",
        ),
        "test": (
            root / "camelyonpatch_level_2_split_test_x.h5",
            root / "camelyonpatch_level_2_split_test_y.h5",
        ),
    }
    if all(x.exists() and y.exists() for x, y in h5_pairs.values()):
        return (
            LazyPCamH5Dataset(*h5_pairs["train"], input_size=input_size, augment=True, seed=seed),
            LazyPCamH5Dataset(*h5_pairs["valid"], input_size=input_size, augment=False, seed=seed),
            LazyPCamH5Dataset(*h5_pairs["test"], input_size=input_size, augment=False, seed=seed),
        )

    # 2. Try Kaggle histopathologic-cancer-detection variant (non-official splits)
    kaggle_csv = root / "train_labels.csv"
    kaggle_imgs = root / "train"
    if kaggle_csv.exists() and kaggle_imgs.exists():
        logger.warning(
            "Using Kaggle histopathologic-cancer-detection variant; splits are NOT the official PCam splits."
        )
        df = pd.read_csv(kaggle_csv).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n = len(df)
        n_tr = int(0.7 * n)
        n_va = int(0.15 * n)
        return (
            KaggleHistopathDataset(df.iloc[:n_tr], kaggle_imgs, input_size=input_size, augment=True, seed=seed),
            KaggleHistopathDataset(df.iloc[n_tr : n_tr + n_va], kaggle_imgs, input_size=input_size, augment=False, seed=seed),
            KaggleHistopathDataset(df.iloc[n_tr + n_va :], kaggle_imgs, input_size=input_size, augment=False, seed=seed),
        )

    # 3. Try torchvision.datasets.PCAM
    try:
        from torchvision.datasets import PCAM

        tr_tv = PCAM(root=str(root), split="train", download=False)
        va_tv = PCAM(root=str(root), split="val", download=False)
        te_tv = PCAM(root=str(root), split="test", download=False)
        return tr_tv, va_tv, te_tv  # type: ignore[return-value]
    except Exception as exc:
        raise FileNotFoundError(
            f"Could not locate PCam HDF5, Kaggle variant, or torchvision PCAM under {root}: {exc}"
        ) from exc


def create_synthetic_pcam_h5(
    root_dir: Path,
    n_train: int = 24,
    n_val: int = 12,
    n_test: int = 12,
    patch_size: int = 96,
    seed: int = 42,
) -> Path:
    """Generate synthetic PCam-named `.h5` splits for smoke tests and lazy-loader pytest."""
    rng = np.random.default_rng(seed)
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)

    c0 = patch_size // 2 - 16
    c1 = patch_size // 2 + 16

    for split_name, count in (("train", n_train), ("valid", n_val), ("test", n_test)):
        x_arr = rng.integers(170, 235, size=(count, patch_size, patch_size, 3), dtype=np.uint8)
        y_arr = np.zeros((count, 1, 1, 1), dtype=np.uint8)
        for i in range(count):
            if i % 2 == 1:
                y_arr[i, 0, 0, 0] = 1
                # Dark purple nuclear cluster inside center 32x32 box
                x_arr[i, c0:c1, c0:c1, 0] = rng.integers(70, 120, size=(32, 32), dtype=np.uint8)
                x_arr[i, c0:c1, c0:c1, 1] = rng.integers(30, 70, size=(32, 32), dtype=np.uint8)
                x_arr[i, c0:c1, c0:c1, 2] = rng.integers(110, 165, size=(32, 32), dtype=np.uint8)

        with h5py.File(root / f"camelyonpatch_level_2_split_{split_name}_x.h5", "w") as fx:
            fx.create_dataset("x", data=x_arr)
        with h5py.File(root / f"camelyonpatch_level_2_split_{split_name}_y.h5", "w") as fy:
            fy.create_dataset("y", data=y_arr)

    return root

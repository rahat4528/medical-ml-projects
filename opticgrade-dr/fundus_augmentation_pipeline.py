"""Fundus preprocessing (border crop, Ben Graham enhancement, duplicate hash) and augmentation."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


def crop_black_borders(image: np.ndarray, tol: int = 7) -> np.ndarray:
    """Crop surrounding black margins from a retinal fundus RGB image."""
    if image.ndim == 2:
        mask = image > tol
        if not mask.any():
            return image
        return image[np.ix_(mask.any(1), mask.any(0))]

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not mask.any():
        return image
    rows = mask.any(axis=1)
    cols = mask.any(axis=0)
    cropped = image[np.ix_(rows, cols)]
    return cropped if cropped.size > 0 else image


def apply_ben_graham_enhancement(image: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    """Subtract Gaussian-blurred local average to normalize retinal illumination."""
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    enhanced = cv2.addWeighted(image, 4.0, blurred, -4.0, 128.0)
    return np.clip(enhanced, 0, 255).astype(np.uint8)


def preprocess_fundus_image(
    image_path: Path,
    image_size: int = 300,
    ben_graham: bool = True,
    ben_graham_sigma: float = 10.0,
) -> np.ndarray:
    """Load, border-crop, resize, and optionally Ben-Graham-enhance a fundus image."""
    with Image.open(image_path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    cropped = crop_black_borders(rgb)
    resized = cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)
    if ben_graham:
        resized = apply_ben_graham_enhancement(resized, sigma=ben_graham_sigma)
    return resized


def detect_duplicate_hashes(image_paths: Sequence[Path]) -> Dict[str, List[str]]:
    """Compute SHA-256 hashes and return groups of duplicate image paths."""
    by_hash: Dict[str, List[str]] = {}
    for p in image_paths:
        digest = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        by_hash.setdefault(digest, []).append(str(p))
    return {h: paths for h, paths in by_hash.items() if len(paths) > 1}


def resolve_image_path(images_dir: Path, id_code: str) -> Path:
    """Resolve an APTOS fundus image file by `id_code` across common extensions."""
    for ext in (".png", ".jpg", ".jpeg", ".tif"):
        candidate = Path(images_dir) / f"{id_code}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Fundus image not found for id_code='{id_code}' in {images_dir}.")


class FundusDataset(Dataset):
    """PyTorch Dataset for APTOS 2019 fundus grading with label-preserving train augmentation."""

    def __init__(
        self,
        df: pd.DataFrame,
        images_dir: Path,
        image_size: int = 300,
        ben_graham: bool = True,
        ben_graham_sigma: float = 10.0,
        augment: bool = False,
        has_labels: bool = True,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        self.ben_graham = ben_graham
        self.ben_graham_sigma = ben_graham_sigma
        self.augment = augment
        self.has_labels = has_labels
        self.rng = random.Random(seed)
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.df)

    def _augment_pil(self, pil_img: Image.Image) -> Image.Image:
        """Apply label-preserving flips, rotation, brightness/contrast, zoom, and light blur."""
        if self.rng.random() < 0.5:
            pil_img = TF.hflip(pil_img)
        if self.rng.random() < 0.5:
            pil_img = TF.vflip(pil_img)

        angle = self.rng.uniform(-25.0, 25.0)
        scale = self.rng.uniform(0.92, 1.08)
        pil_img = TF.affine(
            pil_img, angle=angle, translate=[0, 0], scale=scale, shear=[0.0, 0.0]
        )

        pil_img = TF.adjust_brightness(pil_img, self.rng.uniform(0.88, 1.12))
        pil_img = TF.adjust_contrast(pil_img, self.rng.uniform(0.88, 1.12))
        if self.rng.random() < 0.25:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=self.rng.uniform(0.2, 0.8)))
        return pil_img

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        id_code = str(row["id_code"])
        img_path = resolve_image_path(self.images_dir, id_code)
        arr = preprocess_fundus_image(
            img_path,
            image_size=self.image_size,
            ben_graham=self.ben_graham,
            ben_graham_sigma=self.ben_graham_sigma,
        )
        pil_img = Image.fromarray(arr)
        if self.augment:
            pil_img = self._augment_pil(pil_img)

        tensor = TF.to_tensor(pil_img)
        tensor = (tensor - self.mean) / self.std

        item: Dict[str, object] = {"image": tensor, "id_code": id_code}
        if self.has_labels:
            item["diagnosis"] = int(row["diagnosis"])
        return item


def create_synthetic_aptos_dataset(
    root_dir: Path,
    num_train: int = 30,
    num_test: int = 6,
    image_size: int = 96,
    seed: int = 42,
) -> Path:
    """Create a synthetic APTOS-2019-style dataset with black borders for smoke tests and pytest."""
    rng = np.random.default_rng(seed)
    root = Path(root_dir)
    train_img_dir = root / "train_images"
    test_img_dir = root / "test_images"
    train_img_dir.mkdir(parents=True, exist_ok=True)
    test_img_dir.mkdir(parents=True, exist_ok=True)

    yy, xx = np.ogrid[:image_size, :image_size]
    center = image_size // 2
    radius = int(image_size * 0.36)
    circle = ((yy - center) ** 2 + (xx - center) ** 2) <= radius**2

    def _make_fundus(grade: int) -> Image.Image:
        canvas = np.zeros((image_size, image_size, 3), dtype=np.uint8)
        base = rng.integers(80, 140, size=(image_size, image_size, 3), dtype=np.uint8)
        base[..., 0] = np.clip(base[..., 0] + grade * 15, 0, 255)
        canvas[circle] = base[circle]
        return Image.fromarray(canvas)

    train_rows = []
    for i in range(num_train):
        grade = i % 5
        id_code = f"syn_train_{i:04d}"
        _make_fundus(grade).save(train_img_dir / f"{id_code}.png")
        train_rows.append({"id_code": id_code, "diagnosis": grade})
    pd.DataFrame(train_rows).to_csv(root / "train.csv", index=False)

    test_rows = []
    for i in range(num_test):
        id_code = f"syn_test_{i:04d}"
        _make_fundus(i % 5).save(test_img_dir / f"{id_code}.png")
        test_rows.append({"id_code": id_code})
    pd.DataFrame(test_rows).to_csv(root / "test.csv", index=False)
    return root

"""Dataset discovery, patient-level splitting, and augmentation for LGG FLAIR MRI."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import tifffile
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SliceRecord:
    """Metadata for a single paired MRI slice and tumor mask."""

    patient_id: str
    folder_name: str
    image_path: str
    mask_path: str


def extract_patient_id(folder_name: str) -> str:
    """Derive patient ID from an LGG MRI folder name (e.g., TCGA_CS_4941_... -> TCGA_CS_4941)."""
    parts = folder_name.strip().split("_")
    if len(parts) >= 3 and parts[0].upper() == "TCGA":
        return "_".join(parts[:3])
    return folder_name.strip()


def discover_mri_pairs(data_dir: Path) -> Tuple[List[SliceRecord], Dict[str, List[str]]]:
    """Verify 1-to-1 pairing of `.tif` MRI slices and `_mask.tif` masks, reporting orphans."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"MRI data directory not found: {root}. "
            "Pass --data-dir pointing to the LGG MRI folder or use --smoke-test."
        )

    records: List[SliceRecord] = []
    orphan_images: List[str] = []
    orphan_masks: List[str] = []

    patient_folders = sorted([p for p in root.iterdir() if p.is_dir()])
    if not patient_folders:
        raise RuntimeError(f"No patient folders found inside {root}.")

    for folder in patient_folders:
        patient_id = extract_patient_id(folder.name)
        tifs = sorted(folder.glob("*.tif"))
        image_map: Dict[str, Path] = {}
        mask_map: Dict[str, Path] = {}

        for tif_path in tifs:
            name = tif_path.name
            if name.endswith("_mask.tif"):
                stem = name[: -len("_mask.tif")]
                mask_map[stem] = tif_path
            else:
                stem = tif_path.stem
                image_map[stem] = tif_path

        for stem, img_path in sorted(image_map.items()):
            if stem in mask_map:
                records.append(
                    SliceRecord(
                        patient_id=patient_id,
                        folder_name=folder.name,
                        image_path=str(img_path),
                        mask_path=str(mask_map[stem]),
                    )
                )
            else:
                orphan_images.append(str(img_path))

        for stem, msk_path in sorted(mask_map.items()):
            if stem not in image_map:
                orphan_masks.append(str(msk_path))

    orphans = {"orphan_images": orphan_images, "orphan_masks": orphan_masks}
    if orphan_images or orphan_masks:
        logger.warning(
            "Detected orphan files: %d images without masks, %d masks without images.",
            len(orphan_images),
            len(orphan_masks),
        )

    if not records:
        raise RuntimeError(f"No paired .tif / _mask.tif slices found under {root}.")

    return records, orphans


def split_by_patient(
    records: Sequence[SliceRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    splits_path: Optional[Path] = None,
) -> Dict[str, List[SliceRecord]]:
    """Split slice records deterministically by patient ID and optionally save `splits.json`."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-5):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    patients = sorted({r.patient_id for r in records})
    if len(patients) < 3:
        raise ValueError(f"Need at least 3 distinct patients to split, found {len(patients)}.")

    rng = random.Random(seed)
    shuffled = list(patients)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_patients = set(shuffled[:n_train])
    val_patients = set(shuffled[n_train : n_train + n_val])
    test_patients = set(shuffled[n_train + n_val :])

    assert train_patients.isdisjoint(val_patients)
    assert train_patients.isdisjoint(test_patients)
    assert val_patients.isdisjoint(test_patients)

    splits: Dict[str, List[SliceRecord]] = {
        "train": [r for r in records if r.patient_id in train_patients],
        "val": [r for r in records if r.patient_id in val_patients],
        "test": [r for r in records if r.patient_id in test_patients],
    }

    if splits_path is not None:
        splits_path = Path(splits_path)
        splits_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": seed,
            "patients": {
                "train": sorted(train_patients),
                "val": sorted(val_patients),
                "test": sorted(test_patients),
            },
            "slice_counts": {k: len(v) for k, v in splits.items()},
        }
        splits_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return splits


def _load_tif_image(path: str, image_size: int) -> np.ndarray:
    """Load a `.tif` MRI slice as float32 HxWxC in [0, 1] resized to `image_size`."""
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]

    if arr.dtype != np.uint8:
        max_val = float(arr.max()) if arr.size > 0 else 1.0
        scale = 255.0 if max_val <= 255.0 else max_val
        arr_u8 = np.clip((arr.astype(np.float32) / max(scale, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    else:
        arr_u8 = arr

    pil_img = Image.fromarray(arr_u8).resize((image_size, image_size), Image.BILINEAR)
    return np.asarray(pil_img, dtype=np.float32) / 255.0


def _load_tif_mask(path: str, image_size: int) -> np.ndarray:
    """Load a `_mask.tif` slice as binary float32 HxW in {0.0, 1.0}."""
    arr = tifffile.imread(path)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] <= 4 else arr[0]
    binary = (arr > 0).astype(np.uint8) * 255
    pil_msk = Image.fromarray(binary).resize((image_size, image_size), Image.NEAREST)
    return (np.asarray(pil_msk, dtype=np.float32) > 0).astype(np.float32)


def compute_train_zscore_stats(
    train_records: Sequence[SliceRecord],
    image_size: int = 256,
) -> Tuple[List[float], List[float]]:
    """Compute per-channel mean and std using the train split only."""
    if not train_records:
        raise ValueError("train_records cannot be empty when computing normalization statistics.")

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for rec in train_records:
        img = _load_tif_image(rec.image_path, image_size=image_size)
        channel_sum += img.sum(axis=(0, 1))
        channel_sq_sum += (img.astype(np.float64) ** 2).sum(axis=(0, 1))
        pixel_count += img.shape[0] * img.shape[1]

    mean = channel_sum / max(pixel_count, 1)
    var = np.maximum(channel_sq_sum / max(pixel_count, 1) - mean**2, 1e-12)
    std = np.sqrt(var)
    return mean.tolist(), std.tolist()


class MRISegmentationDataset(Dataset):
    """PyTorch Dataset for paired FLAIR MRI slices and binary tumor masks."""

    def __init__(
        self,
        records: Sequence[SliceRecord],
        mean: Sequence[float],
        std: Sequence[float],
        image_size: int = 256,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.image_size = image_size
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _apply_joint_augmentation(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply identical geometric transforms to image & mask, plus intensity jitter to image."""
        if self.rng.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        if self.rng.random() < 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

        angle = self.rng.uniform(-12.0, 12.0)
        scale = self.rng.uniform(0.92, 1.08)
        image = TF.affine(
            image,
            angle=angle,
            translate=[0, 0],
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=TF.InterpolationMode.BILINEAR,
        )
        mask = TF.affine(
            mask,
            angle=angle,
            translate=[0, 0],
            scale=scale,
            shear=[0.0, 0.0],
            interpolation=TF.InterpolationMode.NEAREST,
        )

        # Intensity jitter on MRI image only
        gain = self.rng.uniform(0.9, 1.1)
        bias = self.rng.uniform(-0.05, 0.05)
        image = torch.clamp(image * gain + bias, 0.0, 1.0)
        mask = (mask > 0.5).float()
        return image, mask

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img_np = _load_tif_image(rec.image_path, self.image_size)
        msk_np = _load_tif_mask(rec.mask_path, self.image_size)

        image = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()
        mask = torch.from_numpy(msk_np).unsqueeze(0).contiguous()

        if self.augment:
            image, mask = self._apply_joint_augmentation(image, mask)

        image = (image - self.mean) / (self.std + 1e-6)
        return {
            "image": image,
            "mask": mask,
            "patient_id": rec.patient_id,
            "image_path": rec.image_path,
        }


def create_synthetic_mri_dataset(
    root_dir: Path,
    num_patients: int = 6,
    slices_per_patient: int = 4,
    image_size: int = 64,
    seed: int = 42,
) -> Path:
    """Generate a tiny synthetic LGG-style `.tif` dataset for smoke tests and pytest."""
    rng = np.random.default_rng(seed)
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)

    yy, xx = np.ogrid[:image_size, :image_size]
    for p_idx in range(num_patients):
        folder = root / f"TCGA_SYN_{1000 + p_idx}_20200101"
        folder.mkdir(parents=True, exist_ok=True)
        for s_idx in range(slices_per_patient):
            img = rng.normal(loc=80.0, scale=18.0, size=(image_size, image_size, 3))
            mask = np.zeros((image_size, image_size), dtype=np.uint8)
            if s_idx > 0:  # Keep slice 0 empty to test empty-mask handling
                cy = int(image_size * rng.uniform(0.3, 0.7))
                cx = int(image_size * rng.uniform(0.3, 0.7))
                rad = max(4, image_size // 6)
                blob = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad**2
                mask[blob] = 255
                img[blob] += 95.0

            img_u8 = np.clip(img, 0, 255).astype(np.uint8)
            stem = f"{folder.name}_{s_idx + 1}"
            tifffile.imwrite(folder / f"{stem}.tif", img_u8)
            tifffile.imwrite(folder / f"{stem}_mask.tif", mask)

    return root

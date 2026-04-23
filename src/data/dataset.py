"""
PyTorch Dataset and DataLoader for building footprint extraction.

Each sample is loaded from a preprocessed .npz file produced by
preprocessing.py and returned as a dict of normalised tensors:

    image       : (3, H, W) float32 in [0, 1]
    interior    : (1, H, W) float32 — binary interior mask
    edge        : (1, H, W) float32 — binary edge mask
    frame_field : (4, H, W) float32 — frame field GT

Optional albumentations augmentations are applied consistently across all
arrays on the training split (random flip, rotate, colour jitter, etc.).

# TODO (Gemini CLI): Generate comprehensive docstrings for each method
#                    and add type annotations for the augmentation pipeline.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    _HAS_ALBUMENTATIONS = True
except ImportError:
    _HAS_ALBUMENTATIONS = False


# ── Augmentation pipelines ─────────────────────────────────────────────────────

def build_train_transforms(patch_size: int = 256) -> Optional[object]:
    if not _HAS_ALBUMENTATIONS:
        return None
    return A.Compose(
        [
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
            A.GaussNoise(p=0.2), # Removed deprecated var_limit
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        ],
        additional_targets={
            "interior":    "mask",
            "edge":        "mask",
            "frame_field": "mask",   # Treated as mask to prevent pixel-level color augmentations
        },
    )


def build_val_transforms() -> Optional[object]:
    return None  # No augmentation for validation/test


# ── Dataset ────────────────────────────────────────────────────────────────────

class BuildingDataset(Dataset):
    """
    Dataset for building footprint extraction.

    Args:
        data_dir:   directory containing .npz patch files (e.g. data/processed/train)
        transforms: albumentations Compose pipeline (None = no augmentation)
        cache:      if True, load all .npz files into RAM at init (fast but memory-heavy)

    Returns per __getitem__:
        dict with keys:
            "image"       : (3, H, W) float32  — normalised RGB [0, 1]
            "interior"    : (1, H, W) float32  — interior mask
            "edge"        : (1, H, W) float32  — edge mask
            "frame_field" : (4, H, W) float32  — frame field GT
            "filename"    : str                 — source .npz filename
    """

    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        data_dir: str,
        transforms=None,
        cache: bool = False,
    ):
        self.data_dir   = Path(data_dir)
        self.transforms = transforms
        self.cache      = cache

        self.files: List[Path] = sorted(self.data_dir.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz files found in {data_dir}")

        self._cache: Dict[int, dict] = {}
        if cache:
            for idx in range(len(self.files)):
                self._cache[idx] = self._load_npz(idx)

    def _load_npz(self, idx: int) -> dict:
        data = np.load(str(self.files[idx]))
        return {
            "image":       data["image"].astype(np.float32),      # (H, W, 3)
            "interior":    data["interior"].astype(np.float32),   # (H, W)
            "edge":        data["edge"].astype(np.float32),        # (H, W)
            "frame_field": data["frame_field"].astype(np.float32), # (H, W, 4)
        }

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        raw = self._cache[idx] if self.cache else self._load_npz(idx)

        img         = raw["image"]          # (H, W, 3) uint8-valued float
        interior    = raw["interior"]        # (H, W) float
        edge        = raw["edge"]            # (H, W) float
        frame_field = raw["frame_field"]     # (H, W, 4)

        # Apply spatial augmentations consistently across all arrays
        if self.transforms is not None:
            aug = self.transforms(
                image=img.astype(np.uint8),
                interior=interior,
                edge=edge,
                frame_field=frame_field,
            )
            img         = aug["image"].astype(np.float32)
            interior    = aug["interior"]
            edge        = aug["edge"]
            frame_field = aug["frame_field"]

        # Normalise image to [0, 1] then ImageNet-normalise
        img = img / 255.0
        img = (img - self.MEAN) / self.STD  # (H, W, 3)

        # Convert to tensors (C, H, W)
        image_t      = torch.from_numpy(img.transpose(2, 0, 1))
        interior_t   = torch.from_numpy(interior).unsqueeze(0)
        edge_t       = torch.from_numpy(edge).unsqueeze(0)
        ff_t         = torch.from_numpy(frame_field.transpose(2, 0, 1))

        return {
            "image":       image_t,
            "interior":    interior_t,
            "edge":        edge_t,
            "frame_field": ff_t,
            "filename":    self.files[idx].name,
        }


# ── DataLoader factory ─────────────────────────────────────────────────────────

def build_dataloaders(
    processed_dir: str,
    batch_size: int = 4,
    num_workers: int = 4,
    patch_size: int = 256,
    cache: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders from preprocessed patches.

    Args:
        processed_dir: root directory with train/ val/ test/ sub-directories
        batch_size:    samples per GPU
        num_workers:   DataLoader workers
        patch_size:    used for augmentation transforms
        cache:         load entire dataset into RAM

    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_ds = BuildingDataset(
        os.path.join(processed_dir, "train"),
        transforms=build_train_transforms(patch_size),
        cache=cache,
    )
    val_ds = BuildingDataset(
        os.path.join(processed_dir, "val"),
        transforms=build_val_transforms(),
        cache=cache,
    )
    test_ds = BuildingDataset(
        os.path.join(processed_dir, "test"),
        transforms=build_val_transforms(),
        cache=cache,
    )

    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader

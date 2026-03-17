# dataset.py — PyTorch Dataset for WLASL keypoint sequences
#
# Loads pre-extracted .npy files from data/keypoints/{split}/{gloss}/{video_id}.npy
# Each sample is a tensor of shape (SEQUENCE_LENGTH, NUM_FEATURES) = (30, 258).

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from collections import Counter

from config import KEYPOINTS_DIR, LABEL_MAP_PATH, SEQUENCE_LENGTH, NUM_FEATURES


class WLASLDataset(Dataset):
    """
    Loads pre-extracted MediaPipe keypoint sequences (.npy files) for WLASL.

    Args:
        split   : "train" | "val" | "test"
        augment : whether to apply data augmentation (training only)
    """

    def __init__(self, split: str = "train", augment: bool = False):
        assert split in ("train", "val", "test"), "split must be train | val | test"
        self.split   = split
        self.augment = augment and (split == "train")
        
        # Load label map
        with open(LABEL_MAP_PATH, "r") as f:
            self.label_map = json.load(f)    # {"hello": 0, "thanks": 1, ...}
        self.idx_to_gloss = {v: k for k, v in self.label_map.items()}

        # Collect all (.npy path, label_int) pairs
        self.samples = []
        split_dir = os.path.join(KEYPOINTS_DIR, split)

        for gloss in os.listdir(split_dir):
            gloss_dir = os.path.join(split_dir, gloss)
            if not os.path.isdir(gloss_dir):
                continue
            label = self.label_map.get(gloss)
            if label is None:
                continue
            for fname in os.listdir(gloss_dir):
                if fname.endswith(".npy"):
                    self.samples.append((os.path.join(gloss_dir, fname), label))

        print(f"[Dataset] {split:5s} → {len(self.samples)} samples, "
              f"{len(self.label_map)} classes")

    # ── Core interface ────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        npy_path, label = self.samples[idx]
        sequence = np.load(npy_path).astype(np.float32)   # (30, 258)

        # Safety: fix shape in case of corrupt / short files
        if sequence.shape != (SEQUENCE_LENGTH, NUM_FEATURES):
            sequence = self._fix_shape(sequence)

        if self.augment:
            sequence = self._augment(sequence)

        return torch.tensor(sequence, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _fix_shape(self, seq: np.ndarray) -> np.ndarray:
        """Pad or truncate sequence to (SEQUENCE_LENGTH, NUM_FEATURES)."""
        T = seq.shape[0]
        if T < SEQUENCE_LENGTH:
            pad = np.zeros((SEQUENCE_LENGTH - T, NUM_FEATURES), dtype=np.float32)
            seq = np.vstack([seq, pad])
        else:
            seq = seq[:SEQUENCE_LENGTH]
        return seq

    def _augment(self, seq: np.ndarray) -> np.ndarray:
        """
        Lightweight CPU augmentation for keypoint sequences.
        Applied randomly during training to improve generalisation.
        """
        # 1. Gaussian noise (subtle jitter on coordinates)
        if np.random.rand() < 0.5:
            seq = seq + np.random.normal(0, 0.005, seq.shape).astype(np.float32)

        # 2. Random time shift (roll the sequence by up to 3 frames)
        if np.random.rand() < 0.4:
            shift = np.random.randint(-3, 4)
            seq = np.roll(seq, shift, axis=0)

        # 3. Horizontal flip (mirror x-coordinates for pose and hands)
        if np.random.rand() < 0.5:
            seq = seq.copy()
            # Pose: indices 0,4,8,... are x values (every 4th value starting at 0)
            seq[:, 0::4] = 1.0 - seq[:, 0::4]       # flip pose x
            seq[:, 132::3] = 1.0 - seq[:, 132::3]   # flip hand x values

        return seq

    # ── Class weights for imbalanced datasets ────────────────────────────────

    def get_weighted_sampler(self) -> WeightedRandomSampler:
        """
        Returns a WeightedRandomSampler to handle class imbalance during training.
        Pass this to DataLoader as `sampler=` instead of `shuffle=True`.
        """
        labels = [label for _, label in self.samples]
        counts = Counter(labels)
        weights = [1.0 / counts[label] for label in labels]
        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(weights),
            num_samples=len(weights),
            replacement=True,
        )
        return sampler


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(batch_size: int = 16, num_workers: int = 4):
    """
    Convenience function: returns (train_loader, val_loader, test_loader).

    num_workers=0 is recommended for Windows / VSCode local runs.
    Set to 2–4 on Colab for speed.
    """
    train_ds = WLASLDataset("train", augment=True)
    val_ds   = WLASLDataset("val",   augment=False)
    test_ds  = WLASLDataset("test",  augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_ds.get_weighted_sampler(),   # handles class imbalance
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=4)
    x, y = next(iter(train_loader))
    print(f"Batch shape : {x.shape}")   # (4, 30, 258)
    print(f"Labels      : {y}")

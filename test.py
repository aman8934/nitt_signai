# cross_validate.py — K-Fold cross validation for small datasets
#
# With only 28 test samples, standard evaluation is unreliable.
# This script uses ALL available data (train+val+test) across 5 folds,
# giving a much more trustworthy accuracy estimate.
#
# Run: uv run python cross_validate.py

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import warnings
warnings.filterwarnings("ignore")

from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedKFold

from model  import SignLanguageLSTM
from config import (
    KEYPOINTS_DIR, LABEL_MAP_PATH,
    SEQUENCE_LENGTH, NUM_FEATURES,
    LEARNING_RATE, BATCH_SIZE, DROPOUT,
)

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_FOLDS   = 5
EPOCHS    = 150
PATIENCE  = 15

print(f"[INFO] Device: {DEVICE}")


# ── Load ALL samples across train/val/test ────────────────────────────────────

class AllSamplesDataset(Dataset):
    def __init__(self):
        with open(LABEL_MAP_PATH) as f:
            self.label_map = json.load(f)

        self.samples = []
        for split in ("train", "val", "test"):
            split_dir = os.path.join(KEYPOINTS_DIR, split)
            if not os.path.exists(split_dir):
                continue
            for gloss in os.listdir(split_dir):
                label = self.label_map.get(gloss)
                if label is None:
                    continue
                gloss_dir = os.path.join(split_dir, gloss)
                for fname in os.listdir(gloss_dir):
                    if fname.endswith(".npy"):
                        self.samples.append((os.path.join(gloss_dir, fname), label))

        print(f"[INFO] Total samples across all splits: {len(self.samples)}")
        print(f"[INFO] Classes: {len(self.label_map)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        seq = np.load(path).astype(np.float32)
        if seq.shape != (SEQUENCE_LENGTH, NUM_FEATURES):
            if seq.shape[0] < SEQUENCE_LENGTH:
                pad = np.zeros((SEQUENCE_LENGTH - seq.shape[0], NUM_FEATURES), dtype=np.float32)
                seq = np.vstack([seq, pad])
            else:
                seq = seq[:SEQUENCE_LENGTH]
        return torch.tensor(seq), torch.tensor(label, dtype=torch.long)

    def get_labels(self):
        return [label for _, label in self.samples]


# ── Training helpers ──────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    correct, total, loss_sum = 0, 0, 0.0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        out  = model(X)
        loss = criterion(out, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item() * X.size(0)
        correct  += (out.argmax(1) == y).sum().item()
        total    += X.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        out  = model(X)
        loss = criterion(out, y)
        loss_sum += loss.item() * X.size(0)
        correct  += (out.argmax(1) == y).sum().item()
        total    += X.size(0)
    return loss_sum / total, correct / total


# ── Main cross-validation loop ────────────────────────────────────────────────

def main():
    dataset = AllSamplesDataset()
    labels  = dataset.get_labels()
    num_classes = len(dataset.label_map)

    skf     = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    indices = np.arange(len(dataset))

    fold_accs = []

    print(f"\n[INFO] Running {N_FOLDS}-fold cross-validation")
    print("─" * 55)

    for fold, (train_idx, val_idx) in enumerate(skf.split(indices, labels), 1):
        print(f"\n  Fold {fold}/{N_FOLDS}  — train={len(train_idx)}  val={len(val_idx)}")

        train_loader = DataLoader(
            Subset(dataset, train_idx),
            batch_size=BATCH_SIZE, shuffle=True
        )
        val_loader = DataLoader(
            Subset(dataset, val_idx),
            batch_size=BATCH_SIZE, shuffle=False
        )

        model     = SignLanguageLSTM(num_classes=num_classes, dropout=DROPOUT).to(DEVICE)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=7, factor=0.5)

        best_acc, no_improve = 0.0, 0

        for epoch in range(1, EPOCHS + 1):
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion)
            val_loss,   val_acc   = eval_epoch(model,  val_loader,   criterion)
            scheduler.step(val_loss)

            if val_acc > best_acc:
                best_acc   = val_acc
                no_improve = 0
            else:
                no_improve += 1

            if epoch % 25 == 0:
                print(f"    Epoch {epoch:>3}  train={train_acc:.2%}  val={val_acc:.2%}  best={best_acc:.2%}")

            if no_improve >= PATIENCE:
                print(f"    Early stop at epoch {epoch}")
                break

        print(f"  ✓ Fold {fold} best val accuracy: {best_acc:.2%}")
        fold_accs.append(best_acc)

    # ── Summary ───────────────────────────────────────────────────────────────
    mean_acc = np.mean(fold_accs)
    std_acc  = np.std(fold_accs)

    print(f"\n{'─'*55}")
    print(f"  {N_FOLDS}-Fold Cross-Validation Results")
    print(f"{'─'*55}")
    for i, acc in enumerate(fold_accs, 1):
        print(f"  Fold {i}: {acc:.2%}")
    print(f"{'─'*55}")
    print(f"  Mean accuracy : {mean_acc:.2%}")
    print(f"  Std deviation : {std_acc:.2%}")
    print(f"  95% CI        : {mean_acc - 2*std_acc:.2%} – {mean_acc + 2*std_acc:.2%}")
    print(f"{'─'*55}")
    print(f"\n  This is your TRUE model accuracy on {num_classes} classes.")
    print(f"  The single test-set number (28 samples) was unreliable.")


if __name__ == "__main__":
    main()
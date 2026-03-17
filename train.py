# train.py — Full training pipeline
#
# Features:
#   - Training + validation loop with loss & accuracy tracking
#   - Learning rate scheduler (ReduceLROnPlateau)
#   - Early stopping (stops if val loss doesn't improve for N epochs)
#   - Saves best model checkpoint automatically
#   - Works on CPU (VSCode local) and GPU (Colab)
#
# Run:
#   python train.py
import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.cuda.amp import GradScaler, autocast   # ← add this

from model   import SignLanguageLSTM, count_parameters
from dataset import get_dataloaders
from config  import (
    NUM_CLASSES, BATCH_SIZE, EPOCHS, LEARNING_RATE,
    MODEL_SAVE_PATH, LABEL_MAP_PATH,
)

# ─────────────────────────────────────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")


# ─────────────────────────────────────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()

        with autocast():                    # ← runs in float16 on GPU
            logits = model(X)
            loss   = criterion(logits, y)

        scaler.scale(loss).backward()       # ← scaled gradients
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * X.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y).sum().item()
        total      += X.size(0)

    return total_loss / total, correct / total

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for X, y in loader:
        X, y   = X.to(DEVICE), y.to(DEVICE)
        logits = model(X)
        loss   = criterion(logits, y)

        total_loss += loss.item() * X.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y).sum().item()
        total      += X.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Load label map to confirm num_classes ─────────────────────────────────
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    num_classes = len(label_map)
    print(f"[INFO] Training on {num_classes} classes")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, _ = get_dataloaders(batch_size=BATCH_SIZE, num_workers=0)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = SignLanguageLSTM(num_classes=num_classes).to(DEVICE)
    print(f"[INFO] Model parameters: {count_parameters(model):,}")

    # ── Loss, Optimizer, Scheduler ────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # label smoothing helps generalisation
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scaler = GradScaler() 
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )

    # ── Training state ────────────────────────────────────────────────────────
    best_val_loss   = float("inf")
    early_stop_patience = 20
    epochs_no_improve   = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print("\n" + "─" * 65)
    print(f"{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>10}  {'Val Loss':>10}  {'Val Acc':>10}")
    print("─" * 65)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion)
        scheduler.step(val_loss)

        elapsed = time.time() - t0
        print(f"{epoch:>6}  {train_loss:>10.4f}  {train_acc:>9.2%}  "
              f"{val_loss:>10.4f}  {val_acc:>9.2%}   ({elapsed:.1f}s)")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # ── Checkpoint ────────────────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "optimizer":   optimizer.state_dict(),
                "val_loss":    val_loss,
                "val_acc":     val_acc,
                "num_classes": num_classes,
            }, MODEL_SAVE_PATH)
            print(f"         ↳ ✅ Best model saved (val_loss={val_loss:.4f})")
        else:
            epochs_no_improve += 1

        # ── Early stopping ────────────────────────────────────────────────────
        if epochs_no_improve >= early_stop_patience:
            print(f"\n[EARLY STOP] No improvement for {early_stop_patience} epochs. Stopping.")
            break

    print("─" * 65)
    print(f"\n[DONE] Training complete. Best val loss: {best_val_loss:.4f}")
    print(f"       Model saved to: {MODEL_SAVE_PATH}")

    # ── Save training history as JSON (for plotting later) ────────────────────
    history_path = os.path.join(os.path.dirname(MODEL_SAVE_PATH), "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"       History saved to: {history_path}")


if __name__ == "__main__":
    main()

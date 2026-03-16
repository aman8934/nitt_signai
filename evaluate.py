# evaluate.py — Evaluation script
#
# Loads the best saved model and evaluates on the test set.
# Prints top-1 and top-5 accuracy, and optionally saves a confusion matrix.
#
# Run:
#   python evaluate.py

import json
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from model   import SignLanguageLSTM
from dataset import get_dataloaders
from config  import MODEL_SAVE_PATH, LABEL_MAP_PATH, BATCH_SIZE, NUM_FEATURES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def top_k_accuracy(outputs: torch.Tensor, targets: torch.Tensor, k: int = 5) -> float:
    """Computes top-k accuracy."""
    _, top_k = outputs.topk(k, dim=1, largest=True, sorted=True)
    correct  = top_k.eq(targets.view(-1, 1).expand_as(top_k))
    return correct.any(dim=1).float().mean().item()


@torch.no_grad()
def run_evaluation(model, loader, idx_to_gloss):
    model.eval()
    all_preds, all_targets, all_probs = [], [], []

    for X, y in loader:
        X = X.to(DEVICE)
        logits = model(X)
        probs  = torch.softmax(logits, dim=1)

        all_probs.append(probs.cpu())
        all_preds.append(logits.argmax(dim=1).cpu())
        all_targets.append(y.cpu())

    all_probs   = torch.cat(all_probs,   dim=0)
    all_preds   = torch.cat(all_preds,   dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    top1 = (all_preds == all_targets).float().mean().item()
    top5 = top_k_accuracy(all_probs, all_targets, k=min(5, all_probs.shape[1]))

    return all_preds, all_targets, top1, top5


# ─────────────────────────────────────────────────────────────────────────────
# Confusion matrix (only for ≤ 30 classes to stay readable)
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(preds, targets, idx_to_gloss, max_classes=30):
    n = len(idx_to_gloss)
    if n > max_classes:
        print(f"[INFO] Skipping confusion matrix plot ({n} classes > {max_classes})")
        return

    labels   = [idx_to_gloss[i] for i in range(n)]
    cm       = confusion_matrix(targets.numpy(), preds.numpy(), labels=list(range(n)))
    cm_norm  = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    plt.figure(figsize=(max(10, n // 2), max(8, n // 2)))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Normalised)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("[INFO] Confusion matrix saved → confusion_matrix.png")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Load label map ────────────────────────────────────────────────────────
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    idx_to_gloss = {v: k for k, v in label_map.items()}
    num_classes  = len(label_map)

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"[INFO] Loading checkpoint: {MODEL_SAVE_PATH}")
    checkpoint = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)

    model = SignLanguageLSTM(num_classes=num_classes).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    print(f"       Checkpoint from epoch {checkpoint['epoch']}  "
          f"(val_acc={checkpoint['val_acc']:.2%})")

    # ── Data ──────────────────────────────────────────────────────────────────
    _, _, test_loader = get_dataloaders(batch_size=BATCH_SIZE, num_workers=0)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    preds, targets, top1, top5 = run_evaluation(model, test_loader, idx_to_gloss)

    print(f"\n{'─'*40}")
    print(f"  Top-1 Accuracy: {top1:.2%}")
    print(f"  Top-5 Accuracy: {top5:.2%}")
    print(f"{'─'*40}\n")

    # Per-class report (only if classes are few enough to be readable)
    if num_classes <= 50:
        target_names = [idx_to_gloss[i] for i in range(num_classes)]
        print(classification_report(
            targets.numpy(), preds.numpy(),
            target_names=target_names, zero_division=0
        ))

    # Confusion matrix
    plot_confusion_matrix(preds, targets, idx_to_gloss)


if __name__ == "__main__":
    main()

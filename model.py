# model.py — PyTorch LSTM model for WLASL sign language recognition
#
# Architecture: Stacked Bidirectional LSTM → Fully Connected head
#
#   Input  : (batch, 30, 258)   ← 30 frames × 258 keypoint features
#   LSTM 1 : 258  → 64  (bidirectional → 128 out)
#   LSTM 2 : 128  → 128 (bidirectional → 256 out)
#   LSTM 3 : 256  → 64
#   FC Head: 64 → 64 → 32 → num_classes
#
# Why bidirectional?
#   Signs unfold over time. A bidirectional LSTM can look at the gesture
#   both forward and backward, capturing context that a one-directional
#   LSTM might miss (e.g., the hand returning to rest after a sign).

import torch
import torch.nn as nn
from config import (
    SEQUENCE_LENGTH, NUM_FEATURES, NUM_CLASSES,
    LSTM_HIDDEN_1, LSTM_HIDDEN_2, LSTM_HIDDEN_3,
    FC_HIDDEN_1, FC_HIDDEN_2, DROPOUT,
)


class SignLanguageLSTM(nn.Module):
    """
    Stacked Bidirectional LSTM for word-level ASL recognition.

    Args:
        num_classes  : number of output classes (glosses)
        input_size   : feature dimension per frame (default 258)
        dropout      : dropout rate applied between FC layers
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        input_size: int  = NUM_FEATURES,
        dropout: float   = DROPOUT,
    ):
        super().__init__()
        self.num_classes = num_classes

        # ── LSTM layers ───────────────────────────────────────────────────────
        # bidirectional=True → output is 2× hidden_size
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=LSTM_HIDDEN_1,
            batch_first=True,
            bidirectional=True,
        )
        self.lstm2 = nn.LSTM(
            input_size=LSTM_HIDDEN_1 * 2,    # ×2 because bidirectional
            hidden_size=LSTM_HIDDEN_2,
            batch_first=True,
            bidirectional=True,
        )
        self.lstm3 = nn.LSTM(
            input_size=LSTM_HIDDEN_2 * 2,
            hidden_size=LSTM_HIDDEN_3,
            batch_first=True,
            bidirectional=False,             # Last layer unidirectional for efficiency
        )

        # ── Fully Connected head ──────────────────────────────────────────────
        self.dropout = nn.Dropout(dropout)
        self.fc1     = nn.Linear(LSTM_HIDDEN_3, FC_HIDDEN_1)
        self.fc2     = nn.Linear(FC_HIDDEN_1,   FC_HIDDEN_2)
        self.fc3     = nn.Linear(FC_HIDDEN_2,   num_classes)

        self.relu    = nn.ReLU()
        self.bn1     = nn.BatchNorm1d(FC_HIDDEN_1)
        self.bn2     = nn.BatchNorm1d(FC_HIDDEN_2)

        # Weight initialisation
        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.fill_(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (batch_size, sequence_length, num_features)
        Returns:
            logits : (batch_size, num_classes)
        """
        # LSTM stack
        x, _ = self.lstm1(x)     # (B, 30, 128)
        x, _ = self.lstm2(x)     # (B, 30, 256)
        x, _ = self.lstm3(x)     # (B, 30, 64)

        # Take only the LAST time step output
        x = x[:, -1, :]          # (B, 64)

        # FC head with BN and Dropout
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.fc3(x)           # (B, num_classes)  — raw logits

        return x


# ─────────────────────────────────────────────────────────────────────────────
# Utility: count trainable parameters
# ─────────────────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = SignLanguageLSTM(num_classes=100)
    print(model)
    print(f"\nTrainable parameters: {count_parameters(model):,}")

    dummy = torch.randn(4, SEQUENCE_LENGTH, NUM_FEATURES)
    out   = model(dummy)
    print(f"Input  shape: {dummy.shape}")
    print(f"Output shape: {out.shape}")   # (4, 100)

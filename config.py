# config.py — Central configuration for the entire pipeline
# Modify this file to change paths, hyperparameters, and dataset settings.

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
RAW_VIDEO_DIR   = os.path.join(DATA_DIR, "raw")          # .mp4 files go here
KEYPOINTS_DIR   = os.path.join(DATA_DIR, "keypoints")    # extracted .npy files saved here
JSON_PATH       = os.path.join(DATA_DIR, "WLASL_v0.3.json")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "model_weights.pth")
LABEL_MAP_PATH  = os.path.join(BASE_DIR, "label_map.json")

# ─── Dataset ──────────────────────────────────────────────────────────────────
# Choose dataset subset: 100, 300, 1000, or 2000
# For CPU / VSCode local testing → use 100
# For Colab training            → use 300 or 1000
NUM_CLASSES         = 100         # WLASL100
MAX_VIDEOS_PER_CLASS = None         # Cap videos per class (set None to use all)
SEQUENCE_LENGTH     = 20         # frames per sample
NUM_FEATURES        = 258         # 33*4 (pose) + 21*3 (left hand) + 21*3 (right hand)

# ─── Training ─────────────────────────────────────────────────────────────────
BATCH_SIZE    = 16
EPOCHS        = 300
LEARNING_RATE = 3e-4
TRAIN_SPLIT   = 0.8   # 80% train, 10% val, 10% test  (if using file splits from JSON)

# ─── Model ────────────────────────────────────────────────────────────────────
LSTM_HIDDEN_1 = 128   # was 64
LSTM_HIDDEN_2 = 256   # was 128
LSTM_HIDDEN_3 = 128   # was 64
FC_HIDDEN_1   = 128   # was 64
FC_HIDDEN_2   = 64    # was 32
DROPOUT       = 0.6

# ─── Inference ────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.75   # Only display prediction above this confidence
MEDIAPIPE_DETECTION_CONFIDENCE  = 0.5
MEDIAPIPE_TRACKING_CONFIDENCE   = 0.5
NUM_WORKERS   = 4 
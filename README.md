# WLASL Real-Time Sign Language Recognition
## End-to-End Pipeline · PyTorch + MediaPipe

---

## 🗂️ Project Structure

```
wlasl_pipeline/
├── config.py          ← All settings in one place (paths, hyperparams)
├── keypoints.py       ← MediaPipe feature extraction utility
├── preprocess.py      ← Step 1: Extract keypoints from WLASL videos → .npy
├── dataset.py         ← Step 2: PyTorch Dataset + DataLoaders
├── model.py           ← Step 3: Bidirectional LSTM architecture
├── train.py           ← Step 4: Training loop (early stopping, checkpointing)
├── evaluate.py        ← Step 5: Test set evaluation (top-1, top-5, confusion matrix)
├── app.py             ← Step 6: Real-time webcam inference
├── requirements.txt
└── data/
    ├── WLASL_v0.3.json     ← Download from Kaggle
    ├── raw/                ← WLASL .mp4 video files
    └── keypoints/          ← Auto-created by preprocess.py
        ├── train/<gloss>/
        ├── val/<gloss>/
        └── test/<gloss>/
```

---

## 🧠 Architecture Overview

```
Webcam Frame
     ↓
MediaPipe Holistic
     ↓  (33 pose × 4) + (21 lh × 3) + (21 rh × 3) = 258 features / frame
Rolling 30-frame Buffer  →  (30 × 258) tensor
     ↓
Bidirectional LSTM Layer 1  →  (30 × 128)
     ↓
Bidirectional LSTM Layer 2  →  (30 × 256)
     ↓
Unidirectional LSTM Layer 3 →  (30 × 64)
     ↓  [take last time step]
FC → BN → ReLU → Dropout
FC → BN → ReLU → Dropout
FC → num_classes
     ↓
Softmax → Predicted Word
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download data
- Get **WLASL_v0.3.json** and the **video .mp4 files** from:
  https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed
- Place `WLASL_v0.3.json` in `data/`
- Place all `.mp4` files in `data/raw/`

### 3. Configure (optional)
Edit `config.py` to change:
- `NUM_CLASSES` — use `100` for local CPU testing, `300` or `1000` for Colab
- `MAX_VIDEOS_PER_CLASS` — reduce this for faster local testing (e.g. `5`)
- `SEQUENCE_LENGTH` — default 30 frames (~1 second)

### 4. Preprocess (extract keypoints)
```bash
python preprocess.py
```
This reads every video in `data/raw/`, runs MediaPipe, and saves `.npy` files
into `data/keypoints/{train,val,test}/{gloss}/`.

### 5. Train
```bash
python train.py
```
- Trains with early stopping and learning rate scheduling
- Saves best model to `model_weights.pth`
- Training history saved to `training_history.json`

### 6. Evaluate
```bash
python evaluate.py
```
Prints top-1 and top-5 accuracy on the test set. Saves confusion matrix image.

### 7. Run real-time inference
```bash
python app.py
```
- Opens your webcam
- Start signing — wait for the 30-frame buffer to fill (progress bar at bottom)
- Press **Q** to quit, **C** to clear the buffer

---

## 💡 Tips

| Situation | Recommendation |
|---|---|
| Local CPU / VSCode | `NUM_CLASSES=100`, `MAX_VIDEOS_PER_CLASS=5` |
| Google Colab (GPU) | `NUM_CLASSES=300` or `1000`, `MAX_VIDEOS_PER_CLASS=None` |
| Low accuracy | Increase `EPOCHS`, reduce `LEARNING_RATE`, add more data |
| Flickering predictions | Increase `PredictionSmoother(window=...)` in `app.py` |
| Slow inference | Reduce `SEQUENCE_LENGTH` to 20 or use LSTM with fewer layers |

---

## 🔗 References
- [WLASL Dataset (Kaggle)](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed)
- [MediaPipe Holistic](https://google.github.io/mediapipe/solutions/holistic.html)
- [Original WLASL Paper](https://arxiv.org/abs/1910.11006)
- [Your existing repo](https://github.com/Vivekananda-nitt27/End_to_end_sign_language_project)

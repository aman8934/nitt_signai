# End-to-End Sign Language Recognition
## WLASL · YOLOv5 + Grok LLM · Real-Time ASL to Natural Language

---

## 🗂️ Project Structure

```
wlasl_pipeline/
├── config.py              ← All settings (paths, hyperparams, num_classes)
├── keypoints.py           ← MediaPipe feature extraction utility
├── preprocess.py          ← Step 1: Extract frames + keypoints from WLASL videos
├── dataset.py             ← Step 2: PyTorch Dataset + DataLoaders
├── model.py               ← Step 3: Bidirectional LSTM architecture
├── simple_video_model.py  ← Step 3 (alt): CNN ResNet18 + frame averaging
├── train.py               ← Step 4: Training loop (early stopping, checkpointing)
├── evaluate.py            ← Step 5: Test set evaluation (top-1, top-5, confusion matrix)
├── cross_validate.py      ← Step 5 (alt): 5-fold cross-validation for small datasets
├── app.py                 ← Step 6: Real-time webcam inference
├── test_video.py          ← Step 6 (alt): Test on a single uploaded video file
├── add_custom_videos.py   ← Register your own recorded videos into the pipeline
├── record_custom.py       ← Record custom sign videos via webcam
├── check_data.py          ← Diagnostic: samples per class
├── inspect_dataset.py     ← Diagnostic: dataset structure and availability
├── requirements.txt
└── data/
    ├── WLASL_v0.3.json        ← Full metadata (gloss + video instances)
    ├── nslt_100.json          ← WLASL100 split (train/val/test video IDs)
    ├── nslt_300.json          ← WLASL300 split
    ├── nslt_1000.json         ← WLASL1000 split
    ├── wlasl_class_list.txt   ← Official class index → gloss mapping
    ├── missing.txt            ← Known unavailable video IDs (skip instantly)
    ├── custom_videos.json     ← Auto-created when you add your own videos
    ├── raw/                   ← WLASL .mp4 video files + custom videos
    ├── custom/                ← Drop your own recorded videos here
    └── keypoints/             ← Auto-created by preprocess.py
        ├── train/<gloss>/
        ├── val/<gloss>/
        └── test/<gloss>/
```

---

## 🧠 Architecture Overview

### Full Pipeline: Video → Sign Detection → Natural Language

```
WLASL Video (.mp4)
     ↓
Extract 30 frames per video
(sampled between action[1]=start_frame and action[2]=end_frame)
     ↓
Each frame annotated with bounding box + ASL class label (YOLO format)
     ↓
┌─────────────────────────────────────────────────────┐
│                  YOLOv5 (Training)                  │
│  Transfer learning on 30+ ASL gesture classes       │
│  Confidence threshold: 0.005  │  IoU threshold: 0.45│
└─────────────────────────────────────────────────────┘
     ↓
At inference: live video → extract frames
     ↓
YOLOv5 → predicted sign label + confidence + bounding box (per frame)
     ↓
Accumulate predicted words across frames
     ↓
┌─────────────────────────────────────────────────────┐
│                   Grok LLM API                      │
│  Word sequence → semantically meaningful sentence   │
│  e.g. "help" "me" "drink" → "Please give me water" │
└─────────────────────────────────────────────────────┘
     ↓
Natural language output displayed to user in real-time
```

---

### Alternative: MediaPipe + BiLSTM Pipeline

```
WLASL Video (.mp4)
     ↓
Sample 30 frames (start_frame → end_frame from nslt JSON)
     ↓
MediaPipe Holistic (per frame)
(33 pose × 4) + (21 lh × 3) + (21 rh × 3) = 258 features/frame
     ↓
(30 × 258) tensor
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
- Download from Kaggle: https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed
- Place in `data/`:
  - `WLASL_v0.3.json`
  - `nslt_100.json`, `nslt_300.json`, `nslt_1000.json`
  - `wlasl_class_list.txt`
  - `missing.txt`
- Place all `.mp4` files in `data/raw/`

### 3. Configure
Edit `config.py`:
- `NUM_CLASSES` — `20` for quick test, `100` for full WLASL100
- `SEQUENCE_LENGTH` — default 20 frames
- `BATCH_SIZE` — `16` for 4GB GPU, `32` for 6GB+

### 4. Preprocess
```bash
python preprocess.py
```
Reads `nslt_100.json`, skips known missing videos via `missing.txt`,
extracts keypoints only from the sign segment (start/end frame),
saves `(20, 258)` `.npy` files into `data/keypoints/`.

### 5. Train
```bash
python train.py
```
- Focal loss + weighted sampling + early stopping
- Saves best model to `model_weights.pth`
- History saved to `training_history.json`

### 6. Evaluate
```bash
python evaluate.py          # standard test set evaluation
python cross_validate.py    # 5-fold CV (more reliable for small datasets)
```

### 7. Test on your own video
```bash
python test_video.py --video path/to/your_sign.mp4 --top 5
```

### 8. Real-time webcam inference
```bash
python app.py
```
- Press **Q** to quit, **C** to clear buffer

### 9. Add your own recorded videos
```bash
# Drop videos into data/custom/, then:
python add_custom_videos.py
python preprocess.py
python train.py
```

---

## 📊 Results

| Setting | Accuracy |
|---|---|
| 20 classes, 5-fold CV | 33.69% mean (±2.35%) |
| Random baseline (20 classes) | 5.00% |
| Improvement over random | 6.7× |
| Top-5 accuracy (20 classes) | 53.57% |

> Note: Low accuracy is primarily due to dataset size (~10 samples/class).
> Adding custom recorded videos significantly improves performance.

---

## 💡 Tips

| Situation | Recommendation |
|---|---|
| Local CPU / VSCode | `NUM_CLASSES=20`, `SEQUENCE_LENGTH=20` |
| GPU (4GB VRAM) | `BATCH_SIZE=32`, `NUM_CLASSES=100` |
| GPU (6GB+ VRAM) | `BATCH_SIZE=64`, `NUM_CLASSES=300` |
| Low accuracy | Add custom videos via `add_custom_videos.py` |
| Flickering predictions | Increase `PredictionSmoother(window=...)` in `app.py` |
| Slow inference | Reduce `SEQUENCE_LENGTH` to 15 |

---

## 🔗 References
- [WLASL Dataset (Kaggle)](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed)
- [Original WLASL Paper](https://arxiv.org/abs/1910.11006)
- [MediaPipe Holistic](https://google.github.io/mediapipe/solutions/holistic.html)
- [YOLOv5](https://github.com/ultralytics/yolov5)
- [Grok API](https://console.groq.com/)
- [Image-based ASL repo](https://github.com/Vivekananda-nitt27/End_to_end_sign_language_project)

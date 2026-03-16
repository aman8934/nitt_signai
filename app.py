# app.py — Real-time Sign Language Recognition (Webcam)
#
# How it works:
#   - Opens webcam via OpenCV
#   - Extracts MediaPipe keypoints for every frame
#   - Maintains a rolling 30-frame buffer
#   - Runs LSTM inference on the buffer every frame
#   - Displays the predicted word + confidence on screen
#
# Controls:
#   Q   → quit
#   C   → clear the frame buffer (reset prediction)
#
# Run:
#   python app.py

import cv2
import torch
import numpy as np
import mediapipe as mp
import json
import collections

from model     import SignLanguageLSTM
from keypoints import extract_keypoints, draw_landmarks, process_frame
from config    import (
    MODEL_SAVE_PATH, LABEL_MAP_PATH,
    SEQUENCE_LENGTH, NUM_FEATURES,
    CONFIDENCE_THRESHOLD,
    MEDIAPIPE_DETECTION_CONFIDENCE, MEDIAPIPE_TRACKING_CONFIDENCE,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mp_holistic = mp.solutions.holistic


# ─────────────────────────────────────────────────────────────────────────────
# Load model
# ─────────────────────────────────────────────────────────────────────────────

def load_model(label_map: dict) -> SignLanguageLSTM:
    num_classes = len(label_map)
    model       = SignLanguageLSTM(num_classes=num_classes).to(DEVICE)
    checkpoint  = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"[INFO] Model loaded ({num_classes} classes, epoch {checkpoint['epoch']})")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Prediction smoothing
# ─────────────────────────────────────────────────────────────────────────────

class PredictionSmoother:
    """
    Majority-vote smoother over the last N predictions.
    Prevents the displayed word from flickering every frame.
    """
    def __init__(self, window: int = 5):
        self.window  = window
        self.history = collections.deque(maxlen=window)

    def update(self, pred: str) -> str:
        self.history.append(pred)
        return collections.Counter(self.history).most_common(1)[0][0]

    def clear(self):
        self.history.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def draw_ui(image: np.ndarray, current_word: str, confidence: float,
            buffer_len: int, sequence_len: int) -> np.ndarray:
    h, w = image.shape[:2]

    # ── Progress bar (shows how full the 30-frame buffer is) ─────────────────
    bar_w = int(w * (buffer_len / sequence_len))
    cv2.rectangle(image, (0, h - 15), (w, h), (50, 50, 50), -1)
    cv2.rectangle(image, (0, h - 15), (bar_w, h), (0, 200, 100), -1)
    cv2.putText(image, f"Buffer: {buffer_len}/{sequence_len}",
                (5, h - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # ── Prediction box ────────────────────────────────────────────────────────
    cv2.rectangle(image, (0, 0), (w, 70), (30, 30, 30), -1)
    if current_word:
        color = (0, 255, 120) if confidence > CONFIDENCE_THRESHOLD else (0, 165, 255)
        cv2.putText(image, current_word.upper(),
                    (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 3, cv2.LINE_AA)
        cv2.putText(image, f"{confidence:.0%}",
                    (w - 90, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
    else:
        cv2.putText(image, "Collecting frames …",
                    (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 150, 150), 2)

    # ── Controls hint ─────────────────────────────────────────────────────────
    cv2.putText(image, "Q: quit   C: clear buffer",
                (5, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    return image


# ─────────────────────────────────────────────────────────────────────────────
# Main inference loop
# ─────────────────────────────────────────────────────────────────────────────

def run():
    # ── Label map ─────────────────────────────────────────────────────────────
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    idx_to_gloss = {v: k for k, v in label_map.items()}

    # ── Model ─────────────────────────────────────────────────────────────────
    model   = load_model(label_map)
    smoother = PredictionSmoother(window=5)

    # ── State ─────────────────────────────────────────────────────────────────
    sequence     = collections.deque(maxlen=SEQUENCE_LENGTH)
    current_word = ""
    confidence   = 0.0

    # ── Webcam ────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Try changing VideoCapture index (0→1).")
        return

    print("[INFO] Webcam open. Press Q to quit, C to clear buffer.")

    with mp_holistic.Holistic(
        min_detection_confidence=MEDIAPIPE_DETECTION_CONFIDENCE,
        min_tracking_confidence=MEDIAPIPE_TRACKING_CONFIDENCE,
    ) as holistic:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)   # Mirror for natural feel

            # ── MediaPipe ─────────────────────────────────────────────────────
            frame, results = process_frame(frame, holistic)
            frame = draw_landmarks(frame, results)

            # ── Keypoint extraction ───────────────────────────────────────────
            kp = extract_keypoints(results)   # (258,)
            sequence.append(kp)

            # ── Inference (only when buffer is full) ──────────────────────────
            if len(sequence) == SEQUENCE_LENGTH:
                seq_array = np.array(sequence, dtype=np.float32)           # (30, 258)
                tensor    = torch.tensor(seq_array).unsqueeze(0).to(DEVICE)  # (1, 30, 258)

                with torch.no_grad():
                    logits = model(tensor)
                    probs  = torch.softmax(logits, dim=1)
                    conf, pred_idx = probs.max(dim=1)

                confidence   = conf.item()
                raw_word     = idx_to_gloss[pred_idx.item()]
                current_word = smoother.update(raw_word) if confidence > CONFIDENCE_THRESHOLD else ""

            # ── Draw UI ───────────────────────────────────────────────────────
            frame = draw_ui(frame, current_word, confidence,
                            len(sequence), SEQUENCE_LENGTH)

            cv2.imshow("ASL Recognition — Real-Time", frame)

            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                sequence.clear()
                smoother.clear()
                current_word = ""
                confidence   = 0.0
                print("[INFO] Buffer cleared.")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    run()

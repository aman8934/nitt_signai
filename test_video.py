# test_video.py — Test the model on your own video file
#
# Usage:
#   uv run python test_video.py --video path/to/your_video.mp4
#   uv run python test_video.py --video path/to/your_video.mp4 --top 5
#
# The script will:
#   1. Open your video
#   2. Extract keypoints using MediaPipe (full video, no frame range needed)
#   3. Run LSTM inference
#   4. Show top-K predicted words with confidence scores
#   5. Save an annotated output video  →  output_prediction.mp4

import argparse
import json
import os
import cv2
import torch
import numpy as np
import mediapipe as mp

from model     import SignLanguageLSTM
from keypoints import extract_keypoints, draw_landmarks, process_frame
from config    import (
    MODEL_SAVE_PATH, LABEL_MAP_PATH,
    SEQUENCE_LENGTH, NUM_FEATURES,
    MEDIAPIPE_DETECTION_CONFIDENCE, MEDIAPIPE_TRACKING_CONFIDENCE,
)

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mp_holistic = mp.solutions.holistic


def load_model(label_map):
    model = SignLanguageLSTM(num_classes=len(label_map)).to(DEVICE)
    ckpt  = torch.load(MODEL_SAVE_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[INFO] Model loaded — epoch {ckpt['epoch']}, val_acc={ckpt['val_acc']:.2%}")
    return model


def sample_frames_from_video(video_path, n):
    """Uniformly sample n frames from the full video."""
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    if total <= 0:
        cap.release()
        return [], fps
    indices = np.linspace(0, total - 1, n, dtype=int)
    frames  = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
    cap.release()
    return frames, fps


def predict_from_video(video_path, model, label_map, top_k=5):
    """
    Main prediction function.
    Returns list of (gloss, confidence) sorted by confidence descending.
    """
    idx_to_gloss = {v: k for k, v in label_map.items()}

    print(f"[INFO] Processing: {video_path}")
    frames, fps = sample_frames_from_video(video_path, SEQUENCE_LENGTH)

    if len(frames) == 0:
        print("[ERROR] Could not read any frames from video.")
        return []

    print(f"[INFO] Sampled {len(frames)} frames (video fps={fps:.1f})")

    # Extract keypoints
    sequence = []
    with mp_holistic.Holistic(
        static_image_mode=True,  # static=True for offline video (more accurate)
        min_detection_confidence=MEDIAPIPE_DETECTION_CONFIDENCE,
        min_tracking_confidence=MEDIAPIPE_TRACKING_CONFIDENCE,
    ) as holistic:
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            sequence.append(extract_keypoints(results))

    # Pad if needed
    while len(sequence) < SEQUENCE_LENGTH:
        sequence.append(np.zeros(NUM_FEATURES, dtype=np.float32))

    # Inference
    tensor = torch.tensor(
        np.array(sequence, dtype=np.float32)
    ).unsqueeze(0).to(DEVICE)  # (1, SEQUENCE_LENGTH, NUM_FEATURES)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]

    # Top-K results
    top_k    = min(top_k, len(label_map))
    vals, idxs = probs.topk(top_k)
    results  = [(idx_to_gloss[i.item()], v.item()) for i, v in zip(idxs, vals)]

    return results


def save_annotated_video(video_path, predictions, output_path="output_prediction.mp4"):
    """Save a copy of the video with prediction overlaid as text."""
    cap     = cv2.VideoCapture(video_path)
    fps     = cap.get(cv2.CAP_PROP_FPS) or 25
    width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
    out     = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    top_word, top_conf = predictions[0]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Dark overlay bar at top
        cv2.rectangle(frame, (0, 0), (width, 70), (30, 30, 30), -1)

        # Prediction text
        color = (0, 255, 120) if top_conf > 0.5 else (0, 165, 255)
        cv2.putText(frame, top_word.upper(),
                    (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3, cv2.LINE_AA)
        cv2.putText(frame, f"{top_conf:.0%}",
                    (width - 100, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

        # Runner-up predictions (smaller, bottom)
        for i, (word, conf) in enumerate(predictions[1:4], 1):
            cv2.putText(frame, f"{i+1}. {word} ({conf:.0%})",
                        (15, height - 60 + (i-1)*20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        out.write(frame)

    cap.release()
    out.release()
    print(f"[INFO] Annotated video saved → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Test sign language model on a video")
    parser.add_argument("--video", required=True, help="Path to input .mp4 video")
    parser.add_argument("--top",   type=int, default=5, help="Show top-K predictions")
    parser.add_argument("--save",  action="store_true", help="Save annotated output video")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"[ERROR] Video not found: {args.video}")
        return

    # Load label map and model
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)

    model = load_model(label_map)

    # Run prediction
    predictions = predict_from_video(args.video, model, label_map, top_k=args.top)

    if not predictions:
        return

    # Print results
    print(f"\n{'─'*40}")
    print(f"  Predictions for: {os.path.basename(args.video)}")
    print(f"{'─'*40}")
    for rank, (word, conf) in enumerate(predictions, 1):
        bar = "█" * int(conf * 20)
        print(f"  #{rank}  {word:<20} {conf:>6.1%}  {bar}")
    print(f"{'─'*40}\n")

    # Optionally save annotated video
    if args.save:
        save_annotated_video(args.video, predictions)


if __name__ == "__main__":
    main()
# preprocess.py — Data preprocessing pipeline
#
# What this script does:
#   1. Reads WLASL_v0.3.json to get the list of glosses (words) and video metadata.
#   2. Filters to the top-N classes defined in config.NUM_CLASSES.
#   3. For each video, opens the .mp4, uniformly samples SEQUENCE_LENGTH frames,
#      runs MediaPipe to extract keypoints, and saves a (30, 258) .npy file.
#   4. Writes a label_map.json  →  { "hello": 0, "thanks": 1, ... }
#
# Run from project root:
#   python preprocess.py
#
# Expected folder layout before running:
#   data/
#     WLASL_v0.3.json
#     raw/
#       <video_id>.mp4   ← the WLASL mp4 files
#
# Output:
#   data/keypoints/
#     train/<gloss>/<video_id>.npy
#     val/<gloss>/<video_id>.npy
#     test/<gloss>/<video_id>.npy
#   label_map.json

import os
import json
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

from config import (
    JSON_PATH, RAW_VIDEO_DIR, KEYPOINTS_DIR,
    LABEL_MAP_PATH, NUM_CLASSES, MAX_VIDEOS_PER_CLASS,
    SEQUENCE_LENGTH, NUM_FEATURES,
    MEDIAPIPE_DETECTION_CONFIDENCE, MEDIAPIPE_TRACKING_CONFIDENCE,
)
from keypoints import extract_keypoints

mp_holistic = mp.solutions.holistic


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def sample_frames(cap: cv2.VideoCapture, n: int) -> list:
    """
    Reads `n` frames uniformly distributed across the full video duration.
    Returns a list of BGR numpy arrays.
    """
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        return []

    indices = np.linspace(0, total_frames - 1, n, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
        else:
            # Append a blank frame on read failure (keeps array length fixed)
            frames.append(np.zeros((480, 640, 3), dtype=np.uint8))
    return frames


def extract_sequence_from_video(video_path: str, holistic) -> np.ndarray | None:
    """
    Opens a video, samples SEQUENCE_LENGTH frames, extracts MediaPipe keypoints,
    and returns a numpy array of shape (SEQUENCE_LENGTH, NUM_FEATURES).

    Returns None if the video cannot be opened.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    frames = sample_frames(cap, SEQUENCE_LENGTH)
    cap.release()

    if len(frames) == 0:
        return None

    sequence = []
    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = holistic.process(rgb)
        kp = extract_keypoints(results)
        sequence.append(kp)

    # Pad with zeros if fewer frames were actually read
    while len(sequence) < SEQUENCE_LENGTH:
        sequence.append(np.zeros(NUM_FEATURES, dtype=np.float32))

    return np.array(sequence, dtype=np.float32)   # (30, 258)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Load JSON ─────────────────────────────────────────────────────────────
    print(f"[INFO] Loading {JSON_PATH} …")
    with open(JSON_PATH, "r") as f:
        wlasl_data = json.load(f)   # list of dicts: [{"gloss": ..., "instances": [...]}, ...]

    # Sort by gloss name and take top-N classes
    wlasl_data = sorted(wlasl_data, key=lambda x: x["gloss"])[:NUM_CLASSES]
    glosses = [entry["gloss"] for entry in wlasl_data]

    # ── Build label map  gloss → int ─────────────────────────────────────────
    label_map = {gloss: idx for idx, gloss in enumerate(glosses)}
    with open(LABEL_MAP_PATH, "w") as f:
        json.dump(label_map, f, indent=2)
    print(f"[INFO] Label map saved → {LABEL_MAP_PATH}")
    print(f"[INFO] Classes: {glosses[:5]} … ({len(glosses)} total)")

    # ── Create output directories ──────────────────────────────────────────────
    for split in ("train", "val", "test"):
        for gloss in glosses:
            os.makedirs(os.path.join(KEYPOINTS_DIR, split, gloss), exist_ok=True)

    # ── Process videos ────────────────────────────────────────────────────────
    total_saved = {"train": 0, "val": 0, "test": 0}
    total_skipped = 0

    with mp_holistic.Holistic(
        static_image_mode=False,
        min_detection_confidence=MEDIAPIPE_DETECTION_CONFIDENCE,
        min_tracking_confidence=MEDIAPIPE_TRACKING_CONFIDENCE,
    ) as holistic:

        for entry in tqdm(wlasl_data, desc="Glosses"):
            gloss = entry["gloss"]
            instances = entry["instances"]

            # Optionally cap the number of videos per class
            if MAX_VIDEOS_PER_CLASS:
                instances = instances[:MAX_VIDEOS_PER_CLASS]

            for inst in instances:
                video_id  = str(inst["video_id"])
                split     = inst.get("split", "train")   # "train" | "val" | "test"
                video_path = os.path.join(RAW_VIDEO_DIR, f"{video_id}.mp4")

                if not os.path.exists(video_path):
                    total_skipped += 1
                    continue

                sequence = extract_sequence_from_video(video_path, holistic)
                if sequence is None:
                    total_skipped += 1
                    continue

                save_path = os.path.join(KEYPOINTS_DIR, split, gloss, f"{video_id}.npy")
                np.save(save_path, sequence)
                total_saved[split] += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n[DONE] Preprocessing complete!")
    print(f"  Train samples : {total_saved['train']}")
    print(f"  Val   samples : {total_saved['val']}")
    print(f"  Test  samples : {total_saved['test']}")
    print(f"  Skipped (missing/unreadable videos): {total_skipped}")
    print(f"  Keypoints saved to: {KEYPOINTS_DIR}")


if __name__ == "__main__":
    main()

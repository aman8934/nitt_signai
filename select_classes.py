import os
import json
import shutil
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

from config import (
    RAW_VIDEO_DIR, KEYPOINTS_DIR,
    LABEL_MAP_PATH, SEQUENCE_LENGTH, NUM_FEATURES,
    MEDIAPIPE_DETECTION_CONFIDENCE, MEDIAPIPE_TRACKING_CONFIDENCE,
)
from keypoints import extract_keypoints

mp_holistic = mp.solutions.holistic

NSLT_JSON_PATH  = os.path.join("data", "nslt_100.json")
WLASL_JSON_PATH = os.path.join("data", "WLASL_v0.3.json")

# ── Top 20 classes by available video count ───────────────────────────────────
# (determined from check_data.py output)
TOP20_GLOSSES = [
    "before", "cool", "thin", "drink", "go",
    "computer", "cousin", "help", "who", "accident",
    "Africa", "all", "black", "bowling", "can",
    "candy", "change", "color", "come", "cook",
]


def build_index_to_gloss(nslt, wlasl):
    video_to_gloss = {}
    for entry in wlasl:
        for inst in entry["instances"]:
            video_to_gloss[str(inst["video_id"])] = entry["gloss"]

    idx_to_gloss = {}
    for vid_id, info in nslt.items():
        class_idx = info["action"][0]
        if class_idx not in idx_to_gloss:
            gloss = video_to_gloss.get(str(vid_id))
            if gloss:
                idx_to_gloss[class_idx] = gloss
    return idx_to_gloss


def sample_frames(cap, n):
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return []
    indices = np.linspace(0, total - 1, n, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        frames.append(frame if ret else np.zeros((480, 640, 3), dtype=np.uint8))
    return frames


def extract_sequence(video_path, holistic):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    frames = sample_frames(cap, SEQUENCE_LENGTH)
    cap.release()
    if not frames:
        return None
    sequence = []
    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = holistic.process(rgb)
        sequence.append(extract_keypoints(results))
    while len(sequence) < SEQUENCE_LENGTH:
        sequence.append(np.zeros(NUM_FEATURES, dtype=np.float32))
    return np.array(sequence, dtype=np.float32)


def main():
    # ── Load JSONs ────────────────────────────────────────────────────────────
    with open(NSLT_JSON_PATH) as f:
        nslt = json.load(f)
    with open(WLASL_JSON_PATH) as f:
        wlasl = json.load(f)

    full_idx_to_gloss = build_index_to_gloss(nslt, wlasl)

    # ── Find which class indices correspond to our top-20 glosses ────────────
    # First count available videos per gloss from nslt
    gloss_video_count = {}
    for vid_id, info in nslt.items():
        class_idx = info["action"][0]
        gloss = full_idx_to_gloss.get(class_idx, "")
        if os.path.exists(os.path.join(RAW_VIDEO_DIR, f"{vid_id}.mp4")):
            gloss_video_count[gloss] = gloss_video_count.get(gloss, 0) + 1

    # Pick top 20 glosses by actual available video count
    top20 = sorted(gloss_video_count.items(), key=lambda x: x[1], reverse=True)[:20]
    top20_glosses = [g for g, _ in top20]

    print(f"[INFO] Top 20 selected classes:")
    for gloss, count in top20:
        print(f"       {gloss:<20} {count} videos")

    # Build new label map: gloss → 0..19
    label_map = {gloss: idx for idx, gloss in enumerate(top20_glosses)}
    with open(LABEL_MAP_PATH, "w") as f:
        json.dump(label_map, f, indent=2)
    print(f"\n[INFO] Label map saved → {LABEL_MAP_PATH}")

    # ── Wipe and recreate keypoints dir ───────────────────────────────────────
    if os.path.exists(KEYPOINTS_DIR):
        shutil.rmtree(KEYPOINTS_DIR)
        print(f"[INFO] Cleared old keypoints")

    for split in ("train", "val", "test"):
        for gloss in top20_glosses:
            os.makedirs(os.path.join(KEYPOINTS_DIR, split, gloss), exist_ok=True)

    # ── Process videos ────────────────────────────────────────────────────────
    total_saved   = {"train": 0, "val": 0, "test": 0}
    total_skipped = 0

    gloss_to_idx_full = {v: k for k, v in full_idx_to_gloss.items()}

    with mp_holistic.Holistic(
        static_image_mode=False,
        min_detection_confidence=MEDIAPIPE_DETECTION_CONFIDENCE,
        min_tracking_confidence=MEDIAPIPE_TRACKING_CONFIDENCE,
    ) as holistic:

        for vid_id, info in tqdm(nslt.items(), desc="Extracting keypoints"):
            class_idx = info["action"][0]
            split     = info["subset"]
            gloss     = full_idx_to_gloss.get(class_idx, "")

            # Skip if not in our top-20
            if gloss not in label_map:
                continue

            video_path = os.path.join(RAW_VIDEO_DIR, f"{vid_id}.mp4")
            if not os.path.exists(video_path):
                total_skipped += 1
                continue

            sequence = extract_sequence(video_path, holistic)
            if sequence is None:
                total_skipped += 1
                continue

            save_path = os.path.join(KEYPOINTS_DIR, split, gloss, f"{vid_id}.npy")
            np.save(save_path, sequence)
            total_saved[split] += 1

    print(f"\n[DONE]")
    print(f"  Train : {total_saved['train']}")
    print(f"  Val   : {total_saved['val']}")
    print(f"  Test  : {total_saved['test']}")
    print(f"  Skipped: {total_skipped}")


if __name__ == "__main__":
    main()
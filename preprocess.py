# preprocess.py — Final version
# Key fix: uses action[1]=start_frame and action[2]=end_frame
# to extract ONLY the frames where the sign actually occurs.

import os
import json
import shutil
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm
from collections import defaultdict

from config import (
    RAW_VIDEO_DIR, KEYPOINTS_DIR, LABEL_MAP_PATH,
    SEQUENCE_LENGTH, NUM_FEATURES, NUM_CLASSES,
    MEDIAPIPE_DETECTION_CONFIDENCE, MEDIAPIPE_TRACKING_CONFIDENCE,
)
from keypoints import extract_keypoints

mp_holistic = mp.solutions.holistic

CLASS_LIST_PATH = os.path.join("data", "wlasl_class_list.txt")
MISSING_PATH    = os.path.join("data", "missing.txt")


def load_class_list() -> dict:
    """Returns {class_idx: gloss} from wlasl_class_list.txt"""
    idx_to_gloss = {}
    with open(CLASS_LIST_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) == 2:
                idx_to_gloss[int(parts[0])] = parts[1].strip()
    return idx_to_gloss


def load_missing() -> set:
    """Returns set of video IDs that are known missing."""
    with open(MISSING_PATH) as f:
        return {l.strip() for l in f if l.strip()}


def get_nslt_path(num_classes: int) -> str:
    """Pick the correct nslt JSON based on NUM_CLASSES."""
    if num_classes <= 100:
        return "data/nslt_100.json"
    elif num_classes <= 300:
        return "data/nslt_300.json"
    elif num_classes <= 1000:
        return "data/nslt_1000.json"
    else:
        return "data/nslt_2000.json"


def sample_frames_in_range(cap, start_frame: int, end_frame: int, n: int) -> list:
    """
    Uniformly samples n frames from [start_frame, end_frame] — the actual
    sign segment, not the entire video. This is the key improvement over
    the previous version which sampled the whole video blindly.

    If start_frame=-1 or end_frame=-1 (meaning unknown), falls back to
    sampling the full video.
    """
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return []

    # Use full video if timing info is missing
    if start_frame <= 0 or end_frame <= 0 or end_frame <= start_frame:
        s, e = 0, total - 1
    else:
        s = max(0, start_frame - 1)        # convert 1-indexed to 0-indexed
        e = min(total - 1, end_frame - 1)

    indices = np.linspace(s, e, n, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        frames.append(frame if ret else np.zeros((480, 640, 3), dtype=np.uint8))
    return frames


def extract_sequence(video_path: str, holistic,
                     start_frame: int, end_frame: int):
    """
    Opens a video, samples SEQUENCE_LENGTH frames from the sign segment
    [start_frame, end_frame], runs MediaPipe, and returns (SEQUENCE_LENGTH, NUM_FEATURES).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    frames = sample_frames_in_range(cap, start_frame, end_frame, SEQUENCE_LENGTH)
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

    return np.array(sequence, dtype=np.float32)  # (SEQUENCE_LENGTH, NUM_FEATURES)


def main():
    # ── Load official class list ──────────────────────────────────────────────
    full_idx_to_gloss = load_class_list()
    print(f"[INFO] {len(full_idx_to_gloss)} classes in wlasl_class_list.txt")

    # ── Load missing video IDs ────────────────────────────────────────────────
    missing_set = load_missing()
    print(f"[INFO] {len(missing_set)} known missing videos (will skip instantly)")

    # ── Load correct nslt JSON ────────────────────────────────────────────────
    nslt_file = get_nslt_path(NUM_CLASSES)
    print(f"[INFO] Using {nslt_file}")
    with open(nslt_file) as f:
        nslt = json.load(f)
        

    # ── Count available videos per class ─────────────────────────────────────
    class_available = defaultdict(int)
    for vid_id, info in nslt.items():
        if vid_id in missing_set:
            continue
        if not os.path.exists(os.path.join(RAW_VIDEO_DIR, f"{vid_id}.mp4")):
            continue
        class_idx = info["action"][0]
        class_available[class_idx] += 1

    # ── Select top-N classes by available video count ─────────────────────────
    top_classes    = sorted(class_available.items(), key=lambda x: x[1], reverse=True)[:NUM_CLASSES]
    selected_indices = {idx for idx, _ in top_classes}

    print(f"\n[INFO] Top {NUM_CLASSES} classes selected:")
    for idx, count in top_classes[:10]:
        print(f"       [{idx:>4}] {full_idx_to_gloss.get(idx,'?'):<20} {count} videos")
    if NUM_CLASSES > 10:
        print(f"       ... and {NUM_CLASSES - 10} more")

    # ── Build label map ───────────────────────────────────────────────────────
    sorted_selected  = sorted(selected_indices)
    label_map        = {full_idx_to_gloss[idx]: i for i, idx in enumerate(sorted_selected)}
    orig_idx_to_new  = {idx: i for i, idx in enumerate(sorted_selected)}

    with open(LABEL_MAP_PATH, "w") as f:
        json.dump(label_map, f, indent=2)
    print(f"\n[INFO] Label map saved → {LABEL_MAP_PATH}  ({len(label_map)} classes)")

    # ── Recreate keypoints directory ──────────────────────────────────────────
    if os.path.exists(KEYPOINTS_DIR):
        shutil.rmtree(KEYPOINTS_DIR)
    for split in ("train", "val", "test"):
        for gloss in label_map:
            os.makedirs(os.path.join(KEYPOINTS_DIR, split, gloss), exist_ok=True)

    # ── Process videos ────────────────────────────────────────────────────────
    total_saved   = {"train": 0, "val": 0, "test": 0}
    total_skipped = 0

    with mp_holistic.Holistic(
        static_image_mode=False,
        min_detection_confidence=MEDIAPIPE_DETECTION_CONFIDENCE,
        min_tracking_confidence=MEDIAPIPE_TRACKING_CONFIDENCE,
    ) as holistic:

        for vid_id, info in tqdm(nslt.items(), desc="Extracting keypoints"):

            # Skip known missing
            if vid_id in missing_set:
                continue

            action    = info["action"]
            class_idx = action[0]
            start_f   = action[1]   # start frame of the sign
            end_f     = action[2]   # end frame of the sign

            # Skip classes not selected
            if class_idx not in selected_indices:
                continue

            split      = info["subset"]
            gloss      = full_idx_to_gloss[class_idx]
            video_path = os.path.join(RAW_VIDEO_DIR, f"{vid_id}.mp4")

            if not os.path.exists(video_path):
                total_skipped += 1
                continue

            # ── KEY FIX: pass start/end frame to only extract the sign ────────
            sequence = extract_sequence(video_path, holistic, start_f, end_f)
            if sequence is None:
                total_skipped += 1
                continue

            save_path = os.path.join(KEYPOINTS_DIR, split, gloss, f"{vid_id}.npy")
            np.save(save_path, sequence)
            total_saved[split] += 1

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n[DONE] Preprocessing complete!")
    print(f"  Train : {total_saved['train']}")
    print(f"  Val   : {total_saved['val']}")
    print(f"  Test  : {total_saved['test']}")
    print(f"  Skipped (unreadable): {total_skipped}")


if __name__ == "__main__":
    main()
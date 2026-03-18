# add_custom_videos.py — Register your own uploaded videos into the pipeline
#
# How to use:
#   1. Record yourself signing a word (any camera, any app)
#   2. Copy the video into data/custom/ folder
#   3. Run this script — it will ask you which word each video is
#   4. It copies videos to data/raw/ with correct IDs and updates the JSON
#   5. Then just rerun preprocess.py + train.py as usual
#
# Run: uv run python add_custom_videos.py
#
# Supported formats: .mp4, .avi, .mov, .mkv

import os
import json
import shutil
from datetime import datetime

from config import RAW_VIDEO_DIR, LABEL_MAP_PATH

CUSTOM_DIR       = os.path.join("data", "custom")   # drop your videos here
CUSTOM_JSON_PATH = os.path.join("data", "custom_videos.json")
SUPPORTED_EXTS   = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def load_label_map():
    with open(LABEL_MAP_PATH) as f:
        return json.load(f)   # {gloss: idx}


def load_custom_json():
    if os.path.exists(CUSTOM_JSON_PATH):
        with open(CUSTOM_JSON_PATH) as f:
            return json.load(f)
    return {}


def save_custom_json(data):
    with open(CUSTOM_JSON_PATH, "w") as f:
        json.dump(data, f, indent=2)


def get_next_video_id(custom_data):
    """Custom videos use c00001, c00002 ... prefix to avoid WLASL ID clash."""
    existing = [k for k in custom_data if k.startswith("c")]
    if not existing:
        return "c00001"
    last_num = max(int(k[1:]) for k in existing)
    return f"c{last_num + 1:05d}"


def assign_split(count_per_gloss):
    """Auto assign train/val/test based on how many videos exist for this gloss."""
    t = count_per_gloss
    if t % 10 < 7:
        return "train"
    elif t % 10 < 9:
        return "val"
    else:
        return "test"


def main():
    # ── Setup ─────────────────────────────────────────────────────────────────
    os.makedirs(CUSTOM_DIR, exist_ok=True)
    os.makedirs(RAW_VIDEO_DIR, exist_ok=True)

    label_map   = load_label_map()
    custom_data = load_custom_json()
    glosses     = sorted(label_map.keys())

    # ── Find all video files in data/custom/ ──────────────────────────────────
    video_files = [
        f for f in os.listdir(CUSTOM_DIR)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS
    ]

    if not video_files:
        print(f"\n[INFO] No videos found in {CUSTOM_DIR}/")
        print(f"       Drop your .mp4 / .mov / .avi files there and rerun.\n")
        return

    print(f"\n[INFO] Found {len(video_files)} video(s) in {CUSTOM_DIR}/")
    print(f"[INFO] {len(glosses)} classes available in label_map\n")

    # ── Print available glosses for reference ─────────────────────────────────
    print("Available words (classes):")
    cols = 5
    for i, g in enumerate(glosses):
        end = "\n" if (i + 1) % cols == 0 else "  "
        print(f"  {i:>3}. {g:<18}", end=end)
    print("\n")

    # ── Process each video ────────────────────────────────────────────────────
    count_per_gloss = {}
    for vid in custom_data.values():
        g = vid.get("gloss", "")
        count_per_gloss[g] = count_per_gloss.get(g, 0) + 1

    registered = 0
    skipped    = 0

    for fname in sorted(video_files):
        src_path = os.path.join(CUSTOM_DIR, fname)
        print(f"─── {fname} ───────────────────────────────")

        # Ask user which word this video shows
        while True:
            gloss_input = input(
                f"  Which word is this? (type word or index, S=skip): "
            ).strip()

            if gloss_input.lower() == "s":
                print(f"  Skipped.\n")
                skipped += 1
                break

            # Accept index or word name
            if gloss_input.isdigit():
                idx = int(gloss_input)
                if 0 <= idx < len(glosses):
                    gloss = glosses[idx]
                else:
                    print(f"  Invalid index. Enter 0–{len(glosses)-1}")
                    continue
            else:
                gloss = gloss_input.lower().strip()
                if gloss not in label_map:
                    # fuzzy match suggestion
                    close = [g for g in glosses if gloss in g or g in gloss]
                    if close:
                        print(f"  '{gloss}' not found. Did you mean: {close[:5]}?")
                    else:
                        print(f"  '{gloss}' not in label_map. Available: {glosses[:10]}...")
                    continue

            # Assign split
            n     = count_per_gloss.get(gloss, 0)
            split = assign_split(n)
            count_per_gloss[gloss] = n + 1

            # Generate new ID and copy to raw/
            vid_id   = get_next_video_id(custom_data)
            dst_path = os.path.join(RAW_VIDEO_DIR, f"{vid_id}.mp4")

            ext = os.path.splitext(fname)[1].lower()
            if ext == ".mp4":
                shutil.copy2(src_path, dst_path)
            else:
                # Convert to mp4 using OpenCV for non-mp4 formats
                try:
                    import cv2
                    cap    = cv2.VideoCapture(src_path)
                    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
                    w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    out    = cv2.VideoWriter(dst_path, fourcc, fps, (w, h))
                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break
                        out.write(frame)
                    cap.release()
                    out.release()
                    print(f"  Converted {ext} → .mp4")
                except Exception as e:
                    print(f"  Conversion failed: {e}. Copy manually as .mp4")
                    skipped += 1
                    break

            # Register in custom JSON
            custom_data[vid_id] = {
                "subset":   split,
                "gloss":    gloss,
                "action":   [label_map[gloss], 1, -1],  # -1 = use full video
                "source":   "custom",
                "original": fname,
                "recorded": datetime.now().isoformat(),
            }
            save_custom_json(custom_data)
            registered += 1

            print(f"  ✓ Registered as {vid_id}.mp4  →  gloss='{gloss}'  split={split}\n")
            break

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"  Registered : {registered} videos")
    print(f"  Skipped    : {skipped} videos")
    print(f"  Total custom videos so far: {len(custom_data)}")
    print(f"\n  Per-class breakdown:")
    for g, n in sorted(count_per_gloss.items()):
        print(f"    {g:<20} {n} custom videos")

    print(f"\n  Next steps:")
    print(f"    uv run python preprocess.py")
    print(f"    uv run python train.py")


if __name__ == "__main__":
    main()
# keypoints.py — MediaPipe Holistic keypoint extraction utility
# This is the core "sense organ" of the pipeline.
# Every other script imports extract_keypoints() from here.

import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils


def extract_keypoints(results) -> np.ndarray:
    """
    Extracts and concatenates (x, y, z) or (x, y, z, visibility) coordinates
    from MediaPipe Holistic results into a single flat numpy array.

    Feature layout (258 values total):
        Pose      : 33 landmarks × 4 (x, y, z, visibility) = 132
        Left Hand : 21 landmarks × 3 (x, y, z)             =  63
        Right Hand: 21 landmarks × 3 (x, y, z)             =  63
                                                    Total   = 258

    Fills with zeros when a landmark group is not detected in the frame,
    so the array shape is always (258,) — no variable-length issues.
    """
    # ── Pose (33 × 4 = 132) ──────────────────────────────────────────────────
    if results.pose_landmarks:
        pose = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility]
             for lm in results.pose_landmarks.landmark],
            dtype=np.float32
        ).flatten()
    else:
        pose = np.zeros(33 * 4, dtype=np.float32)

    # ── Left Hand (21 × 3 = 63) ──────────────────────────────────────────────
    if results.left_hand_landmarks:
        lh = np.array(
            [[lm.x, lm.y, lm.z]
             for lm in results.left_hand_landmarks.landmark],
            dtype=np.float32
        ).flatten()
    else:
        lh = np.zeros(21 * 3, dtype=np.float32)

    # ── Right Hand (21 × 3 = 63) ─────────────────────────────────────────────
    if results.right_hand_landmarks:
        rh = np.array(
            [[lm.x, lm.y, lm.z]
             for lm in results.right_hand_landmarks.landmark],
            dtype=np.float32
        ).flatten()
    else:
        rh = np.zeros(21 * 3, dtype=np.float32)

    return np.concatenate([pose, lh, rh])   # shape: (258,)


def draw_landmarks(image: np.ndarray, results) -> np.ndarray:
    """
    Draws MediaPipe skeleton overlays on the frame for visual debugging.
    Returns the annotated image (same array, drawn in-place).
    """
    # Pose
    mp_drawing.draw_landmarks(
        image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(80, 22, 10),  thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(80, 44, 121), thickness=2, circle_radius=2),
    )
    # Left hand
    mp_drawing.draw_landmarks(
        image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(121, 22, 76),  thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2, circle_radius=2),
    )
    # Right hand
    mp_drawing.draw_landmarks(
        image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2),
    )
    return image


def process_frame(frame: np.ndarray, holistic_model):
    """
    Runs MediaPipe Holistic on a single BGR frame.
    Returns (annotated_frame, results).
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    results = holistic_model.process(rgb)
    rgb.flags.writeable = True
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr, results

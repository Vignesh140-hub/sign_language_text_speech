"""Google MediaPipe hand tracking, landmark normalization, and gesture recognition."""

from __future__ import annotations

import base64
import logging
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from app.config import MEDIAPIPE_GESTURE_TASK, MEDIAPIPE_HAND_TASK
from app.services.features import normalize_hand_2d_42  # re-exported for callers

logger = logging.getLogger(__name__)

UNIVERSAL_GESTURE_MAP: dict[str, str] = {
    "Thumb_Up": "Yes",
    "Thumb_Down": "No",
    "Open_Palm": "Hello",
    "Closed_Fist": "Wait",
    "Victory": "Peace",
    "Pointing_Up": "Attention",
    "ILoveYou": "I Love You",
}


class MediaPipeHandTracker:
    """Wraps MediaPipe Python HandLandmarker and GestureRecognizer."""

    def __init__(self) -> None:
        self.hand_landmarker = None
        self.gesture_recognizer = None
        self.error: str | None = None
        self._init_tasks()

    def _init_tasks(self) -> None:
        try:
            if MEDIAPIPE_HAND_TASK.exists():
                base_hand = mp_python.BaseOptions(model_asset_path=str(MEDIAPIPE_HAND_TASK))
                hand_opts = mp_vision.HandLandmarkerOptions(
                    base_options=base_hand,
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_hands=2,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                self.hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_opts)

            if MEDIAPIPE_GESTURE_TASK.exists():
                base_gest = mp_python.BaseOptions(model_asset_path=str(MEDIAPIPE_GESTURE_TASK))
                gest_opts = mp_vision.GestureRecognizerOptions(
                    base_options=base_gest,
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_hands=2,
                    min_hand_detection_confidence=0.45,
                    min_hand_presence_confidence=0.45,
                    min_tracking_confidence=0.45,
                )
                self.gesture_recognizer = mp_vision.GestureRecognizer.create_from_options(gest_opts)
        except Exception as exc:
            self.error = str(exc)
            logger.exception("Failed to initialize MediaPipe tasks: %s", exc)

    @property
    def is_ready(self) -> bool:
        return self.hand_landmarker is not None or self.gesture_recognizer is not None

    def extract_landmarks(self, rgb_image: np.ndarray) -> list[list[list[float]]]:
        """Extract 21x3 landmarks per hand from an RGB uint8 image."""
        if self.hand_landmarker is None or rgb_image is None:
            return []
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        result = self.hand_landmarker.detect(mp_img)
        hands: list[list[list[float]]] = []
        for hand in result.hand_landmarks or []:
            hands.append([[float(lm.x), float(lm.y), float(lm.z)] for lm in hand])
        return hands

    def recognize_universal_gesture(self, rgb_image: np.ndarray) -> tuple[str | None, float]:
        """Run MediaPipe GestureRecognizer on an RGB frame and map to communication words."""
        if self.gesture_recognizer is None or rgb_image is None:
            return None, 0.0
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        result = self.gesture_recognizer.recognize(mp_img)
        if not result.gestures:
            return None, 0.0
        best_cat = max(
            (cat for hand_cats in result.gestures for cat in hand_cats),
            key=lambda c: c.score,
            default=None,
        )
        if best_cat is None or best_cat.category_name == "None":
            return None, 0.0
        mapped = UNIVERSAL_GESTURE_MAP.get(best_cat.category_name, best_cat.category_name.replace("_", " "))
        return mapped, float(best_cat.score)


def decode_b64_rgb(image_b64: str | None) -> np.ndarray | None:
    """Decode base64-encoded JPEG/PNG image bytes into an RGB uint8 numpy array."""
    if not image_b64:
        return None
    try:
        raw = base64.b64decode(image_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


def normalize_two_hands_126(
    hands: Sequence[Sequence[Sequence[float]]],
    handedness: Sequence[str] | None = None,
) -> np.ndarray:
    """Normalize up to 2 hands (Left in slot 0, Right in slot 1) into a 126-D vector."""
    out = np.zeros((2, 21, 3), dtype=np.float32)
    for idx, hand in enumerate(hands[:2]):
        arr = np.asarray(hand, dtype=np.float32)
        if arr.shape[0] != 21:
            continue
        if arr.shape[1] == 2:
            arr = np.pad(arr, ((0, 0), (0, 1)))
        arr = arr[:, :3] - arr[0:1, :3]
        scale = float(np.linalg.norm(arr[9, :2]))
        if scale < 1e-6:
            scale = float(np.max(np.abs(arr)))
        if scale > 1e-6:
            arr /= scale

        slot = idx
        if handedness and idx < len(handedness):
            side = str(handedness[idx]).lower()
            if "left" in side:
                slot = 0
            elif "right" in side:
                slot = 1
        out[slot] = arr
    return out.reshape(-1)


def crop_hand_roi(rgb_image: np.ndarray, hand_landmarks: Sequence[Sequence[float]], pad_ratio: float = 0.28) -> np.ndarray | None:
    """Crop a square RGB region around MediaPipe hand landmarks for vision classifiers."""
    if rgb_image is None or not hand_landmarks:
        return None
    h, w = rgb_image.shape[:2]
    pts = np.asarray(hand_landmarks, dtype=np.float32)
    xs = pts[:, 0] * w
    ys = pts[:, 1] * h
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))

    box_w = max(x_max - x_min, 24.0)
    box_h = max(y_max - y_min, 24.0)
    side = max(box_w, box_h) * (1.0 + pad_ratio * 2.0)
    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0

    x1 = max(0, int(cx - side / 2.0))
    y1 = max(0, int(cy - side / 2.0))
    x2 = min(w, int(cx + side / 2.0))
    y2 = min(h, int(cy + side / 2.0))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = rgb_image[y1:y2, x1:x2]
    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)


hand_tracker = MediaPipeHandTracker()

"""Pre-trained & custom ISL, ASL, and Universal sign classifiers + temporal stabilization."""

from __future__ import annotations

import json
import logging
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Sequence

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from app.config import (
    ASL_MODEL_DIR,
    ASL_STATIC_MODEL_DIR,
    DEFAULT_MIN_CONFIDENCE,
    HOLD_COMMIT_SECONDS,
    HOLD_COOLDOWN_SECONDS,
    ISL_MODEL_DIR,
    MODELS_DIR,
    SEQUENCE_LENGTH,
    SMOOTHING_WINDOW,
)
from app.services.custom_trainer import custom_trainer
from app.services.features import normalize_hand_2d_42, single_hand_geometric_66
from app.services.hand_tracker import (
    MediaPipeHandTracker,
    crop_hand_roi,
    decode_b64_rgb,
    hand_tracker,
    normalize_two_hands_126,
)

logger = logging.getLogger(__name__)
ASL_LANDMARK_MODEL_PATH = MODELS_DIR / "asl_landmark" / "asl_landmark_model.joblib"


@dataclass
class PredictionResult:
    label: str | None
    confidence: float
    mode: str
    detail: str = ""


class ImprovedASLModel(nn.Module):
    """Exact architecture matching namratha2412/asl-improved-recognition."""

    def __init__(self, num_classes: int = 77) -> None:
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(126, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.attention = nn.Sequential(
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.conv_layers(x)
        x = x.transpose(1, 2)
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.classifier(context)


class StaticASLResNet(nn.Module):
    """Exact architecture matching huzaifanasirrr/realtime-sign-language-translator."""

    def __init__(self, num_classes: int = 26) -> None:
        super().__init__()
        backbone = models.resnet18(weights=None)
        backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ISLClassifier:
    """Custom calibrated ISL + mirror-aware Abs6187/isl-models Random Forest classifier."""

    def __init__(self) -> None:
        self.rf = None
        self.ready = False
        self.detail = "Not loaded"
        self._load()

    def _load(self) -> None:
        rf_path = ISL_MODEL_DIR / "isl_rf_model.pkl"
        if not rf_path.exists():
            self.detail = "isl_rf_model.pkl missing (run setup_models.py)"
            return
        try:
            self.rf = joblib.load(rf_path)
            self.ready = True
            n_cls = len(getattr(self.rf, "classes_", []))
            self.detail = f"Abs6187/isl-models RandomForest ({n_cls} classes: 1–9, A–Z) + Custom Calibration"
        except Exception as exc:
            self.detail = f"Load error: {exc}"
            logger.exception("Failed loading ISL RandomForest: %s", exc)

    def predict(self, landmarks: Sequence[Sequence[Sequence[float]]]) -> PredictionResult:
        if not landmarks:
            return PredictionResult(None, 0.0, "isl")

        # 1. Prioritize user's calibrated 1-hand or 2-hand ISL model if confident
        c_label, c_conf = custom_trainer.predict("isl", landmarks)
        if c_label and c_conf >= 0.70:
            return PredictionResult(c_label, c_conf, "isl", detail="custom")

        if not self.ready or self.rf is None:
            return PredictionResult(c_label, c_conf, "isl")

        best_label = None
        best_conf = 0.0
        for hand in landmarks[:2]:
            # Evaluate both raw & horizontally-mirrored orientations so left/right/mirrored cameras align
            for mirror in (False, True):
                vec = normalize_hand_2d_42(hand, mirror_x=mirror).reshape(1, -1)
                probs = self.rf.predict_proba(vec)[0]
                idx = int(np.argmax(probs))
                conf = float(probs[idx])
                if conf > best_conf:
                    best_conf = conf
                    best_label = str(self.rf.classes_[idx])

        if c_label and c_conf >= best_conf:
            return PredictionResult(c_label, c_conf, "isl", detail="custom")
        return PredictionResult(best_label, best_conf, "isl")


class ASLClassifier:
    """Custom calibrated ASL + background-invariant Geometric MLP + crisp ResNet18 + gated BiLSTM."""

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self) -> None:
        self.landmark_mlp = None
        self.seq_model: ImprovedASLModel | None = None
        self.seq_labels: list[str] = []
        self.static_model: StaticASLResNet | None = None
        self.static_labels: dict[int, str] = {}
        self.ready = False
        self.detail = "Not loaded"
        self._load()

    def _load(self) -> None:
        loaded_parts: list[str] = []

        if ASL_LANDMARK_MODEL_PATH.exists():
            try:
                self.landmark_mlp = joblib.load(ASL_LANDMARK_MODEL_PATH)
                loaded_parts.append("Geometric Landmark MLP (A–Z)")
            except Exception as exc:
                logger.warning("Could not load ASL landmark MLP: %s", exc)

        static_ckpt = ASL_STATIC_MODEL_DIR / "best_model.pth"
        static_map = ASL_STATIC_MODEL_DIR / "class_mapping.json"
        if static_ckpt.exists() and static_map.exists():
            try:
                mapping = json.loads(static_map.read_text(encoding="utf-8"))
                idx_to_class = {int(k): str(v) for k, v in mapping["idx_to_class"].items()}
                s_model = StaticASLResNet(num_classes=len(idx_to_class))
                ckpt = torch.load(static_ckpt, map_location="cpu", weights_only=False)
                sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
                s_model.load_state_dict(sd)
                s_model.eval()
                self.static_model = s_model
                self.static_labels = idx_to_class
                loaded_parts.append("ResNet18 A–Z")
            except Exception as exc:
                logger.warning("Could not load static ASL ResNet18 model: %s", exc)

        seq_ckpt = ASL_MODEL_DIR / "best_model.pth"
        seq_classes = ASL_MODEL_DIR / "label_encoder_classes.npy"
        if seq_ckpt.exists() and seq_classes.exists():
            try:
                classes = np.load(seq_classes, allow_pickle=True).tolist()
                model = ImprovedASLModel(num_classes=len(classes))
                ckpt = torch.load(seq_ckpt, map_location="cpu", weights_only=False)
                sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
                model.load_state_dict(sd)
                model.eval()
                self.seq_model = model
                self.seq_labels = [str(c).replace("_", " ") for c in classes]
                loaded_parts.append(f"ImprovedASL ({len(classes)} classes)")
            except Exception as exc:
                logger.warning("Could not load sequence ASL model: %s", exc)

        self.ready = any([self.landmark_mlp is not None, self.static_model is not None, self.seq_model is not None])
        self.detail = " + ".join(loaded_parts) if loaded_parts else "No ASL weights found"

    def reload_landmark_model(self) -> None:
        if ASL_LANDMARK_MODEL_PATH.exists():
            self.landmark_mlp = joblib.load(ASL_LANDMARK_MODEL_PATH)
            if "Geometric Landmark MLP" not in self.detail:
                self.detail = f"Geometric Landmark MLP (A–Z) + {self.detail}"
            self.ready = True

    def predict(
        self,
        landmarks: Sequence[Sequence[Sequence[float]]],
        seq_buffer: Sequence[np.ndarray],
        rgb_image: np.ndarray | None = None,
        hand_crop_rgb: np.ndarray | None = None,
    ) -> PredictionResult:
        if not landmarks:
            return PredictionResult(None, 0.0, "asl")

        # 1. Prioritize user's custom calibrated 1-hand or 2-hand ASL model
        c_label, c_conf = custom_trainer.predict("asl", landmarks)
        if c_label and c_conf >= 0.70:
            return PredictionResult(c_label, c_conf, "asl", detail="custom")

        if not self.ready:
            return PredictionResult(c_label, c_conf, "asl")

        # 2. If 2 hands are visible and enough real frames collected, evaluate conversational sequence model
        if len(landmarks) >= 2 and len(seq_buffer) >= 12:
            seq_pred = self._predict_sequence(seq_buffer)
            if seq_pred.label and seq_pred.confidence >= 0.65:
                return seq_pred

        # 3. Single-hand static fingerspelling: background-invariant Geometric Landmark MLP + crisp ResNet18 crop
        lm_pred = self._predict_landmark_mlp(landmarks[0])
        static_pred = self._predict_static(landmarks[0], rgb_image, hand_crop_rgb)

        if lm_pred.label and static_pred.label:
            if lm_pred.label == static_pred.label:
                return PredictionResult(lm_pred.label, min(0.99, 0.5 * (lm_pred.confidence + static_pred.confidence) + 0.1), "asl")
            return lm_pred if lm_pred.confidence >= static_pred.confidence else static_pred
        if lm_pred.label:
            return lm_pred
        if static_pred.label and static_pred.confidence >= 0.55:
            return static_pred

        # Only allow sequence word fallback on single hand if very confident & sequence buffer is mature
        if len(seq_buffer) >= 15:
            seq_pred = self._predict_sequence(seq_buffer)
            if seq_pred.label and seq_pred.confidence >= 0.80:
                return seq_pred

        return lm_pred if lm_pred.confidence >= static_pred.confidence else static_pred

    def _predict_landmark_mlp(self, hand_landmarks: Sequence[Sequence[float]]) -> PredictionResult:
        if self.landmark_mlp is None:
            return PredictionResult(None, 0.0, "asl")
        best_label = None
        best_conf = 0.0
        for mirror in (False, True):
            feats = single_hand_geometric_66(normalize_hand_2d_42(hand_landmarks, mirror_x=mirror)).reshape(1, -1)
            probs = self.landmark_mlp.predict_proba(feats)[0]
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            if conf > best_conf:
                best_conf = conf
                best_label = str(self.landmark_mlp.classes_[idx])
        return PredictionResult(best_label, best_conf, "asl")

    def _predict_static(
        self,
        hand_landmarks: Sequence[Sequence[float]],
        rgb_image: np.ndarray | None,
        hand_crop_rgb: np.ndarray | None,
    ) -> PredictionResult:
        if self.static_model is None:
            return PredictionResult(None, 0.0, "asl")

        roi = None
        if hand_crop_rgb is not None:
            roi = cv2.resize(hand_crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        elif rgb_image is not None:
            roi = crop_hand_roi(rgb_image, hand_landmarks)
        if roi is None:
            return PredictionResult(None, 0.0, "asl")

        arr = roi.astype(np.float32) / 255.0
        arr = (arr - self.IMAGENET_MEAN) / self.IMAGENET_STD
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.static_model(tensor), dim=-1)[0]
            conf, idx = torch.max(probs, dim=0)
        return PredictionResult(self.static_labels.get(int(idx.item())), float(conf.item()), "asl")

    def _predict_sequence(self, seq_buffer: Sequence[np.ndarray]) -> PredictionResult:
        if self.seq_model is None or not seq_buffer:
            return PredictionResult(None, 0.0, "asl")
        arr = np.stack(list(seq_buffer), axis=0)
        if arr.shape[0] < SEQUENCE_LENGTH:
            pad_count = SEQUENCE_LENGTH - arr.shape[0]
            pad = np.repeat(arr[-1:], pad_count, axis=0)
            arr = np.concatenate([arr, pad], axis=0)
        tensor = torch.from_numpy(arr[-SEQUENCE_LENGTH:]).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.seq_model(tensor), dim=-1)[0]
            conf, idx = torch.max(probs, dim=0)
        label = self.seq_labels[int(idx.item())]
        return PredictionResult(label, float(conf.item()), "asl")


class TemporalStabilizer:
    """Smooths frame-level predictions and commits signs only after a steady hold."""

    def __init__(
        self,
        window: int = SMOOTHING_WINDOW,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        hold_seconds: float = HOLD_COMMIT_SECONDS,
        cooldown_seconds: float = HOLD_COOLDOWN_SECONDS,
    ) -> None:
        self.history: deque[str] = deque(maxlen=window)
        self.min_confidence = min_confidence
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds
        self.active_label: str | None = None
        self.hold_start: float = 0.0
        self.last_committed_label: str | None = None
        self.last_committed_at: float = 0.0

    def reset(self) -> None:
        self.history.clear()
        self.active_label = None
        self.hold_start = 0.0

    def update(self, pred: PredictionResult, now: float | None = None) -> dict:
        ts = time.monotonic() if now is None else now
        if not pred.label or pred.confidence < self.min_confidence:
            self.reset()
            return {
                "live_label": None,
                "confidence": pred.confidence,
                "hold_progress": 0.0,
                "committed_token": None,
                "detected_mode": pred.mode,
            }

        self.history.append(pred.label)
        majority_label, count = Counter(self.history).most_common(1)[0]
        if count < max(2, len(self.history) // 2 + 1) and len(self.history) >= 3:
            return {
                "live_label": majority_label,
                "confidence": pred.confidence,
                "hold_progress": 0.0,
                "committed_token": None,
                "detected_mode": pred.mode,
            }

        if majority_label != self.active_label:
            self.active_label = majority_label
            self.hold_start = ts

        elapsed = max(0.0, ts - self.hold_start)
        hold_progress = min(1.0, elapsed / self.hold_seconds)
        committed_token = None

        if hold_progress >= 1.0:
            in_cooldown = (
                majority_label == self.last_committed_label
                and (ts - self.last_committed_at) < self.cooldown_seconds
            )
            if not in_cooldown:
                committed_token = majority_label
                self.last_committed_label = majority_label
                self.last_committed_at = ts
                self.hold_start = ts

        return {
            "live_label": majority_label,
            "confidence": round(pred.confidence, 3),
            "hold_progress": round(hold_progress, 3),
            "committed_token": committed_token,
            "detected_mode": pred.mode,
        }


class SessionRecognizer:
    """Per-connection recognition pipeline maintaining sequence buffer and stabilizer."""

    def __init__(self, router: SignClassifierRouter) -> None:
        self.router = router
        self.seq_buffer: deque[np.ndarray] = deque(maxlen=SEQUENCE_LENGTH)
        self.stabilizer = TemporalStabilizer()
        self.mode = "auto"

    def set_mode(self, mode: str) -> None:
        if mode in ("isl", "asl", "universal", "auto"):
            self.mode = mode
            self.stabilizer.reset()

    def process_frame(
        self,
        landmarks: Sequence[Sequence[Sequence[float]]] | None,
        image_b64: str | None = None,
        hand_crop_b64: str | None = None,
        handedness: Sequence[str] | None = None,
        mode: str | None = None,
    ) -> dict:
        active_mode = mode if mode in ("isl", "asl", "universal", "auto") else self.mode
        rgb_image = decode_b64_rgb(image_b64)
        hand_crop_rgb = decode_b64_rgb(hand_crop_b64)

        if (not landmarks) and rgb_image is not None:
            landmarks = hand_tracker.extract_landmarks(rgb_image)

        if not landmarks:
            self.seq_buffer.clear()
            return self.stabilizer.update(PredictionResult(None, 0.0, active_mode))

        self.seq_buffer.append(normalize_two_hands_126(landmarks, handedness=handedness))
        pred = self.router.predict(active_mode, landmarks, self.seq_buffer, rgb_image, hand_crop_rgb)
        return self.stabilizer.update(pred)


class SignClassifierRouter:
    """Loads and routes ISL, ASL, Universal, and Auto-Detect predictions."""

    def __init__(self, tracker: MediaPipeHandTracker) -> None:
        self.tracker = tracker
        self.isl = ISLClassifier()
        self.asl = ASLClassifier()

    def get_health(self) -> dict:
        return {
            "mediapipe_ready": self.tracker.is_ready,
            "mediapipe_error": self.tracker.error,
            "isl_ready": self.isl.ready,
            "isl_detail": self.isl.detail,
            "asl_ready": self.asl.ready,
            "asl_detail": self.asl.detail,
            "universal_ready": self.tracker.gesture_recognizer is not None,
            "custom_isl_classes": custom_trainer.list_signs("isl")["classes"],
            "custom_asl_classes": custom_trainer.list_signs("asl")["classes"],
        }

    def predict(
        self,
        mode: str,
        landmarks: Sequence[Sequence[Sequence[float]]],
        seq_buffer: Sequence[np.ndarray],
        rgb_image: np.ndarray | None = None,
        hand_crop_rgb: np.ndarray | None = None,
    ) -> PredictionResult:
        if mode == "isl":
            return self.isl.predict(landmarks)
        if mode == "asl":
            return self.asl.predict(landmarks, seq_buffer, rgb_image, hand_crop_rgb)
        if mode == "universal":
            label, conf = self.tracker.recognize_universal_gesture(rgb_image)
            return PredictionResult(label, conf, "universal")

        candidates: list[PredictionResult] = []
        if self.isl.ready or custom_trainer.list_signs("isl")["classes"]:
            candidates.append(self.isl.predict(landmarks))
        if self.asl.ready or custom_trainer.list_signs("asl")["classes"]:
            candidates.append(self.asl.predict(landmarks, seq_buffer, rgb_image, hand_crop_rgb))
        if self.tracker.gesture_recognizer is not None and rgb_image is not None:
            u_label, u_conf = self.tracker.recognize_universal_gesture(rgb_image)
            candidates.append(PredictionResult(u_label, u_conf, "universal"))

        valid = [c for c in candidates if c.label]
        if not valid:
            return PredictionResult(None, 0.0, "auto")
        return max(valid, key=lambda c: c.confidence)


classifier_router = SignClassifierRouter(hand_tracker)

"""In-app custom sign calibration & instant geometric landmark training service."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import MODELS_DIR
from app.services.features import extract_two_hand_geometric_137

CUSTOM_DIR = MODELS_DIR / "custom"


class CustomSignTrainer:
    """Stores user-calibrated 1-hand & 2-hand landmark samples and trains instant classifiers."""

    def __init__(self, base_dir: Path = CUSTOM_DIR) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._models: dict[str, dict] = {}
        for mode in ("isl", "asl"):
            self._load_mode(mode)

    def _samples_path(self, mode: str) -> Path:
        return self.base_dir / f"{mode}_samples.json"

    def _model_path(self, mode: str) -> Path:
        return self.base_dir / f"{mode}_custom.joblib"

    def _load_samples(self, mode: str) -> dict[str, list[list[float]]]:
        path = self._samples_path(mode)
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {str(k): v for k, v in data.items() if isinstance(v, list)}
        except Exception:
            return {}

    def _save_samples(self, mode: str, samples: dict[str, list[list[float]]]) -> None:
        self._samples_path(mode).write_text(json.dumps(samples), encoding="utf-8")

    def _load_mode(self, mode: str) -> None:
        m_path = self._model_path(mode)
        if m_path.exists():
            try:
                self._models[mode] = joblib.load(m_path)
                return
            except Exception:
                pass
        samples = self._load_samples(mode)
        if samples:
            self._fit_and_save(mode, samples)

    def _fit_and_save(self, mode: str, samples: dict[str, list[list[float]]]) -> dict:
        if not samples:
            self._models.pop(mode, None)
            self._model_path(mode).unlink(missing_ok=True)
            return {"classes": [], "counts": {}, "total_samples": 0}

        rng = np.random.default_rng(7)
        X_list: list[np.ndarray] = []
        y_list: list[str] = []
        centroids: dict[str, np.ndarray] = {}
        counts: dict[str, int] = {}

        for label, vecs in samples.items():
            if not vecs:
                continue
            arr = np.asarray(vecs, dtype=np.float32)
            counts[label] = int(len(arr))
            mean_vec = np.mean(arr, axis=0)
            norm = float(np.linalg.norm(mean_vec))
            centroids[label] = mean_vec / max(norm, 1e-6)

            for v in arr:
                X_list.append(v)
                y_list.append(label)
                # Add slight Gaussian jitter augmentation for webcam robustness
                X_list.append(v + rng.normal(0.0, 0.015, size=v.shape).astype(np.float32))
                y_list.append(label)

        clf = None
        if len(counts) >= 2:
            X = np.stack(X_list, axis=0)
            y = np.array(y_list)
            clf = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("logreg", LogisticRegression(C=4.0, max_iter=500)),
                ]
            )
            clf.fit(X, y)

        bundle = {
            "clf": clf,
            "centroids": centroids,
            "counts": counts,
        }
        self._models[mode] = bundle
        joblib.dump(bundle, self._model_path(mode))
        return {
            "classes": sorted(counts.keys()),
            "counts": counts,
            "total_samples": sum(counts.values()),
        }

    def add_samples(
        self,
        mode: str,
        label: str,
        frames_landmarks: Sequence[Sequence[Sequence[Sequence[float]]]],
    ) -> dict:
        clean_mode = mode if mode in ("isl", "asl") else "isl"
        clean_label = label.strip()
        if not clean_label:
            raise ValueError("Sign label must not be empty.")

        extracted: list[list[float]] = []
        for hands in frames_landmarks:
            if not hands:
                continue
            vec = extract_two_hand_geometric_137(hands)
            extracted.append(vec.tolist())

        if not extracted:
            raise ValueError("No valid hand landmarks were recorded.")

        with self._lock:
            samples = self._load_samples(clean_mode)
            existing = samples.get(clean_label, [])
            # Keep up to 150 most recent frames per custom sign to stay snappy
            samples[clean_label] = (existing + extracted)[-150:]
            self._save_samples(clean_mode, samples)
            summary = self._fit_and_save(clean_mode, samples)
        return {"mode": clean_mode, "label": clean_label, "added": len(extracted), **summary}

    def delete_sign(self, mode: str, label: str) -> dict:
        clean_mode = mode if mode in ("isl", "asl") else "isl"
        with self._lock:
            samples = self._load_samples(clean_mode)
            samples.pop(label.strip(), None)
            self._save_samples(clean_mode, samples)
            summary = self._fit_and_save(clean_mode, samples)
        return {"mode": clean_mode, **summary}

    def reset(self, mode: str) -> dict:
        clean_mode = mode if mode in ("isl", "asl") else "isl"
        with self._lock:
            self._samples_path(clean_mode).unlink(missing_ok=True)
            summary = self._fit_and_save(clean_mode, {})
        return {"mode": clean_mode, **summary}

    def list_signs(self, mode: str) -> dict:
        clean_mode = mode if mode in ("isl", "asl") else "isl"
        bundle = self._models.get(clean_mode)
        if not bundle:
            return {"mode": clean_mode, "classes": [], "counts": {}, "total_samples": 0}
        counts = bundle.get("counts", {})
        return {
            "mode": clean_mode,
            "classes": sorted(counts.keys()),
            "counts": counts,
            "total_samples": sum(counts.values()),
        }

    def predict(self, mode: str, hands: Sequence[Sequence[Sequence[float]]]) -> tuple[str | None, float]:
        bundle = self._models.get(mode)
        if not bundle or not hands:
            return None, 0.0

        vec = extract_two_hand_geometric_137(hands)
        v_norm = vec / max(float(np.linalg.norm(vec)), 1e-6)
        centroids: dict[str, np.ndarray] = bundle.get("centroids", {})
        if not centroids:
            return None, 0.0

        # Check cosine similarity to nearest trained prototype first (prevents false positives on unseen shapes)
        best_proto_label = None
        best_sim = -1.0
        for lbl, c_vec in centroids.items():
            sim = float(np.dot(v_norm, c_vec))
            if sim > best_sim:
                best_sim = sim
                best_proto_label = lbl

        if best_sim < 0.86:
            return None, 0.0

        clf = bundle.get("clf")
        if clf is None:
            # Single custom class calibrated so far
            conf = float(np.clip((best_sim - 0.80) / 0.18, 0.0, 0.99))
            return best_proto_label, conf

        probs = clf.predict_proba(vec.reshape(1, -1))[0]
        idx = int(np.argmax(probs))
        pred_label = str(clf.classes_[idx])
        pred_conf = float(probs[idx])
        # Blend probability with prototype similarity so out-of-distribution gestures fall back cleanly
        if pred_conf < 0.65:
            return None, 0.0
        return pred_label, min(0.99, 0.5 * pred_conf + 0.5 * max(0.0, best_sim))


custom_trainer = CustomSignTrainer()

"""Download public ASL MediaPipe keypoint dataset and train a background-invariant MLP classifier."""

from __future__ import annotations

import csv
from pathlib import Path

import httpx
import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import MODELS_DIR
from app.services.features import single_hand_geometric_66

ASL_KEYPOINT_URL = (
    "https://raw.githubusercontent.com/Muhib-Mehdi/ASL-Recognition-System/"
    "main/model/keypoint_classifier/keypoint.csv"
)
ASL_LABEL_URL = (
    "https://raw.githubusercontent.com/Muhib-Mehdi/ASL-Recognition-System/"
    "main/model/keypoint_classifier/keypoint_classifier_label.csv"
)
OUT_DIR = MODELS_DIR / "asl_landmark"


def download_csv(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)


def train() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "keypoint.csv"
    lbl_path = OUT_DIR / "labels.csv"
    download_csv(ASL_KEYPOINT_URL, csv_path)
    download_csv(ASL_LABEL_URL, lbl_path)

    labels = [line.strip().lstrip("\ufeff") for line in lbl_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    X_raw: list[np.ndarray] = []
    y_raw: list[str] = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) != 43:
                continue
            cls_idx = int(float(row[0].strip()))
            if not (0 <= cls_idx < len(labels)):
                continue
            vec42 = np.array([float(v.strip()) for v in row[1:]], dtype=np.float32)
            X_raw.append(single_hand_geometric_66(vec42))
            y_raw.append(labels[cls_idx])

            # Mirror-augment horizontally so both left/right hands and mirrored webcams match
            mirrored = vec42.copy()
            mirrored[0::2] = -mirrored[0::2]
            X_raw.append(single_hand_geometric_66(mirrored))
            y_raw.append(labels[cls_idx])

    X = np.stack(X_raw, axis=0)
    y = np.array(y_raw)
    print(f"Loaded {len(X)} augmented samples across {len(set(y))} ASL classes.")

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(256, 128),
                    activation="relu",
                    alpha=1e-3,
                    batch_size=256,
                    learning_rate_init=1e-3,
                    max_iter=60,
                    early_stopping=True,
                    n_iter_no_change=8,
                    random_state=42,
                    verbose=True,
                ),
            ),
        ]
    )
    clf.fit(X_train, y_train)
    val_acc = accuracy_score(y_val, clf.predict(X_val))
    print(f"ASL Landmark MLP validation accuracy: {val_acc * 100:.2f}%")

    model_out = OUT_DIR / "asl_landmark_model.joblib"
    joblib.dump(clf, model_out)
    print(f"Saved trained ASL landmark model to {model_out}")


if __name__ == "__main__":
    train()

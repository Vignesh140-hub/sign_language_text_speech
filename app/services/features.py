"""Shared geometric hand feature extraction for sign classification & custom training."""

from __future__ import annotations

from typing import Sequence

import numpy as np

# Finger joint triples (base, mid, tip) for 15 curl angles
_JOINT_TRIPLES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4),       # Thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),       # Index
    (0, 9, 10), (9, 10, 11), (10, 11, 12), # Middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16), # Ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20), # Pinky
)

_FINGERTIPS: tuple[int, ...] = (4, 8, 12, 16, 20)


def normalize_hand_2d_42(hand_landmarks: Sequence[Sequence[float]], mirror_x: bool = False) -> np.ndarray:
    """Normalize 21 (x, y, ...) landmarks relative to wrist and max absolute span into [-1, 1]."""
    pts = np.asarray(hand_landmarks, dtype=np.float32)[:, :2].copy()
    if pts.shape[0] != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {pts.shape[0]}")
    if mirror_x:
        pts[:, 0] = -pts[:, 0]
    pts -= pts[0]
    flat = pts.reshape(-1)
    max_val = float(np.max(np.abs(flat)))
    if max_val > 1e-6:
        flat /= max_val
    return flat


def single_hand_geometric_66(vec42: np.ndarray) -> np.ndarray:
    """Expand a normalized 42-D (21x2) hand vector into 66 rotation/scale-resilient features."""
    pts = vec42.reshape(21, 2)
    palm_scale = float(np.linalg.norm(pts[9] - pts[0]))
    if palm_scale < 1e-5:
        palm_scale = 1.0

    # 5 fingertip-to-wrist distances normalized by palm size
    tip_wrist = np.array([np.linalg.norm(pts[t] - pts[0]) / palm_scale for t in _FINGERTIPS], dtype=np.float32)

    # 4 adjacent inter-fingertip distances
    inter_tip = np.array(
        [np.linalg.norm(pts[_FINGERTIPS[i + 1]] - pts[_FINGERTIPS[i]]) / palm_scale for i in range(4)],
        dtype=np.float32,
    )

    # 15 joint bend cosines
    angles = np.empty(len(_JOINT_TRIPLES), dtype=np.float32)
    for idx, (a, b, c) in enumerate(_JOINT_TRIPLES):
        v1 = pts[a] - pts[b]
        v2 = pts[c] - pts[b]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom > 1e-6:
            angles[idx] = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        else:
            angles[idx] = 0.0

    return np.concatenate([vec42.astype(np.float32), tip_wrist, inter_tip, angles])


def extract_two_hand_geometric_137(hands: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    """Build a 137-D feature vector supporting both 1-hand and 2-hand signs."""
    if not hands:
        return np.zeros(137, dtype=np.float32)

    # Sort hands deterministically left-to-right by wrist X so slot order is consistent
    ordered = sorted(hands[:2], key=lambda h: float(h[0][0]))
    f0 = single_hand_geometric_66(normalize_hand_2d_42(ordered[0]))

    if len(ordered) == 1:
        f1 = np.zeros(66, dtype=np.float32)
        meta = np.zeros(5, dtype=np.float32)  # [two_hands_flag=0, dx, dy, wrist_dist, tip_dist]
        return np.concatenate([f0, f1, meta])

    f1 = single_hand_geometric_66(normalize_hand_2d_42(ordered[1]))
    w0 = np.asarray(ordered[0][0][:2], dtype=np.float32)
    w1 = np.asarray(ordered[1][0][:2], dtype=np.float32)
    m0 = np.asarray(ordered[0][9][:2], dtype=np.float32)
    m1 = np.asarray(ordered[1][9][:2], dtype=np.float32)
    avg_palm = max(0.5 * (float(np.linalg.norm(m0 - w0)) + float(np.linalg.norm(m1 - w1))), 1e-4)

    dx = float((w1[0] - w0[0]) / avg_palm)
    dy = float((w1[1] - w0[1]) / avg_palm)
    wrist_dist = float(np.linalg.norm(w1 - w0) / avg_palm)
    idx0 = np.asarray(ordered[0][8][:2], dtype=np.float32)
    idx1 = np.asarray(ordered[1][8][:2], dtype=np.float32)
    tip_dist = float(np.linalg.norm(idx1 - idx0) / avg_palm)

    meta = np.array([1.0, dx, dy, wrist_dist, tip_dist], dtype=np.float32)
    return np.concatenate([f0, f1, meta])

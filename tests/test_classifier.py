"""Tests for MediaPipe normalization, pre-trained ISL/ASL inference, and stabilizer."""

import numpy as np

from app.services.custom_trainer import CustomSignTrainer
from app.services.features import extract_two_hand_geometric_137, single_hand_geometric_66
from app.services.hand_tracker import hand_tracker, normalize_hand_2d_42, normalize_two_hands_126
from app.services.sign_classifier import PredictionResult, SessionRecognizer, TemporalStabilizer, classifier_router


def _synthetic_hand() -> list[list[float]]:
    rng = np.random.default_rng(42)
    pts = np.linspace(0.2, 0.7, 21)[:, None] + rng.normal(0.0, 0.02, size=(21, 3))
    return pts.tolist()


def test_landmark_normalization_shapes_and_bounds():
    hand = _synthetic_hand()
    vec42 = normalize_hand_2d_42(hand)
    assert vec42.shape == (42,)
    assert vec42[0] == 0.0 and vec42[1] == 0.0
    assert float(np.max(np.abs(vec42))) <= 1.0 + 1e-6

    vec126 = normalize_two_hands_126([hand])
    assert vec126.shape == (126,)
    assert np.allclose(vec126[63:], 0.0)


def test_pretrained_models_loaded_and_infer():
    health = classifier_router.get_health()
    assert health["mediapipe_ready"] is True
    assert health["isl_ready"] is True
    assert health["asl_ready"] is True
    assert health["universal_ready"] is True

    hand = _synthetic_hand()
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)

    isl_res = classifier_router.predict("isl", [hand], [], rgb)
    assert isl_res.mode == "isl"
    assert isl_res.label is not None

    seq = [normalize_two_hands_126([hand]) for _ in range(5)]
    asl_res = classifier_router.predict("asl", [hand], seq, rgb)
    assert asl_res.mode == "asl"
    assert asl_res.label is not None

    auto_res = classifier_router.predict("auto", [hand], seq, rgb)
    assert auto_res.label is not None


def test_temporal_stabilizer_hold_and_cooldown():
    stab = TemporalStabilizer(window=3, min_confidence=0.5, hold_seconds=0.5, cooldown_seconds=1.0)
    pred = PredictionResult(label="Hello", confidence=0.9, mode="asl")

    r1 = stab.update(pred, now=1.0)
    assert r1["committed_token"] is None
    assert r1["hold_progress"] == 0.0

    r2 = stab.update(pred, now=1.3)
    assert r2["hold_progress"] > 0.5
    assert r2["committed_token"] is None

    r3 = stab.update(pred, now=1.6)
    assert r3["committed_token"] == "Hello"

    # During cooldown, holding same sign should not duplicate commit
    r4 = stab.update(pred, now=2.1)
    assert r4["committed_token"] is None

    # After cooldown, it can commit again
    r5 = stab.update(pred, now=2.7)
    assert r5["committed_token"] == "Hello"


def test_session_recognizer_no_hands_resets_cleanly():
    session = SessionRecognizer(classifier_router)
    res = session.process_frame(landmarks=[], mode="isl")
    assert res["live_label"] is None
    assert res["hold_progress"] == 0.0


def test_mediapipe_blank_frame_returns_empty_landmarks():
    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    assert hand_tracker.extract_landmarks(blank) == []


def test_geometric_features_and_custom_trainer(tmp_path):
    hand1 = _synthetic_hand()
    hand2 = (np.array(hand1) + np.array([0.25, 0.0, 0.0])).tolist()

    v66 = single_hand_geometric_66(normalize_hand_2d_42(hand1))
    assert v66.shape == (66,)

    v137_one = extract_two_hand_geometric_137([hand1])
    v137_two = extract_two_hand_geometric_137([hand1, hand2])
    assert v137_one.shape == (137,)
    assert v137_two.shape == (137,)
    assert v137_one[132] == 0.0
    assert v137_two[132] == 1.0

    trainer = CustomSignTrainer(base_dir=tmp_path)
    res1 = trainer.add_samples("isl", "Hello", [[hand1] for _ in range(10)])
    assert res1["classes"] == ["Hello"]
    label1, conf1 = trainer.predict("isl", [hand1])
    assert label1 == "Hello"
    assert conf1 > 0.7

    res2 = trainer.add_samples("isl", "Water", [[hand1, hand2] for _ in range(10)])
    assert res2["classes"] == ["Hello", "Water"]
    label2, conf2 = trainer.predict("isl", [hand1, hand2])
    assert label2 == "Water"
    assert conf2 > 0.7

    trainer.reset("isl")
    assert trainer.list_signs("isl")["classes"] == []

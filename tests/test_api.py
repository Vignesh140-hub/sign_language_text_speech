"""Integration tests for FastAPI REST & WebSocket endpoints."""

import numpy as np
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_index_serves_html():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "SignBridge" in resp.text


def test_health_and_languages_endpoints():
    health = client.get("/api/health")
    assert health.status_code == 200
    data = health.json()
    assert data["status"] == "ok"
    assert data["models"]["isl_ready"] is True
    assert data["models"]["asl_ready"] is True
    assert data["models"]["mediapipe_ready"] is True

    langs = client.get("/api/languages")
    assert langs.status_code == 200
    lang_data = langs.json()
    assert lang_data["count"] == 23


def test_translate_and_tts_endpoints():
    tr = client.post("/api/translate", json={"text": "Hello", "target_lang": "en", "mode": "auto"})
    assert tr.status_code == 200
    assert tr.json()["translated_text"] == "Hello"

    tts = client.post("/api/tts", json={"text": "Hello", "target_lang": "en", "prefer_offline": True})
    assert tts.status_code == 200


def test_websocket_recognize():
    pts = np.linspace(0.2, 0.7, 21)[:, None] + np.zeros((21, 3))
    with client.websocket_connect("/ws/recognize") as ws:
        ws.send_json({"type": "set_mode", "mode": "isl"})
        ack = ws.receive_json()
        assert ack == {"type": "mode_ack", "mode": "isl"}

        ws.send_json({"type": "frame", "mode": "isl", "landmarks": [pts.tolist()]})
        pred = ws.receive_json()
        assert "live_label" in pred
        assert "hold_progress" in pred
        assert pred["detected_mode"] == "isl"


def test_custom_training_endpoints():
    pts = np.linspace(0.2, 0.7, 21)[:, None] + np.zeros((21, 3))
    res = client.post(
        "/api/custom/train",
        json={"mode": "asl", "label": "TestSign", "frames": [[pts.tolist()] for _ in range(5)]},
    )
    assert res.status_code == 200
    assert "TestSign" in res.json()["classes"]

    listed = client.get("/api/custom/asl")
    assert listed.status_code == 200
    assert "TestSign" in listed.json()["classes"]

    deleted = client.delete("/api/custom/asl/TestSign")
    assert deleted.status_code == 200
    assert "TestSign" not in deleted.json()["classes"]

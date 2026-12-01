# SignBridge — Sign Language to Text & Speech

Accessible, minimal web application that tracks hand movements using **Google MediaPipe** and converts **Indian Sign Language (ISL)**, **American Sign Language (ASL)**, and **Universal Gestures** into text and speech across **English + all 22 scheduled Indian languages**.

## Pre-trained Models Installed (Free & Open Source)
- **Hand Tracking & Universal Gestures:** Google MediaPipe `hand_landmarker.task` & `gesture_recognizer.task` + local `@mediapipe/tasks-vision` WASM bundle.
- **ISL (Indian Sign Language):** `Abs6187/isl-models` (`isl_rf_model.pkl`, 35 classes: `1–9`, `A–Z`).
- **ASL (American Sign Language):**
  - `namratha2412/asl-improved-recognition` (CNN + BiLSTM + Attention, 77 classes: `A–Z` + 51 common words).
  - `huzaifanasirrr/realtime-sign-language-translator` (ResNet18 static `A–Z`).
- **Translation (Online + Offline):** `deep-translator` (online) + `facebook/nllb-200-distilled-600M` (offline across all 22 Indian languages including Bodo).
- **Speech Synthesis (TTS):** `edge-tts` Indian neural voices, `gTTS`, macOS offline `say` fallback, and browser Web Speech API fallback.

## Setup (From Scratch)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python setup_models.py --with-offline-translator
```

## Running the App

```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in Chrome, Edge, or Safari and allow camera access.

## Re-downloading Models

```bash
.venv/bin/python setup_models.py --with-offline-translator
```

## Running Tests

```bash
.venv/bin/pytest -v
```

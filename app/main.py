"""FastAPI server for SignBridge Sign Language to Text & Speech."""

from __future__ import annotations

import os
import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import MODELS_DIR, SIGN_MODES, STATIC_DIR, SUPPORTED_LANGUAGES
from app.services.custom_trainer import custom_trainer
from app.services.sign_classifier import SessionRecognizer, classifier_router
from app.services.translator import TranslateMode, translator_service
from app.services.tts_service import tts_service

app = FastAPI(title="SignBridge — Sign Language to Text & Speech", version="1.1.0")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if MODELS_DIR.exists():
    app.mount("/models", StaticFiles(directory=str(MODELS_DIR)), name="models")


class TranslateRequest(BaseModel):
    text: str = Field(..., max_length=2000)
    target_lang: str = Field(default="hi", max_length=20)
    mode: TranslateMode = Field(default="auto")


class TTSRequest(BaseModel):
    text: str = Field(..., max_length=2000)
    target_lang: str = Field(default="hi", max_length=20)
    prefer_offline: bool = Field(default=False)


class CustomTrainRequest(BaseModel):
    mode: str = Field(..., pattern="^(isl|asl)$")
    label: str = Field(..., min_length=1, max_length=60)
    frames: list[list[list[list[float]]]]


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {
        "status": "ok",
        "models": classifier_router.get_health(),
        "translator": translator_service.get_status(),
        "sign_modes": list(SIGN_MODES.values()),
    }


@app.get("/api/languages")
async def list_languages() -> dict:
    return {
        "count": len(SUPPORTED_LANGUAGES),
        "languages": [lang.to_dict() for lang in SUPPORTED_LANGUAGES],
    }


@app.post("/api/translate")
async def translate_text(req: TranslateRequest) -> dict:
    return translator_service.translate(req.text, req.target_lang, mode=req.mode)


@app.post("/api/tts")
async def synthesize_speech(req: TTSRequest) -> Response:
    result = await tts_service.synthesize(req.text, req.target_lang, prefer_offline=req.prefer_offline)
    if result["mode"] == "audio":
        return Response(
            content=result["audio_bytes"],
            media_type=result["media_type"],
            headers={
                "X-TTS-Provider": str(result.get("provider", "")),
                "X-TTS-Voice": str(result.get("voice", "")),
            },
        )
    return JSONResponse(
        {
            "mode": result["mode"],
            "provider": result.get("provider"),
            "bcp47": result.get("bcp47"),
            "message": result.get("message"),
        }
    )


@app.get("/api/custom/{mode}")
async def list_custom_signs(mode: str) -> dict:
    if mode not in ("isl", "asl"):
        raise HTTPException(status_code=400, detail="Mode must be 'isl' or 'asl'.")
    return custom_trainer.list_signs(mode)


@app.post("/api/custom/train")
async def train_custom_sign(req: CustomTrainRequest) -> dict:
    try:
        return custom_trainer.add_samples(req.mode, req.label, req.frames)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/custom/{mode}/{label}")
async def delete_custom_sign(mode: str, label: str) -> dict:
    if mode not in ("isl", "asl"):
        raise HTTPException(status_code=400, detail="Mode must be 'isl' or 'asl'.")
    return custom_trainer.delete_sign(mode, label)


@app.delete("/api/custom/{mode}")
async def reset_custom_signs(mode: str) -> dict:
    if mode not in ("isl", "asl"):
        raise HTTPException(status_code=400, detail="Mode must be 'isl' or 'asl'.")
    return custom_trainer.reset(mode)


@app.websocket("/ws/recognize")
async def ws_recognize(websocket: WebSocket) -> None:
    await websocket.accept()
    session = SessionRecognizer(classifier_router)
    try:
        while True:
            payload = await websocket.receive_json()
            msg_type = payload.get("type", "frame")
            if msg_type == "set_mode":
                session.set_mode(str(payload.get("mode", "auto")))
                await websocket.send_json({"type": "mode_ack", "mode": session.mode})
                continue

            result = session.process_frame(
                landmarks=payload.get("landmarks"),
                image_b64=payload.get("image_b64"),
                hand_crop_b64=payload.get("hand_crop_b64"),
                handedness=payload.get("handedness"),
                mode=payload.get("mode"),
            )
            await websocket.send_json(result)
    except WebSocketDisconnect:
        return

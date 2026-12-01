"""Free Text-to-Speech (TTS) service for English and Indian languages."""

from __future__ import annotations

import io
import logging
import subprocess
import tempfile
from pathlib import Path

from app.config import LANGUAGE_MAP

logger = logging.getLogger(__name__)


class TTSService:
    """Synthesizes speech using free edge-tts, gTTS, and macOS offline fallback."""

    async def synthesize(self, text: str, target_lang: str, prefer_offline: bool = False) -> dict:
        clean_text = (text or "").strip()
        if not clean_text:
            return {"mode": "empty", "audio_bytes": b"", "media_type": "audio/mpeg", "message": "No text to speak."}

        lang_cfg = LANGUAGE_MAP.get(target_lang, LANGUAGE_MAP["en"])

        # 1. Online neural voice via edge-tts (best quality for Indian languages)
        if not prefer_offline and lang_cfg.edge_voice:
            try:
                import edge_tts

                communicate = edge_tts.Communicate(clean_text, lang_cfg.edge_voice)
                chunks: list[bytes] = []
                async for item in communicate.stream():
                    if item["type"] == "audio":
                        chunks.append(item["data"])
                audio_bytes = b"".join(chunks)
                if audio_bytes:
                    return {
                        "mode": "audio",
                        "provider": "edge-tts",
                        "voice": lang_cfg.edge_voice,
                        "audio_bytes": audio_bytes,
                        "media_type": "audio/mpeg",
                    }
            except Exception as exc:
                logger.warning("edge-tts failed for %s: %s", lang_cfg.code, exc)

        # 2. Online fallback via gTTS
        if not prefer_offline and lang_cfg.gtts_code:
            try:
                from gtts import gTTS

                buf = io.BytesIO()
                tts = gTTS(text=clean_text, lang=lang_cfg.gtts_code, slow=False)
                tts.write_to_fp(buf)
                audio_bytes = buf.getvalue()
                if audio_bytes:
                    return {
                        "mode": "audio",
                        "provider": "gtts",
                        "voice": lang_cfg.gtts_code,
                        "audio_bytes": audio_bytes,
                        "media_type": "audio/mpeg",
                    }
            except Exception as exc:
                logger.warning("gTTS failed for %s: %s", lang_cfg.code, exc)

        # 3. Offline macOS `say` synthesis (AIFF/M4A) for supported Indian/English voices
        if prefer_offline or lang_cfg.code == "en":
            offline_bytes = self._try_macos_say(clean_text, lang_cfg.bcp47)
            if offline_bytes:
                return {
                    "mode": "audio",
                    "provider": "macos-say-offline",
                    "voice": lang_cfg.bcp47,
                    "audio_bytes": offline_bytes,
                    "media_type": "audio/mp4",
                }

        # 4. Graceful browser Web Speech API or text-only indicator
        return {
            "mode": "browser_fallback" if lang_cfg.has_server_tts or lang_cfg.code == "en" else "text_only",
            "provider": "browser_speech_synthesis",
            "bcp47": lang_cfg.bcp47,
            "audio_bytes": b"",
            "message": (
                f"Using browser speech synthesis for {lang_cfg.name}."
                if lang_cfg.has_server_tts or lang_cfg.code == "en"
                else f"No free TTS voice is available for {lang_cfg.name}; showing translated text."
            ),
        }

    def _try_macos_say(self, text: str, bcp47: str) -> bytes | None:
        """Attempt offline macOS speech synthesis to m4a bytes if `say` is present."""
        voice_map = {
            "en-IN": "Rishi",
            "hi-IN": "Lekha",
        }
        voice = voice_map.get(bcp47)
        if not voice:
            return None
        try:
            with tempfile.NamedTemporaryFile(suffix=".m4a", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                proc = subprocess.run(
                    ["say", "-v", voice, "-o", str(tmp_path), "--data-format=aac", text],
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
                if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
                    return tmp_path.read_bytes()
            finally:
                tmp_path.unlink(missing_ok=True)
        except Exception:
            return None
        return None


tts_service = TTSService()

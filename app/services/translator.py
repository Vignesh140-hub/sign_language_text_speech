"""Free online (deep-translator) and offline (NLLB-200) translation service."""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal

from app.config import LANGUAGE_MAP, MODELS_DIR, NLLB_MODEL_ID

logger = logging.getLogger(__name__)

TranslateMode = Literal["auto", "online", "offline"]
NLLB_LOCAL_DIR = MODELS_DIR / "nllb-200-distilled-600M"


class TranslationService:
    """Translates English sign output to English and all 22 Indian languages."""

    def __init__(self) -> None:
        self._nllb_lock = threading.Lock()
        self._nllb_tokenizer = None
        self._nllb_model = None
        self._nllb_load_error: str | None = None

    def is_offline_model_available(self) -> bool:
        """Check whether NLLB-200 weights are cached locally or in HF cache."""
        if NLLB_LOCAL_DIR.exists() and any(NLLB_LOCAL_DIR.iterdir()):
            return True
        hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
        if hf_cache.exists():
            return any(p.name == "models--facebook--nllb-200-distilled-600M" for p in hf_cache.iterdir())
        return False

    def get_status(self) -> dict:
        return {
            "online_provider": "deep-translator (Google Translate)",
            "offline_model": NLLB_MODEL_ID,
            "offline_available": self.is_offline_model_available(),
            "offline_loaded": self._nllb_model is not None,
            "offline_error": self._nllb_load_error,
        }

    def _load_offline_model(self) -> bool:
        if self._nllb_model is not None:
            return True
        with self._nllb_lock:
            if self._nllb_model is not None:
                return True
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                source = str(NLLB_LOCAL_DIR) if NLLB_LOCAL_DIR.exists() and any(NLLB_LOCAL_DIR.iterdir()) else NLLB_MODEL_ID
                local_only = NLLB_LOCAL_DIR.exists() and any(NLLB_LOCAL_DIR.iterdir())
                logger.info("Loading offline translation model from %s", source)
                self._nllb_tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
                self._nllb_model = AutoModelForSeq2SeqLM.from_pretrained(source, local_files_only=local_only)
                self._nllb_model.eval()
                self._nllb_load_error = None
                return True
            except Exception as exc:
                self._nllb_load_error = str(exc)
                logger.warning("Offline NLLB model load failed: %s", exc)
                return False

    @lru_cache(maxsize=512)
    def _translate_online_cached(self, text: str, gtrans_code: str) -> str:
        from deep_translator import GoogleTranslator

        result = GoogleTranslator(source="en", target=gtrans_code).translate(text)
        return result or text

    @lru_cache(maxsize=512)
    def _translate_offline_cached(self, text: str, nllb_code: str) -> str:
        if not self._load_offline_model():
            raise RuntimeError(self._nllb_load_error or "Offline NLLB model unavailable")
        import torch

        assert self._nllb_tokenizer is not None and self._nllb_model is not None
        self._nllb_tokenizer.src_lang = "eng_Latn"
        inputs = self._nllb_tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        forced_bos_token_id = self._nllb_tokenizer.convert_tokens_to_ids(nllb_code)
        with torch.no_grad():
            generated = self._nllb_model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                max_new_tokens=256,
            )
        return self._nllb_tokenizer.batch_decode(generated, skip_special_tokens=True)[0]

    def translate(self, text: str, target_lang: str, mode: TranslateMode = "auto") -> dict:
        clean_text = (text or "").strip()
        lang_cfg = LANGUAGE_MAP.get(target_lang, LANGUAGE_MAP["en"])

        if not clean_text or lang_cfg.code == "en":
            return {
                "source_text": clean_text,
                "translated_text": clean_text,
                "target_lang": lang_cfg.code,
                "language_name": lang_cfg.name,
                "provider_used": "identity",
                "warning": None,
            }

        # Online path
        if mode in ("online", "auto") and lang_cfg.gtrans_code:
            try:
                translated = self._translate_online_cached(clean_text, lang_cfg.gtrans_code)
                return {
                    "source_text": clean_text,
                    "translated_text": translated,
                    "target_lang": lang_cfg.code,
                    "language_name": lang_cfg.name,
                    "provider_used": "online",
                    "warning": None,
                }
            except Exception as exc:
                logger.warning("Online translation failed for %s: %s", lang_cfg.code, exc)
                if mode == "online":
                    return {
                        "source_text": clean_text,
                        "translated_text": clean_text,
                        "target_lang": lang_cfg.code,
                        "language_name": lang_cfg.name,
                        "provider_used": "fallback_english",
                        "warning": f"Online translation failed ({exc}). Switch to Offline or Auto mode if cached.",
                    }

        # Offline NLLB-200 path (supports all 22 Indian languages including Bodo)
        if mode in ("offline", "auto"):
            if self.is_offline_model_available() or mode == "offline":
                try:
                    translated = self._translate_offline_cached(clean_text, lang_cfg.nllb_code)
                    return {
                        "source_text": clean_text,
                        "translated_text": translated,
                        "target_lang": lang_cfg.code,
                        "language_name": lang_cfg.name,
                        "provider_used": "offline_nllb",
                        "warning": None,
                    }
                except Exception as exc:
                    logger.warning("Offline translation failed for %s: %s", lang_cfg.code, exc)
                    return {
                        "source_text": clean_text,
                        "translated_text": clean_text,
                        "target_lang": lang_cfg.code,
                        "language_name": lang_cfg.name,
                        "provider_used": "fallback_english",
                        "warning": f"Offline translation unavailable: {exc}",
                    }

        return {
            "source_text": clean_text,
            "translated_text": clean_text,
            "target_lang": lang_cfg.code,
            "language_name": lang_cfg.name,
            "provider_used": "fallback_english",
            "warning": f"{lang_cfg.name} requires the offline NLLB-200 model for translation.",
        }


translator_service = TranslationService()

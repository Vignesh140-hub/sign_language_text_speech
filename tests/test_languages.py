"""Tests for English + all 22 Eighth Schedule Indian languages configuration."""

from app.config import LANGUAGE_MAP, SUPPORTED_LANGUAGES
from app.services.translator import translator_service


def test_all_22_indian_languages_plus_english_registered():
    assert len(SUPPORTED_LANGUAGES) == 23
    expected_names = {
        "English (India)",
        "Hindi",
        "Bengali",
        "Telugu",
        "Marathi",
        "Tamil",
        "Urdu",
        "Gujarati",
        "Kannada",
        "Malayalam",
        "Odia",
        "Punjabi",
        "Assamese",
        "Maithili",
        "Santali",
        "Kashmiri",
        "Nepali",
        "Sindhi",
        "Konkani",
        "Dogri",
        "Manipuri (Meitei)",
        "Sanskrit",
        "Bodo",
    }
    assert {lang.name for lang in SUPPORTED_LANGUAGES} == expected_names
    for lang in SUPPORTED_LANGUAGES:
        assert lang.nllb_code
        assert lang.bcp47
        assert lang.native_name


def test_identity_english_translation():
    res = translator_service.translate("Hello", "en", mode="auto")
    assert res["translated_text"] == "Hello"
    assert res["provider_used"] == "identity"


def test_language_lookup_defaults_cleanly():
    assert "hi" in LANGUAGE_MAP
    assert LANGUAGE_MAP["hi"].edge_voice == "hi-IN-SwaraNeural"
    assert LANGUAGE_MAP["ta"].edge_voice == "ta-IN-PallaviNeural"
    assert LANGUAGE_MAP["brx"].nllb_code == "brx_Deva"


def test_offline_nllb_translation_works_for_hindi_and_bodo():
    assert translator_service.is_offline_model_available() is True
    hi_res = translator_service.translate("Hello", "hi", mode="offline")
    assert hi_res["provider_used"] == "offline_nllb"
    assert hi_res["translated_text"] != ""

    brx_res = translator_service.translate("Hello", "brx", mode="offline")
    assert brx_res["provider_used"] == "offline_nllb"
    assert brx_res["translated_text"] != ""

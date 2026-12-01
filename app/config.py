"""Central configuration, model paths, and Indian language metadata."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR / "app"
MODELS_DIR = APP_DIR / "models"
STATIC_DIR = APP_DIR / "static"
VENDOR_DIR = STATIC_DIR / "vendor" / "mediapipe"

MEDIAPIPE_HAND_TASK = MODELS_DIR / "hand_landmarker.task"
MEDIAPIPE_GESTURE_TASK = MODELS_DIR / "gesture_recognizer.task"
ISL_MODEL_DIR = MODELS_DIR / "isl"
ASL_MODEL_DIR = MODELS_DIR / "asl"
ASL_STATIC_MODEL_DIR = MODELS_DIR / "asl_static"
NLLB_MODEL_ID = "facebook/nllb-200-distilled-600M"

# Recognition tuning defaults
DEFAULT_MIN_CONFIDENCE = 0.45
HOLD_COMMIT_SECONDS = 0.85
HOLD_COOLDOWN_SECONDS = 1.15
SMOOTHING_WINDOW = 5
SEQUENCE_LENGTH = 30


@dataclass(frozen=True)
class LanguageConfig:
    """Metadata for a supported output language."""

    code: str
    name: str
    native_name: str
    gtrans_code: str | None
    nllb_code: str
    edge_voice: str | None
    gtts_code: str | None
    bcp47: str

    @property
    def has_server_tts(self) -> bool:
        return bool(self.edge_voice or self.gtts_code)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["has_server_tts"] = self.has_server_tts
        return data


# English + all 22 Eighth Schedule Indian languages
SUPPORTED_LANGUAGES: tuple[LanguageConfig, ...] = (
    LanguageConfig("en", "English (India)", "English", "en", "eng_Latn", "en-IN-NeerjaNeural", "en", "en-IN"),
    LanguageConfig("hi", "Hindi", "हिन्दी", "hi", "hin_Deva", "hi-IN-SwaraNeural", "hi", "hi-IN"),
    LanguageConfig("bn", "Bengali", "বাংলা", "bn", "ben_Beng", "bn-IN-TanishaaNeural", "bn", "bn-IN"),
    LanguageConfig("te", "Telugu", "తెలుగు", "te", "tel_Telu", "te-IN-ShrutiNeural", "te", "te-IN"),
    LanguageConfig("mr", "Marathi", "मराठी", "mr", "mar_Deva", "mr-IN-AarohiNeural", "mr", "mr-IN"),
    LanguageConfig("ta", "Tamil", "தமிழ்", "ta", "tam_Taml", "ta-IN-PallaviNeural", "ta", "ta-IN"),
    LanguageConfig("ur", "Urdu", "اردو", "ur", "urd_Arab", "ur-IN-GulNeural", "ur", "ur-IN"),
    LanguageConfig("gu", "Gujarati", "ગુજરાતી", "gu", "guj_Gujr", "gu-IN-DhwaniNeural", "gu", "gu-IN"),
    LanguageConfig("kn", "Kannada", "ಕನ್ನಡ", "kn", "kan_Knda", "kn-IN-SapnaNeural", "kn", "kn-IN"),
    LanguageConfig("ml", "Malayalam", "മലയാളം", "ml", "mal_Mlym", "ml-IN-SobhanaNeural", "ml", "ml-IN"),
    LanguageConfig("or", "Odia", "ଓଡ଼ିଆ", "or", "ory_Orya", "or-IN-SubhasiniNeural", None, "or-IN"),
    LanguageConfig("pa", "Punjabi", "ਪੰਜਾਬੀ", "pa", "pan_Guru", "pa-IN-VaaniNeural", "pa", "pa-IN"),
    LanguageConfig("as", "Assamese", "অসমীয়া", "as", "asm_Beng", "as-IN-YashicaNeural", None, "as-IN"),
    LanguageConfig("mai", "Maithili", "मैथिली", "mai", "mai_Deva", None, None, "mai-IN"),
    LanguageConfig("sat", "Santali", "ᱥᱟᱱᱛᱟᱲᱤ", "sat", "sat_Olck", None, None, "sat-IN"),
    LanguageConfig("ks", "Kashmiri", "कॉशुर / کٲشُر", "ks", "kas_Arab", None, None, "ks-IN"),
    LanguageConfig("ne", "Nepali", "नेपाली", "ne", "npi_Deva", None, "ne", "ne-NP"),
    LanguageConfig("sd", "Sindhi", "سنڌي", "sd", "snd_Arab", None, None, "sd-IN"),
    LanguageConfig("gom", "Konkani", "कोंकणी", "gom", "gom_Deva", None, None, "gom-IN"),
    LanguageConfig("doi", "Dogri", "डोगरी", "doi", "doi_Deva", None, None, "doi-IN"),
    LanguageConfig("mni", "Manipuri (Meitei)", "মৈতৈলোন্", "mni-Mtei", "mni_Beng", None, None, "mni-IN"),
    LanguageConfig("sa", "Sanskrit", "संस्कृतम्", "sa", "san_Deva", None, None, "sa-IN"),
    LanguageConfig("brx", "Bodo", "बड़ो", None, "brx_Deva", None, None, "brx-IN"),
)

LANGUAGE_MAP: dict[str, LanguageConfig] = {lang.code: lang for lang in SUPPORTED_LANGUAGES}

SIGN_MODES: dict[str, dict[str, str]] = {
    "isl": {
        "id": "isl",
        "name": "ISL (Indian Sign Language)",
        "short": "ISL",
        "description": "Indian Sign Language recognition using pre-trained ISL model & MediaPipe landmarks.",
    },
    "asl": {
        "id": "asl",
        "name": "ASL (American Sign Language)",
        "short": "ASL",
        "description": "American Sign Language fingerspelling (A–Z) & common conversational signs.",
    },
    "universal": {
        "id": "universal",
        "name": "Universal Gestures",
        "short": "Universal",
        "description": "Google MediaPipe universal hand gestures (Yes, No, Hello, Wait, Peace, I Love You).",
    },
    "auto": {
        "id": "auto",
        "name": "Auto-Detect (Beta)",
        "short": "Auto",
        "description": "Automatically scores ISL, ASL, and Universal models and picks the highest confidence match.",
    },
}

"""Download free Google MediaPipe assets and pre-trained ISL/ASL/NLLB models."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download

from app.config import (
    ASL_MODEL_DIR,
    ASL_STATIC_MODEL_DIR,
    ISL_MODEL_DIR,
    MEDIAPIPE_GESTURE_TASK,
    MEDIAPIPE_HAND_TASK,
    MODELS_DIR,
    NLLB_MODEL_ID,
    VENDOR_DIR,
)

MEDIAPIPE_URLS = {
    MEDIAPIPE_HAND_TASK: (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    MEDIAPIPE_GESTURE_TASK: (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
        "gesture_recognizer/float16/1/gesture_recognizer.task"
    ),
}

VENDOR_MEDIAPIPE_FILES = {
    VENDOR_DIR / "vision_bundle.mjs": "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs",
    VENDOR_DIR / "wasm" / "vision_wasm_internal.js": "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/vision_wasm_internal.js",
    VENDOR_DIR / "wasm" / "vision_wasm_internal.wasm": "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/vision_wasm_internal.wasm",
    VENDOR_DIR / "wasm" / "vision_wasm_nosimd_internal.js": "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/vision_wasm_nosimd_internal.js",
    VENDOR_DIR / "wasm" / "vision_wasm_nosimd_internal.wasm": "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm/vision_wasm_nosimd_internal.wasm",
}


def download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [ok] {dest.name} (cached)")
        return
    print(f"  [downloading] {url} -> {dest}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0, headers={"User-Agent": "SignBridge-Setup/1.0"}) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as out:
            for chunk in resp.iter_bytes():
                out.write(chunk)


def download_hf_files(repo_id: str, filenames: list[str], dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for fname in filenames:
        target = dest_dir / Path(fname).name
        if target.exists() and target.stat().st_size > 0:
            print(f"  [ok] {repo_id}/{fname} (cached)")
            continue
        print(f"  [hf] {repo_id}/{fname}")
        cached = hf_hub_download(repo_id=repo_id, filename=fname)
        shutil.copy2(cached, target)


def download_offline_translator() -> None:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    dest = MODELS_DIR / "nllb-200-distilled-600M"
    if dest.exists() and any(dest.iterdir()):
        print(f"  [ok] {NLLB_MODEL_ID} (cached at {dest})")
        return
    print(f"  [hf] Downloading offline translator {NLLB_MODEL_ID}...")
    dest.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL_ID)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL_ID)
    tokenizer.save_pretrained(dest)
    model.save_pretrained(dest)
    print(f"  [ok] Saved offline translator to {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pre-trained MediaPipe & Sign Language models.")
    parser.add_argument(
        "--with-offline-translator",
        action="store_true",
        help="Also download facebook/nllb-200-distilled-600M (~2.4 GB) for 100% offline Indian language translation.",
    )
    args = parser.parse_args()

    print("1/4 Downloading Google MediaPipe Task models...")
    for dest, url in MEDIAPIPE_URLS.items():
        download_url(url, dest)

    print("2/4 Caching MediaPipe Tasks Vision JS/WASM assets locally...")
    for dest, url in VENDOR_MEDIAPIPE_FILES.items():
        try:
            download_url(url, dest)
        except Exception as exc:
            print(f"  [warn] Could not cache {dest.name} ({exc}); browser will use CDN fallback.")

    print("3/4 Downloading pre-trained ISL model (Abs6187/isl-models)...")
    download_hf_files(
        "Abs6187/isl-models",
        ["isl_rf_model.pkl", "config.json", "metadata.json", "README.md"],
        ISL_MODEL_DIR,
    )

    print("4/4 Downloading pre-trained ASL models (namratha2412 + huzaifanasirrr)...")
    download_hf_files(
        "namratha2412/asl-improved-recognition",
        ["best_model.pth", "label_encoder_classes.npy", "model_config.json", "README.md"],
        ASL_MODEL_DIR,
    )
    download_hf_files(
        "huzaifanasirrr/realtime-sign-language-translator",
        ["best_model.pth", "class_mapping.json", "config.json", "README.md"],
        ASL_STATIC_MODEL_DIR,
    )

    if args.with_offline_translator:
        print("5/5 Downloading offline NLLB-200 translator...")
        download_offline_translator()

    asl_lm_path = MODELS_DIR / "asl_landmark" / "asl_landmark_model.joblib"
    if not asl_lm_path.exists():
        print("Training background-invariant ASL geometric landmark model...")
        from train_asl_landmark import train as train_asl_landmark

        train_asl_landmark()

    print("Done! All requested models are ready.")


if __name__ == "__main__":
    main()

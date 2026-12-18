"""Local, configurable screening settings. Conservative defaults are not calibrated."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

def env_float(name, default):
    try:
        return float(os.getenv(name, default))
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric.") from exc

MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000
MIN_IMAGE_SIDE = 64
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
CLIP_MODEL = os.getenv("CLIP_MODEL", str(MODEL_DIR / "clip_guard") if (MODEL_DIR / "clip_guard" / "config.json").is_file() else "openai/clip-vit-base-patch32")
LEAF_MARGIN = env_float("LEAF_MARGIN", "2.0")
TOMATO_MARGIN = env_float("TOMATO_MARGIN", "0.5")
MIN_DISEASE_CONFIDENCE = env_float("MIN_DISEASE_CONFIDENCE", "0.70")
MIN_DISEASE_MARGIN = env_float("MIN_DISEASE_MARGIN", "0.15")
PORT = int(os.getenv("PORT", "5000"))
if not (0 <= MIN_DISEASE_CONFIDENCE <= 1 and 0 <= MIN_DISEASE_MARGIN <= 1):
    raise ValueError("Disease confidence and margin must be between zero and one.")

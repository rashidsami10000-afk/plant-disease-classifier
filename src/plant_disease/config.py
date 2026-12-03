"""Shared configuration and constants."""

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
IMAGE_DIR = DATA_DIR / "color"
ARTIFACTS_DIR = ROOT / "artifacts"
ASSETS_DIR = ROOT / "assets"

IMAGE_SIZE = 160
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

for _d in (DATA_DIR, ARTIFACTS_DIR, ASSETS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

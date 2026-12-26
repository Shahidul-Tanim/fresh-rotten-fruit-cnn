"""Shared settings, so every script and the app behave the same way."""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
MANIFEST = DATA / "manifest.csv"
MODEL_PATH = ROOT / "models" / "fruit_cnn.keras"
CLASSES = ["fresh", "rotten"]          # label 0, label 1
FRUITS = ["apple", "banana", "orange", "grape", "guava", "jujube", "pomegranate", "strawberry"]
IMG_SIZE, PER_CLASS, SEED = 128, 500, 42

def decode(raw: bytes):
    """Bytes -> RGB image of IMG_SIZE x IMG_SIZE, or None if corrupted."""
    if not raw:
        return None
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # OpenCV loads BGR
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

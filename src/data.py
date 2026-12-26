import csv
from pathlib import Path
import numpy as np
from config import MANIFEST, decode

def load(split):
    with open(MANIFEST) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    x = np.stack([decode(Path(r["path"]).read_bytes()) for r in rows]).astype("float32")
    y = np.array([int(r["label"]) for r in rows])
    return x, y, rows

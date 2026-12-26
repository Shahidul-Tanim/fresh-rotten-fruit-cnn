"""Select a balanced set of ORIGINAL images, split it, and explore it.
Usage: python src/prepare_data.py path/to/extracted_dataset"""
import csv, hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from config import *

def describe(path: Path, root: Path):
    """(label, fruit) from folder names; None for augmented or unlabelled files."""
    parts = [p.lower() for p in path.relative_to(root).parts]
    if any("aug" in p and "orig" not in p for p in parts):
        return None
    for part in reversed(parts):             # nearest folder wins
        found = [c for c in CLASSES if c in part]
        if len(found) == 1:
            text = "/".join(parts)
            fruit = next((f for f in FRUITS if f in text), "unknown")
            return CLASSES.index(found[0]), fruit
    return None

def dhash(img):
    """64-bit visual fingerprint: catches resized/re-saved copies."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (9, 8))
    return np.packbits(g[:, 1:] > g[:, :-1]).tobytes()

def main(source):
    root = Path(source).resolve()
    items, bad, seen = [], [], {}
    conflicts, duplicates = set(), 0
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        info = describe(p, root)
        if info is None:
            continue
        raw = p.read_bytes()
        img = decode(raw)
        if img is None:
            bad.append(str(p)); continue
        keys = [hashlib.md5(raw).hexdigest(), dhash(img)]
        old = next((seen[k] for k in keys if k in seen), None)
        if old is not None:
            duplicates += 1
            if old[1] != info[0]:
                conflicts.add(old[0])        # same picture, two labels
            continue
        for k in keys:
            seen[k] = (len(items), info[0])
        h, w = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR).shape[:2]
        items.append(dict(path=str(p), label=info[0], fruit=info[1],
                          width=w, height=h, format=p.suffix.lower()))
    items = [x for i, x in enumerate(items) if i not in conflicts]

    rng, chosen = random.Random(SEED), []
    counts = [sum(x["label"] == c for x in items) for c in (0, 1)]
    target = min(PER_CLASS, *counts)
    if target < 20:
        sys.exit(f"Too few images found {counts}. Check the folder path and names.")
    for label in (0, 1):
        groups = defaultdict(list)
        for x in items:
            if x["label"] == label:
                groups[x["fruit"]].append(x)
        for g in groups.values():
            rng.shuffle(g)
        picked = []
        while len(picked) < target:          # round-robin over fruit types
            for name in sorted(groups):
                if groups[name] and len(picked) < target:
                    picked.append(groups[name].pop())
        chosen += picked

    strata = lambda rows: [f'{r["label"]}_{r["fruit"]}' for r in rows]
    def split(rows, size):
        try:
            return train_test_split(rows, test_size=size, random_state=SEED, stratify=strata(rows))
        except ValueError:                   # a fruit group is too small
            return train_test_split(rows, test_size=size, random_state=SEED,
                                    stratify=[r["label"] for r in rows])
    train, rest = split(chosen, 0.30)
    val, test = split(rest, 0.50)
    for name, rows in (("train", train), ("val", val), ("test", test)):
        for r in rows:
            r["split"] = name

    DATA.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(chosen[0])); out.writeheader(); out.writerows(chosen)
    summary = dict(usable_per_class=dict(zip(CLASSES, counts)), selected_per_class=target,
        corrupted=len(bad), duplicates=duplicates, label_conflicts=len(conflicts),
        splits=dict(Counter(r["split"] for r in chosen)),
        fruits=dict(Counter(f'{CLASSES[r["label"]]}_{r["fruit"]}' for r in chosen)),
        formats=dict(Counter(r["format"] for r in chosen)),
        width_range=[min(r["width"] for r in chosen), max(r["width"] for r in chosen)],
        height_range=[min(r["height"] for r in chosen), max(r["height"] for r in chosen)])
    (RESULTS / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    plt.figure(); plt.bar(CLASSES, [target, target]); plt.title("Selected images per class")
    plt.savefig(RESULTS / "class_distribution.png"); plt.close()
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.5))
    for label, row in enumerate(axes):
        for ax, r in zip(row, rng.sample([c for c in chosen if c["label"] == label], 6)):
            ax.imshow(decode(Path(r["path"]).read_bytes())); ax.axis("off")
            ax.set_title(f'{CLASSES[label]} {r["fruit"]}', fontsize=8)
    fig.tight_layout(); fig.savefig(RESULTS / "samples.png"); plt.close(fig)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])

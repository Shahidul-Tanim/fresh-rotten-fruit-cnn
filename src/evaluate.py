"""Test-set metrics and figures; writes real results into README.md."""
import json, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from config import *
from data import load

def grid(x, y, p, idx, name):
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, idx):
        pred = int(p[i] >= 0.5)
        ax.imshow(x[i].astype("uint8"))
        ax.set_title(f"true {CLASSES[y[i]]} / pred {CLASSES[pred]}\n"
                     f"{max(p[i], 1 - p[i]):.1%}", fontsize=8)
    if len(idx) == 0:
        axes[0, 0].text(0, 0.5, "No examples")
    fig.tight_layout(); fig.savefig(RESULTS / name); plt.close(fig)

x, y, rows = load("test")
p = tf.keras.models.load_model(MODEL_PATH).predict(x).ravel()
pred = (p >= 0.5).astype(int)
acc = accuracy_score(y, pred)
report = classification_report(y, pred, target_names=CLASSES, digits=4)
cm = confusion_matrix(y, pred, labels=[0, 1])
(RESULTS / "metrics.txt").write_text(f"Test accuracy: {acc:.4f}\n\n{report}")

ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues")
plt.savefig(RESULTS / "confusion_matrix.png"); plt.close()

h = json.loads((RESULTS / "history.json").read_text())
for key in ("accuracy", "loss"):
    plt.figure()
    plt.plot(h[key], label="training"); plt.plot(h["val_" + key], label="validation")
    plt.xlabel("epoch"); plt.ylabel(key); plt.legend()
    plt.savefig(RESULTS / f"{key}_curve.png"); plt.close()

rng = np.random.default_rng(SEED)
grid(x, y, p, rng.permutation(np.where(pred == y)[0])[:8], "correct.png")
grid(x, y, p, np.where(pred != y)[0][:8], "incorrect.png")
grid(x, y, p, rng.permutation(len(y))[:8], "sample_predictions.png")

per_fruit = "\n".join(
    f"| {f} | {np.mean(pred[m] == y[m]):.1%} | {m.sum()} |"
    for f in sorted({r["fruit"] for r in rows})
    for m in [np.array([r["fruit"] == f for r in rows])])
(tn, fp), (fn, tp) = cm
block = f"""**Test accuracy: {acc:.2%}** on {len(y)} unseen images.

```
{report}```

Reading the matrix: {tn} fresh and {tp} rotten images were correct. {fp} fresh images
were called rotten, and {fn} rotten images were called fresh.

| Fruit | Accuracy | Test images |
|---|---|---|
{per_fruit}"""
readme = ROOT / "README.md"
readme.write_text(re.sub(r"(<!-- RESULTS -->).*?(<!-- /RESULTS -->)",
    lambda m: f"{m[1]}\n{block}\n{m[2]}", readme.read_text(), flags=re.S))
print(block)

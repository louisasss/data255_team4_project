"""Annotated success/failure examples for the reference baseline (validation set).
Uses the saved predictions from src/confusion.py
(logreg, 50 images/class, seed 1) for RGB, RGB+NIR and all 13 bands.
Run from the project root:
    python -m src.error_gallery
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import CLASSES

RGB_IDX = [3, 2, 1]
NIR_IDX = 7
PRED_DIR = Path("results/predictions")
TAG = "logreg_{bands}_b50_s1_val.npz"
SHORT = {"HerbaceousVegetation": "HerbVeg", "PermanentCrop": "PermCrop"}

GROUPS = [
    ("Fixed by NIR", "Forest",
     lambda t, r, n, a: (r == CLASSES.index("SeaLake")) & (n == t)),
    ("Fixed by NIR", "Highway",
     lambda t, r, n, a: (r == CLASSES.index("River")) & (n == t)),
    ("Wrong in all three", "PermanentCrop",
     lambda t, r, n, a: (r == CLASSES.index("AnnualCrop")) & (n != t) & (a != t)),
    ("Correct in all three", "SeaLake",
     lambda t, r, n, a: (r == t) & (n == t) & (a == t)),
]
PER_GROUP = 2


def short(c):
    return SHORT.get(c, c)


def load_preds():
    p = {b: np.load(PRED_DIR / TAG.format(bands=b)) for b in ["rgb", "rgb_nir", "all"]}
    y_true = p["rgb"]["y_true"]
    for b in p:
        assert np.array_equal(p[b]["y_true"], y_true), "prediction files do not line up"
    return y_true, p["rgb"]["y_pred"], p["rgb_nir"]["y_pred"], p["all"]["y_pred"]


def pick(y_true, r, n, a, seed=0):
    rng = np.random.default_rng(seed)
    chosen = []
    for title, cls, rule in GROUPS:
        mask = (y_true == CLASSES.index(cls)) & rule(y_true, r, n, a)
        idx = np.flatnonzero(mask)
        print(f"{title:22s} {cls:15s} candidates: {len(idx)}")
        take = rng.choice(idx, size=min(PER_GROUP, len(idx)), replace=False) if len(idx) else []
        chosen += [(title, int(i)) for i in sorted(take)]
    return chosen


def mark(pred, true):
    return f"{short(CLASSES[pred])} {'✓' if pred == true else '✗'}"


def plot(dataset, chosen, y_true, r, n, a, out_path="results/figures/error_gallery_logreg_b50_s1_val.png"):
    imgs = [dataset[i]["image"].numpy().astype(np.float32) for _, i in chosen]
    rng_ = {b: np.percentile(np.stack([im[b] for im in imgs]), [2, 98]) for b in RGB_IDX + [NIR_IDX]}
    stretch = lambda x, b: np.clip((x - rng_[b][0]) / (rng_[b][1] - rng_[b][0] + 1e-8), 0, 1)

    k = len(chosen)
    fig, axes = plt.subplots(2, k, figsize=(1.6 * k, 4.7))
    for col, ((title, i), img) in enumerate(zip(chosen, imgs)):
        t = y_true[i]
        axes[0, col].imshow(np.stack([stretch(img[b], b) for b in RGB_IDX], axis=-1))
        axes[1, col].imshow(stretch(img[NIR_IDX], NIR_IDX), cmap="gray")
        axes[0, col].set_title(f"{title}\nTrue: {short(CLASSES[t])}", fontsize=11)
        axes[1, col].set_xlabel(f"RGB: {mark(r[i], t)}\n+NIR: {mark(n[i], t)}\nAll 13: {mark(a[i], t)}\nval #{i}",
                                fontsize=10)
        for row in range(2):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    axes[0, 0].set_ylabel("RGB", fontsize=11)
    axes[1, 0].set_ylabel("NIR (B8)", fontsize=11)
    fig.suptitle("Reference baseline (logistic regression, 50 images/class, seed 1): "
                 "predictions on validation images", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    from src.data import load_eurosat
    y_true, r, n, a = load_preds()
    chosen = pick(y_true, r, n, a)
    print("Validation indices used:", [i for _, i in chosen])
    plot(load_eurosat("val"), chosen, y_true, r, n, a)

"""Load Omniglot into cached arrays: 28x28 grayscale, one row per image."""
import os, glob, numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, "cache")

def _load_split(folder):
    paths = sorted(glob.glob(os.path.join(ROOT, folder, "*", "*", "*.png")))
    labels = [p.split(os.sep)[-2] + "/" + p.split(os.sep)[-3] for p in paths]
    classes = sorted(set(labels))
    idx = {c: i for i, c in enumerate(classes)}
    y = np.array([idx[l] for l in labels], dtype=np.int64)
    x = np.zeros((len(paths), 28, 28), dtype=np.uint8)
    for i, p in enumerate(paths):
        im = Image.open(p).convert("L").resize((28, 28), Image.BILINEAR)
        x[i] = np.array(im, dtype=np.uint8)
    return x, y, classes

def load(split):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, split + ".npz")
    if os.path.exists(f):
        d = np.load(f, allow_pickle=True)
        return d["x"], d["y"], list(d["classes"])
    x, y, classes = _load_split("images_" + split)
    np.savez_compressed(f, x=x, y=y, classes=np.array(classes))
    return x, y, classes

if __name__ == "__main__":
    for s in ("background", "evaluation"):
        x, y, c = load(s)
        print(s, x.shape, y.shape, len(c), x.dtype, "labels 0..", y.max())

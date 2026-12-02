"""Download official MNIST and prepare 12x12 grayscale images in [-1, 1] matching exp2_diffusion.

Downloads standard MNIST IDX gzip files into gitignored `data/mnist/` and caches downsampled
12x12 float32 arrays in `data/mnist12.npz`.
"""
from __future__ import annotations

import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MNIST_DIR = DATA_DIR / "mnist"
CACHE_PATH = DATA_DIR / "mnist12.npz"

FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}
MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_mnist() -> None:
    MNIST_DIR.mkdir(parents=True, exist_ok=True)
    for _, (fname, expected_md5) in FILES.items():
        dst = MNIST_DIR / fname
        if dst.exists() and _md5(dst) == expected_md5:
            continue
        last_err = None
        for base in MIRRORS:
            url = base + fname
            try:
                tmp = dst.with_suffix(".tmp")
                urllib.request.urlretrieve(url, tmp)
                got = _md5(tmp)
                if got != expected_md5:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"MD5 mismatch for {url}: got {got}, expected {expected_md5}")
                tmp.replace(dst)
                break
            except Exception as e:
                last_err = e
        else:
            raise RuntimeError(f"Failed to download {fname}: {last_err}")


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Bad magic {magic}"
        arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)
    return arr


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Bad magic {magic}"
        return np.frombuffer(f.read(), dtype=np.uint8).copy()


def _resize_to_12x12(imgs_u8: np.ndarray) -> np.ndarray:
    """Resize (N, 28, 28) uint8 images to (N, 144) float32 in [-1, 1] using area-averaging BOX filter."""
    n = imgs_u8.shape[0]
    out = np.empty((n, 12, 12), dtype=np.float32)
    for i in range(n):
        im = Image.fromarray(imgs_u8[i], mode="L").resize((12, 12), resample=Image.Resampling.BOX)
        out[i] = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return out.reshape(n, 144)


def load_mnist12() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_train, y_train, x_test, y_test) with x in [-1, 1], shape (N, 144)."""
    if CACHE_PATH.exists():
        d = np.load(CACHE_PATH)
        return d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    download_mnist()
    x_tr = _resize_to_12x12(_read_idx_images(MNIST_DIR / FILES["train_images"][0]))
    y_tr = _read_idx_labels(MNIST_DIR / FILES["train_labels"][0])
    x_te = _resize_to_12x12(_read_idx_images(MNIST_DIR / FILES["test_images"][0]))
    y_te = _read_idx_labels(MNIST_DIR / FILES["test_labels"][0])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_PATH, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te)
    return x_tr, y_tr, x_te, y_te


if __name__ == "__main__":
    x_tr, y_tr, x_te, y_te = load_mnist12()
    print(f"MNIST 12x12 ready: train={x_tr.shape} [{x_tr.min():.2f}, {x_tr.max():.2f}], test={x_te.shape}")
    for d in range(10):
        c_tr = int((y_tr == d).sum())
        c_te = int((y_te == d).sum())
        print(f"  digit {d}: train={c_tr:5d}, test={c_te:4d}, mean_pix={x_tr[y_tr == d].mean():+.3f}")

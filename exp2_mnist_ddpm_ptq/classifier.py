"""Dedicated FP32 12x12 MNIST classifier for evaluating DDPM sample accuracy, class entropy, and mini-FID."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy import linalg

from data import load_mnist12

ROOT = Path(__file__).resolve().parent
CLF_PATH = ROOT / "networks" / "mnist12_clf.npz"


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def forward_clf(clf: dict[str, np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (logits (N, 10), feat64 (N, 64)) for 12x12 inputs in [-1, 1]."""
    x32 = x.astype(np.float32, copy=False)
    h1 = np.maximum(np.float32(0.0), x32 @ clf["W1"] + clf["b1"])
    h2 = np.maximum(np.float32(0.0), h1 @ clf["W2"] + clf["b2"])
    feat = np.maximum(np.float32(0.0), h2 @ clf["W3"] + clf["b3"])
    logits = feat @ clf["W4"] + clf["b4"]
    return logits, feat


def train_mnist12_classifier(epochs: int = 35, batch_size: int = 256, lr: float = 2e-3, seed: int = 0) -> dict[str, np.ndarray]:
    """Train a 144 -> 256 -> 128 -> 64 -> 10 ReLU MLP on real 12x12 MNIST (~97.5%+ test accuracy)."""
    x_tr, y_tr, x_te, y_te = load_mnist12()
    rng = np.random.default_rng(seed)

    def he(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
        W = (rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)).astype(np.float32)
        b = np.zeros(n_out, dtype=np.float32)
        return W, b

    w: dict[str, np.ndarray] = {}
    w["W1"], w["b1"] = he(144, 256)
    w["W2"], w["b2"] = he(256, 128)
    w["W3"], w["b3"] = he(128, 64)
    w["W4"], w["b4"] = he(64, 10)
    keys = ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")
    m = {k: np.zeros_like(w[k]) for k in keys}
    v = {k: np.zeros_like(w[k]) for k in keys}
    wd = np.float32(1e-4)

    n = x_tr.shape[0]
    t0 = time.time()
    step = 0
    best_acc = 0.0
    best_w = {k: arr.copy() for k, arr in w.items()}

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n)
        cur_lr = np.float32(lr * (0.5 * (1.0 + np.cos(np.pi * (ep - 1) / epochs))) + 1e-4)
        for i0 in range(0, n, batch_size):
            idx = perm[i0 : i0 + batch_size]
            xb = x_tr[idx]
            yb = y_tr[idx]
            B = len(idx)
            step += 1

            z1 = xb @ w["W1"] + w["b1"]
            h1 = np.maximum(np.float32(0.0), z1)
            z2 = h1 @ w["W2"] + w["b2"]
            h2 = np.maximum(np.float32(0.0), z2)
            z3 = h2 @ w["W3"] + w["b3"]
            h3 = np.maximum(np.float32(0.0), z3)
            lg = h3 @ w["W4"] + w["b4"]

            probs = softmax_np(lg).astype(np.float32)
            dlg = probs
            dlg[np.arange(B), yb] -= np.float32(1.0)
            dlg /= np.float32(B)

            gW4 = h3.T @ dlg + wd * w["W4"]
            gb4 = dlg.sum(axis=0)
            dz3 = (dlg @ w["W4"].T) * (z3 > 0.0)
            gW3 = h2.T @ dz3 + wd * w["W3"]
            gb3 = dz3.sum(axis=0)
            dz2 = (dz3 @ w["W3"].T) * (z2 > 0.0)
            gW2 = h1.T @ dz2 + wd * w["W2"]
            gb2 = dz2.sum(axis=0)
            dz1 = (dz2 @ w["W2"].T) * (z1 > 0.0)
            gW1 = xb.T @ dz1 + wd * w["W1"]
            gb1 = dz1.sum(axis=0)

            bc1 = np.float32(1.0 - 0.9 ** step)
            bc2 = np.float32(1.0 - 0.999 ** step)
            ss = cur_lr / bc1
            isb2 = np.float32(1.0 / np.sqrt(bc2))
            for k, g in zip(keys, (gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4)):
                m[k] = np.float32(0.9) * m[k] + np.float32(0.1) * g
                v[k] = np.float32(0.999) * v[k] + np.float32(0.001) * (g * g)
                w[k] -= ss * m[k] / (np.sqrt(v[k]) * isb2 + np.float32(1e-8))

        lg_te, _ = forward_clf(w, x_te)
        acc = float(np.mean(np.argmax(lg_te, axis=1) == y_te) * 100.0)
        if acc > best_acc:
            best_acc = acc
            best_w = {k: arr.copy() for k, arr in w.items()}
        if ep in (1, 10, 20, epochs):
            print(f"  clf epoch {ep:2d}/{epochs}: test_acc={acc:.2f}% (best={best_acc:.2f}%) [{time.time() - t0:.1f}s]", flush=True)

    CLF_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CLF_PATH, **best_w, test_acc=np.array([best_acc], dtype=np.float32))
    print(f"Saved 12x12 MNIST classifier to {CLF_PATH} (test_acc={best_acc:.2f}%)")
    return best_w


def load_clf() -> dict[str, np.ndarray]:
    if not CLF_PATH.exists():
        return train_mnist12_classifier()
    d = np.load(CLF_PATH)
    return {k: d[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")}


def frechet_distance(feat_real: np.ndarray, feat_gen: np.ndarray) -> float:
    """Compute Frechet Feature Distance (mini-FID) between two 64-dim feature clouds."""
    f1 = feat_real.astype(np.float64)
    f2 = feat_gen.astype(np.float64)
    mu1, mu2 = f1.mean(axis=0), f2.mean(axis=0)
    sig1 = np.cov(f1, rowvar=False) + 1e-6 * np.eye(f1.shape[1])
    sig2 = np.cov(f2, rowvar=False) + 1e-6 * np.eye(f2.shape[1])
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sig1 @ sig2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sig1 + sig2 - 2.0 * covmean))
    return max(0.0, fid)


def evaluate_generative_quality(
    clf: dict[str, np.ndarray],
    x_gen: np.ndarray,
    x_real_ref: np.ndarray,
    target_digit: int | None = None,
) -> dict[str, float | list[float]]:
    """Evaluate generated samples via trained 12x12 MNIST classifier: accuracy/entropy/IS/mini-FID."""
    lg_gen, feat_gen = forward_clf(clf, x_gen)
    _, feat_real = forward_clf(clf, x_real_ref)
    probs = softmax_np(lg_gen)
    preds = np.argmax(probs, axis=1)

    fid = frechet_distance(feat_real, feat_gen)
    # Inception-style score: exp(E_x[KL(p(y|x) || p(y))])
    p_marg = probs.mean(axis=0, keepdims=True)
    eps = 1e-12
    kl = np.sum(probs * (np.log(probs + eps) - np.log(p_marg + eps)), axis=1)
    is_score = float(np.exp(np.mean(kl)))
    # Predicted class histogram & entropy (max ln(10) = 2.3026)
    hist = np.bincount(preds, minlength=10).astype(np.float64)
    hist /= max(1.0, hist.sum())
    entropy = float(-np.sum(hist * np.log(hist + eps)))
    mean_max_conf = float(np.mean(np.max(probs, axis=1)) * 100.0)

    out: dict[str, float | list[float]] = {
        "mini_fid": round(fid, 3),
        "inception_score": round(is_score, 3),
        "class_entropy": round(entropy, 3),
        "mean_max_conf_pct": round(mean_max_conf, 2),
        "mean_pixel": round(float(x_gen.mean()), 4),
        "std_pixel": round(float(x_gen.std()), 4),
        "class_hist": [round(float(v), 4) for v in hist],
    }
    if target_digit is not None:
        out["target_acc_pct"] = round(float(np.mean(preds == target_digit) * 100.0), 2)
        out["target_conf_pct"] = round(float(np.mean(probs[:, target_digit]) * 100.0), 2)
    return out


if __name__ == "__main__":
    train_mnist12_classifier()

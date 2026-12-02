"""Train all 11 12x12 MNIST DDPMs (digit_0..digit_9 + all_digits) matching exp2_diffusion architecture.

Saves:
  - networks/<id>.npz            (W1, b1, W2, b2, W3, b3)
  - networks/meta/<name>.json    (training curve, sample quality, classifier accuracy, mini-FID)
  - networks/answer_key.json     (anonymous network ID -> model name & quality)
  - networks/description.txt     (verbatim exp2_diffusion description.txt)
  - figures/fig0_fp32_samples.png (real 12x12 MNIST vs FP32 DDPM samples for all 11 models)

Usage:
  python train_all.py --models all --steps 35000
  python train_all.py --models digit_3 all_digits --steps 35000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from classifier import evaluate_generative_quality, load_clf
from data import load_mnist12
from ddpm import sample_ddpm_coupled, train_ddpm

ROOT = Path(__file__).resolve().parent
NETWORKS_DIR = ROOT / "networks"
META_DIR = NETWORKS_DIR / "meta"
FIG_DIR = ROOT / "figures"

ALL_MODELS = tuple([f"digit_{d}" for d in range(10)] + ["all_digits"])


def model_id(name: str) -> str:
    """Deterministic anonymous 8-hex-char ID (reveals nothing about the digit/class)."""
    return hashlib.sha256(f"exp2_mnist_ddpm_v1::{name}".encode()).hexdigest()[:8]


MODEL_TO_ID = {name: model_id(name) for name in ALL_MODELS}
ID_TO_MODEL = {v: k for k, v in MODEL_TO_ID.items()}


def ensure_description() -> None:
    NETWORKS_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    src = Path("/home/antigravity/lm_understand-logs/exp2_diffusion/networks/description.txt")
    dst = NETWORKS_DIR / "description.txt"
    if not dst.exists() and src.exists():
        shutil.copy2(src, dst)


def train_one(
    name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    clf: dict[str, np.ndarray],
    steps: int = 35000,
    steps_all: int = 60000,
    force: bool = False,
) -> dict[str, Any]:
    nid = MODEL_TO_ID[name]
    npz_path = NETWORKS_DIR / f"{nid}.npz"
    meta_path = META_DIR / f"{name}.json"

    if npz_path.exists() and meta_path.exists() and not force:
        print(f"Skipping {name} ({nid}): already trained.", flush=True)
        return json.loads(meta_path.read_text())

    if name == "all_digits":
        x_sub = x_tr
        x_ref = x_te
        target_digit = None
        use_steps = steps_all
        seed = 100
        n_eval = 1000
    else:
        d = int(name.split("_")[1])
        x_sub = x_tr[y_tr == d]
        x_ref = x_te[y_te == d]
        target_digit = d
        use_steps = steps
        seed = d
        n_eval = 500

    print(f"\n=== Training {name} (id={nid}, n_train={len(x_sub)}, steps={use_steps}) ===", flush=True)
    w, tmeta = train_ddpm(x_sub, steps=use_steps, batch_size=512, lr=2e-3, lr_end=2e-4, seed=seed, log_every=10000)

    # Evaluate FP32 generative sample quality via 1,000-step DDPM sampling
    x_gen = sample_ddpm_coupled(w, n_samples=n_eval, seed=42)
    qual = evaluate_generative_quality(clf, x_gen, x_ref, target_digit=target_digit)

    np.savez(npz_path, **w)
    record = {
        "name": name,
        "id": nid,
        "target_digit": target_digit,
        "n_train": int(len(x_sub)),
        "n_eval_samples": n_eval,
        "training": tmeta,
        "fp32_quality": qual,
    }
    meta_path.write_text(json.dumps(record, indent=2))
    acc_str = f"target_acc={qual['target_acc_pct']:.1f}%" if target_digit is not None else f"entropy={qual['class_entropy']:.2f}/2.30 IS={qual['inception_score']:.2f}"
    print(f"  DONE {name} ({nid}): time={tmeta['train_s']:.1f}s loss={tmeta['final_loss']:.4f} | {acc_str} mini_FID={qual['mini_fid']:.2f} mean_pix={qual['mean_pixel']:+.3f}", flush=True)
    return record


def render_fp32_sample_grid(x_te: np.ndarray, y_te: np.ndarray) -> None:
    """Render side-by-side real 12x12 MNIST vs FP32 DDPM generated samples across all trained models."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    trained = [m for m in ALL_MODELS if (NETWORKS_DIR / f"{MODEL_TO_ID[m]}.npz").exists()]
    if not trained:
        return
    n_show = 8
    fig, axes = plt.subplots(len(trained), n_show * 2 + 1, figsize=(15, 1.15 * len(trained)))
    if len(trained) == 1:
        axes = axes[None, :]
    rng = np.random.default_rng(7)
    for row_idx, name in enumerate(trained):
        nid = MODEL_TO_ID[name]
        d = np.load(NETWORKS_DIR / f"{nid}.npz")
        w = {k: d[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        x_gen = sample_ddpm_coupled(w, n_samples=n_show, seed=42)
        if name == "all_digits":
            x_real = x_te[rng.choice(len(x_te), size=n_show, replace=False)]
            label = "All 0-9"
        else:
            dig = int(name.split("_")[1])
            pool = x_te[y_te == dig]
            x_real = pool[:n_show]
            label = f"Digit {dig}"

        for j in range(n_show):
            ax = axes[row_idx, j]
            ax.imshow(x_real[j].reshape(12, 12), cmap="gray", vmin=-1, vmax=1)
            ax.axis("off")
            if row_idx == 0 and j == 3:
                ax.set_title("Real 12x12 MNIST", fontsize=10, fontweight="bold")
        axes[row_idx, n_show].axis("off")
        axes[row_idx, n_show].text(0.5, 0.5, label, ha="center", va="center", fontsize=9, fontweight="bold")
        for j in range(n_show):
            ax = axes[row_idx, n_show + 1 + j]
            ax.imshow(x_gen[j].reshape(12, 12), cmap="gray", vmin=-1, vmax=1)
            ax.axis("off")
            if row_idx == 0 and j == 3:
                ax.set_title("FP32 DDPM Samples (1000-step)", fontsize=10, fontweight="bold")
    fig.suptitle("Exp 2: Real 12x12 MNIST vs. Trained FP32 MLP DDPM Samples (160->64->64->144, 23,824 params)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig0_fp32_samples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sample grid to {FIG_DIR / 'fig0_fp32_samples.png'}")


def update_answer_key() -> None:
    key: dict[str, Any] = {}
    for name in ALL_MODELS:
        mp = META_DIR / f"{name}.json"
        if mp.exists():
            rec = json.loads(mp.read_text())
            key[rec["id"]] = {
                "name": name,
                "target_digit": rec["target_digit"],
                "fp32_quality": rec["fp32_quality"],
            }
    (NETWORKS_DIR / "answer_key.json").write_text(json.dumps(key, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--steps", type=int, default=35000)
    ap.add_argument("--steps-all", type=int, default=60000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ensure_description()
    x_tr, y_tr, x_te, y_te = load_mnist12()
    clf = load_clf()

    targets = list(ALL_MODELS) if "all" in args.models else args.models
    for name in targets:
        train_one(name, x_tr, y_tr, x_te, y_te, clf, steps=args.steps, steps_all=args.steps_all, force=args.force)
        update_answer_key()
    render_fp32_sample_grid(x_te, y_te)


if __name__ == "__main__":
    main()

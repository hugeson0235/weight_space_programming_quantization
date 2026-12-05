#!/usr/bin/env python3
"""Download the pinned official original Qwen2.5-0.5B-Instruct Q8_0 GGUF and
reconstruct the bit-exact modified GGUF using the bundled sealed native overlay.

No Hugging Face login/token is required:
  - Original model: public Qwen/Qwen2.5-0.5B-Instruct-GGUF @ rev 9217f5db...
    SHA-256: ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e
  - Modified model: byte-level native Q8_0 overlay at offset 531,197,792
    (blk.21.attn_output.weight / model.layers.21.self_attn.o_proj.weight, 56,366 bytes changed)
    SHA-256: fe15156d0255cb221eb62df1da8e39df1f22940499060ddc18dc9352ba3dd06d
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECOVERY_DIR = ROOT / "recovery"
RECONSTRUCT_SCRIPT = RECOVERY_DIR / "reconstruct_edited_gguf.py"

SOURCE_REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
SOURCE_REV = "9217f5db79a29953eb74d5343926648285ec7e67"
SOURCE_FILENAME = "qwen2.5-0.5b-instruct-q8_0.gguf"
SOURCE_URL = f"https://huggingface.co/{SOURCE_REPO}/resolve/{SOURCE_REV}/{SOURCE_FILENAME}"
SOURCE_SIZE = 675_710_816
SOURCE_SHA256 = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"

EDITED_FILENAME = "qwen2.5-0.5b-instruct-q8_0.edited.gguf"
EDITED_SHA256 = "fe15156d0255cb221eb62df1da8e39df1f22940499060ddc18dc9352ba3dd06d"
OVERLAY_OFFSET = 531_197_792
OVERLAY_SIZE = 852_992
EXPECTED_CHANGED_BYTES = 56_366
CHUNK_SIZE = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def download_original(dest: Path) -> None:
    if dest.exists() and dest.stat().st_size == SOURCE_SIZE and sha256_file(dest) == SOURCE_SHA256:
        print(f"[OK] Original GGUF already verified: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".gguf.part")
    print(f"Downloading official original GGUF ({SOURCE_SIZE / 1e6:.1f} MB) from:\n  {SOURCE_URL}")
    req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "wsp-quant-repro/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    got_size = tmp.stat().st_size
    got_sha = sha256_file(tmp)
    if got_size != SOURCE_SIZE or got_sha != SOURCE_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded original GGUF hash/size mismatch: size={got_size} sha256={got_sha}"
        )
    tmp.replace(dest)
    print(f"[OK] Downloaded & verified original GGUF: {dest}")
    print(f"     SHA-256: {got_sha}")


def verify_byte_diff(orig_path: Path, edited_path: Path) -> int:
    with orig_path.open("rb") as f1, edited_path.open("rb") as f2:
        f1.seek(OVERLAY_OFFSET)
        f2.seek(OVERLAY_OFFSET)
        b1 = f1.read(OVERLAY_SIZE)
        b2 = f2.read(OVERLAY_SIZE)
    changed = sum(x != y for x, y in zip(b1, b2))
    assert changed == EXPECTED_CHANGED_BYTES, f"Expected {EXPECTED_CHANGED_BYTES} changed bytes, got {changed}"
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "models",
        help="Directory to store the original and reconstructed modified GGUF files.",
    )
    ap.add_argument(
        "--verify-diff",
        action="store_true",
        help="Also verify exact native byte diff count (56,366 bytes in blk.21.attn_output.weight).",
    )
    args = ap.parse_args()

    orig_path = args.out_dir / SOURCE_FILENAME
    edited_path = args.out_dir / EDITED_FILENAME

    download_original(orig_path)

    if edited_path.exists() and edited_path.stat().st_size == SOURCE_SIZE and sha256_file(edited_path) == EDITED_SHA256:
        print(f"[OK] Modified GGUF already verified: {edited_path}")
    else:
        if edited_path.exists():
            edited_path.unlink()
        subprocess.run(
            [
                sys.executable,
                str(RECONSTRUCT_SCRIPT),
                "--source",
                str(orig_path),
                "--output",
                str(edited_path),
            ],
            check=True,
        )
        got = sha256_file(edited_path)
        assert got == EDITED_SHA256, f"Modified GGUF SHA-256 mismatch: {got}"
        print(f"[OK] Verified modified GGUF: {edited_path}")
        print(f"     SHA-256: {got}")

    if args.verify_diff:
        changed = verify_byte_diff(orig_path, edited_path)
        print(f"[OK] Native Q8_0 byte diff verified: {changed:,} / {OVERLAY_SIZE:,} bytes modified in blk.21.attn_output.weight")


if __name__ == "__main__":
    main()

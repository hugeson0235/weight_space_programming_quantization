#!/usr/bin/env python3
"""Reconstruct the frozen edited GGUF from the exact official source and overlay.

This utility performs a byte-level replacement only. It does not decode,
dequantize, or requantize the model. The source, overlay, and completed output
must all match the hashes sealed by the experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import tempfile
from pathlib import Path


SOURCE_SIZE = 675_710_816
SOURCE_SHA256 = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
OVERLAY_OFFSET = 531_197_792
OVERLAY_SIZE = 852_992
OVERLAY_SHA256 = "6bd5f2e3950fe4b9d556b8b6cad063987b4ffefb8d74806eb012124a26785f95"
FINAL_SHA256 = "fe15156d0255cb221eb62df1da8e39df1f22940499060ddc18dc9352ba3dd06d"
DEFAULT_OVERLAY = Path(__file__).with_name(f"native-{OVERLAY_SHA256}.bin")
CHUNK_SIZE = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_regular(path: Path, label: str) -> None:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise SystemExit(f"{label} must be a regular, non-symlink file: {path}")


def copy_exact(source, destination, count: int) -> None:
    remaining = count
    while remaining:
        chunk = source.read(min(CHUNK_SIZE, remaining))
        if not chunk:
            raise SystemExit("source ended before the sealed overlay offset")
        destination.write(chunk)
        remaining -= len(chunk)


def reconstruct(source_path: Path, overlay_path: Path, output_path: Path) -> None:
    source_path = source_path.expanduser().resolve(strict=True)
    overlay_path = overlay_path.expanduser().resolve(strict=True)
    output_path = output_path.expanduser().absolute()
    require_regular(source_path, "source")
    require_regular(overlay_path, "overlay")
    if output_path.exists() or output_path.is_symlink():
        raise SystemExit(f"refusing to overwrite existing output: {output_path}")
    if source_path.stat().st_size != SOURCE_SIZE or sha256_file(source_path) != SOURCE_SHA256:
        raise SystemExit("source size or SHA-256 does not match the sealed official artifact")
    if overlay_path.stat().st_size != OVERLAY_SIZE or sha256_file(overlay_path) != OVERLAY_SHA256:
        raise SystemExit("overlay size or SHA-256 does not match the sealed checkpoint object")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.reconstruct-", dir=output_path.parent
    )
    temporary = Path(temporary_name)
    try:
        with source_path.open("rb") as source, os.fdopen(descriptor, "wb") as output:
            copy_exact(source, output, OVERLAY_OFFSET)
            with overlay_path.open("rb") as overlay:
                copy_exact(overlay, output, OVERLAY_SIZE)
                if overlay.read(1):
                    raise SystemExit("overlay contains unexpected trailing bytes")
            source.seek(OVERLAY_OFFSET + OVERLAY_SIZE)
            for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        if temporary.stat().st_size != SOURCE_SIZE or sha256_file(temporary) != FINAL_SHA256:
            raise SystemExit("reconstructed output failed its sealed size or SHA-256 check")
        os.chmod(temporary, 0o400)
        os.replace(temporary, output_path)
        directory_fd = os.open(output_path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"reconstructed {output_path}")
    print(f"sha256 {FINAL_SHA256}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--overlay", type=Path, default=DEFAULT_OVERLAY)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reconstruct(args.source, args.overlay, args.output)


if __name__ == "__main__":
    main()

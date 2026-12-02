"""Download the released Exp5 networks, prompts and paper scores into WSP_EXP5_DATA (default data/exp5)."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_lab.quantwsp.settings import GAMES, RELEASE_BASE_URL, data_dir  # noqa: E402


def files() -> list[str]:
    out = ["eval/minatar_eval.json"]
    for g in GAMES:
        out += [f"networks/{g}/hand.npz", f"runs/{g}/message.txt", f"runs/{g}/reply/answer.md"]
    return out


def main() -> None:
    root = data_dir()
    for rel in files():
        dst = root / rel
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{RELEASE_BASE_URL}/{rel}", dst)
        print("fetched", rel)
    print("data in", root.resolve())


if __name__ == "__main__":
    main()

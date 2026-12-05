"""Explicit five-condition, terminal-measurement pilot amendment."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from .experiment import StudyRun


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m wsp_quant.pilot_amendment",
        description=(
            "Dry-run or append the five-condition round-10 pilot overlay. "
            "The immutable preregistration is not modified and no API/model work is performed."
        ),
    )
    parser.add_argument("run")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Append the hash-chained amendment; omit for a read-only eligibility report",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = StudyRun(args.run).amend_pilot_execution_policy(execute=args.execute)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("eligible") is True else 2


if __name__ == "__main__":  # pragma: no cover - exercised through main/subprocess tests
    raise SystemExit(main())

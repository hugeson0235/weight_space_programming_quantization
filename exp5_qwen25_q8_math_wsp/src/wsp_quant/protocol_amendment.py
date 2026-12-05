"""Explicit pre-editor protocol amendment for legacy study runs."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from .experiment import StudyRun


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m wsp_quant.protocol_amendment",
        description=(
            "Dry-run or explicitly append the deterministic final-source selection rule "
            "to an eligible legacy run. No model, API, or final-data work is performed."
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
    result = StudyRun(args.run).amend_final_source_selection_rule(execute=args.execute)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("eligible") is True else 2


if __name__ == "__main__":  # pragma: no cover - exercised through main/subprocess tests
    raise SystemExit(main())

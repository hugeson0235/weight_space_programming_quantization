#!/usr/bin/env python3
"""Regenerate durable quality evidence without changing experiment state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wsp_quant.config import file_sha256
from wsp_quant.quality_gates import capture_quality_gates
from wsp_quant.wsp_math_config import load_math_study_config
from wsp_quant.wsp_math_run import MathStudyRun


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/wsp_math_astra.yaml")
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parents[1]
    config = load_math_study_config(args.config)
    run = MathStudyRun.open(config)
    evidence = capture_quality_gates(run, project_root=project_root)
    print(
        json.dumps(
            {
                "status": "pass",
                "evidence": evidence.relative_to(run.root).as_posix(),
                "evidence_sha256": file_sha256(evidence),
                "stage": run.stage.value,
                "heldout_opened": run.state.get("heldout_opened"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

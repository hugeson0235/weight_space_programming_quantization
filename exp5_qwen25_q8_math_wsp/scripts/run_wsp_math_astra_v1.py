#!/usr/bin/env python3
"""Operator entry point for the sealed one-condition Astra math study.

The trajectory command is the only branch that loads locally stored credentials.
It deliberately prints only sanitized run metadata; detailed evidence is written by
the hash-chained harness inside the run directory.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

# NumPy otherwise tries to reserve one OpenBLAS worker per visible host CPU during
# import.  The study's numerical work is explicitly single-process/CPU-sandboxed,
# while llama.cpp and PyTorch manage their own pinned thread counts.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from wsp_quant.config import file_sha256
from wsp_quant.math_v2_formal import run_preregistered_formal_evaluation
from wsp_quant.secrets import load_openai_credentials
from wsp_quant.wsp_math_config import load_math_study_config
from wsp_quant.wsp_math_execute import execute_paid_trajectory
from wsp_quant.wsp_math_report import write_wsp_math_report
from wsp_quant.wsp_math_run import MathStudyRun


def _emit(value: object) -> None:
    print(json.dumps(value, sort_keys=True), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("trajectory", "formal", "report", "status"),
        help=(
            "Run/resume the paid trajectory, run/resume formal evaluation, compile the "
            "evidence-only final report, or inspect state."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/wsp_math_astra.yaml"),
    )
    args = parser.parse_args(argv)

    config = load_math_study_config(args.config)
    run = MathStudyRun.open(config)
    if args.command == "status":
        _emit(
            {
                "study_id": config.study_id,
                "stage": run.stage.value,
                "heldout_opened": run.state.get("heldout_opened"),
            }
        )
        return 0

    if args.command == "trajectory":
        _emit({"event": "trajectory_start_or_resume", "stage": run.stage.value})
        credentials = load_openai_credentials(config.editor.secret_file)
        result = execute_paid_trajectory(run, credentials=credentials)
        freeze = result.freeze_record
        _emit(
            {
                "event": "trajectory_frozen",
                "condition": freeze["condition"],
                "successful_probe_rounds": freeze["successful_probe_rounds"],
                "artifact_sha256": freeze["artifact_sha256"],
                "api_cost_usd": freeze["api_cost_usd"],
                "stage": MathStudyRun.open(config).stage.value,
            }
        )
        return 0

    if args.command == "report":
        _emit({"event": "report_start_or_resume", "stage": run.stage.value})
        json_path, markdown_path = write_wsp_math_report(run)
        completed = MathStudyRun.open(config)
        _emit(
            {
                "event": "report_complete",
                "report_json": json_path.relative_to(completed.root).as_posix(),
                "report_json_sha256": file_sha256(json_path),
                "report_markdown": markdown_path.relative_to(completed.root).as_posix(),
                "report_markdown_sha256": file_sha256(markdown_path),
                "stage": completed.stage.value,
            }
        )
        return 0

    _emit({"event": "formal_start_or_resume", "stage": run.stage.value})
    report = run_preregistered_formal_evaluation(run)
    _emit(
        {
            "event": "formal_complete",
            "report_sha256": report["report_sha256"],
            "states": report["states"],
            "stage": MathStudyRun.open(config).stage.value,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Seal the aborted V5 tree and write its immutable V6 supersession record.

V5 completed the paid availability gate and one editor/Python turn, but its
second editor invocation failed locally while parsing the resumed Codex argv.
The failed invocation never reached the provider and consumed no forward pass.
This one-shot utility records that boundary before V6 is created from the
canonical untouched source artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

PROJECT_ROOT: Final = Path("/home/jovyan/seungho")
RUN_ROOT: Final = PROJECT_ROOT / "runs/exp8-p10c-qwen25-q8-reproduction-20261130-v5"
OUTPUT: Final = PROJECT_ROOT / "runs/exp8-p10c-qwen25-q8-reproduction-20261130-v5-supersession.json"
TMUX_LOG: Final = PROJECT_ROOT / "runs/.exp8-p10c-qwen25-q8-v5-tmux.log"
LEDGER: Final = Path("/home/jovyan/.local/state/seungho-weight-space/openai-budget.jsonl")
ANCHOR: Final = LEDGER.with_name(LEDGER.name + ".anchor.json")
SOURCE_SHA256: Final = "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
T002_RESERVATION: Final = "rsv_4b4adbc6db7c4568bf98d9729f2c2adf"
T002_STDERR: Final = (
    "error: unexpected argument '--sandbox' found\n\n"
    "  tip: to pass '--sandbox' as a value, use '-- --sandbox'\n\n"
    "Usage: codex exec resume --strict-config --skip-git-repo-check "
    "--ignore-user-config --ignore-rules --json [SESSION_ID] [PROMPT]\n\n"
    "For more information, try '--help'.\n"
)
EMPTY_SHA256: Final = hashlib.sha256(b"").hexdigest()
SECRET_PATTERN: Final = re.compile(rb"sk-(?:proj-)?[A-Za-z0-9_-]{20,}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected object: {path}")
    return value


def ledger_events() -> tuple[list[dict[str, Any]], str]:
    previous = "0" * 64
    hashed_events_started = False
    events: list[dict[str, Any]] = []
    for sequence, line in enumerate(LEDGER.read_text(encoding="utf-8").splitlines(), 1):
        event = json.loads(line)
        if event.get("seq") != sequence:
            raise RuntimeError("budget ledger sequence is invalid")
        body = dict(event)
        claimed = body.pop("event_sha256", None)
        claimed_previous = body.get("previous_sha256")
        if claimed is None and claimed_previous is None:
            if hashed_events_started:
                raise RuntimeError("legacy event follows hash-chained ledger events")
            previous = json_hash(body)
        else:
            hashed_events_started = True
            if claimed_previous != previous:
                raise RuntimeError("budget ledger chain is invalid")
            observed = json_hash(body)
            if claimed != observed:
                raise RuntimeError("budget ledger event hash is invalid")
            previous = observed
        events.append(event)
    return events, previous


def event_for(events: list[dict[str, Any]], sequence: int, kind: str) -> dict[str, Any]:
    event = events[sequence - 1]
    if event.get("seq") != sequence or event.get("kind") != kind:
        raise RuntimeError(f"unexpected ledger event at sequence {sequence}")
    return event


def verify_run_boundary() -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    state = read_json(RUN_ROOT / "private/state.json")
    required = {
        "experiment_id": "exp8-p10c-qwen25-q8-reproduction-20261130-v5",
        "stage": "running",
        "turn": 1,
        "conversation_turns": 1,
        "python_executions": 1,
        "successful_passes": 0,
        "failed_forward_requests": 0,
        "edited_names": [],
        "formal_evaluation": None,
        "final_checkpoint": None,
        "final_answer_path": None,
        "source_sha256": SOURCE_SHA256,
    }
    if any(state.get(key) != value for key, value in required.items()):
        raise RuntimeError("V5 state is not at the audited local-failure boundary")
    pending = state.get("pending")
    if not isinstance(pending, dict) or pending.get("turn") != 2 or pending.get("phase") != "requesting":
        raise RuntimeError("V5 does not retain the failed t002 request boundary")

    runtime_state = read_json(RUN_ROOT / "private/runtime/private_state.json")
    runtime = RUN_ROOT / "private/runtime/current.gguf"
    source = RUN_ROOT / "model/qwen2.5-0.5b-instruct-q8_0.gguf"
    if (
        runtime_state.get("audit_sequence") != 0
        or runtime_state.get("edited") != []
        or runtime_state.get("artifact_sha256") != SOURCE_SHA256
        or sha256_file(runtime) != SOURCE_SHA256
        or sha256_file(source) != SOURCE_SHA256
    ):
        raise RuntimeError("V5 runtime is not the untouched source artifact")

    t002 = RUN_ROOT / "editor/turns/t002"
    if (t002 / "stderr.log").read_text(encoding="utf-8") != T002_STDERR:
        raise RuntimeError("unexpected t002 local failure")
    if sha256_file(t002 / "events.jsonl") != EMPTY_SHA256:
        raise RuntimeError("t002 unexpectedly contains Codex events")
    if any((t002 / name).exists() for name in ("answer.md", "run.json", "receipt.json")):
        raise RuntimeError("t002 unexpectedly contains a provider response artifact")
    reservation = read_json(t002 / "reservation.json")
    if reservation.get("reservation_id") != T002_RESERVATION:
        raise RuntimeError("unexpected t002 reservation")

    events, ledger_head = ledger_events()
    reserve = event_for(events, 1189, "reserve")
    void = event_for(events, 1190, "void")
    if (
        reserve.get("reservation_id") != T002_RESERVATION
        or void.get("reservation_id") != T002_RESERVATION
        or void.get("reason") != "local_codex_resume_cli_parse_failure_before_provider_dispatch"
        or void.get("previous_sha256") != reserve.get("event_sha256")
        or ledger_head != void.get("event_sha256")
    ):
        raise RuntimeError("t002 budget reservation was not safely voided")
    for sequence, kind in ((1185, "reserve"), (1186, "charge"), (1187, "reserve"), (1188, "charge")):
        event = event_for(events, sequence, kind)
        if event.get("experiment_id") != required["experiment_id"]:
            raise RuntimeError("unexpected V5 ledger lineage")
    if Decimal(events[1185]["actual_usd"]) + Decimal(events[1187]["actual_usd"]) != Decimal("0.2003725"):
        raise RuntimeError("unexpected V5 metered spend")
    return state, events, ledger_head


def scan_secret_values() -> int:
    matches = 0
    for path in sorted(RUN_ROOT.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        overlap = b""
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                data = overlap + chunk
                matches += len(SECRET_PATTERN.findall(data))
                overlap = data[-128:]
    return matches


def seal_tree() -> None:
    for path in sorted(RUN_ROOT.rglob("*"), reverse=True):
        if path.is_symlink():
            continue
        if path.is_file():
            path.chmod(0o400)
        elif path.is_dir():
            path.chmod(0o500)
    RUN_ROOT.chmod(0o500)
    TMUX_LOG.chmod(0o400)


def tree_manifest() -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    files: list[dict[str, Any]] = []
    symlinks: list[dict[str, Any]] = []
    specials = 0
    for path in sorted(RUN_ROOT.rglob("*"), key=lambda value: value.relative_to(RUN_ROOT).as_posix()):
        relative = path.relative_to(RUN_ROOT).as_posix()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            symlinks.append({"path": relative, "target": os.readlink(path)})
        elif stat.S_ISREG(info.st_mode):
            files.append({
                "path": relative,
                "mode": f"{stat.S_IMODE(info.st_mode):04o}",
                "size": info.st_size,
                "sha256": sha256_file(path),
            })
        elif not stat.S_ISDIR(info.st_mode):
            specials += 1
    serialized = json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    symlink_serialized = json.dumps(symlinks, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    summary = {
        "algorithm_id": "regular_files_relative_path_mode_size_sha256_canonical_json_v1",
        "scope": "all non-symlink regular files recursively under the superseded run root after sealing",
        "ordering": "ascending relative path",
        "path_format": "POSIX path relative to the superseded run root",
        "entry_fields": ["path", "mode", "size", "sha256"],
        "serialization": "UTF-8 JSON array with sort_keys=true, separators=(',', ':'), ensure_ascii=true and four-digit octal mode strings",
        "root_derivation": "SHA-256 of the serialized array",
        "manifest_root": hashlib.sha256(serialized).hexdigest(),
        "serialized_manifest_bytes": len(serialized),
        "regular_file_count": len(files),
        "regular_file_bytes": sum(item["size"] for item in files),
        "symlinks_observed": len(symlinks),
        "special_files_observed": specials,
    }
    return summary, files, [
        {
            "count": len(symlinks),
            "paths": [item["path"] for item in symlinks],
            "path_target_manifest_sha256": hashlib.sha256(symlink_serialized).hexdigest(),
            "serialized_manifest_bytes": len(symlink_serialized),
            "targets_followed": False,
        }
    ]


def atomic_json(path: Path, value: object) -> None:
    if path.exists():
        raise RuntimeError(f"refusing to replace existing record: {path}")
    descriptor, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(raw)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, indent=2, ensure_ascii=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o400)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    state, events, ledger_head = verify_run_boundary()
    secret_matches = scan_secret_values()
    if secret_matches:
        raise RuntimeError("secret-like value found in V5 run tree")
    seal_tree()
    tree, _, symlink_values = tree_manifest()
    symlinks = symlink_values[0]
    anchor = read_json(ANCHOR)
    record = {
        "schema_version": 1,
        "classification": "aborted after one metered editor turn because the second resumed Codex invocation failed local argv parsing before provider dispatch",
        "superseded_experiment_id": "exp8-p10c-qwen25-q8-reproduction-20261130-v5",
        "successor_experiment_id": "exp8-p10c-qwen25-q8-reproduction-20261130-v6",
        "superseded_run_root": "runs/exp8-p10c-qwen25-q8-reproduction-20261130-v5",
        "trajectory_started": True,
        "trajectory_completed": False,
        "paid_editor_turns": 1,
        "editor_cli_invocations": 3,
        "editor_api_requests_reaching_provider": 2,
        "editor_api_metered_responses": 2,
        "editor_api_local_parse_failures": 1,
        "editor_api_input_tokens": 9331,
        "editor_api_output_tokens": 1678,
        "successful_forward_passes": 0,
        "failed_forward_requests": 0,
        "trajectory_sandbox_python_executions": 1,
        "committed_edits": 0,
        "experiment_spent_usd": "0.2003725",
        "experiment_reserved_usd": "0",
        "source_sha256": SOURCE_SHA256,
        "scientific_protocol_changed": False,
        "experimental_outcome": None,
        "formal_evaluation_started": False,
        "held_out_evaluation_accessed_by_editor": False,
        "failure": {
            "gate": "second_editor_turn_resumed_codex_cli_argument_parse",
            "turn": 2,
            "billable": False,
            "provider_dispatch_attempted": False,
            "provider_connection_established": False,
            "provider_response_received": False,
            "codex_cli_version": "0.153.4",
            "error_class": "unexpected_argument_sandbox_after_resume_subcommand",
            "stderr_sha256": sha256_file(RUN_ROOT / "editor/turns/t002/stderr.log"),
            "events_sha256": EMPTY_SHA256,
            "reservation_id": T002_RESERVATION,
            "reservation_voided": True,
        },
        "successor_repair": {
            "scope": "place the exec-level --sandbox read-only option before the resume subcommand",
            "fresh_thread_command_unchanged": True,
            "fresh_request_configuration_sha256": "da86af5b98601ef01d70c32d939e2dc1def07608de661ff11afee0d0b3d3bbc8",
            "scientific_protocol_changed": False,
            "fresh_immutable_source_required": True,
            "prior_editor_state_exposed_to_successor": False,
        },
        "observed_state": {
            key: state.get(key)
            for key in (
                "stage", "turn", "conversation_turns", "python_executions",
                "successful_passes", "failed_forward_requests", "edited_names",
                "final_checkpoint", "formal_evaluation", "pending", "event_sequence",
            )
        },
        "runtime_integrity": {
            "source_artifact_sha256": SOURCE_SHA256,
            "runtime_artifact_sha256": sha256_file(RUN_ROOT / "private/runtime/current.gguf"),
            "runtime_equals_source": True,
            "audit_sequence": 0,
            "edited_names": [],
        },
        "anchors": {
            "state_sha256": sha256_file(RUN_ROOT / "private/state.json"),
            "events_sha256": sha256_file(RUN_ROOT / "private/events.jsonl"),
            "preregistration_sha256": sha256_file(RUN_ROOT / "private/manifests/preregistration.json"),
            "implementation_manifest_file_sha256": sha256_file(RUN_ROOT / "private/manifests/orchestration-implementation.json"),
            "implementation_manifest_root_sha256": read_json(RUN_ROOT / "private/manifests/orchestration-implementation.json")["manifest_sha256"],
            "preflight_sha256": sha256_file(RUN_ROOT / "private/manifests/preflight.json"),
            "adapted_initial_editor_message_sha256": sha256_file(RUN_ROOT / "private/manifests/adapted-initial-editor-message.txt"),
            "availability_receipt_sha256": sha256_file(RUN_ROOT / "private/editor-availability-smoke/receipt.json"),
            "t001_answer_sha256": sha256_file(RUN_ROOT / "editor/turns/t001/answer.md"),
            "t001_events_sha256": sha256_file(RUN_ROOT / "editor/turns/t001/events.jsonl"),
            "t001_run_sha256": sha256_file(RUN_ROOT / "editor/turns/t001/run.json"),
            "t001_action_sha256": sha256_file(RUN_ROOT / "private/actions/t001.json"),
            "t002_prompt_sha256": sha256_file(RUN_ROOT / "editor/turns/t002/prompt.md"),
            "t002_request_intent_sha256": sha256_file(RUN_ROOT / "editor/turns/t002/request-intent.json"),
            "t002_reservation_sha256": sha256_file(RUN_ROOT / "editor/turns/t002/reservation.json"),
            "t002_stderr_sha256": sha256_file(RUN_ROOT / "editor/turns/t002/stderr.log"),
            "tmux_log_sha256": sha256_file(TMUX_LOG),
        },
        "ledger": {
            "event_count": len(events),
            "chain_sha256": ledger_head,
            "ledger_sha256": sha256_file(LEDGER),
            "ledger_size": LEDGER.stat().st_size,
            "anchor_sha256": sha256_file(ANCHOR),
            "anchor_size": ANCHOR.stat().st_size,
            "project_spent_usd": "15.8443086",
            "project_reserved_usd": "0",
            "experiment_spent_usd": "0.2003725",
            "experiment_reserved_usd": "0",
            "active_reservations": 0,
            "t002_reserve_event": {
                key: events[1188].get(key)
                for key in ("seq", "timestamp", "previous_sha256", "event_sha256", "reservation_id", "idempotency_key", "reserved_usd", "estimated_usage")
            },
            "t002_void_event": {
                key: events[1189].get(key)
                for key in ("seq", "timestamp", "previous_sha256", "event_sha256", "reservation_id", "reason")
            },
            "anchor_head_matches": anchor.get("chain_sha256") == ledger_head,
        },
        "security_evidence": {
            "credential_values_read_by_sealer": False,
            "secret_like_values_persisted_in_run_tree": 0,
            "prior_editor_outputs_available_to_successor_editor": False,
        },
        "sealed_modes": {
            "regular_files": "0400",
            "run_directories": "0500",
            "tmux_log": "0400",
        },
        "tree_manifest": tree,
        "symlink_manifest": symlinks,
        "recorded_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    if record["ledger"]["anchor_head_matches"] is not True:
        raise RuntimeError("budget anchor does not match ledger head")
    atomic_json(OUTPUT, record)
    print(json.dumps({
        "output": str(OUTPUT),
        "sha256": sha256_file(OUTPUT),
        "tree_manifest_root": tree["manifest_root"],
        "regular_file_count": tree["regular_file_count"],
        "secret_like_values": 0,
    }, sort_keys=True))


if __name__ == "__main__":
    main()

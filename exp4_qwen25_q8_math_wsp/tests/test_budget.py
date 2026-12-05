from __future__ import annotations

import json
import stat
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_quant.budget import (
    ABSOLUTE_STOP_USD,
    ASTRA_MODEL,
    GLOBAL_APP_STOP_USD,
    GPT6_ASTRA_MODEL,
    MAX_ESTIMATED_INPUT_TOKENS,
    PHASE_CAPS_USD,
    AbsoluteBudgetExceeded,
    BudgetError,
    BudgetExceeded,
    BudgetManager,
    BudgetPhase,
    LedgerIntegrityError,
    TokenUsage,
    UsageError,
    calculate_cost,
)


def test_standard_and_cache_token_rates() -> None:
    assert calculate_cost(TokenUsage(100_000, output_tokens=100_000)) == Decimal("1.2")
    assert calculate_cost(TokenUsage(100_000, cached_input_tokens=100_000)) == Decimal("0.01")
    assert calculate_cost(TokenUsage(100_000, cache_write_tokens=100_000)) == Decimal("0.25")
    usage = TokenUsage(
        200_000,
        cached_input_tokens=40_000,
        cache_write_tokens=20_000,
        output_tokens=100_000,
    )
    assert calculate_cost(usage) == Decimal("1.334")


def test_astra_standard_and_cache_token_rates_are_model_keyed() -> None:
    assert calculate_cost(TokenUsage(100_000, output_tokens=100_000), model=ASTRA_MODEL) == Decimal(
        "4.8"
    )
    assert calculate_cost(
        TokenUsage(100_000, cached_input_tokens=100_000), model=ASTRA_MODEL
    ) == Decimal("0.04")
    assert calculate_cost(
        TokenUsage(100_000, cache_write_tokens=100_000), model=ASTRA_MODEL
    ) == Decimal("1")


def test_gpt6_astra_standard_and_cache_token_rates_are_model_keyed() -> None:
    assert calculate_cost(
        TokenUsage(100_000, output_tokens=100_000), model=GPT6_ASTRA_MODEL
    ) == Decimal("6")
    assert calculate_cost(
        TokenUsage(100_000, cached_input_tokens=100_000), model=GPT6_ASTRA_MODEL
    ) == Decimal("0.1")
    assert calculate_cost(
        TokenUsage(100_000, cache_write_tokens=100_000), model=GPT6_ASTRA_MODEL
    ) == Decimal("1.25")


def test_nested_phase_caps_match_preregistration() -> None:
    assert PHASE_CAPS_USD == {
        BudgetPhase.PILOT: Decimal("9.00"),
        BudgetPhase.SCREEN: Decimal("66.75"),
        BudgetPhase.CONFIRM: Decimal("22.50"),
    }


def test_long_context_multiplier_applies_to_entire_request() -> None:
    usage = TokenUsage(273_000, output_tokens=100_000)
    # 273k * $2 * 2 + 100k * $10 * 1.5
    assert calculate_cost(usage) == Decimal("2.592")


def test_usage_rejects_overlapping_breakdown() -> None:
    with pytest.raises(UsageError):
        TokenUsage(100, cached_input_tokens=80, cache_write_tokens=30)


def test_preflight_and_postcharge_append_jsonl_and_release_reservation(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.jsonl"
    manager = BudgetManager(ledger)
    estimate = TokenUsage(10_000, cache_write_tokens=10_000, output_tokens=1_000)

    reservation = manager.preflight(BudgetPhase.PILOT, estimate)
    reserved = manager.snapshot()
    assert reserved.active_reservations == 1
    assert reserved.reserved_usd == calculate_cost(estimate)
    assert reserved.spent_usd == 0

    actual = TokenUsage(
        8_000, cached_input_tokens=4_000, cache_write_tokens=1_000, output_tokens=700
    )
    charge = manager.postcharge(reservation, actual, response_id="resp_test_1")
    final = manager.snapshot()
    assert charge.actual_usd == calculate_cost(actual)
    assert final.active_reservations == 0
    assert final.reserved_usd == 0
    assert final.spent_usd == charge.actual_usd

    lines = ledger.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["kind"] for line in lines] == ["reserve", "charge"]
    assert stat.S_IMODE(ledger.stat().st_mode) == 0o600


def test_active_reservations_count_toward_phase_cap(tmp_path: Path) -> None:
    caps = {
        BudgetPhase.PILOT: Decimal("0.01"),
        BudgetPhase.SCREEN: Decimal(1),
        BudgetPhase.CONFIRM: Decimal(1),
    }
    manager = BudgetManager(tmp_path / "ledger.jsonl", phase_caps=caps)
    estimate = TokenUsage(0, output_tokens=600)  # $0.006
    manager.preflight("pilot", estimate)

    with pytest.raises(BudgetExceeded, match="phase cap"):
        manager.preflight("pilot", estimate)


def test_configured_limits_can_only_tighten_safety_stops(tmp_path: Path) -> None:
    raised_caps = dict(PHASE_CAPS_USD)
    raised_caps[BudgetPhase.PILOT] += Decimal("0.01")
    with pytest.raises(BudgetError, match="cannot exceed"):
        BudgetManager(tmp_path / "phase.jsonl", phase_caps=raised_caps)
    with pytest.raises(BudgetError, match="global budget"):
        BudgetManager(
            tmp_path / "app.jsonl",
            app_stop_usd=GLOBAL_APP_STOP_USD + Decimal("0.01"),
        )
    with pytest.raises(BudgetError, match="global budget"):
        BudgetManager(
            tmp_path / "absolute.jsonl",
            absolute_stop_usd=ABSOLUTE_STOP_USD + Decimal("0.01"),
        )


def test_global_and_absolute_preflight_stops(tmp_path: Path) -> None:
    tightened_caps = {phase: Decimal("0.10") for phase in BudgetPhase}
    manager = BudgetManager(
        tmp_path / "global.jsonl",
        phase_caps=tightened_caps,
        app_stop_usd=Decimal("0.01"),
        absolute_stop_usd=Decimal("0.02"),
    )
    with pytest.raises(BudgetExceeded, match="global application"):
        manager.preflight("pilot", TokenUsage(0, output_tokens=1_100))
    with pytest.raises(AbsoluteBudgetExceeded, match="absolute"):
        manager.preflight("pilot", TokenUsage(0, output_tokens=2_100))


def test_rejects_estimate_at_250k_before_reserving(tmp_path: Path) -> None:
    manager = BudgetManager(tmp_path / "ledger.jsonl")
    with pytest.raises(BudgetExceeded, match="below 250k"):
        manager.preflight("pilot", TokenUsage(MAX_ESTIMATED_INPUT_TOKENS, output_tokens=1))
    assert manager.snapshot().active_reservations == 0


def test_postcharge_records_overrun_then_stops_future_work(tmp_path: Path) -> None:
    caps = {
        BudgetPhase.PILOT: Decimal("0.01"),
        BudgetPhase.SCREEN: Decimal(10),
        BudgetPhase.CONFIRM: Decimal(10),
    }
    manager = BudgetManager(tmp_path / "ledger.jsonl", phase_caps=caps)
    reservation = manager.preflight("pilot", TokenUsage(0, output_tokens=100))

    with pytest.raises(BudgetExceeded, match="phase cap"):
        manager.postcharge(
            reservation, TokenUsage(0, output_tokens=2_000), response_id="resp_overrun"
        )

    snapshot = manager.snapshot()
    assert snapshot.active_reservations == 0
    assert snapshot.spent_usd == Decimal("0.02")
    with pytest.raises(BudgetExceeded):
        manager.preflight("pilot", TokenUsage(0, output_tokens=1))


def test_void_is_append_only_and_releases_confirmed_nonbillable_request(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.jsonl"
    manager = BudgetManager(ledger)
    reservation = manager.preflight("pilot", TokenUsage(100, output_tokens=100))
    manager.void(reservation, reason="authentication_failed")

    snapshot = manager.snapshot()
    assert snapshot.active_reservations == 0
    assert snapshot.spent_usd == 0
    assert [
        json.loads(line)["kind"] for line in ledger.read_text(encoding="utf-8").splitlines()
    ] == ["reserve", "void"]


def test_malformed_or_partial_ledger_fails_closed(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"seq":1', encoding="utf-8")
    ledger.chmod(0o600)

    with pytest.raises(LedgerIntegrityError, match="partial"):
        BudgetManager(ledger).snapshot()


def test_insecure_existing_ledger_fails_closed(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("", encoding="utf-8")
    ledger.chmod(0o644)

    with pytest.raises(LedgerIntegrityError, match="no broader than 0600"):
        BudgetManager(ledger).snapshot()


def test_anchor_rejects_ledger_truncation_or_replacement(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    manager = BudgetManager(ledger)
    reservation = manager.preflight("pilot", TokenUsage(10, output_tokens=10))
    manager.postcharge(reservation, TokenUsage(5, output_tokens=5))
    original = ledger.read_bytes()
    ledger.write_bytes(original.splitlines(keepends=True)[0])
    with pytest.raises(LedgerIntegrityError, match="replaced, truncated"):
        manager.snapshot()


def test_hashed_event_mutation_is_detected(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    manager = BudgetManager(ledger)
    manager.preflight("pilot", TokenUsage(10, output_tokens=10))
    event = json.loads(ledger.read_text(encoding="utf-8"))
    event["reserved_usd"] = "0"
    ledger.write_text(json.dumps(event, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(LedgerIntegrityError, match="event hash"):
        manager.snapshot()


def test_mixed_sol_and_astra_records_share_one_hash_chain(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    manager = BudgetManager(ledger, experiment_id="astra-math-v1")
    sol = manager.preflight("screen", TokenUsage(100, output_tokens=10))
    manager.postcharge(sol, TokenUsage(80, output_tokens=8), response_id="resp_sol")
    astra = manager.preflight("screen", TokenUsage(100, output_tokens=10), model=ASTRA_MODEL)
    manager.postcharge(astra, TokenUsage(80, output_tokens=8), response_id="resp_astra")

    events = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert [event["model"] for event in events] == [
        "gpt-6.2-sol",
        "gpt-6.2-sol",
        ASTRA_MODEL,
        ASTRA_MODEL,
    ]
    assert all(event["experiment_id"] == "astra-math-v1" for event in events)
    assert BudgetManager(ledger, experiment_id="astra-math-v1").snapshot().spent_usd == (
        calculate_cost(TokenUsage(80, output_tokens=8))
        + calculate_cost(TokenUsage(80, output_tokens=8), model=ASTRA_MODEL)
    )


def test_legacy_sol_records_without_experiment_or_idempotency_remain_readable(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.jsonl"
    records = [
        {
            "seq": 1,
            "timestamp": "2026-01-01T00:00:00+00:00",
            "model": "gpt-6.2-sol",
            "kind": "reserve",
            "phase": "pilot",
            "reservation_id": "rsv_legacy",
            "reserved_usd": "0.001",
            "estimated_usage": TokenUsage(0, output_tokens=100).as_dict(),
        },
        {
            "seq": 2,
            "timestamp": "2026-01-01T00:00:01+00:00",
            "model": "gpt-6.2-sol",
            "kind": "charge",
            "phase": "pilot",
            "reservation_id": "rsv_legacy",
            "actual_usd": "0.001",
            "actual_usage": TokenUsage(0, output_tokens=100).as_dict(),
            "response_id": "resp_legacy",
        },
    ]
    ledger.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    ledger.chmod(0o600)

    snapshot = BudgetManager(ledger).snapshot()
    assert snapshot.spent_usd == Decimal("0.001")
    assert snapshot.active_reservations == 0


def test_experiment_cap_counts_spend_and_active_reservations(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    manager = BudgetManager(
        ledger,
        experiment_id="astra-math-v1",
        experiment_cap_usd=Decimal("0.01"),
    )
    usage = TokenUsage(0, output_tokens=200)  # Astra: $0.008.
    reservation = manager.preflight("screen", usage, model=ASTRA_MODEL)
    assert reservation.experiment_id == "astra-math-v1"
    assert reservation.idempotency_key == reservation.reservation_id
    assert manager.snapshot().experiment_committed_usd == Decimal("0.008")

    with pytest.raises(BudgetExceeded, match="experiment budget cap"):
        manager.preflight("screen", usage, model=ASTRA_MODEL)

    manager.postcharge(reservation, TokenUsage(0, output_tokens=100))
    snapshot = manager.snapshot()
    assert snapshot.experiment_spent_usd == Decimal("0.004")
    assert snapshot.experiment_reserved_usd == 0

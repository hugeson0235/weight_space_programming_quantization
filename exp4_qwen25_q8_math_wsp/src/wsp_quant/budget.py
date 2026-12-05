"""Fail-closed token accounting and an append-only OpenAI spend ledger."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any, Final

MODEL: Final[str] = "gpt-6.2-sol"
ASTRA_MODEL: Final[str] = "gpt-6.2-astra"
GPT6_ASTRA_MODEL: Final[str] = "gpt-6-astra"
SUPPORTED_MODELS: Final[frozenset[str]] = frozenset(
    {MODEL, ASTRA_MODEL, GPT6_ASTRA_MODEL}
)
ONE_MILLION: Final[Decimal] = Decimal(1_000_000)
INPUT_RATE: Final[Decimal] = Decimal(2)
CACHED_INPUT_RATE: Final[Decimal] = Decimal("0.10")
CACHE_WRITE_RATE: Final[Decimal] = Decimal("2.50")
OUTPUT_RATE: Final[Decimal] = Decimal(10)
MODEL_RATES: Final[Mapping[str, tuple[Decimal, Decimal, Decimal, Decimal]]] = {
    MODEL: (INPUT_RATE, CACHED_INPUT_RATE, CACHE_WRITE_RATE, OUTPUT_RATE),
    ASTRA_MODEL: (Decimal(8), Decimal("0.40"), Decimal(10), Decimal(40)),
    GPT6_ASTRA_MODEL: (Decimal(10), Decimal(1), Decimal("12.50"), Decimal(50)),
}
LONG_CONTEXT_THRESHOLD: Final[int] = 272_000
MAX_ESTIMATED_INPUT_TOKENS: Final[int] = 250_000

DEFAULT_LEDGER_PATH: Final[Path] = Path(
    "/home/jovyan/.local/state/seungho-weight-space/openai-budget.jsonl"
)
GLOBAL_APP_STOP_USD: Final[Decimal] = Decimal(135)
ABSOLUTE_STOP_USD: Final[Decimal] = Decimal(150)
MAX_EXPERIMENT_CAP_USD: Final[Decimal] = Decimal(30)


class BudgetPhase(str, Enum):
    PILOT = "pilot"
    SCREEN = "screen"
    CONFIRM = "confirm"


PHASE_CAPS_USD: Final[Mapping[BudgetPhase, Decimal]] = {
    BudgetPhase.PILOT: Decimal(9),
    BudgetPhase.SCREEN: Decimal("66.75"),
    BudgetPhase.CONFIRM: Decimal("22.50"),
}

_SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_MAX_LEDGER_BYTES = 64 * 1024 * 1024


class BudgetError(RuntimeError):
    """Base class for budget and ledger failures."""


class BudgetExceeded(BudgetError):
    """A phase or application stop would be exceeded."""


class AbsoluteBudgetExceeded(BudgetExceeded):
    """Actual charges have crossed the non-negotiable absolute stop."""


class LedgerIntegrityError(BudgetError):
    """The append-only ledger is malformed, unsafe, or inconsistent."""


class UsageError(BudgetError):
    """API usage is absent or internally inconsistent."""


def _nonnegative_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise UsageError(f"{field} must be a non-negative integer")
    if value < 0:
        raise UsageError(f"{field} must be a non-negative integer")
    return value


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


@dataclass(frozen=True)
class TokenUsage:
    """Billable token categories from one Responses API request."""

    input_tokens: int
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        for name in (
            "input_tokens",
            "cached_input_tokens",
            "cache_write_tokens",
            "output_tokens",
        ):
            object.__setattr__(self, name, _nonnegative_int(getattr(self, name), name))
        if self.cached_input_tokens + self.cache_write_tokens > self.input_tokens:
            raise UsageError("cached and cache-write tokens exceed total input tokens")

    @classmethod
    def from_api(cls, usage: Any) -> TokenUsage:
        if usage is None:
            raise UsageError("OpenAI response did not include token usage")
        details = _field(usage, "input_tokens_details", None)
        return cls(
            input_tokens=_field(usage, "input_tokens", None),
            cached_input_tokens=_field(details, "cached_tokens", 0) or 0,
            cache_write_tokens=_field(details, "cache_write_tokens", 0) or 0,
            output_tokens=_field(usage, "output_tokens", None),
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
        }

    def __add__(self, other: TokenUsage) -> TokenUsage:
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


def calculate_cost(usage: TokenUsage, model: str = MODEL) -> Decimal:
    """Calculate Standard-tier cost for one request to a supported editor model.

    ``MODEL`` remains the default so historical callers and ledgers retain their
    exact GPT-6.2 Sol behavior.  New reservations record their model explicitly.
    """

    try:
        input_rate, cached_rate, cache_write_rate, output_rate = MODEL_RATES[model]
    except KeyError as exc:
        raise UsageError("unsupported editor model for budget accounting") from exc

    ordinary_input = usage.input_tokens - usage.cached_input_tokens - usage.cache_write_tokens
    input_multiplier = Decimal(2) if usage.input_tokens > LONG_CONTEXT_THRESHOLD else Decimal(1)
    output_multiplier = (
        Decimal("1.5") if usage.input_tokens > LONG_CONTEXT_THRESHOLD else Decimal(1)
    )
    input_cost = (
        Decimal(ordinary_input) * input_rate
        + Decimal(usage.cached_input_tokens) * cached_rate
        + Decimal(usage.cache_write_tokens) * cache_write_rate
    )
    output_cost = Decimal(usage.output_tokens) * output_rate
    return (input_cost * input_multiplier + output_cost * output_multiplier) / ONE_MILLION


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    phase: BudgetPhase
    reserved_usd: Decimal
    estimated_usage: TokenUsage
    model: str = MODEL
    experiment_id: str | None = None
    idempotency_key: str | None = None


@dataclass(frozen=True)
class Charge:
    reservation_id: str
    phase: BudgetPhase
    actual_usd: Decimal
    actual_usage: TokenUsage
    response_id: str | None
    model: str = MODEL
    experiment_id: str | None = None


@dataclass(frozen=True)
class BudgetSnapshot:
    spent_usd: Decimal
    reserved_usd: Decimal
    spent_by_phase: Mapping[BudgetPhase, Decimal]
    reserved_by_phase: Mapping[BudgetPhase, Decimal]
    active_reservations: int
    experiment_id: str | None = None
    experiment_spent_usd: Decimal = Decimal(0)
    experiment_reserved_usd: Decimal = Decimal(0)

    @property
    def committed_usd(self) -> Decimal:
        return self.spent_usd + self.reserved_usd

    @property
    def experiment_committed_usd(self) -> Decimal:
        return self.experiment_spent_usd + self.experiment_reserved_usd


@dataclass
class _LedgerState:
    event_count: int
    active: dict[str, dict[str, Any]]
    spent_by_phase: dict[BudgetPhase, Decimal]
    spent_by_experiment: dict[str, Decimal] = field(default_factory=dict)
    chain_sha256: str = "0" * 64

    @property
    def spent(self) -> Decimal:
        return sum(self.spent_by_phase.values(), Decimal(0))

    @property
    def reserved_by_phase(self) -> dict[BudgetPhase, Decimal]:
        totals = {phase: Decimal(0) for phase in BudgetPhase}
        for event in self.active.values():
            totals[BudgetPhase(event["phase"])] += _money(event["reserved_usd"])
        return totals

    @property
    def reserved(self) -> Decimal:
        return sum(self.reserved_by_phase.values(), Decimal(0))

    def experiment_spent(self, experiment_id: str) -> Decimal:
        return self.spent_by_experiment.get(experiment_id, Decimal(0))

    def experiment_reserved(self, experiment_id: str) -> Decimal:
        return sum(
            (
                _money(event["reserved_usd"])
                for event in self.active.values()
                if event.get("experiment_id") == experiment_id
            ),
            Decimal(0),
        )


def _money(value: Any) -> Decimal:
    try:
        converted = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise LedgerIntegrityError("ledger contains invalid money data") from exc
    if not converted.is_finite() or converted < 0:
        raise LedgerIntegrityError("ledger contains invalid money data")
    return converted


def _validate_identifier(value: str | None, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not _SAFE_ID.fullmatch(value):
        raise LedgerIntegrityError("ledger identifier is invalid")
    return value


class BudgetManager:
    """Serialize reservations and charges through an owner-only JSONL ledger."""

    def __init__(
        self,
        ledger_path: str | os.PathLike[str] = DEFAULT_LEDGER_PATH,
        *,
        phase_caps: Mapping[BudgetPhase | str, Decimal | str | int] | None = None,
        app_stop_usd: Decimal | str | int = GLOBAL_APP_STOP_USD,
        absolute_stop_usd: Decimal | str | int = ABSOLUTE_STOP_USD,
        experiment_id: str | None = None,
        experiment_cap_usd: Decimal | str | int = MAX_EXPERIMENT_CAP_USD,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.anchor_path = self.ledger_path.with_name(self.ledger_path.name + ".anchor.json")
        source_caps = PHASE_CAPS_USD if phase_caps is None else phase_caps
        try:
            self.phase_caps = {
                BudgetPhase(phase): Decimal(str(cap)) for phase, cap in source_caps.items()
            }
        except (ValueError, InvalidOperation) as exc:
            raise BudgetError("invalid phase cap configuration") from exc
        if set(self.phase_caps) != set(BudgetPhase):
            raise BudgetError("all phase caps must be configured")
        if any(not value.is_finite() or value < 0 for value in self.phase_caps.values()):
            raise BudgetError("phase caps must be finite and non-negative")
        if any(self.phase_caps[phase] > PHASE_CAPS_USD[phase] for phase in BudgetPhase):
            raise BudgetError("phase caps cannot exceed application safety limits")
        try:
            self.app_stop_usd = Decimal(str(app_stop_usd))
            self.absolute_stop_usd = Decimal(str(absolute_stop_usd))
        except (InvalidOperation, ValueError) as exc:
            raise BudgetError("invalid global budget stops") from exc
        if (
            not self.app_stop_usd.is_finite()
            or not self.absolute_stop_usd.is_finite()
            or self.app_stop_usd < 0
            or self.absolute_stop_usd < self.app_stop_usd
            or self.app_stop_usd > GLOBAL_APP_STOP_USD
            or self.absolute_stop_usd > ABSOLUTE_STOP_USD
        ):
            raise BudgetError("invalid global budget stops")
        try:
            validated_experiment = _validate_identifier(experiment_id, optional=True)
            experiment_cap = Decimal(str(experiment_cap_usd))
        except (LedgerIntegrityError, InvalidOperation, ValueError) as exc:
            raise BudgetError("invalid experiment budget configuration") from exc
        if (
            not experiment_cap.is_finite()
            or experiment_cap < 0
            or experiment_cap > MAX_EXPERIMENT_CAP_USD
        ):
            raise BudgetError("experiment cap must be between zero and 30 USD")
        self.experiment_id = validated_experiment
        self.experiment_cap_usd = experiment_cap

    @contextmanager
    def _locked_ledger(self) -> Iterator[tuple[int, _LedgerState]]:
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as exc:
            raise LedgerIntegrityError("ledger directory is unavailable") from exc

        flags = (
            os.O_RDWR
            | os.O_APPEND
            | os.O_CREAT
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            fd = os.open(self.ledger_path, flags, 0o600)
        except OSError as exc:
            raise LedgerIntegrityError("ledger cannot be opened safely") from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise LedgerIntegrityError("ledger must be a regular file")
            if stat.S_IMODE(info.st_mode) & ~0o600:
                raise LedgerIntegrityError("ledger permissions must be no broader than 0600")
            if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
                raise LedgerIntegrityError("ledger must be owned by this user")
            if info.st_size > _MAX_LEDGER_BYTES:
                raise LedgerIntegrityError("ledger is unexpectedly large")

            os.lseek(fd, 0, os.SEEK_SET)
            chunks: list[bytes] = []
            remaining = _MAX_LEDGER_BYTES + 1
            while remaining:
                chunk = os.read(fd, min(64 * 1024, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw = b"".join(chunks)
            if len(raw) > _MAX_LEDGER_BYTES:
                raise LedgerIntegrityError("ledger is unexpectedly large")
            state = self._parse_ledger(raw)
            self._verify_or_initialize_anchor(info, state)
            yield fd, state
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _parse_ledger(self, raw: bytes) -> _LedgerState:
        state = _LedgerState(
            event_count=0,
            active={},
            spent_by_phase={phase: Decimal(0) for phase in BudgetPhase},
        )
        if not raw:
            return state
        if not raw.endswith(b"\n"):
            raise LedgerIntegrityError("ledger has a partial final record")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LedgerIntegrityError("ledger is not UTF-8") from exc

        hashed_events_started = False
        previous = "0" * 64
        for expected_sequence, line in enumerate(text.splitlines(), start=1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LedgerIntegrityError("ledger contains invalid JSON") from exc
            if not isinstance(event, dict) or event.get("seq") != expected_sequence:
                raise LedgerIntegrityError("ledger sequence is invalid")
            claimed_hash = event.pop("event_sha256", None)
            claimed_previous = event.get("previous_sha256")
            if claimed_hash is None and claimed_previous is None:
                if hashed_events_started:
                    raise LedgerIntegrityError("legacy ledger record follows hashed records")
                previous = hashlib.sha256(
                    json.dumps(
                        event,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=True,
                    ).encode("utf-8")
                ).hexdigest()
            else:
                hashed_events_started = True
                if claimed_previous != previous:
                    raise LedgerIntegrityError("ledger hash chain is broken")
                observed_hash = hashlib.sha256(
                    json.dumps(
                        event,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=True,
                    ).encode("utf-8")
                ).hexdigest()
                if claimed_hash != observed_hash:
                    raise LedgerIntegrityError("ledger event hash does not match")
                previous = claimed_hash
            model = event.get("model")
            if model not in SUPPORTED_MODELS:
                raise LedgerIntegrityError("ledger model is invalid")
            experiment_id = _validate_identifier(event.get("experiment_id"), optional=True)
            try:
                phase = BudgetPhase(event.get("phase"))
            except ValueError as exc:
                raise LedgerIntegrityError("ledger phase is invalid") from exc
            reservation_id = _validate_identifier(event.get("reservation_id"))
            kind = event.get("kind")
            if kind == "reserve":
                if reservation_id in state.active:
                    raise LedgerIntegrityError("duplicate active reservation")
                _money(event.get("reserved_usd"))
                self._usage_from_event(event, "estimated_usage")
                _validate_identifier(event.get("idempotency_key"), optional=True)
                state.active[reservation_id] = event
            elif kind == "charge":
                active = state.active.pop(reservation_id, None)
                if (
                    active is None
                    or active.get("phase") != phase.value
                    or active.get("model") != model
                    or active.get("experiment_id") != experiment_id
                ):
                    raise LedgerIntegrityError("charge has no matching reservation")
                amount = _money(event.get("actual_usd"))
                self._usage_from_event(event, "actual_usage")
                _validate_identifier(event.get("response_id"), optional=True)
                state.spent_by_phase[phase] += amount
                if experiment_id is not None:
                    state.spent_by_experiment[experiment_id] = (
                        state.spent_by_experiment.get(experiment_id, Decimal(0)) + amount
                    )
            elif kind == "void":
                active = state.active.pop(reservation_id, None)
                if (
                    active is None
                    or active.get("phase") != phase.value
                    or active.get("model") != model
                    or active.get("experiment_id") != experiment_id
                ):
                    raise LedgerIntegrityError("void has no matching reservation")
                _validate_identifier(event.get("reason"))
            else:
                raise LedgerIntegrityError("ledger event kind is invalid")
            state.event_count = expected_sequence
            state.chain_sha256 = previous
        return state

    @staticmethod
    def _usage_from_event(event: Mapping[str, Any], key: str) -> TokenUsage:
        usage = event.get(key)
        if not isinstance(usage, Mapping):
            raise LedgerIntegrityError("ledger usage data is invalid")
        try:
            return TokenUsage(**usage)
        except (TypeError, UsageError) as exc:
            raise LedgerIntegrityError("ledger usage data is invalid") from exc

    def _append(self, fd: int, state: _LedgerState, event: dict[str, Any]) -> None:
        event = {
            "seq": state.event_count + 1,
            "timestamp": datetime.now(UTC).isoformat(),
            "model": MODEL,
            "previous_sha256": state.chain_sha256,
            **event,
        }
        event["event_sha256"] = hashlib.sha256(
            json.dumps(
                event,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
            ).encode("utf-8")
        ).hexdigest()
        encoded = (
            json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
        ).encode("utf-8")
        if len(encoded) > 64 * 1024:
            raise LedgerIntegrityError("ledger record is unexpectedly large")
        written = os.write(fd, encoded)
        if written != len(encoded):
            raise LedgerIntegrityError("ledger append was incomplete")
        os.fsync(fd)
        state.event_count += 1
        state.chain_sha256 = str(event["event_sha256"])
        self._write_anchor(os.fstat(fd), state)

    def _verify_or_initialize_anchor(self, info: os.stat_result, state: _LedgerState) -> None:
        """Detect ledger replacement/truncation using an owner-only sidecar anchor."""

        expected = {
            "schema_version": 1,
            "device": int(info.st_dev),
            "inode": int(info.st_ino),
            "size": int(info.st_size),
            "events": state.event_count,
            "chain_sha256": state.chain_sha256,
        }
        if not self.anchor_path.exists():
            self._write_anchor(info, state)
            return
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            anchor_fd = os.open(self.anchor_path, flags)
        except OSError as exc:
            raise LedgerIntegrityError("ledger anchor cannot be opened safely") from exc
        try:
            anchor_info = os.fstat(anchor_fd)
            if not stat.S_ISREG(anchor_info.st_mode):
                raise LedgerIntegrityError("ledger anchor must be a regular file")
            if stat.S_IMODE(anchor_info.st_mode) & ~0o600:
                raise LedgerIntegrityError("ledger anchor permissions must be owner-only")
            if hasattr(os, "geteuid") and anchor_info.st_uid != os.geteuid():
                raise LedgerIntegrityError("ledger anchor must be owned by this user")
            raw = os.read(anchor_fd, 4097)
            if len(raw) > 4096:
                raise LedgerIntegrityError("ledger anchor is unexpectedly large")
            observed = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LedgerIntegrityError("ledger anchor is malformed") from exc
        finally:
            os.close(anchor_fd)
        if observed != expected:
            raise LedgerIntegrityError(
                "ledger was replaced, truncated, modified, or not durably anchored"
            )

    def _write_anchor(self, info: os.stat_result, state: _LedgerState) -> None:
        payload = {
            "schema_version": 1,
            "device": int(info.st_dev),
            "inode": int(info.st_ino),
            "size": int(info.st_size),
            "events": state.event_count,
            "chain_sha256": state.chain_sha256,
        }
        self.anchor_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.anchor_path.name}.", dir=self.anchor_path.parent
        )
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True, separators=(",", ":")))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, self.anchor_path)
            directory_fd = os.open(self.anchor_path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass

    @staticmethod
    def _phase(value: BudgetPhase | str) -> BudgetPhase:
        try:
            return BudgetPhase(value)
        except ValueError as exc:
            raise BudgetError("unknown budget phase") from exc

    def preflight(
        self,
        phase: BudgetPhase | str,
        estimated_usage: TokenUsage,
        *,
        model: str = MODEL,
    ) -> Reservation:
        """Atomically reserve the conservative cost of one future request."""

        selected_phase = self._phase(phase)
        if model not in SUPPORTED_MODELS:
            raise BudgetError("unsupported editor model")
        if estimated_usage.input_tokens >= MAX_ESTIMATED_INPUT_TOKENS:
            raise BudgetExceeded("estimated request input must remain below 250k tokens")
        reserved_cost = calculate_cost(estimated_usage, model=model)

        with self._locked_ledger() as (fd, state):
            reserved_by_phase = state.reserved_by_phase
            phase_committed = (
                state.spent_by_phase[selected_phase]
                + reserved_by_phase[selected_phase]
                + reserved_cost
            )
            total_committed = state.spent + state.reserved + reserved_cost
            experiment_committed = None
            if self.experiment_id is not None:
                experiment_committed = (
                    state.experiment_spent(self.experiment_id)
                    + state.experiment_reserved(self.experiment_id)
                    + reserved_cost
                )
            if phase_committed > self.phase_caps[selected_phase]:
                raise BudgetExceeded(f"{selected_phase.value} phase cap would be exceeded")
            if total_committed > self.absolute_stop_usd:
                raise AbsoluteBudgetExceeded("absolute budget stop would be exceeded")
            if total_committed > self.app_stop_usd:
                raise BudgetExceeded("global application stop would be exceeded")
            if experiment_committed is not None and experiment_committed > self.experiment_cap_usd:
                raise BudgetExceeded("experiment budget cap would be exceeded")

            reservation_id = f"rsv_{uuid.uuid4().hex}"
            reservation = Reservation(
                reservation_id=reservation_id,
                phase=selected_phase,
                reserved_usd=reserved_cost,
                estimated_usage=estimated_usage,
                model=model,
                experiment_id=self.experiment_id,
                idempotency_key=reservation_id,
            )
            experiment_fields = (
                {"experiment_id": self.experiment_id} if self.experiment_id is not None else {}
            )
            self._append(
                fd,
                state,
                {
                    "kind": "reserve",
                    "phase": selected_phase.value,
                    "model": model,
                    "reservation_id": reservation.reservation_id,
                    "idempotency_key": reservation.idempotency_key,
                    "reserved_usd": str(reserved_cost),
                    "estimated_usage": estimated_usage.as_dict(),
                    **experiment_fields,
                },
            )
            return reservation

    def postcharge(
        self,
        reservation: Reservation,
        actual_usage: TokenUsage,
        *,
        response_id: str | None = None,
    ) -> Charge:
        """Replace a reservation with the response's actual, auditable charge."""

        response_id = _validate_identifier(response_id, optional=True)
        if reservation.model not in SUPPORTED_MODELS:
            raise LedgerIntegrityError("reservation model is invalid")
        actual_cost = calculate_cost(actual_usage, model=reservation.model)
        with self._locked_ledger() as (fd, state):
            active = state.active.get(reservation.reservation_id)
            if active is None:
                raise LedgerIntegrityError("reservation is not active")
            if (
                active.get("phase") != reservation.phase.value
                or _money(active.get("reserved_usd")) != reservation.reserved_usd
                or active.get("model") != reservation.model
                or active.get("experiment_id") != reservation.experiment_id
                or active.get("idempotency_key") != reservation.idempotency_key
            ):
                raise LedgerIntegrityError("reservation does not match ledger")

            reserved_by_phase = state.reserved_by_phase
            future_phase_committed = (
                state.spent_by_phase[reservation.phase]
                + reserved_by_phase[reservation.phase]
                - reservation.reserved_usd
                + actual_cost
            )
            future_total_committed = (
                state.spent + state.reserved - reservation.reserved_usd + actual_cost
            )
            future_experiment_committed = None
            if reservation.experiment_id is not None:
                future_experiment_committed = (
                    state.experiment_spent(reservation.experiment_id)
                    + state.experiment_reserved(reservation.experiment_id)
                    - reservation.reserved_usd
                    + actual_cost
                )
            experiment_fields = (
                {"experiment_id": reservation.experiment_id}
                if reservation.experiment_id is not None
                else {}
            )
            self._append(
                fd,
                state,
                {
                    "kind": "charge",
                    "phase": reservation.phase.value,
                    "model": reservation.model,
                    "reservation_id": reservation.reservation_id,
                    "actual_usd": str(actual_cost),
                    "actual_usage": actual_usage.as_dict(),
                    "response_id": response_id,
                    **experiment_fields,
                },
            )

        if future_total_committed > self.absolute_stop_usd:
            raise AbsoluteBudgetExceeded("actual charge crossed the absolute budget stop")
        if future_total_committed > self.app_stop_usd:
            raise BudgetExceeded("actual charge crossed the global application stop")
        if future_phase_committed > self.phase_caps[reservation.phase]:
            raise BudgetExceeded("actual charge crossed the phase cap")
        if (
            future_experiment_committed is not None
            and future_experiment_committed > self.experiment_cap_usd
        ):
            raise BudgetExceeded("actual charge crossed the experiment budget cap")
        return Charge(
            reservation_id=reservation.reservation_id,
            phase=reservation.phase,
            actual_usd=actual_cost,
            actual_usage=actual_usage,
            response_id=response_id,
            model=reservation.model,
            experiment_id=reservation.experiment_id,
        )

    def void(self, reservation: Reservation, *, reason: str) -> None:
        """Release a reservation only for a confirmed non-billable request."""

        validated_reason = _validate_identifier(reason)
        if validated_reason is None:  # Defensive; ``reason`` is not optional.
            raise LedgerIntegrityError("void reason is invalid")
        with self._locked_ledger() as (fd, state):
            active = state.active.get(reservation.reservation_id)
            if active is None:
                raise LedgerIntegrityError("reservation is not active")
            if (
                active.get("phase") != reservation.phase.value
                or active.get("model") != reservation.model
                or active.get("experiment_id") != reservation.experiment_id
                or active.get("idempotency_key") != reservation.idempotency_key
            ):
                raise LedgerIntegrityError("reservation does not match ledger")
            experiment_fields = (
                {"experiment_id": reservation.experiment_id}
                if reservation.experiment_id is not None
                else {}
            )
            self._append(
                fd,
                state,
                {
                    "kind": "void",
                    "phase": reservation.phase.value,
                    "model": reservation.model,
                    "reservation_id": reservation.reservation_id,
                    "reason": validated_reason,
                    **experiment_fields,
                },
            )

    def snapshot(self) -> BudgetSnapshot:
        with self._locked_ledger() as (_, state):
            reserved_by_phase = state.reserved_by_phase
            return BudgetSnapshot(
                spent_usd=state.spent,
                reserved_usd=state.reserved,
                spent_by_phase=dict(state.spent_by_phase),
                reserved_by_phase=dict(reserved_by_phase),
                active_reservations=len(state.active),
                experiment_id=self.experiment_id,
                experiment_spent_usd=(
                    state.experiment_spent(self.experiment_id)
                    if self.experiment_id is not None
                    else Decimal(0)
                ),
                experiment_reserved_usd=(
                    state.experiment_reserved(self.experiment_id)
                    if self.experiment_id is not None
                    else Decimal(0)
                ),
            )


__all__ = [
    "ABSOLUTE_STOP_USD",
    "ASTRA_MODEL",
    "CACHED_INPUT_RATE",
    "CACHE_WRITE_RATE",
    "DEFAULT_LEDGER_PATH",
    "GLOBAL_APP_STOP_USD",
    "INPUT_RATE",
    "LONG_CONTEXT_THRESHOLD",
    "MAX_ESTIMATED_INPUT_TOKENS",
    "MAX_EXPERIMENT_CAP_USD",
    "MODEL",
    "MODEL_RATES",
    "OUTPUT_RATE",
    "PHASE_CAPS_USD",
    "SUPPORTED_MODELS",
    "AbsoluteBudgetExceeded",
    "BudgetError",
    "BudgetExceeded",
    "BudgetManager",
    "BudgetPhase",
    "BudgetSnapshot",
    "Charge",
    "LedgerIntegrityError",
    "Reservation",
    "TokenUsage",
    "UsageError",
    "calculate_cost",
]

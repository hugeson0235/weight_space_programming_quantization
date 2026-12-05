"""JSON and Markdown reporting for paired WSP quantization results."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, is_dataclass
from statistics import stdev
from typing import Iterable, Mapping, Sequence

try:  # pragma: no cover - availability is environment-dependent.
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

from .stats import (
    PairedItemResult,
    exact_mcnemar,
    holm_correction,
    noninferiority_margin,
    paired_bootstrap,
    prompt_cluster_bootstrap,
    recovery_estimands,
)


def build_report(
    records: Iterable[PairedItemResult | Mapping[str, object]],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int | None = 0,
    planned_formats: Sequence[str] | None = None,
    holm_family_size: int | None = None,
    confirmatory: bool = False,
    expected_dataset_fingerprints: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Build a statistical report grouped by task and quantization format.

    Confirmatory claims are emitted only when ``confirmatory`` is true, the exact
    selected formats are locked, and the preregistered multiplicity family size
    is supplied.  Degradation, repair, and float-superiority are each separate
    two-sided exact paired-test families within task, with the observed effect
    required to have the preregistered positive direction.
    """

    source_rows = list(records)
    rows = [_coerce_record(record) for record in source_rows]
    if not rows:
        raise ValueError("at least one result record is required")
    descriptive_payloads: dict[
        tuple[str, str, str],
        tuple[Mapping[str, object] | None, Mapping[str, object] | None],
    ] = {}
    for source, row in zip(source_rows, rows):
        key = (row.task, row.format_id, row.item_id)
        if key in descriptive_payloads:
            raise ValueError("paired result item IDs must be unique within a task/format")
        descriptive_payloads[key] = (
            _optional_record_mapping(source, "secondary_endpoints"),
            _optional_record_mapping(source, "output_telemetry"),
        )
    groups: dict[tuple[str, str], list[PairedItemResult]] = {}
    for row in rows:
        groups.setdefault((row.task, row.format_id), []).append(row)

    if planned_formats is not None:
        expected = set(planned_formats)
        if not expected or len(expected) != len(planned_formats):
            raise ValueError("planned_formats must contain unique format names")
        for task in {task for task, _ in groups}:
            observed = {fmt for group_task, fmt in groups if group_task == task}
            if observed != expected:
                raise ValueError(
                    f"format family for {task!r} is incomplete; "
                    f"missing={sorted(expected - observed)}, "
                    f"extra={sorted(observed - expected)}"
                )
    if confirmatory:
        if planned_formats is None:
            raise ValueError("confirmatory reports require locked planned_formats")
        if holm_family_size != 9:
            raise ValueError("confirmatory reports require the nine-quantization family")
        if set(groups_task for groups_task, _ in groups) != {"gsm8k", "ifeval"}:
            raise ValueError("confirmatory reports require exactly GSM8K and IFEval")
        if expected_dataset_fingerprints is None or set(expected_dataset_fingerprints) != {
            "gsm8k",
            "ifeval",
        }:
            raise ValueError("confirmatory reports require both locked dataset fingerprints")
        for task, expected_count in {"gsm8k": 1319, "ifeval": 541}.items():
            task_groups = [group for (group_task, _), group in groups.items() if group_task == task]
            if any(len(group) != expected_count for group in task_groups):
                raise ValueError(
                    f"confirmatory {task} groups require exactly {expected_count} rows"
                )
            expected_fingerprint = expected_dataset_fingerprints[task]
            if len(expected_fingerprint) != 64 or any(
                char not in "0123456789abcdef" for char in expected_fingerprint
            ):
                raise ValueError(f"invalid locked dataset fingerprint for {task}")
            if any(
                row.dataset_fingerprint != expected_fingerprint
                for group in task_groups
                for row in group
            ):
                raise ValueError(f"dataset fingerprint mismatch for {task}")
            _validate_cross_format_alignment(task_groups)

    summaries: list[dict[str, object]] = []
    raw_p_values: dict[str, dict[str, dict[str, float]]] = {}
    for group_index, ((task, format_id), group) in enumerate(sorted(groups.items())):
        _validate_group(group)
        reference = [row.reference for row in group]
        attribution_reference = [
            float(row.engine_reference) if row.engine_reference is not None else row.reference
            for row in group
        ]
        untreated = [row.untreated for row in group]
        treated = [row.treated for row in group]
        clusters = [row.cluster_id or row.item_id for row in group]
        estimates = recovery_estimands(group)
        control_estimands = _control_estimands(group)
        control_contrasts = _control_contrast_summary(
            group,
            control_estimands,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=_derived_seed(seed, group_index, 20),
        )
        group_payloads = [
            descriptive_payloads[(row.task, row.format_id, row.item_id)] for row in group
        ]
        secondary_endpoints = _secondary_endpoint_summary(
            group,
            [payload[0] for payload in group_payloads],
            n_resamples=n_resamples,
            confidence=confidence,
            seed=_derived_seed(seed, group_index, 10),
            required=confirmatory,
        )
        output_pathologies = _output_pathology_summary(
            group,
            [payload[1] for payload in group_payloads],
            n_resamples=n_resamples,
            confidence=confidence,
            seed=_derived_seed(seed, group_index, 11),
            required=confirmatory,
        )
        if confirmatory and (
            control_estimands is None or any(row.reference_treated is None for row in group)
        ):
            raise ValueError("confirmatory reports require all preregistered attribution controls")

        degradation_ci = _contrast_interval(
            untreated,
            attribution_reference,
            task=task,
            cluster_ids=clusters,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=_derived_seed(seed, group_index, 0),
        )
        gain_ci = _contrast_interval(
            untreated,
            treated,
            task=task,
            cluster_ids=clusters,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=_derived_seed(seed, group_index, 1),
        )
        exceedance_ci = _contrast_interval(
            reference,
            treated,
            task=task,
            cluster_ids=clusters,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=_derived_seed(seed, group_index, 2),
        )

        margin = noninferiority_margin(task)
        clears_loss_floor = estimates.D > estimates.loss_threshold or math.isclose(
            estimates.D,
            estimates.loss_threshold,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        degraded_raw = clears_loss_floor and degradation_ci.lower > 0.0
        improved_raw = gain_ci.lower > 0.0
        noninferior = exceedance_ci.lower > -margin
        superior_raw = exceedance_ci.lower > 0.0

        did_ci = None
        if estimates.difference_in_differences is not None:
            did_values = [
                (row.treated - row.untreated) - (float(row.reference_treated) - row.reference)
                for row in group
            ]
            did_ci = _contrast_interval(
                [0.0] * len(group),
                did_values,
                task=task,
                cluster_ids=clusters,
                n_resamples=n_resamples,
                confidence=confidence,
                seed=_derived_seed(seed, group_index, 3),
            )

        degradation_test = None
        repair_test = None
        superiority_test = None
        if _is_binary(reference + untreated + treated) and _mcnemar_is_valid(task, clusters):
            # Contrasts are left -> right: quantized -> float for degradation,
            # untreated -> WSP for repair, and float -> WSP for superiority.
            # The preregistered tests are two-sided; decisions additionally
            # require a positive observed right-minus-left effect.
            degradation_result = exact_mcnemar(untreated, attribution_reference)
            repair_result = exact_mcnemar(untreated, treated)
            superiority_result = exact_mcnemar(reference, treated)
            degradation_test = degradation_result.to_dict()
            repair_test = repair_result.to_dict()
            superiority_test = superiority_result.to_dict()
            task_families = raw_p_values.setdefault(task, {})
            task_families.setdefault("degradation", {})[format_id] = degradation_result.p_value
            task_families.setdefault("repair", {})[format_id] = repair_result.p_value
            task_families.setdefault("superiority", {})[format_id] = superiority_result.p_value

        summaries.append(
            {
                "task": task,
                "format_id": format_id,
                "n_items": len(group),
                "scores": {
                    "reference": sum(reference) / len(reference),
                    "engine_reference": (
                        None
                        if group[0].engine_reference is None
                        else sum(attribution_reference) / len(attribution_reference)
                    ),
                    "untreated": sum(untreated) / len(untreated),
                    "treated": sum(treated) / len(treated),
                    "reference_treated": (
                        None
                        if group[0].reference_treated is None
                        else sum(float(row.reference_treated) for row in group) / len(group)
                    ),
                },
                "estimands": estimates.to_dict(),
                "control_estimands": control_estimands,
                "control_contrasts": control_contrasts,
                "secondary_endpoints": secondary_endpoints,
                "output_pathologies": output_pathologies,
                "intervals": {
                    "D": degradation_ci.to_dict(),
                    "G": gain_ci.to_dict(),
                    "E": exceedance_ci.to_dict(),
                    "difference_in_differences": (None if did_ci is None else did_ci.to_dict()),
                },
                "noninferiority_margin": margin,
                "decisions": {
                    "raw_degraded": degraded_raw,
                    "raw_improved": improved_raw,
                    "noninferior": noninferior,
                    "raw_superior": superior_raw,
                    "degraded": False,
                    "improved": False,
                    "superior": False,
                    "recovered": False,
                    "confirmatory": confirmatory,
                    "status": "pending multiplicity adjustment",
                },
                "mcnemar_degradation": degradation_test,
                "mcnemar_repair": repair_test,
                "mcnemar_superiority": superiority_test,
            }
        )

    adjusted_by_task = {
        task: {
            contrast: holm_correction(values, family_size=holm_family_size)
            for contrast, values in contrasts.items()
        }
        for task, contrasts in raw_p_values.items()
    }
    for summary in summaries:
        task = str(summary["task"])
        format_id = str(summary["format_id"])
        decisions = summary["decisions"]
        assert isinstance(decisions, dict)
        adjusted_flags: dict[str, bool] = {}
        for contrast, field in (
            ("degradation", "mcnemar_degradation"),
            ("repair", "mcnemar_repair"),
            ("superiority", "mcnemar_superiority"),
        ):
            test = summary[field]
            if isinstance(test, dict):
                adjusted = adjusted_by_task[task][contrast][format_id]
                test["p_value_holm"] = adjusted
                adjusted_flags[contrast] = adjusted < 0.05 and float(test["effect"]) > 0
            else:
                adjusted_flags[contrast] = False
        degraded = bool(decisions["raw_degraded"]) and adjusted_flags["degradation"]
        improved = bool(decisions["raw_improved"]) and adjusted_flags["repair"]
        superior = bool(decisions["raw_superior"]) and adjusted_flags["superiority"]
        recovered = degraded and improved and bool(decisions["noninferior"])
        if confirmatory:
            decisions.update(
                degraded=degraded,
                improved=improved,
                superior=superior,
                recovered=recovered,
                status=_status(
                    degraded=degraded,
                    improved=improved,
                    noninferior=bool(decisions["noninferior"]),
                    superior=superior,
                ),
            )
        else:
            decisions["status"] = "exploratory only; no confirmatory claim emitted"

    return {
        "schema_version": 1,
        "analysis": {
            "paired": True,
            "bootstrap_resamples": n_resamples,
            "bootstrap_confidence": confidence,
            "bootstrap_seed": seed,
            "holm_family": "nine_quantizations_within_each_task_and_contrast",
            "holm_family_size": holm_family_size,
            "confirmatory": confirmatory,
            "secondary_endpoint_policy": (
                "descriptive_only; excluded from confirmatory tests and multiplicity family"
            ),
            "pathology_telemetry_policy": "descriptive_diagnostic_only",
            "control_interval_policy": (
                "descriptive paired bootstrap; excluded from confirmatory tests and "
                "multiplicity family"
            ),
        },
        "groups": summaries,
    }


def report_to_json(report: object, *, indent: int = 2) -> str:
    """Serialize a report, result records, or dataclasses as stable JSON."""

    return json.dumps(
        _jsonable(report),
        indent=indent,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def report_to_markdown(
    report: Mapping[str, object], *, title: str = "WSP Quantization Evaluation"
) -> str:
    """Render the output of :func:`build_report` as a compact Markdown report."""

    groups = report.get("groups")
    if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes)):
        raise ValueError("report must contain a sequence under 'groups'")
    lines = [f"# {title}", ""]
    analysis = report.get("analysis")
    if isinstance(analysis, Mapping):
        lines.extend(
            [
                f"Paired bootstrap: {analysis.get('bootstrap_resamples')} resamples, "
                f"{_percent(float(analysis.get('bootstrap_confidence', 0.95)))} CI, "
                f"seed `{analysis.get('bootstrap_seed')}`.",
                "",
            ]
        )
    lines.extend(
        [
            "| Task | Format | N | D | G | R | E | DiD | NI | Recovered | Holm p |",
            "|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|",
        ]
    )
    for raw_group in groups:
        if not isinstance(raw_group, Mapping):
            raise ValueError("each report group must be a mapping")
        estimands = _mapping(raw_group.get("estimands"), "estimands")
        decisions = _mapping(raw_group.get("decisions"), "decisions")
        mcnemar = raw_group.get("mcnemar_repair")
        holm = mcnemar.get("p_value_holm") if isinstance(mcnemar, Mapping) else None
        lines.append(
            "| {task} | {format_id} | {n} | {D} | {G} | {R} | {E} | {did} | "
            "{ni} | {recovered} | {holm} |".format(
                task=raw_group.get("task"),
                format_id=raw_group.get("format_id"),
                n=raw_group.get("n_items"),
                D=_effect(estimands.get("D")),
                G=_effect(estimands.get("G")),
                R=_ratio(estimands.get("R")),
                E=_effect(estimands.get("E")),
                did=_effect(estimands.get("difference_in_differences")),
                ni="yes" if decisions.get("noninferior") else "no",
                recovered="yes" if decisions.get("recovered") else "no",
                holm=_p_value(holm),
            )
        )

    lines.extend(["", "## Decision details", ""])
    for raw_group in groups:
        group = _mapping(raw_group, "group")
        decisions = _mapping(group.get("decisions"), "decisions")
        lines.append(
            f"- `{group.get('task')}/{group.get('format_id')}`: {decisions.get('status')}."
        )

    if any(
        isinstance(group, Mapping) and group.get("control_contrasts") is not None
        for group in groups
    ):
        lines.extend(
            [
                "",
                "## Descriptive attribution-control contrasts",
                "",
                "These paired control estimates and confidence intervals are descriptive "
                "and not multiplicity-adjusted. They do not enter the primary McNemar "
                "tests, Holm families, or recovery decisions.",
                "",
                "| Task | Format | Control family | Contrast (right - left) | Paired N | "
                "Estimate | Descriptive CI |",
                "|---|---|---|---|---:|---:|---:|",
            ]
        )
        for raw_group in groups:
            group = _mapping(raw_group, "group")
            control_raw = group.get("control_contrasts")
            if control_raw is None:
                continue
            controls = _mapping(control_raw, "control_contrasts")
            contrasts = _mapping(controls.get("contrasts"), "control contrast collection")
            for contrast_name, raw_contrast in contrasts.items():
                contrast = _mapping(raw_contrast, f"control contrast {contrast_name}")
                interval = _mapping(
                    contrast.get("confidence_interval"),
                    f"control contrast {contrast_name} confidence interval",
                )
                lines.append(
                    "| {task} | {format_id} | {family} | {contrast} | {n} | "
                    "{estimate} | {interval} |".format(
                        task=group.get("task"),
                        format_id=group.get("format_id"),
                        family=contrast.get("family"),
                        contrast=contrast.get("contrast"),
                        n=_count(contrast.get("n_items")),
                        estimate=_effect(contrast.get("estimate")),
                        interval=_effect_interval(interval),
                    )
                )

    if any(
        isinstance(group, Mapping) and group.get("secondary_endpoints") is not None
        for group in groups
    ):
        lines.extend(
            [
                "",
                "## Descriptive secondary endpoints",
                "",
                "These scores and confidence intervals are secondary, descriptive, and "
                "not multiplicity-adjusted. They do not support confirmatory claims.",
                "",
                "| Task | Format | Endpoint | Arm | Denominator unit | Passed | "
                "Denominator | Score | Descriptive CI |",
                "|---|---|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for raw_group in groups:
            group = _mapping(raw_group, "group")
            secondary_raw = group.get("secondary_endpoints")
            if secondary_raw is None:
                continue
            secondary = _mapping(secondary_raw, "secondary_endpoints")
            endpoints = _mapping(secondary.get("endpoints"), "secondary endpoint collection")
            for endpoint, raw_endpoint in endpoints.items():
                endpoint_summary = _mapping(raw_endpoint, f"secondary endpoint {endpoint}")
                arms = _mapping(endpoint_summary.get("arms"), f"secondary endpoint {endpoint} arms")
                for arm, raw_arm in arms.items():
                    arm_summary = _mapping(raw_arm, f"secondary endpoint {endpoint}/{arm}")
                    interval = _mapping(
                        arm_summary.get("confidence_interval"),
                        f"secondary endpoint {endpoint}/{arm} confidence interval",
                    )
                    lines.append(
                        "| {task} | {format_id} | {endpoint} | {arm} | {unit} | "
                        "{numerator} | {denominator} | {score} | {interval} |".format(
                            task=group.get("task"),
                            format_id=group.get("format_id"),
                            endpoint=endpoint,
                            arm=arm,
                            unit=arm_summary.get("denominator_unit"),
                            numerator=_count(arm_summary.get("numerator")),
                            denominator=_count(arm_summary.get("denominator")),
                            score=_rate(arm_summary.get("score")),
                            interval=_rate_interval(interval),
                        )
                    )

    if any(
        isinstance(group, Mapping) and group.get("output_pathologies") is not None
        for group in groups
    ):
        lines.extend(
            [
                "",
                "## Final-arm output pathology telemetry",
                "",
                "These output-level rates and length summaries are descriptive diagnostics; "
                "they do not alter primary endpoint decisions.",
                "",
                "| Task | Format | Arm | Outputs | Mean chars (descriptive CI) | "
                "Truncated | Repetition | Refusal | Invalid |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for raw_group in groups:
            group = _mapping(raw_group, "group")
            pathology_raw = group.get("output_pathologies")
            if pathology_raw is None:
                continue
            pathology = _mapping(pathology_raw, "output_pathologies")
            arms = _mapping(pathology.get("arms"), "output pathology arms")
            for arm, raw_arm in arms.items():
                arm_summary = _mapping(raw_arm, f"output pathology {arm}")
                mean_length = _mapping(
                    arm_summary.get("mean_length"),
                    f"output pathology {arm} mean_length",
                )
                length_interval = _mapping(
                    mean_length.get("confidence_interval"),
                    f"output pathology {arm} mean_length confidence interval",
                )
                rates = [_pathology_rate(arm_summary, field) for field in _PATHOLOGY_RATE_FIELDS]
                lines.append(
                    "| {task} | {format_id} | {arm} | {n} | {length} | {truncated} | "
                    "{repetition} | {refusal} | {invalid} |".format(
                        task=group.get("task"),
                        format_id=group.get("format_id"),
                        arm=arm,
                        n=_count(arm_summary.get("n_outputs")),
                        length=(
                            f"{float(mean_length.get('mean')):.1f} "
                            f"{_number_interval(length_interval, digits=1)}"
                        ),
                        truncated=rates[0],
                        repetition=rates[1],
                        refusal=rates[2],
                        invalid=rates[3],
                    )
                )
    measurements = report.get("final_generation_measurements")
    if measurements is not None:
        measurement_map = _mapping(measurements, "final_generation_measurements")
        raw_records = measurement_map.get("records")
        if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)):
            raise ValueError("final generation measurement records must be a sequence")
        lines.extend(
            [
                "",
                "## Final-arm generation measurements",
                "",
                str(measurement_map.get("claim_boundary", "")),
                "",
                "| Task | Format | Arm | Scope | N | Prompt tok | Generated tok | "
                "Latency (s) | Tok/s | Peak memory (B) |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for raw_record in raw_records:
            record = _mapping(raw_record, "final generation measurement record")
            telemetry = record.get("generation_telemetry")
            measured = telemetry if isinstance(telemetry, Mapping) else {}
            lines.append(
                "| {task} | {format_id} | {arm} | {scope} | {n} | {prompt} | "
                "{generated} | {latency} | {rate} | {peak} |".format(
                    task=record.get("task"),
                    format_id=record.get("format_id"),
                    arm=record.get("arm"),
                    scope=record.get("measurement_scope"),
                    n=_count(measured.get("n_outputs")),
                    prompt=_count(measured.get("prompt_tokens_total")),
                    generated=_count(measured.get("generated_tokens_total")),
                    latency=_number(measured.get("latency_seconds_total"), digits=3),
                    rate=_number(measured.get("generated_tokens_per_second"), digits=2),
                    peak=_count(measured.get("peak_memory_bytes_max")),
                )
            )
    return "\n".join(lines) + "\n"


def records_to_json(
    records: Iterable[PairedItemResult | Mapping[str, object]], **kwargs: object
) -> str:
    """Build and serialize a paired statistical report."""

    return report_to_json(build_report(records, **kwargs))


def records_to_markdown(
    records: Iterable[PairedItemResult | Mapping[str, object]],
    *,
    title: str = "WSP Quantization Evaluation",
    **kwargs: object,
) -> str:
    """Build and render a paired statistical report."""

    return report_to_markdown(build_report(records, **kwargs), title=title)


_SECONDARY_ENDPOINT_UNITS: Mapping[str, Mapping[str, str]] = {
    "gsm8k": {"strict_exact_match": "prompts"},
    "ifeval": {
        "prompt_loose": "prompts",
        "instruction_strict": "instructions",
        "instruction_loose": "instructions",
    },
}
_PATHOLOGY_RATE_FIELDS = (
    "truncation_rate",
    "repetition_rate",
    "refusal_rate",
    "invalid_rate",
)


def _secondary_endpoint_summary(
    group: Sequence[PairedItemResult],
    payloads: Sequence[Mapping[str, object] | None],
    *,
    n_resamples: int,
    confidence: float,
    seed: int | None,
    required: bool,
) -> Mapping[str, object] | None:
    present = [payload is not None for payload in payloads]
    if not any(present):
        if required:
            raise ValueError("confirmatory reports require secondary endpoint item outcomes")
        return None
    if not all(present):
        raise ValueError("secondary endpoint coverage must be complete within a group")

    task = group[0].task
    try:
        endpoint_units = _SECONDARY_ENDPOINT_UNITS[task]
    except KeyError as exc:
        raise ValueError(f"no registered secondary endpoints for task {task!r}") from exc
    arms = _paired_arm_names(group)
    contributions: dict[tuple[str, str], tuple[list[float], list[float]]] = {
        (endpoint, arm): ([], []) for endpoint in endpoint_units for arm in arms
    }
    for row, raw_payload in zip(group, payloads):
        assert raw_payload is not None
        if set(raw_payload) != set(endpoint_units):
            raise ValueError(
                f"secondary endpoints for {task}/{row.item_id} do not match the registration"
            )
        instruction_counts: list[int] = []
        for endpoint, denominator_unit in endpoint_units.items():
            raw_arms = raw_payload.get(endpoint)
            if not isinstance(raw_arms, Mapping) or set(raw_arms) != set(arms):
                raise ValueError(
                    f"secondary arm coverage for {task}/{endpoint}/{row.item_id} is invalid"
                )
            for arm in arms:
                value = raw_arms[arm]
                numerators, denominators = contributions[(endpoint, arm)]
                if denominator_unit == "prompts":
                    outcome = _descriptive_bool(value, f"{task}/{endpoint}/{arm}/{row.item_id}")
                    numerators.append(float(outcome))
                    denominators.append(1.0)
                else:
                    outcomes = _descriptive_bool_sequence(
                        value,
                        f"{task}/{endpoint}/{arm}/{row.item_id}",
                    )
                    instruction_counts.append(len(outcomes))
                    numerators.append(float(sum(outcomes)))
                    denominators.append(float(len(outcomes)))
        if instruction_counts and len(set(instruction_counts)) != 1:
            raise ValueError(
                f"instruction denominators differ across endpoints/arms for {task}/{row.item_id}"
            )

    intervals = _descriptive_ratio_intervals(
        contributions,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
    endpoints: dict[str, object] = {}
    for endpoint, denominator_unit in endpoint_units.items():
        arm_summaries: dict[str, object] = {}
        for arm in arms:
            numerators, denominators = contributions[(endpoint, arm)]
            numerator = int(sum(numerators))
            denominator = int(sum(denominators))
            interval = dict(intervals[(endpoint, arm)])
            interval.update(
                method=(
                    "prompt-clustered percentile bootstrap"
                    if denominator_unit == "instructions"
                    else "prompt/item percentile bootstrap"
                ),
                resampling_unit="prompt" if task == "ifeval" else "item",
                clustered=denominator_unit == "instructions",
            )
            arm_summaries[arm] = {
                "numerator": numerator,
                "denominator": denominator,
                "denominator_unit": denominator_unit,
                "score": numerator / denominator,
                "confidence_interval": interval,
            }
        endpoints[endpoint] = {
            "denominator_unit": denominator_unit,
            "arms": arm_summaries,
        }
    return {
        "role": "descriptive_secondary",
        "confirmatory": False,
        "multiplicity_adjusted": False,
        "claim_boundary": (
            "Secondary endpoint estimates and confidence intervals are descriptive only; "
            "they are excluded from confirmatory decisions and the primary Holm family."
        ),
        "endpoints": endpoints,
    }


def _output_pathology_summary(
    group: Sequence[PairedItemResult],
    payloads: Sequence[Mapping[str, object] | None],
    *,
    n_resamples: int,
    confidence: float,
    seed: int | None,
    required: bool,
) -> Mapping[str, object] | None:
    present = [payload is not None for payload in payloads]
    if not any(present):
        if required:
            raise ValueError("confirmatory reports require output-pathology item telemetry")
        return None
    if not all(present):
        raise ValueError("output-pathology coverage must be complete within a group")

    arms = _paired_arm_names(group)
    metric_names = ("mean_length", *_PATHOLOGY_RATE_FIELDS)
    contributions: dict[tuple[str, str], tuple[list[float], list[float]]] = {
        (metric, arm): ([], []) for metric in metric_names for arm in arms
    }
    for row, raw_payload in zip(group, payloads):
        assert raw_payload is not None
        if set(raw_payload) != set(arms):
            raise ValueError(
                f"output-pathology arm coverage for {row.task}/{row.item_id} is invalid"
            )
        for arm in arms:
            raw_telemetry = raw_payload[arm]
            if not isinstance(raw_telemetry, Mapping):
                raise ValueError(
                    f"output telemetry for {row.task}/{arm}/{row.item_id} must be a mapping"
                )
            length = raw_telemetry.get("length")
            if isinstance(length, bool) or not isinstance(length, int) or length < 0:
                raise ValueError(f"output length for {row.task}/{arm}/{row.item_id} is invalid")
            contributions[("mean_length", arm)][0].append(float(length))
            contributions[("mean_length", arm)][1].append(1.0)
            for output_field, report_field in (
                ("truncated", "truncation_rate"),
                ("repetition", "repetition_rate"),
                ("refusal", "refusal_rate"),
                ("invalid", "invalid_rate"),
            ):
                outcome = _descriptive_bool(
                    raw_telemetry.get(output_field),
                    f"{row.task}/{output_field}/{arm}/{row.item_id}",
                )
                contributions[(report_field, arm)][0].append(float(outcome))
                contributions[(report_field, arm)][1].append(1.0)

    intervals = _descriptive_ratio_intervals(
        contributions,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
    arm_summaries: dict[str, object] = {}
    for arm in arms:
        length_numerators, length_denominators = contributions[("mean_length", arm)]
        length_interval = dict(intervals[("mean_length", arm)])
        length_interval.update(
            method="prompt/item percentile bootstrap",
            resampling_unit="prompt" if group[0].task == "ifeval" else "item",
            clustered=False,
        )
        n_outputs = int(sum(length_denominators))
        summary: dict[str, object] = {
            "n_outputs": n_outputs,
            "mean_length": {
                "total_characters": int(sum(length_numerators)),
                "denominator": n_outputs,
                "denominator_unit": "outputs",
                "mean": sum(length_numerators) / n_outputs,
                "confidence_interval": length_interval,
            },
        }
        for field in _PATHOLOGY_RATE_FIELDS:
            numerators, denominators = contributions[(field, arm)]
            numerator = int(sum(numerators))
            denominator = int(sum(denominators))
            interval = dict(intervals[(field, arm)])
            interval.update(
                method="prompt/item percentile bootstrap",
                resampling_unit="prompt" if group[0].task == "ifeval" else "item",
                clustered=False,
            )
            summary[field] = {
                "numerator": numerator,
                "denominator": denominator,
                "denominator_unit": "outputs",
                "rate": numerator / denominator,
                "confidence_interval": interval,
            }
        arm_summaries[arm] = summary
    return {
        "role": "descriptive_diagnostic",
        "confirmatory": False,
        "multiplicity_adjusted": False,
        "claim_boundary": (
            "Output pathology summaries are descriptive diagnostics and do not alter "
            "primary endpoint decisions."
        ),
        "arms": arm_summaries,
    }


def _descriptive_ratio_intervals(
    contributions: Mapping[tuple[str, str], tuple[Sequence[float], Sequence[float]]],
    *,
    n_resamples: int,
    confidence: float,
    seed: int | None,
) -> dict[tuple[str, str], dict[str, object]]:
    """Bootstrap ratio-of-totals metrics while resampling whole prompt rows."""

    if not isinstance(n_resamples, int) or isinstance(n_resamples, bool) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    keys = list(contributions)
    if not keys:
        raise ValueError("at least one descriptive metric is required")
    item_count = len(contributions[keys[0]][0])
    if item_count < 1:
        raise ValueError("descriptive metrics require at least one prompt/item")
    for numerators, denominators in contributions.values():
        if len(numerators) != item_count or len(denominators) != item_count:
            raise ValueError("descriptive metric prompt coverage differs")
        if any(not math.isfinite(float(value)) or float(value) < 0.0 for value in numerators):
            raise ValueError("descriptive metric numerators must be finite and non-negative")
        if any(not math.isfinite(float(value)) or float(value) <= 0.0 for value in denominators):
            raise ValueError("descriptive metric denominators must be finite and positive")

    alpha = (1.0 - confidence) / 2.0
    sampled: dict[tuple[str, str], list[float]] = {}
    if _np is not None:
        numerator_matrix = _np.asarray(
            [contributions[key][0] for key in keys],
            dtype=float,
        )
        denominator_matrix = _np.asarray(
            [contributions[key][1] for key in keys],
            dtype=float,
        )
        rng = _np.random.default_rng(seed)
        sample_matrix = _np.empty((len(keys), n_resamples), dtype=float)
        # A binary prompt/item mean has the exact nonparametric-bootstrap
        # distribution Binomial(n, observed_rate)/n. Sampling it directly
        # avoids materializing O(metrics * resamples * prompts) indexed arrays.
        binary_rows = [
            index
            for index in range(len(keys))
            if _np.all(denominator_matrix[index] == 1.0)
            and _np.all((numerator_matrix[index] == 0.0) | (numerator_matrix[index] == 1.0))
        ]
        if binary_rows:
            probabilities = numerator_matrix[binary_rows].mean(axis=1)[:, None]
            sample_matrix[binary_rows] = rng.binomial(
                item_count,
                probabilities,
                size=(len(binary_rows), n_resamples),
            ) / float(item_count)
        binary_row_set = set(binary_rows)
        general_rows = [index for index in range(len(keys)) if index not in binary_row_set]
        if general_rows:
            probabilities = _np.full(item_count, 1.0 / item_count, dtype=float)
            general_numerators = numerator_matrix[general_rows]
            general_denominators = denominator_matrix[general_rows]
            for start in range(0, n_resamples, 512):
                stop = min(start + 512, n_resamples)
                counts = rng.multinomial(item_count, probabilities, size=stop - start)
                sample_matrix[general_rows, start:stop] = (general_numerators @ counts.T) / (
                    general_denominators @ counts.T
                )
        lower = _np.quantile(sample_matrix, alpha, axis=1)
        upper = _np.quantile(sample_matrix, 1.0 - alpha, axis=1)
        errors = (
            _np.std(sample_matrix, axis=1, ddof=1)
            if n_resamples > 1
            else _np.zeros(len(keys), dtype=float)
        )
        return {
            key: {
                "estimate": float(sum(contributions[key][0]) / sum(contributions[key][1])),
                "lower": float(lower[index]),
                "upper": float(upper[index]),
                "standard_error": float(errors[index]),
                "confidence": confidence,
                "n_resamples": n_resamples,
                "seed": seed,
            }
            for index, key in enumerate(keys)
        }

    rng = random.Random(seed)  # pragma: no cover - NumPy is used in the test environment.
    sampled = {key: [] for key in keys}
    for _ in range(n_resamples):  # pragma: no cover
        indices = [rng.randrange(item_count) for _ in range(item_count)]
        for key in keys:
            numerators, denominators = contributions[key]
            sampled[key].append(
                sum(float(numerators[index]) for index in indices)
                / sum(float(denominators[index]) for index in indices)
            )
    return {
        key: {
            "estimate": float(sum(contributions[key][0]) / sum(contributions[key][1])),
            "lower": _descriptive_quantile(sorted(sampled[key]), alpha),
            "upper": _descriptive_quantile(sorted(sampled[key]), 1.0 - alpha),
            "standard_error": stdev(sampled[key]) if n_resamples > 1 else 0.0,
            "confidence": confidence,
            "n_resamples": n_resamples,
            "seed": seed,
        }
        for key in keys
    }


def _descriptive_quantile(ordered: Sequence[float], probability: float) -> float:
    if len(ordered) == 1:
        return float(ordered[0])
    position = probability * (len(ordered) - 1)
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return float(ordered[lower_index])
    fraction = position - lower_index
    return float(ordered[lower_index] * (1.0 - fraction) + ordered[upper_index] * fraction)


def _paired_arm_names(group: Sequence[PairedItemResult]) -> tuple[str, ...]:
    arms = ["reference"]
    if group[0].engine_reference is not None:
        arms.append("engine_reference")
    arms.extend(("untreated", "treated"))
    for field in (
        "reference_treated",
        "noop_roundtrip",
        "matched_random",
        "float_wsp_then_quantize",
    ):
        if getattr(group[0], field) is not None:
            arms.append(field)
    return tuple(arms)


def _descriptive_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"descriptive outcome {label} must be boolean")
    return value


def _descriptive_bool_sequence(value: object, label: str) -> tuple[bool, ...]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or not value
        or any(type(entry) is not bool for entry in value)
    ):
        raise ValueError(f"descriptive outcome {label} must be a non-empty boolean sequence")
    return tuple(value)


def _contrast_interval(
    left: Sequence[float],
    right: Sequence[float],
    *,
    task: str,
    cluster_ids: Sequence[str],
    n_resamples: int,
    confidence: float,
    seed: int | None,
):
    if task.lower().startswith("ifeval"):
        return prompt_cluster_bootstrap(
            left,
            right,
            cluster_ids,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        )
    return paired_bootstrap(
        left,
        right,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )


def _coerce_record(
    value: PairedItemResult | Mapping[str, object],
) -> PairedItemResult:
    return value if isinstance(value, PairedItemResult) else PairedItemResult.from_mapping(value)


def _optional_record_mapping(
    value: PairedItemResult | Mapping[str, object],
    field: str,
) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        raw = value.get(field)
    else:
        raw = getattr(value, field, None)
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field} must be a mapping when supplied")
    return raw


def _validate_group(group: Sequence[PairedItemResult]) -> None:
    item_ids = [row.item_id for row in group]
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("paired result item IDs must be unique within a task/format")
    controls = [row.reference_treated is not None for row in group]
    if any(controls) and not all(controls):
        raise ValueError("reference_treated coverage must be complete within a group")
    engine_controls = [row.engine_reference is not None for row in group]
    if any(engine_controls) and not all(engine_controls):
        raise ValueError("engine_reference coverage must be complete within a group")
    if group[0].format_id.startswith("gguf_") and not all(engine_controls):
        raise ValueError("GGUF reports require the engine-matched FP16 GGUF reference")
    for field in (
        "noop_roundtrip",
        "matched_random",
        "float_wsp_then_quantize",
    ):
        coverage = [getattr(row, field) is not None for row in group]
        if any(coverage) and not all(coverage):
            raise ValueError(f"{field} coverage must be complete within a group")


_CONTROL_CONTRAST_SPECS = (
    (
        "noop_minus_untouched",
        "no_op",
        "untreated",
        "noop_roundtrip",
    ),
    (
        "direct_wsp_minus_noop",
        "no_op",
        "noop_roundtrip",
        "treated",
    ),
    (
        "matched_random_gain",
        "matched_random",
        "untreated",
        "matched_random",
    ),
    (
        "direct_wsp_over_matched_random",
        "matched_random",
        "matched_random",
        "treated",
    ),
    (
        "float_wsp_then_quantize_gain",
        "edit_order",
        "untreated",
        "float_wsp_then_quantize",
    ),
    (
        "direct_wsp_minus_float_wsp_then_quantize",
        "edit_order",
        "float_wsp_then_quantize",
        "treated",
    ),
)


def _control_estimands(group: Sequence[PairedItemResult]) -> Mapping[str, float] | None:
    controls = (
        group[0].noop_roundtrip,
        group[0].matched_random,
        group[0].float_wsp_then_quantize,
    )
    if all(value is None for value in controls):
        return None
    if any(value is None for value in controls):
        raise ValueError("all three quantization controls must be supplied together")
    return {
        name: sum(
            _control_arm_score(row, right_arm) - _control_arm_score(row, left_arm) for row in group
        )
        / len(group)
        for name, _, left_arm, right_arm in _CONTROL_CONTRAST_SPECS
    }


def _control_contrast_summary(
    group: Sequence[PairedItemResult],
    estimands: Mapping[str, float] | None,
    *,
    n_resamples: int,
    confidence: float,
    seed: int | None,
) -> Mapping[str, object] | None:
    if estimands is None:
        return None
    contrasts: dict[str, object] = {}
    for index, (name, family, left_arm, right_arm) in enumerate(_CONTROL_CONTRAST_SPECS):
        left = [_control_arm_score(row, left_arm) for row in group]
        right = [_control_arm_score(row, right_arm) for row in group]
        interval = paired_bootstrap(
            left,
            right,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=None if seed is None else seed + index,
        ).to_dict()
        interval.update(
            {
                "method": "paired percentile bootstrap",
                "resampling_unit": "paired_item",
            }
        )
        contrasts[name] = {
            "family": family,
            "left_arm": left_arm,
            "right_arm": right_arm,
            "contrast": f"{right_arm} - {left_arm}",
            "estimate": estimands[name],
            "n_items": len(group),
            "denominator_unit": "paired_items",
            "confidence_interval": interval,
        }
    return {
        "role": "descriptive_control",
        "confirmatory": False,
        "multiplicity_adjusted": False,
        "claim_boundary": (
            "Control contrasts and their paired confidence intervals are descriptive; "
            "they are excluded from primary decisions and Holm correction."
        ),
        "contrasts": contrasts,
    }


def _control_arm_score(row: PairedItemResult, arm: str) -> float:
    value = getattr(row, arm)
    if value is None:
        raise ValueError(f"control arm {arm} is missing")
    return float(value)


def _validate_cross_format_alignment(
    groups: Sequence[Sequence[PairedItemResult]],
) -> None:
    if not groups:
        raise ValueError("confirmatory task has no format groups")
    baseline = {row.item_id: (row.cluster_id, row.reference) for row in groups[0]}
    for group in groups[1:]:
        observed = {row.item_id: (row.cluster_id, row.reference) for row in group}
        if observed != baseline:
            raise ValueError(
                "confirmatory formats must use identical item IDs, clusters, and references"
            )


def _mcnemar_is_valid(task: str, clusters: Sequence[str]) -> bool:
    # Flattened IFEval instruction rows share prompt cluster IDs and therefore do
    # not satisfy ordinary McNemar independence. Prompt-level rows do.
    return not task.lower().startswith("ifeval") or len(set(clusters)) == len(clusters)


def _is_binary(values: Sequence[float]) -> bool:
    return all(value in (0.0, 1.0) for value in values)


def _derived_seed(seed: int | None, group_index: int, contrast_index: int) -> int | None:
    if seed is None:
        return None
    return seed + group_index * 101 + contrast_index


def _status(*, degraded: bool, improved: bool, noninferior: bool, superior: bool) -> str:
    if not degraded:
        return "no measurable untreated loss to recover"
    if not improved:
        return "no statistically supported repair"
    if superior:
        return "repaired and superior to float"
    if noninferior:
        return "repaired and recovered within the NI margin"
    return "repaired, but not recovered to the float NI margin"


def _jsonable(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _jsonable(to_dict())
    raise TypeError(f"{type(value).__name__} is not report-serializable")


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _effect(value: object) -> str:
    return "—" if value is None else f"{float(value) * 100:+.2f} pp"


def _ratio(value: object) -> str:
    return "—" if value is None else f"{float(value):.2f}"


def _p_value(value: object) -> str:
    if value is None:
        return "—"
    number = float(value)
    return "<0.0001" if number < 0.0001 else f"{number:.4f}"


def _count(value: object) -> str:
    return "—" if value is None else f"{int(value):,}"


def _number(value: object, *, digits: int) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _rate(value: object) -> str:
    return "—" if value is None else f"{float(value) * 100:.2f}%"


def _rate_interval(interval: Mapping[str, object]) -> str:
    return "[{lower}, {upper}]".format(
        lower=_rate(interval.get("lower")),
        upper=_rate(interval.get("upper")),
    )


def _effect_interval(interval: Mapping[str, object]) -> str:
    return "[{lower}, {upper}]".format(
        lower=_effect(interval.get("lower")),
        upper=_effect(interval.get("upper")),
    )


def _number_interval(interval: Mapping[str, object], *, digits: int) -> str:
    return "[{lower}, {upper}]".format(
        lower=_number(interval.get("lower"), digits=digits),
        upper=_number(interval.get("upper"), digits=digits),
    )


def _pathology_rate(arm_summary: Mapping[str, object], field: str) -> str:
    raw = _mapping(arm_summary.get(field), f"output pathology {field}")
    interval = _mapping(
        raw.get("confidence_interval"),
        f"output pathology {field} confidence interval",
    )
    return f"{_rate(raw.get('rate'))} {_rate_interval(interval)}"


__all__ = [
    "build_report",
    "records_to_json",
    "records_to_markdown",
    "report_to_json",
    "report_to_markdown",
]

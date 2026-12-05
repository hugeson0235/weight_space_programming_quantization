from __future__ import annotations

import json
import unittest

from wsp_quant.reporting import build_report, report_to_json, report_to_markdown
from wsp_quant.stats import (
    PairedItemResult,
    exact_mcnemar,
    holm_correction,
    noninferiority_check,
    noninferiority_margin,
    paired_bootstrap,
    prompt_cluster_bootstrap,
    recovery_estimands,
)


class RecoveryEstimandTests(unittest.TestCase):
    def test_estimands_and_difference_in_differences(self) -> None:
        rows = [
            PairedItemResult("a", "q4", "gsm8k", 1, 0, 1, 1),
            PairedItemResult("b", "q4", "gsm8k", 1, 0, 0, 1),
            PairedItemResult("c", "q4", "gsm8k", 1, 1, 1, 0),
            PairedItemResult("d", "q4", "gsm8k", 1, 1, 1, 1),
        ]
        result = recovery_estimands(rows)
        self.assertEqual(result.n_items, 4)
        self.assertAlmostEqual(result.D, 0.5)
        self.assertAlmostEqual(result.G, 0.25)
        self.assertAlmostEqual(result.R or 0.0, 0.5)
        self.assertAlmostEqual(result.E, -0.25)
        self.assertAlmostEqual(result.difference_in_differences or 0.0, 0.5)

    def test_ratio_is_suppressed_below_two_point_loss(self) -> None:
        below = [PairedItemResult("a", "q8", "gsm8k", 0.8, 0.781, 0.79)]
        # 0.82 - 0.80 is represented just below 0.02 in binary floating point.
        boundary = [PairedItemResult("a", "q8", "gsm8k", 0.82, 0.8, 0.81)]
        self.assertIsNone(recovery_estimands(below).R)
        self.assertIsNotNone(recovery_estimands(boundary).R)

    def test_partial_float_treated_control_fails(self) -> None:
        rows = [
            PairedItemResult("a", "q4", "gsm8k", 1, 0, 1, 1),
            PairedItemResult("b", "q4", "gsm8k", 1, 0, 1),
        ]
        with self.assertRaises(ValueError):
            recovery_estimands(rows)


class InferenceTests(unittest.TestCase):
    def test_paired_bootstrap_is_seeded_and_positive(self) -> None:
        before = [0, 0, 0, 1, 1, 1]
        after = [1, 1, 1, 1, 1, 1]
        first = paired_bootstrap(before, after, n_resamples=300, seed=7)
        second = paired_bootstrap(before, after, n_resamples=300, seed=7)
        self.assertEqual(first, second)
        self.assertGreater(first.lower, 0)
        self.assertAlmostEqual(first.estimate, 0.5)

    def test_prompt_cluster_bootstrap_keeps_clusters(self) -> None:
        before = [0, 0, 0, 0]
        after = [1, 1, 0, 0]
        clusters = ["p1", "p1", "p2", "p2"]
        result = prompt_cluster_bootstrap(before, after, clusters, n_resamples=200, seed=11)
        repeat = prompt_cluster_bootstrap(before, after, clusters, n_resamples=200, seed=11)
        self.assertEqual(result, repeat)
        self.assertTrue(result.clustered)
        self.assertAlmostEqual(result.estimate, 0.5)
        self.assertEqual(result.lower, 0.0)
        self.assertEqual(result.upper, 1.0)

    def test_exact_mcnemar_known_case_and_zero_discordance(self) -> None:
        # Eight candidate wins and two untreated wins.
        before = [0] * 8 + [1] * 2
        after = [1] * 8 + [0] * 2
        result = exact_mcnemar(before, after)
        self.assertEqual(result.treated_only, 8)
        self.assertEqual(result.untreated_only, 2)
        self.assertAlmostEqual(result.p_value, 0.109375)
        self.assertAlmostEqual(result.effect, 0.6)
        self.assertEqual(exact_mcnemar([0, 1], [0, 1]).p_value, 1.0)

    def test_mcnemar_rejects_fractional_outcomes(self) -> None:
        with self.assertRaises(ValueError):
            exact_mcnemar([0.5, 1], [1, 1])

    def test_holm_correction(self) -> None:
        adjusted = holm_correction({"a": 0.01, "b": 0.03, "c": 0.04})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["b"], 0.06)
        self.assertAlmostEqual(adjusted["c"], 0.06)

    def test_noninferiority_margins_and_decision(self) -> None:
        self.assertEqual(noninferiority_margin("gsm8k"), 0.02)
        self.assertEqual(noninferiority_margin("ifeval", "prompt_strict"), 0.04)
        passing = noninferiority_check(
            [0.8] * 6,
            [0.79] * 6,
            task="gsm8k",
            n_resamples=50,
            seed=3,
        )
        failing = noninferiority_check(
            [0.8] * 6,
            [0.7] * 6,
            task="gsm8k",
            n_resamples=50,
            seed=3,
        )
        self.assertTrue(passing.noninferior)
        self.assertFalse(failing.noninferior)


class ReportingTests(unittest.TestCase):
    @staticmethod
    def _telemetry(
        length: int,
        *,
        truncated: bool = False,
        repetition: bool = False,
        refusal: bool = False,
        invalid: bool = False,
    ) -> dict[str, object]:
        return {
            "length": length,
            "word_count": length // 2,
            "token_count": length // 3,
            "truncated": truncated,
            "repetition": repetition,
            "refusal": refusal,
            "invalid": invalid,
        }

    def test_all_frozen_controls_are_reported_descriptively(self) -> None:
        rows = [
            PairedItemResult(
                "a",
                "q4",
                "gsm8k",
                1,
                0,
                1,
                reference_treated=1,
                noop_roundtrip=0,
                matched_random=0,
                float_wsp_then_quantize=1,
            ),
            PairedItemResult(
                "b",
                "q4",
                "gsm8k",
                1,
                1,
                1,
                reference_treated=1,
                noop_roundtrip=0,
                matched_random=1,
                float_wsp_then_quantize=0,
            ),
        ]
        report = build_report(rows, n_resamples=200, seed=13)
        group = report["groups"][0]
        controls = group["control_estimands"]
        self.assertAlmostEqual(controls["noop_minus_untouched"], -0.5)
        self.assertAlmostEqual(controls["direct_wsp_over_matched_random"], 0.5)
        self.assertAlmostEqual(controls["direct_wsp_minus_float_wsp_then_quantize"], 0.5)
        details = group["control_contrasts"]
        self.assertEqual(details["role"], "descriptive_control")
        self.assertFalse(details["confirmatory"])
        self.assertFalse(details["multiplicity_adjusted"])
        self.assertEqual(
            set(details["contrasts"]),
            {
                "noop_minus_untouched",
                "direct_wsp_minus_noop",
                "matched_random_gain",
                "direct_wsp_over_matched_random",
                "float_wsp_then_quantize_gain",
                "direct_wsp_minus_float_wsp_then_quantize",
            },
        )
        no_op = details["contrasts"]["noop_minus_untouched"]
        self.assertEqual(no_op["n_items"], 2)
        self.assertEqual(no_op["denominator_unit"], "paired_items")
        self.assertEqual(no_op["estimate"], -0.5)
        self.assertEqual(no_op["confidence_interval"]["estimate"], -0.5)
        self.assertEqual(no_op["confidence_interval"]["n_resamples"], 200)
        self.assertEqual(no_op["confidence_interval"]["seed"], 33)
        self.assertNotIn("p_value", no_op["confidence_interval"])
        repeated = build_report(rows, n_resamples=200, seed=13)["groups"][0]["control_contrasts"]
        self.assertEqual(details, repeated)
        primary_only = [
            PairedItemResult(
                row.item_id,
                row.format_id,
                row.task,
                row.reference,
                row.untreated,
                row.treated,
            )
            for row in rows
        ]
        primary_group = build_report(primary_only, n_resamples=200, seed=13)["groups"][0]
        for field in (
            "mcnemar_degradation",
            "mcnemar_repair",
            "mcnemar_superiority",
            "decisions",
        ):
            self.assertEqual(group[field], primary_group[field])
        markdown = report_to_markdown(report)
        self.assertIn("## Descriptive attribution-control contrasts", markdown)
        self.assertIn(
            "| gsm8k | q4 | no_op | noop_roundtrip - untreated | 2 | -50.00 pp |",
            markdown,
        )

    def test_json_markdown_and_holm_are_emitted(self) -> None:
        rows = []
        for format_id in ("q2", "q4"):
            for index, (untreated, treated) in enumerate([(0, 1), (0, 1), (1, 1), (1, 1)]):
                rows.append(PairedItemResult(str(index), format_id, "gsm8k", 1, untreated, treated))
        report = build_report(
            rows,
            n_resamples=100,
            seed=9,
            planned_formats=["q2", "q4"],
        )
        encoded = report_to_json(report)
        decoded = json.loads(encoded)
        self.assertEqual(len(decoded["groups"]), 2)
        self.assertIn("p_value_holm", decoded["groups"][0]["mcnemar_repair"])
        markdown = report_to_markdown(report)
        self.assertIn("| Task | Format |", markdown)
        self.assertIn("gsm8k/q2", markdown)

    def test_markdown_emits_explicit_final_generation_scope(self) -> None:
        report = build_report(
            [PairedItemResult("a", "q4", "gsm8k", 1, 0, 1)],
            n_resamples=10,
        )
        report["final_generation_measurements"] = {
            "schema_version": 1,
            "claim_boundary": "Only complete records support speed claims.",
            "records": [
                {
                    "task": "gsm8k",
                    "format_id": "q4",
                    "arm": "quant_direct_wsp",
                    "measurement_scope": "quality_only",
                    "generation_telemetry": None,
                }
            ],
        }

        markdown = report_to_markdown(report)

        self.assertIn("## Final-arm generation measurements", markdown)
        self.assertIn("| gsm8k | q4 | quant_direct_wsp | quality_only |", markdown)
        self.assertIn("Only complete records support speed claims.", markdown)

    def test_registered_secondary_endpoints_use_registered_denominators(self) -> None:
        arms = ("reference", "untreated", "treated")
        rows: list[dict[str, object]] = []
        for item_id, instruction_count in (("p1", 1), ("p2", 3)):
            treated_strict = [True] if item_id == "p1" else [False] * instruction_count
            rows.append(
                {
                    "item_id": item_id,
                    "format_id": "q4",
                    "task": "ifeval",
                    "reference": 1,
                    "untreated": 0,
                    "treated": int(item_id == "p1"),
                    "cluster_id": item_id,
                    "secondary_endpoints": {
                        "prompt_loose": {
                            "reference": True,
                            "untreated": False,
                            "treated": True,
                        },
                        "instruction_strict": {
                            "reference": [True] * instruction_count,
                            "untreated": [False] * instruction_count,
                            "treated": treated_strict,
                        },
                        "instruction_loose": {
                            "reference": [True] * instruction_count,
                            "untreated": [False] * instruction_count,
                            "treated": [True] * instruction_count,
                        },
                    },
                    "output_telemetry": {
                        arm: self._telemetry(
                            10 if item_id == "p1" else 30,
                            truncated=arm == "treated" and item_id == "p2",
                            invalid=arm == "treated" and item_id == "p2",
                        )
                        for arm in arms
                    },
                }
            )

        report = build_report(rows, n_resamples=30, seed=17)
        group = report["groups"][0]
        secondary = group["secondary_endpoints"]
        strict = secondary["endpoints"]["instruction_strict"]["arms"]["treated"]
        prompt_loose = secondary["endpoints"]["prompt_loose"]["arms"]["treated"]
        self.assertEqual(strict["numerator"], 1)
        self.assertEqual(strict["denominator"], 4)
        self.assertEqual(strict["denominator_unit"], "instructions")
        self.assertEqual(strict["score"], 0.25)
        self.assertEqual(prompt_loose["denominator"], 2)
        self.assertFalse(secondary["confirmatory"])
        self.assertFalse(secondary["multiplicity_adjusted"])
        pathologies = group["output_pathologies"]["arms"]["treated"]
        self.assertEqual(pathologies["n_outputs"], 2)
        self.assertEqual(pathologies["mean_length"]["mean"], 20.0)
        self.assertEqual(pathologies["truncation_rate"]["numerator"], 1)
        self.assertEqual(pathologies["invalid_rate"]["rate"], 0.5)

        markdown = report_to_markdown(report)
        self.assertIn("## Descriptive secondary endpoints", markdown)
        self.assertIn(
            "| ifeval | q4 | instruction_strict | treated | instructions | 1 | 4 | 25.00% |",
            markdown,
        )
        self.assertIn("## Final-arm output pathology telemetry", markdown)
        self.assertIn("| ifeval | q4 | treated | 2 | 20.0", markdown)

    def test_gsm8k_strict_exact_match_is_descriptive_secondary(self) -> None:
        rows = []
        for item_id, strict in (("a", True), ("b", False)):
            rows.append(
                {
                    "item_id": item_id,
                    "format_id": "q4",
                    "task": "gsm8k",
                    "reference": 1,
                    "untreated": 0,
                    "treated": 1,
                    "secondary_endpoints": {
                        "strict_exact_match": {
                            "reference": True,
                            "untreated": False,
                            "treated": strict,
                        }
                    },
                    "output_telemetry": {
                        arm: self._telemetry(12) for arm in ("reference", "untreated", "treated")
                    },
                }
            )
        group = build_report(rows, n_resamples=20)["groups"][0]
        treated = group["secondary_endpoints"]["endpoints"]["strict_exact_match"]["arms"]["treated"]
        self.assertEqual(treated["numerator"], 1)
        self.assertEqual(treated["denominator"], 2)
        self.assertEqual(treated["denominator_unit"], "prompts")
        self.assertEqual(treated["score"], 0.5)
        self.assertNotIn("p_value", treated)

    def test_partial_descriptive_payload_fails_closed(self) -> None:
        complete = {
            "item_id": "a",
            "format_id": "q4",
            "task": "gsm8k",
            "reference": 1,
            "untreated": 0,
            "treated": 1,
            "secondary_endpoints": {
                "strict_exact_match": {
                    "reference": True,
                    "untreated": False,
                    "treated": True,
                }
            },
            "output_telemetry": {
                arm: self._telemetry(12) for arm in ("reference", "untreated", "treated")
            },
        }
        incomplete = {
            "item_id": "b",
            "format_id": "q4",
            "task": "gsm8k",
            "reference": 1,
            "untreated": 0,
            "treated": 1,
        }
        with self.assertRaisesRegex(ValueError, "coverage must be complete"):
            build_report([complete, incomplete], n_resamples=10)

    def test_incomplete_confirmatory_family_fails(self) -> None:
        rows = [PairedItemResult("a", "q2", "gsm8k", 1, 0, 1)]
        with self.assertRaises(ValueError):
            build_report(rows, n_resamples=10, planned_formats=["q2", "q4"])


if __name__ == "__main__":
    unittest.main()

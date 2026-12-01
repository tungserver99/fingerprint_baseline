import math
import json
import tempfile
import unittest
from pathlib import Path

from robust_fp.fsr import (
    budget_prefix,
    decision_from_counts,
    fsr_summary,
    normal_sf,
    read_generation_jsonl,
    validate_shared_prompts,
)


class FSRTests(unittest.TestCase):
    def test_normal_survival_probability_and_alpha_boundary(self):
        self.assertEqual(normal_sf(0.0), 0.5)
        self.assertAlmostEqual(normal_sf(3.090232), 0.001, delta=2e-9)
        self.assertFalse(decision_from_counts(2633, 10000, 0.25, 0.001)["detected"])
        self.assertTrue(decision_from_counts(2634, 10000, 0.25, 0.001)["detected"])

    def test_fsr_aggregates_independent_run_decisions_not_mean_z(self):
        summary = fsr_summary([True, True, True, True, False])
        self.assertEqual(summary["successful_runs"], 4)
        self.assertEqual(summary["attempted_runs"], 5)
        self.assertEqual(summary["fsr_percent"], 80.0)

    def test_zero_trials_are_invalid_not_detected(self):
        result = decision_from_counts(0, 0, 0.25, 0.001)
        self.assertTrue(math.isnan(result["z"]))
        self.assertTrue(math.isnan(result["p_value"]))
        self.assertIsNone(result["detected"])

    def test_generation_rows_reject_duplicates_missing_and_empty_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run.jsonl"
            rows = [
                {"prompts": "p0", "completions": "answer"},
                {"prompts": "p0", "completions": "answer"},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_generation_jsonl(path, expected_n=2)
            path.write_text(json.dumps({"prompts": "p0", "completions": " "}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "empty"):
                read_generation_jsonl(path, expected_n=1)

    def test_generation_prompt_ids_must_be_ordered_and_unique(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "run.jsonl"
            rows = [{"prompt_id": 1, "prompts": "p0", "completions": "c0"},
                    {"prompt_id": 0, "prompts": "p1", "completions": "c1"}]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prompt_id"):
                read_generation_jsonl(path, expected_n=2)

    def test_budgets_are_nested_prefixes_and_prompt_orders_must_match(self):
        rows = [{"prompt": f"p{i}", "completion": f"c{i}", "prompt_id": i} for i in range(1000)]
        for budget in (100, 500, 1000):
            self.assertEqual(budget_prefix(rows, budget), rows[:budget])
        validate_shared_prompts(rows, list(rows), "same run")
        changed = list(rows)
        changed[50] = {**changed[50], "prompt": "wrong"}
        with self.assertRaisesRegex(ValueError, "prompt order/ID"):
            validate_shared_prompts(rows, changed, "mixed model")


if __name__ == "__main__":
    unittest.main()

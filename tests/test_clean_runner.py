import json
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, "scripts/detection")
from evaluate_fsr import _merge_existing, _summarize

from robust_fp.clean_runner import (
    checkpoint_has_weights,
    method_cells,
    preflight_generation_files,
    train_command,
    valid_generation_prefix,
)


class CleanRunnerTests(unittest.TestCase):
    def test_method_cells_are_isolated(self):
        self.assertEqual(method_cells("scw_kgw"), ["kgw_d4"])
        self.assertEqual(method_cells("kgw_neartie"), ["kgwnt_q30_d4", "kgwnt_q50_d4"])

    def test_preflight_keeps_complete_runs_and_reports_missing_or_wrong_prompts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"prompt_id": 0, "prompts": "p0", "completions": "a0"},
                {"prompt_id": 1, "prompts": "p1", "completions": "a1"},
            ]
            for label in ("base", "kgw_d4"):
                with open(root / f"{label}_r0.jsonl", "w", encoding="utf-8") as stream:
                    stream.write("".join(json.dumps(row) + "\n" for row in rows))
            rows_by_key, errors = preflight_generation_files(root, ["kgw_d4"], 1, ["p0", "p1"], expected_n=2)
            self.assertEqual(len(rows_by_key), 2)
            self.assertEqual(errors, {})
            (root / "kgw_d4_r0.jsonl").write_text(json.dumps({**rows[0], "prompts": "other"}) + "\n", encoding="utf-8")
            rows_by_key, errors = preflight_generation_files(root, ["kgw_d4"], 1, ["p0", "p1"], expected_n=2)
            self.assertIn(("kgw_d4", 0), errors)
            self.assertNotIn(("kgw_d4", 0), rows_by_key)

    def test_missing_checkpoint_reports_exact_relative_training_command(self):
        command = train_command("kgw_d4", Path("models"))
        self.assertEqual(command, [
            "python", "-m", "robust_fp.train", "--config", "configs/qwen2.5-3b/kgw_d4.yaml",
            "--output_dir", "models/Qwen2.5-3B-Instruct_kgw_d4",
        ])

    def test_checkpoint_discovery_and_generation_cache_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "model"
            checkpoint.mkdir()
            self.assertFalse(checkpoint_has_weights(checkpoint))
            (checkpoint / "model.safetensors").touch()
            self.assertTrue(checkpoint_has_weights(checkpoint))
            prefix = root / "base"
            with open(f"{prefix}_r0.jsonl", "w", encoding="utf-8") as f:
                f.write(json.dumps({"prompts": "p", "completions": "c"}) + "\n")
            self.assertTrue(valid_generation_prefix(prefix, runs=1, expected_n=1, expected_prompts=["p"]))
            self.assertFalse(valid_generation_prefix(prefix, runs=1, expected_n=1, expected_prompts=["different prompt"]))

    def test_method_evaluations_merge_without_dropping_other_method_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fsr_per_run.csv"
            prior = [{"model": "kgw_d4", "cell": "kgw_d4", "detector_type": "SCW_KGW",
                      "verification_mode": "SCW_original", "run": 0, "N": 500,
                      "G": 10, "T_dedup": 100, "detected": False, "alpha": 0.001, "gamma": 0.25}]
            from evaluate_fsr import RUN_FIELDS, _write_rows
            _write_rows(path, RUN_FIELDS, prior)
            new = [{"model": "kgwnt_q30_d4", "cell": "kgwnt_q30_d4", "detector_type": "neartie",
                    "verification_mode": "NearTie_eligible", "run": 0, "N": 100,
                    "G": 10, "T_dedup": 100, "detected": False, "alpha": 0.001, "gamma": 0.25}]
            merged = _merge_existing(path, new)
            self.assertEqual({row["cell"] for row in merged}, {"kgw_d4", "kgwnt_q30_d4"})

            same_cell_new_budget = [{"model": "kgw_d4", "cell": "kgw_d4", "detector_type": "SCW_KGW",
                                     "verification_mode": "SCW_original", "run": 0, "N": 100,
                                     "G": 10, "T_dedup": 100, "detected": False,
                                     "alpha": 0.001, "gamma": 0.25}]
            merged = _merge_existing(path, same_cell_new_budget)
            self.assertEqual({row["N"] for row in merged if row["cell"] == "kgw_d4"}, {100, 500})

    def test_summary_uses_per_run_decisions_and_pairs_base_false_positives(self):
        common = {"cell": "kgw_d4", "detector_type": "SCW_KGW", "verification_mode": "SCW_original",
                  "N": 100, "alpha": 0.001, "z": 1.0}
        rows = [{**common, "model": "kgw_d4", "detected": detected} for detected in (True, True, True, True, False)]
        rows += [{**common, "model": "base", "detected": False} for _ in range(5)]
        summary = {row["model"]: row for row in _summarize(rows)}
        self.assertEqual(summary["kgw_d4"]["FSR_percent"], 80.0)
        self.assertEqual(summary["kgw_d4"]["observed_base_false_positives"], 0)


if __name__ == "__main__":
    unittest.main()

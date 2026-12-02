#!/usr/bin/env python3
"""Train if explicitly requested, reuse/generate clean runs, then evaluate SCW-style FSR."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from robust_fp.clean_runner import (  # noqa: E402
    checkpoint_has_weights,
    checkpoint_path,
    cached_model_revision,
    clear_incomplete_checkpoint,
    method_cells,
    model_is_cached,
    read_prompt_file,
    train_command,
    validate_generation_set,
    valid_generation_prefix,
)


def _run(command: list[str], cwd: Path):
    print("+", " ".join(command), flush=True)
    env = os.environ.copy()
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (src_path, env.get("PYTHONPATH", ""))))
    subprocess.run(command, cwd=cwd, check=True, env=env)


def _utility(args, cells, method_results_dir: Path):
    utility_dir = method_results_dir / "clean_fsr" / "utility"
    for label, model in [("base", args.base_model)] + [
        (cell, str(checkpoint_path(cell, args.checkpoints_dir))) for cell in cells
    ]:
        command = [
            sys.executable, "scripts/utility/generate.py", "--model", model, "--cell", label,
            "--prompts", "data/writingprompts_fr_500.json", "--n", "500", "--out_dir", str(utility_dir),
            "--temperature", "1.0", "--top_p", "0.9", "--top_k", "50", "--max_new_tokens", "256",
            "--min_new_tokens", "25", "--rep_penalty", "1.1",
        ]
        if args.model_revision:
            command += ["--revision", args.model_revision]
        _run(command, ROOT)
    _run([sys.executable, "scripts/utility/score_ppl.py", "--dir", str(utility_dir)], ROOT)
    stats_path = utility_dir / "ppl_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    base = stats.get("base", {}).get("corpus")
    ratio_path = method_results_dir / "clean_fsr" / "ppl_ratio.csv"
    ratio_path.parent.mkdir(parents=True, exist_ok=True)
    with ratio_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["cell", "base_corpus_ppl", "cell_corpus_ppl", "ppl_ratio", "n"])
        writer.writeheader()
        for cell, values in stats.items():
            writer.writerow({"cell": cell, "base_corpus_ppl": base or "",
                             "cell_corpus_ppl": values.get("corpus", ""),
                             "ppl_ratio": values["corpus"] / base if base else "",
                             "n": values.get("n", "")})
    print(f"Utility PPL ratios: {ratio_path}")


def _reuse_legacy_generations(legacy_dir: Path, method_dir: Path, labels: list[str], runs: int,
                              expected_prompts: list[str]):
    """Copy valid rows from the former shared folder into this method's isolated folder."""
    for label in labels:
        old_prefix, new_prefix = legacy_dir / label, method_dir / label
        if valid_generation_prefix(new_prefix, runs, 1000, expected_prompts):
            continue
        if not valid_generation_prefix(old_prefix, runs, 1000, expected_prompts):
            continue
        method_dir.mkdir(parents=True, exist_ok=True)
        for run in range(runs):
            shutil.copy2(f"{old_prefix}_r{run}.jsonl", f"{new_prefix}_r{run}.jsonl")
        print(f"[reuse legacy] copied validated generations for {label} into {method_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", required=True, choices=("scw_kgw", "kgw_neartie"))
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--model-revision", default=None, help="immutable Hub commit hash; defaults to the cached snapshot")
    ap.add_argument("--model-family", default="qwen2.5-3b", choices=("qwen2.5-3b",))
    ap.add_argument("--checkpoints-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/french_alpaca_1000.json")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--budgets", default="100,500,1000")
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--train-missing", action="store_true", help="train absent checkpoints; never overwrite existing weights")
    ap.add_argument("--allow-model-download", action="store_true", help="allow Transformers/vLLM to download absent models")
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--utility", action="store_true", help="run the optional Qwen2.5-32B oracle PPL evaluation")
    ap.add_argument("--skip-utility", action="store_true", help="skip the optional 32B-oracle PPL evaluation")
    args = ap.parse_args()
    if args.generate_only and args.score_only:
        ap.error("--generate-only and --score-only cannot be combined")
    if args.utility and args.skip_utility:
        ap.error("--utility and --skip-utility cannot be combined")
    if args.runs < 1:
        ap.error("--runs must be positive")
    budgets = [int(x) for x in args.budgets.split(",")]
    if not budgets or any(n not in (100, 500, 1000) for n in budgets):
        ap.error("--budgets must be a comma-separated subset of 100,500,1000")
    budgets = sorted(set(budgets))
    cells = method_cells(args.method)
    expected_n = 1000
    prompts = read_prompt_file(args.prompts, expected_n)
    method_results_dir = args.results_dir / args.method
    generation_dir = method_results_dir / "clean_fsr" / "generations"
    _reuse_legacy_generations(args.results_dir / "clean_fsr" / "generations", generation_dir,
                              ["base", *cells], args.runs, prompts)

    if not args.score_only:
        missing = [cell for cell in cells if not checkpoint_has_weights(checkpoint_path(cell, args.checkpoints_dir))]
        if missing and not args.train_missing:
            print("Missing trained checkpoints. Exact commands (run after installing this repository):", file=sys.stderr)
            for cell in missing:
                print("  " + " ".join(train_command(cell, args.checkpoints_dir)), file=sys.stderr)
            raise SystemExit(2)
    if not args.allow_model_download and not model_is_cached(args.base_model):
        raise SystemExit(f"Base model {args.base_model!r} is not cached locally. Add --allow-model-download to opt in.")
    if not args.model_revision:
        args.model_revision = cached_model_revision(args.base_model)

    if not args.score_only:
        missing = [cell for cell in cells if not checkpoint_has_weights(checkpoint_path(cell, args.checkpoints_dir))]
        for cell in missing:
            clear_incomplete_checkpoint(checkpoint_path(cell, args.checkpoints_dir), args.checkpoints_dir)
            command = train_command(cell, args.checkpoints_dir)
            _run([sys.executable, *command[1:]], ROOT)
            if not checkpoint_has_weights(checkpoint_path(cell, args.checkpoints_dir)):
                raise SystemExit(f"Training command returned without checkpoint weights: {checkpoint_path(cell, args.checkpoints_dir)}")

        if not args.generate_only:
            generation_dir.mkdir(parents=True, exist_ok=True)
            labels = [("base", args.base_model)] + [
                (cell, str(checkpoint_path(cell, args.checkpoints_dir))) for cell in cells
            ]
            for label, model in labels:
                prefix = generation_dir / label
                if not valid_generation_prefix(prefix, args.runs, expected_n, expected_prompts=prompts):
                    command = [
                        sys.executable, "scripts/detection/generate.py", "--model", model,
                        "--prompts", str(args.prompts), "--n", str(expected_n), "--runs", str(args.runs),
                        "--out_prefix", str(prefix), "--temperature", "0.7", "--top_k", "0",
                        "--overwrite",
                    ]
                    if args.model_revision:
                        command += ["--revision", args.model_revision]
                    if args.allow_model_download:
                        print(f"[download opt-in] generation may fetch model {model}")
                    _run(command, ROOT)
                else:
                    print(f"[reuse] validated {args.runs} complete runs for {label}")
            validate_generation_set([generation_dir / label for label, _ in labels], args.runs, expected_n,
                                    expected_prompts=prompts)
        if args.generate_only:
            print("Generation complete; scoring was not requested.")
            return 0

    evaluator = [
        sys.executable, "scripts/detection/evaluate_fsr.py", "--model", args.model_family,
        "--method", args.method,
        "--base-model", args.base_model, "--configs", str(ROOT / "configs/qwen2.5-3b"),
        "--results", str(args.results_dir), "--checkpoints-dir", str(args.checkpoints_dir),
        "--prompts", str(args.prompts), "--cells", *cells, "--arms", "clean",
        "--runs", str(args.runs), "--budgets", ",".join(map(str, budgets)), "--alpha", str(args.alpha),
        "--score-only",
    ]
    if args.model_revision:
        evaluator += ["--tokenizer-revision", args.model_revision]
    _run(evaluator, ROOT)
    if args.utility:
        if not model_is_cached("Qwen/Qwen2.5-32B-Instruct") and not args.allow_model_download:
            raise SystemExit("PPL oracle Qwen/Qwen2.5-32B-Instruct is not cached; pass --allow-model-download to opt in.")
        _utility(args, cells, method_results_dir)
    elif not args.skip_utility:
        print("Utility PPL skipped by default; pass --utility on a machine with enough memory for the 32B oracle.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

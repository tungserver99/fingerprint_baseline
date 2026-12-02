#!/usr/bin/env python3
"""Evaluate clean model-level FSR using SCW decisions and method-specific token evidence.

This scores existing ``<label>_r<run>.jsonl`` files under
``results/<method>/clean_fsr/generations``; it never generates text or loads a fingerprinted checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from robust_fp.fsr import budget_prefix, decision_from_counts  # noqa: E402
from robust_fp.fsr_verification import missing_verification_modes, scw_token_counts, verification_key  # noqa: E402
from robust_fp.clean_runner import (  # noqa: E402
    method_cells,
    model_is_cached,
    preflight_generation_files,
    read_prompt_file,
)


RUN_FIELDS = [
    "model", "cell", "checkpoint", "detector_type", "verification_mode", "run", "N", "alpha",
    "gamma", "key_id_or_config", "G", "T_dedup", "eligible_fraction", "z", "p_value", "detected",
    "status", "prompts_file", "generations_file", "source_commit", "elapsed_seconds",
]
SUMMARY_FIELDS = [
    "model", "cell", "detector_type", "verification_mode", "N", "alpha", "successful_runs",
    "scored_runs", "attempted_runs", "FSR_percent", "mean_z", "std_z",
    "observed_base_false_positives",
]


@functools.lru_cache(maxsize=1)
def _source_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _record(args, cell, checkpoint, detector_type, mode, run, budget, gamma, config, gen_file,
            counts=None, status="ok", elapsed=None):
    if counts is None:
        counts = {"G": "", "T_dedup": "", "eligible_fraction": "", "z": "", "p_value": "", "detected": ""}
    else:
        decision = decision_from_counts(counts["G"], counts["T"], gamma, args.alpha)
        counts = {
            "G": decision["G"], "T_dedup": decision["T"],
            "eligible_fraction": counts.get("eligible_fraction", 1.0),
            "z": decision["z"], "p_value": decision["p_value"], "detected": decision["detected"],
        }
        if decision["detected"] is None:
            status = "unscorable_T0"
    return {
        "model": "base" if checkpoint == args.base_model else cell,
        "cell": cell,
        "checkpoint": checkpoint,
        "detector_type": detector_type,
        "verification_mode": mode,
        "run": run,
        "N": budget,
        "alpha": args.alpha,
        "gamma": gamma,
        "key_id_or_config": str(args.configs / f"{cell}.yaml"),
        **counts,
        "status": status,
        "prompts_file": str(args.prompts),
        "generations_file": str(gen_file),
        "source_commit": _source_commit(),
        "elapsed_seconds": elapsed if elapsed is not None else "",
    }


def _write_rows(path: Path, fields: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _persist_records(args, records: list[dict]) -> list[dict]:
    output_dir = args.results / args.method / "clean_fsr"
    records = _merge_existing(output_dir / "fsr_per_run.csv", records)
    _write_rows(output_dir / "fsr_per_run.csv", RUN_FIELDS, records)
    _write_rows(output_dir / "fsr_summary.csv", SUMMARY_FIELDS, _summarize(records))
    return records


def _merge_existing(path: Path, current: list[dict]) -> list[dict]:
    """Replace matching run/mode/budget rows while preserving other rows for this method."""
    def key(row):
        return (row["model"], row["cell"], row["detector_type"], row["verification_mode"],
                row["run"], row["N"], row["alpha"])

    current_keys = {key(row) for row in current}
    existing = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            for raw in csv.DictReader(stream):
                row = dict(raw)
                for field in ("run", "N", "G", "T_dedup"):
                    if row.get(field) not in (None, ""):
                        row[field] = int(row[field])
                for field in ("alpha", "gamma", "eligible_fraction", "z", "p_value", "elapsed_seconds"):
                    if row.get(field) not in (None, ""):
                        row[field] = float(row[field])
                if row.get("detected") == "True":
                    row["detected"] = True
                elif row.get("detected") == "False":
                    row["detected"] = False
                elif row.get("detected") == "":
                    row["detected"] = None
                if key(row) not in current_keys:
                    existing.append(row)
    unique = {}
    for row in existing + current:
        unique[key(row)] = row
    return [unique[row_key] for row_key in sorted(unique)]


def _summarize(records: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for record in records:
        groups[(record["model"], record["cell"], record["detector_type"],
                record["verification_mode"], record["N"], record["alpha"])].append(record)
    base_fp = {}
    for key, values in groups.items():
        model, cell, detector, mode, budget, alpha = key
        if model == "base":
            valid_base = [r for r in values if r.get("detected") in (True, False)]
            base_fp[(cell, detector, mode, budget)] = (
                sum(r.get("detected") is True for r in valid_base) if valid_base else ""
            )
    summary = []
    for key, values in sorted(groups.items()):
        model, cell, detector, mode, budget, alpha = key
        valid = [r for r in values if r.get("detected") in (True, False)]
        zs = [float(r["z"]) for r in valid if r.get("z") not in ("", None) and math.isfinite(float(r["z"]))]
        hits = sum(r["detected"] is True for r in valid)
        summary.append({
            "model": model, "cell": cell, "detector_type": detector, "verification_mode": mode,
            "N": budget, "alpha": alpha, "successful_runs": hits,
            "scored_runs": len(valid), "attempted_runs": len(values),
            "FSR_percent": 100.0 * hits / len(valid) if valid else "",
            "mean_z": statistics.mean(zs) if zs else "",
            "std_z": statistics.stdev(zs) if len(zs) > 1 else (0.0 if zs else ""),
            "observed_base_false_positives": (
                base_fp.get((cell, detector, mode, budget), "") if model != "base" else (hits if valid else "")
            ),
        })
    return summary


def _score_scw(args, rows, run, cell, checkpoint, cfg, greenlist, gen_file, records):
    tokenization_start = time.perf_counter()
    tokenizer = args.tokenizer
    enc = tokenizer([row["completion"] for row in rows], return_tensors="pt", padding=True)
    input_ids_all, attention_all = enc["input_ids"], enc["attention_mask"]
    tokenization_elapsed = time.perf_counter() - tokenization_start
    # SCW randomly permutes the already-tokenized rows before flattening. Fix one permutation per
    # run and use nested prefixes so budgets share the same generated responses/order.
    generator = torch.Generator(device="cpu").manual_seed(args.seed + run)
    perm = torch.randperm(len(rows), generator=generator)
    for budget in args.budgets:
        start = time.perf_counter()
        selected = perm[:budget]
        ids = input_ids_all[selected].reshape(-1)
        attention = attention_all[selected].reshape(-1)
        counts = scw_token_counts(ids, attention, greenlist.masks, greenlist.k, cfg.watermark.config.gamma)
        records.append(_record(args, cell, checkpoint, "SCW_KGW", "SCW_original", run, budget,
                               cfg.watermark.config.gamma, cfg, gen_file, counts,
                               elapsed=tokenization_elapsed + time.perf_counter() - start))


def _score_native(args, flags, flags_elapsed, run, cell, checkpoint, cfg, detector, gen_file, records, mode, key):
    from robust_fp.detection import PooledCounts

    for budget in args.budgets:
        start = time.perf_counter()
        counts = PooledCounts(detector.gamma)
        for response_flags in budget_prefix(flags, budget):
            counts.add(response_flags)
        green, total = counts.counts(key)
        tall = counts.T_all
        fraction = counts.T_elig / tall if tall else math.nan
        item = {"G": green, "T": total, "eligible_fraction": fraction if key == "elig_z" else 1.0}
        records.append(_record(args, cell, checkpoint, detector.wm.name, mode, run, budget,
                               detector.gamma, cfg, gen_file, item,
                               elapsed=flags_elapsed + time.perf_counter() - start))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen2.5-3b")
    ap.add_argument("--method", choices=("scw_kgw", "kgw_neartie"))
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--configs", type=Path, default=ROOT / "configs/qwen2.5-3b")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--checkpoints-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--prompts", type=Path, default=ROOT / "data/french_alpaca_1000.json")
    ap.add_argument("--cells", nargs="+")
    ap.add_argument("--arms", nargs="+", default=["clean"])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--budgets", type=lambda s: [int(x) for x in s.split(",")], default=[100, 500, 1000])
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=314159)
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--allow-model-download", action="store_true",
                    help="allow Transformers to download an absent base model")
    ap.add_argument("--score-only", action="store_true", help="score pre-existing clean generations")
    args = ap.parse_args()
    if args.method is None:
        if not args.cells:
            ap.error("pass --method or --cells belonging to a single method")
        matching_methods = [method for method in ("scw_kgw", "kgw_neartie")
                            if set(args.cells).issubset(method_cells(method))]
        if len(matching_methods) != 1:
            ap.error("--cells must belong to exactly one method; pass --method to select its result folder")
        args.method = matching_methods[0]
    if args.cells is None:
        args.cells = method_cells(args.method)
    elif not set(args.cells).issubset(method_cells(args.method)):
        ap.error(f"cells {args.cells} do not belong to method {args.method}")
    if args.model != "qwen2.5-3b" or args.arms != ["clean"]:
        ap.error("this clean-only evaluator currently supports --model qwen2.5-3b --arms clean")
    if any(n > 1000 or n <= 0 for n in args.budgets) or args.runs <= 0:
        ap.error("budgets must be 1..1000 and runs must be positive")
    for cell in args.cells:
        if not (args.configs / f"{cell}.yaml").is_file():
            ap.error(f"missing configuration: {args.configs / f'{cell}.yaml'}")
    from robust_fp.config import MainConfiguration
    from robust_fp.detection import Detector

    cell_cfgs = {cell: MainConfiguration.from_yaml(args.configs / f"{cell}.yaml") for cell in args.cells}
    mismatched_models = {cell: cfg.base_model for cell, cfg in cell_cfgs.items() if cfg.base_model != args.base_model}
    if mismatched_models:
        raise SystemExit(f"configuration/base model mismatch: requested {args.base_model}, configs={mismatched_models}")
    first_cfg = next(iter(cell_cfgs.values()))
    gamma, scheme = first_cfg.watermark.config.gamma, first_cfg.watermark.config.seeding_scheme
    if any(c.watermark.config.gamma != gamma or c.watermark.config.seeding_scheme != scheme for c in cell_cfgs.values()):
        raise SystemExit("all cells must share gamma and seeding_scheme for this evaluation")

    generation_dir = args.results / args.method / "clean_fsr" / "generations"
    expected_n = 1000
    expected_prompts = read_prompt_file(args.prompts, expected_n)
    rows_by_model_run, generation_errors = preflight_generation_files(
        generation_dir, args.cells, args.runs, expected_prompts, expected_n
    )
    for (model_label, run), error in generation_errors.items():
        gen_file = generation_dir / f"{model_label}_r{run}.jsonl"
        print(f"[missing] {gen_file}: {error}", file=sys.stderr)

    records: list[dict] = []
    for cell, cfg in cell_cfgs.items():
        wm_cfg = cfg.watermark.config
        checkpoint = str(args.checkpoints_dir / f"Qwen2.5-3B-Instruct_{cell}")
        for run in range(args.runs):
            for model_label, model_checkpoint in (("base", args.base_model), (cell, checkpoint)):
                error = generation_errors.get((model_label, run))
                if error is None:
                    continue
                gen_file = generation_dir / f"{model_label}_r{run}.jsonl"
                for budget in args.budgets:
                    for mode, detector_type in missing_verification_modes(cell, wm_cfg.name):
                        records.append(_record(args, cell, model_checkpoint, detector_type, mode, run, budget,
                                               wm_cfg.gamma, cfg, gen_file, status="missing_generation"))
    if records:
        records = _persist_records(args, records)

    if not args.allow_model_download and not model_is_cached(args.base_model):
        raise SystemExit(f"Base model {args.base_model!r} is not cached locally; pass --allow-model-download to opt in.")

    if not torch.cuda.is_available():
        suffix = " Missing-generation status rows were written before GPU setup." if generation_errors else ""
        raise SystemExit("FSR evaluation needs CUDA: the fingerprint green lists must use the training RNG device." + suffix)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, padding_side="left",
                                               revision=args.tokenizer_revision)
    resolved_revision = args.tokenizer_revision or getattr(tokenizer, "init_kwargs", {}).get("_commit_hash")
    if resolved_revision:
        args.tokenizer_revision = resolved_revision
    args.tokenizer = tokenizer
    print("Building GPU green list with the same CUDA RNG device required by training/detection.", flush=True)
    greenlist = first_cfg.watermark.config.build_greenlist(tokenizer, device=device)

    needs_base = any(verification_key(cfg.watermark.config.model_dump()) == "elig_z" for cfg in cell_cfgs.values())
    base_model = None
    if needs_base:
        base_model = AutoModelForCausalLM.from_pretrained(
            first_cfg.base_model, torch_dtype=torch.bfloat16, revision=args.tokenizer_revision
        ).to(device).eval()
    for cell, cfg in cell_cfgs.items():
        wm_cfg = cfg.watermark.config
        watermark = wm_cfg.build(tokenizer, device=device, greenlist=greenlist)
        detector = Detector(watermark, tokenizer, base_model if watermark.restricts_positions else None)
        for model_label, checkpoint in [("base", args.base_model), (cell, str(args.checkpoints_dir / f"Qwen2.5-3B-Instruct_{cell}"))]:
            for run in range(args.runs):
                gen_file = generation_dir / f"{model_label}_r{run}.jsonl"
                if (model_label, run) in generation_errors:
                    continue
                rows = rows_by_model_run[(model_label, run)]
                if cell == "kgw_d4":
                    _score_scw(args, rows, run, cell, checkpoint, cfg, greenlist, gen_file, records)
                    flags_start = time.perf_counter()
                    flags = [detector.response_flags(row["prompt"], row["completion"]) for row in rows]
                    flags_elapsed = time.perf_counter() - flags_start
                    _score_native(args, flags, flags_elapsed, run, cell, checkpoint, cfg, detector, gen_file, records,
                                  "NearTie_compatible_all_tokens", "all_z")
                else:
                    flags_start = time.perf_counter()
                    flags = [detector.response_flags(row["prompt"], row["completion"]) for row in rows]
                    flags_elapsed = time.perf_counter() - flags_start
                    _score_native(args, flags, flags_elapsed, run, cell, checkpoint, cfg, detector, gen_file, records,
                                  "NearTie_eligible", "elig_z")
                    _score_native(args, flags, flags_elapsed, run, cell, checkpoint, cfg, detector, gen_file, records,
                                  "NearTie_all_tokens_secondary", "all_z")

    output_dir = args.results / args.method / "clean_fsr"
    records = _persist_records(args, records)
    metadata = {
        "model_family": args.model, "base_model": args.base_model,
        "model_revision": args.tokenizer_revision or "model default",
        "tokenizer_revision": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash") or "model default",
        "source_commit": _source_commit(), "torch_version": torch.__version__,
        "source_tree_dirty": bool(subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).strip()),
        "cuda_version": torch.version.cuda, "device": torch.cuda.get_device_name(),
        "gamma": gamma, "seeding_scheme": scheme, "query_budgets": args.budgets,
        "runs": args.runs, "alpha": args.alpha,
        "watermark_configs": {
            cell: {"gamma": cfg.watermark.config.gamma, "delta": cfg.watermark.config.delta,
                   "tau_gap": cfg.watermark.config.tau_gap,
                   "seeding_scheme": cfg.watermark.config.seeding_scheme}
            for cell, cfg in cell_cfgs.items()
        },
        "generation": {"temperature": 0.7, "top_p": 0.9, "top_k": 0, "max_tokens": 200,
                       "min_tokens": 25, "repetition_penalty": 1.1, "sampling_seed": None},
        "note": "Budgets are nested prefixes of one fixed, seeded response ordering per run.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "run_metadata.json"
    if metadata_path.is_file():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        all_configs = previous.get("watermark_configs", {})
        all_configs.update(metadata["watermark_configs"])
        metadata["watermark_configs"] = all_configs
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    missing = sum(record["status"] != "ok" for record in records)
    print(f"Wrote {len(records)} run-budget records to {output_dir}; non-ok records={missing}.")
    return 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())

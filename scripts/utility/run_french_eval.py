# Copyright (c) 2026 Jeongyeon Hwang, Anshul Nasery, Sewoong Oh and Jungseul Ok
# Licensed under the Responsible AI SOURCE CODE License, Version 1.1
# (see LICENSE_CODE).

"""Resume-friendly French utility evaluation for Base, SCW, and two Near-Tie models."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from robust_fp.clean_runner import checkpoint_has_weights, checkpoint_path  # noqa: E402

PROMPTS_PATH = ROOT / "data/writingprompts_fr_500.json"
OUT_DIR = ROOT / "results/french_utility"
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
ORACLES = ("Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen2.5-32B-Instruct")
MODELS = [
    ("base", "Base", BASE_MODEL),
    ("scw_kgw_d4", "SCW", None),
    ("neartie_q30_d4", "Near-Tie q=30", None),
    ("neartie_q50_d4", "Near-Tie q=50", None),
]
GENERATION = {
    "dataset": "data/writingprompts_fr_500.json",
    "samples": 500,
    "temperature": 1.0,
    "top_p": 0.9,
    "top_k": 50,
    "repetition_penalty": 1.1,
    "min_new_tokens": 25,
    "max_new_tokens": 256,
}


def _prompts():
    data = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    values = [(row.get("prompt") or row.get("text")) if isinstance(row, dict) else row for row in data]
    if len(values) < GENERATION["samples"] or any(not isinstance(x, str) or not x.strip()
                                                   for x in values[:GENERATION["samples"]]):
        raise SystemExit(f"{PROMPTS_PATH} must contain 500 non-empty French prompts")
    return values[:GENERATION["samples"]]


def _valid_comps(path: Path, prompts: list[str]) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return (data.get("prompts") == prompts and isinstance(data.get("completions"), list)
                and len(data["completions"]) == len(prompts)
                and all(isinstance(x, str) for x in data["completions"]))
    except (OSError, json.JSONDecodeError, AttributeError):
        return False


def _run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def _write_summary(out_dir: Path, oracle: str) -> None:
    stats = json.loads((out_dir / "ppl_stats.json").read_text(encoding="utf-8"))
    labels = [(key, name) for key, name, _ in MODELS]
    base = stats.get("base", {}).get("corpus")
    rows = []
    for key, name in labels:
        result = stats.get(key, {})
        ppl = result.get("corpus")
        ratio = (ppl / base) if ppl is not None and base else None
        rows.append({"Model": name, "Corpus PPL": ppl, "PPL ratio": ratio,
                     "Valid samples": result.get("n", 0)})

    csv_path = out_dir / "ppl_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Model", "Corpus PPL", "PPL ratio", "Valid samples"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"Model": row["Model"],
                             "Corpus PPL": "" if row["Corpus PPL"] is None else f'{row["Corpus PPL"]:.3f}',
                             "PPL ratio": "" if row["PPL ratio"] is None else f'{row["PPL ratio"]:.2f}',
                             "Valid samples": row["Valid samples"]})
    md = [f"Oracle: `{oracle}` (BF16). Do not compare these values with results from a different oracle.", "",
          "| Model | Corpus PPL | PPL ratio | Valid samples |", "| --- | ---: | ---: | ---: |"]
    for row in rows:
        ppl = "—" if row["Corpus PPL"] is None else f'{row["Corpus PPL"]:.3f}'
        ratio = "—" if row["PPL ratio"] is None else f'{row["PPL ratio"]:.2f}'
        md.append(f'| {row["Model"]} | {ppl} | {ratio} | {row["Valid samples"]} |')
    (out_dir / "ppl_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oracle", choices=ORACLES, default=ORACLES[0],
                    help="BF16 oracle; the default 14B model fits an A100 40GB")
    ap.add_argument("--checkpoints-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--results-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--score-only", action="store_true", help="skip response generation")
    ap.add_argument("--examples-only", action="store_true", help="only export HTML and Markdown examples")
    ap.add_argument("--oracle-shard", action="store_true", help="allow device_map=auto for the BF16 oracle")
    ap.add_argument("--seed", type=int, default=20261203, help="fixed seed for the random example group")
    args = ap.parse_args()
    if args.score_only and args.examples_only:
        ap.error("--score-only and --examples-only cannot be combined")
    out_dir = args.results_dir if args.results_dir.is_absolute() else ROOT / args.results_dir
    checkpoints_dir = (args.checkpoints_dir if args.checkpoints_dir.is_absolute()
                       else ROOT / args.checkpoints_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = _prompts()

    if not args.examples_only:
        if not args.score_only:
            checkpoint_cells = ["kgw_d4", "kgwnt_q30_d4", "kgwnt_q50_d4"]
            missing = [cell for cell in checkpoint_cells
                       if not checkpoint_has_weights(checkpoint_path(cell, checkpoints_dir))]
            if missing:
                raise SystemExit("Missing trained checkpoint(s); this utility runner never trains: " +
                                 ", ".join(missing))

            for key, _, model in MODELS:
                path = out_dir / f"comps_{key}.json"
                if _valid_comps(path, prompts):
                    print(f"[reuse] validated 500 responses for {key}", flush=True)
                    continue
                if model is None:
                    cell = {"scw_kgw_d4": "kgw_d4", "neartie_q30_d4": "kgwnt_q30_d4",
                            "neartie_q50_d4": "kgwnt_q50_d4"}[key]
                    model = str(checkpoint_path(cell, checkpoints_dir).resolve())
                command = [sys.executable, "scripts/utility/generate.py", "--model", model, "--cell", key,
                           "--prompts", str(PROMPTS_PATH), "--n", "500", "--out_dir", str(out_dir.resolve()),
                           "--temperature", "1.0", "--top_p", "0.9", "--top_k", "50", "--rep_penalty", "1.1",
                           "--min_new_tokens", "25", "--max_new_tokens", "256", "--overwrite"]
                _run(command)
                if not _valid_comps(path, prompts):
                    raise SystemExit(f"generation output failed validation: {path}")
            print("[generation] all generation subprocesses have exited; GPU memory is released before PPL", flush=True)
        else:
            for key, _, _ in MODELS:
                if not _valid_comps(out_dir / f"comps_{key}.json", prompts):
                    raise SystemExit(f"--score-only requires a valid 500-response file: {out_dir / f'comps_{key}.json'}")

        _run([sys.executable, "scripts/utility/score_ppl.py", "--dir", str(out_dir.resolve()),
              "--oracle", args.oracle, "--n", "500"] + (["--shard"] if args.oracle_shard else []))
        _write_summary(out_dir, args.oracle)
        ppl_stats = json.loads((out_dir / "ppl_stats.json").read_text(encoding="utf-8"))
        meta = {
            "oracle": args.oracle,
            "precision": "bfloat16",
            "sample_count_requested_per_model": 500,
            "valid_sample_count_per_model": {key: ppl_stats.get(key, {}).get("n", 0)
                                             for key, _, _ in MODELS},
            "generation": GENERATION,
            "models": {key: {"display_name": name, "model": model or str(
                checkpoint_path({"scw_kgw_d4": "kgw_d4", "neartie_q30_d4": "kgwnt_q30_d4",
                                 "neartie_q50_d4": "kgwnt_q50_d4"}[key], checkpoints_dir))}
                       for key, name, model in MODELS},
        }
        (out_dir / "french_utility_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                                              encoding="utf-8")

    _run([sys.executable, "scripts/utility/export_french_examples.py", "--dir", str(out_dir.resolve()),
          "--seed", str(args.seed)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

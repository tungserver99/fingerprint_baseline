# Copyright (c) 2026 Jeongyeon Hwang, Anshul Nasery, Sewoong Oh and Jungseul Ok
# Licensed under the Responsible AI SOURCE CODE License, Version 1.1
# (see LICENSE_CODE).

"""Perplexity of generated responses under an external BF16 oracle model.

Corpus PPL is exp(total completion-token NLL / total scored completion tokens). Each
``ppl_raw.json`` list is aligned with the matching ``comps_<cell>.json`` by prompt index;
invalid or unscored responses are kept as null/invalid entries so examples can be joined safely.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import statistics
import tempfile

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dir", required=True)
ap.add_argument("--oracle", default="Qwen/Qwen2.5-14B-Instruct")
ap.add_argument("--max_len", type=int, default=1024)
ap.add_argument("--n", type=int, default=0, help="score the first n responses per file (0 = all)")
ap.add_argument("--shard", action="store_true", help="use device_map=auto for a larger/multi-GPU oracle")
a = ap.parse_args()


def _atomic_json(path, obj):
    directory = os.path.dirname(path)
    fd, temporary = tempfile.mkstemp(prefix=".ppl-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(obj, stream, ensure_ascii=False, indent=1)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


os.makedirs(a.dir, exist_ok=True)
files = sorted(glob.glob(os.path.join(a.dir, "comps_*.json")))
if not files:
    raise SystemExit(f"no comps_*.json files found in {a.dir}")
cell_files = {os.path.basename(f)[len("comps_"):-len(".json")]: f for f in files}
source_hashes = {cell: _sha256(path) for cell, path in cell_files.items()}
meta_path = os.path.join(a.dir, "ppl_score_metadata.json")
raw_path = os.path.join(a.dir, "ppl_raw.json")
stats_path = os.path.join(a.dir, "ppl_stats.json")
score_meta = {
    "schema_version": 2,
    "oracle": a.oracle,
    "precision": "bfloat16",
    "max_len": a.max_len,
    "n_requested_per_file": a.n,
    "source_sha256": source_hashes,
}
try:
    previous_meta = json.load(open(meta_path, encoding="utf-8"))
    previous_raw = json.load(open(raw_path, encoding="utf-8"))
except (OSError, json.JSONDecodeError):
    previous_meta, previous_raw = {}, {}
reuse_compatible = all(previous_meta.get(k) == v for k, v in score_meta.items()
                       if k != "source_sha256")
raw = {}
for cell, path in cell_files.items():
    data = json.load(open(path, encoding="utf-8"))
    prompts, completions = data["prompts"], data["completions"]
    n = min(len(prompts), len(completions), a.n or len(prompts))
    old = previous_raw.get(cell) if reuse_compatible and previous_meta.get("source_sha256", {}).get(cell) == source_hashes[cell] else None
    if isinstance(old, list) and len(old) == n:
        raw[cell] = old
    else:
        raw[cell] = [None] * n

# Refuse to silently score a quantized repository/cache copy as if it were BF16.
config = AutoConfig.from_pretrained(a.oracle)
quantization_config = getattr(config, "quantization_config", None)
if quantization_config:
    raise SystemExit(f"oracle {a.oracle!r} declares quantization_config; use an unquantized BF16 checkpoint")
tok = AutoTokenizer.from_pretrained(a.oracle)
load_args = {"torch_dtype": torch.bfloat16}
if a.shard:
    load_args["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(a.oracle, **load_args).eval()
else:
    model = AutoModelForCausalLM.from_pretrained(a.oracle, **load_args).to("cuda").eval()
if getattr(model, "is_quantized", False):
    raise SystemExit("loaded oracle is quantized; refusing to label its scores as BF16")
print(f"[ppl] oracle={a.oracle} precision=bfloat16", flush=True)


@torch.no_grad()
def score(prompt, completion):
    """(perplexity, summed NLL, scored tokens) or None for an unscorable response."""
    if not completion or not completion.strip():
        return None
    pre = tok(prompt, add_special_tokens=True).input_ids
    cont = tok(" " + completion, add_special_tokens=False).input_ids
    full = (pre + cont)[:a.max_len]
    if len(full) <= len(pre) + 1:
        return None
    ids = torch.tensor([full], device=model.device)
    labels = ids.clone()
    labels[0, :len(pre)] = -100
    nll = model(ids, labels=labels).loss.item()
    ntok = len(full) - len(pre)
    ppl = math.exp(nll)
    if not (math.isfinite(ppl) and ntok > 0):
        return None
    return ppl, nll * ntok, ntok


def save_progress():
    _atomic_json(raw_path, raw)
    stats = {}
    for cell, rows in raw.items():
        valid = [r for r in rows if r and r.get("valid")]
        if not valid:
            continue
        ppls = [r["ppl"] for r in valid]
        nll = sum(r["nll"] for r in valid)
        ntok = sum(r["ntok"] for r in valid)
        stats[cell] = dict(median=round(statistics.median(ppls), 3), mean=round(statistics.mean(ppls), 3),
                           corpus=round(math.exp(nll / ntok), 3), n=len(valid), requested=len(rows),
                           scored_tokens=ntok)
    _atomic_json(stats_path, stats)
    _atomic_json(meta_path, score_meta)


save_progress()
for cell, path in cell_files.items():
    data = json.load(open(path, encoding="utf-8"))
    prompts, completions = data["prompts"], data["completions"]
    n = len(raw[cell])
    for i in range(n):
        if raw[cell][i] is not None:
            continue
        result = score(prompts[i], completions[i])
        raw[cell][i] = ({"prompt_index": i, "valid": False} if result is None else
                        {"prompt_index": i, "valid": True, "ppl": round(result[0], 4),
                         "nll": round(result[1], 4), "ntok": result[2]})
        if (i + 1) % 10 == 0 or i + 1 == n:
            save_progress()
    valid_n = sum(bool(r and r.get("valid")) for r in raw[cell])
    print(f"{cell}: valid={valid_n}/{n}", flush=True)
save_progress()
print(f"wrote {stats_path}, {raw_path}, and {meta_path}")

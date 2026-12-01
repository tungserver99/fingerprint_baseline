# Copyright (c) 2026 Jeongyeon Hwang, Anshul Nasery, Sewoong Oh and Jungseul Ok
# Licensed under the Responsible AI SOURCE CODE License, Version 1.1
# (see LICENSE_CODE).

"""Safe, method-scoped helpers for the clean FSR runner."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from robust_fp.fsr import read_generation_jsonl, validate_shared_prompts


METHOD_CELLS = {
    "scw_kgw": ["kgw_d4"],
    "kgw_neartie": ["kgwnt_q30_d4", "kgwnt_q50_d4"],
}


def method_cells(method: str) -> list[str]:
    try:
        return list(METHOD_CELLS[method])
    except KeyError as exc:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHOD_CELLS)}") from exc


def checkpoint_path(cell: str, checkpoints_dir: Path) -> Path:
    return checkpoints_dir / f"Qwen2.5-3B-Instruct_{cell}"


def checkpoint_has_weights(path: str | Path) -> bool:
    path = Path(path)
    if not path.is_dir():
        return False
    patterns = ("model.safetensors", "pytorch_model.bin", "model-*.safetensors", "pytorch_model-*.bin")
    return any(any(path.glob(pattern)) for pattern in patterns)


def clear_incomplete_checkpoint(path: str | Path, checkpoints_dir: str | Path) -> bool:
    """Remove a failed checkpoint output, but only inside its configured root."""
    path = Path(path)
    if not (path.exists() or path.is_symlink()) or checkpoint_has_weights(path):
        return False
    root = Path(checkpoints_dir).resolve()
    if path.resolve().parent != root:
        raise ValueError(f"refusing to remove checkpoint path outside {root}: {path}")
    print(f"[cleanup] removing incomplete checkpoint output: {path}", flush=True)
    if path.is_symlink() or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)
    return True


def train_command(cell: str, checkpoints_dir: Path) -> list[str]:
    return [
        "python", "-m", "robust_fp.train", "--config", f"configs/qwen2.5-3b/{cell}.yaml",
        "--output_dir", checkpoint_path(cell, checkpoints_dir).as_posix(),
    ]


def valid_generation_prefix(prefix: str | Path, runs: int, expected_n: int,
                            expected_prompts: list[str] | None = None) -> bool:
    """True only if every cached run is complete and has unique nonempty response rows."""
    prefix = Path(prefix)
    try:
        for run in range(runs):
            rows = read_generation_jsonl(f"{prefix}_r{run}.jsonl", expected_n=expected_n)
            if expected_prompts is not None and any(
                row["prompt_id"] != index or row["prompt"] != expected_prompts[index]
                for index, row in enumerate(rows)
            ):
                return False
    except (OSError, ValueError):
        return False
    return True


def validate_generation_set(prefixes: list[str | Path], runs: int, expected_n: int,
                            expected_prompts: list[str] | None = None) -> None:
    """Validate all cached files and ordered prompts across each generation label."""
    reference = None
    for prefix in prefixes:
        for run in range(runs):
            rows = read_generation_jsonl(f"{prefix}_r{run}.jsonl", expected_n=expected_n)
            if expected_prompts is not None and any(
                row["prompt_id"] != index or row["prompt"] != expected_prompts[index]
                for index, row in enumerate(rows)
            ):
                raise ValueError(f"{prefix} run {run}: cached prompts do not match the requested prompt file")
            if reference is None:
                reference = rows
            else:
                validate_shared_prompts(reference, rows, f"{prefix} run {run}")


def preflight_generation_files(generation_dir: str | Path, cells: list[str], runs: int,
                               expected_prompts: list[str], expected_n: int = 1000
                               ) -> tuple[dict[tuple[str, int], list[dict]], dict[tuple[str, int], str]]:
    """Validate run files and prompt identity before any model or GPU allocation."""
    generation_dir = Path(generation_dir)
    rows_by_key, errors = {}, {}
    for label in ["base", *cells]:
        for run in range(runs):
            path = generation_dir / f"{label}_r{run}.jsonl"
            try:
                rows = read_generation_jsonl(path, expected_n=expected_n)
                if any(row["prompt_id"] != index or row["prompt"] != expected_prompts[index]
                       for index, row in enumerate(rows)):
                    raise ValueError("ordered prompts/IDs do not match the requested prompts file")
                rows_by_key[(label, run)] = rows
            except (OSError, ValueError) as exc:
                errors[(label, run)] = str(exc)
    return rows_by_key, errors


def read_prompt_file(path: str | Path, expected_n: int) -> list[str]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts = [item.get("prompt", item.get("text")) if isinstance(item, dict) else item for item in raw]
    if len(prompts) < expected_n:
        raise ValueError(f"{path} has {len(prompts)} prompts; exactly {expected_n} are required")
    if any(not isinstance(p, str) or not p.strip() for p in prompts[:expected_n]):
        raise ValueError(f"{path} contains an empty or non-string prompt in the first {expected_n} rows")
    if len(set(prompts[:expected_n])) != expected_n:
        raise ValueError(f"{path} contains duplicate prompts in the first {expected_n} rows")
    return prompts[:expected_n]


def model_is_cached(model_id_or_path: str) -> bool:
    """Check a local model directory or HF cache without triggering a network request."""
    path = Path(model_id_or_path)
    if path.is_dir():
        return (path / "config.json").is_file()
    try:
        from huggingface_hub import try_to_load_from_cache
        result = try_to_load_from_cache(model_id_or_path, "config.json")
        return isinstance(result, str) and Path(result).is_file()
    except Exception:
        return False


def cached_model_revision(model_id_or_path: str) -> str | None:
    """Return the immutable Hub snapshot hash when the requested model is already cached."""
    if Path(model_id_or_path).is_dir():
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
        config_path = try_to_load_from_cache(model_id_or_path, "config.json")
        if isinstance(config_path, str):
            snapshot = Path(config_path).parent
            if snapshot.parent.name == "snapshots":
                return snapshot.name
    except Exception:
        pass
    return None

# Copyright (c) 2026 Jeongyeon Hwang, Anshul Nasery, Sewoong Oh and Jungseul Ok
# Licensed under the Responsible AI SOURCE CODE License, Version 1.1
# (see LICENSE_CODE).

"""Shared arithmetic and validation for SCW-style run-level FSR evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def normal_sf(z: float) -> float:
    """Stable upper tail probability of a standard normal, including extreme positive Z."""
    return 0.5 * math.erfc(float(z) / math.sqrt(2.0))


def decision_from_counts(green: int, total: int, gamma: float, alpha: float) -> dict:
    """Return one one-sided normal-test decision; zero evidence is explicitly unscorable."""
    if not 0.0 < gamma < 1.0:
        raise ValueError("gamma must be strictly between 0 and 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    if total < 0 or green < 0 or green > total:
        raise ValueError("counts must satisfy 0 <= green <= total")
    if total == 0:
        return {"G": green, "T": total, "z": math.nan, "p_value": math.nan, "detected": None}
    z = (green - gamma * total) / math.sqrt(gamma * (1.0 - gamma) * total)
    p_value = normal_sf(z)
    return {"G": green, "T": total, "z": z, "p_value": p_value, "detected": p_value < alpha}


def fsr_summary(decisions: Iterable[bool | None]) -> dict:
    """Aggregate independent binary decisions; never threshold an average Z-score."""
    values = list(decisions)
    valid = [value for value in values if value is not None]
    detected = sum(value is True for value in valid)
    return {
        "successful_runs": detected,
        "scored_runs": len(valid),
        "attempted_runs": len(values),
        "fsr_percent": 100.0 * detected / len(valid) if valid else math.nan,
    }


def read_generation_jsonl(path: str | Path, expected_n: int = 1000) -> list[dict]:
    """Read and validate one complete generation run without dropping bad rows."""
    rows: list[dict] = []
    with open(path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: blank generation row")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            prompt = row.get("prompts", row.get("prompt"))
            completion = row.get("completions", row.get("completion"))
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{path}:{line_number}: missing prompt")
            if not isinstance(completion, str) or not completion.strip():
                raise ValueError(f"{path}:{line_number}: empty or missing completion")
            prompt_id = row.get("prompt_id", len(rows))
            if type(prompt_id) is not int or prompt_id != len(rows):
                raise ValueError(f"{path}:{line_number}: prompt_id must equal its zero-based row index")
            rows.append({"prompt": prompt, "completion": completion, "prompt_id": prompt_id})
    if len(rows) != expected_n:
        raise ValueError(f"{path}: expected exactly {expected_n} complete rows, found {len(rows)}")
    pairs = [(row["prompt"], row["completion"]) for row in rows]
    if len(set(pairs)) != len(pairs):
        raise ValueError(f"{path}: duplicate prompt/completion response rows")
    return rows


def validate_shared_prompts(reference: Sequence[Mapping], candidate: Sequence[Mapping], label: str) -> None:
    """Require identical ordered prompts/IDs across methods and generation runs."""
    if len(reference) != len(candidate):
        raise ValueError(f"{label}: row count differs ({len(candidate)} != {len(reference)})")
    for index, (expected, actual) in enumerate(zip(reference, candidate)):
        if expected["prompt"] != actual["prompt"] or expected["prompt_id"] != actual["prompt_id"]:
            raise ValueError(f"{label}: prompt order/ID differs at row {index}")


def budget_prefix(rows: Sequence[dict], budget: int) -> list[dict]:
    """Select the first N rows of one already generated run."""
    if budget <= 0 or budget > len(rows):
        raise ValueError(f"budget must be in [1, {len(rows)}], got {budget}")
    return list(rows[:budget])

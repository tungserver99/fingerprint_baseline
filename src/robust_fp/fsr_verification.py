# Copyright (c) 2026 Jeongyeon Hwang, Anshul Nasery, Sewoong Oh and Jungseul Ok
# Licensed under the Responsible AI SOURCE CODE License, Version 1.1
# (see LICENSE_CODE).

"""Token-count paths for SCW's original KGW verification and Near-Tie's own detector."""

from __future__ import annotations

from typing import Mapping

import torch


def verification_key(watermark_config: Mapping) -> str:
    """Choose the detector's evidence set from the configured teacher, never by fallback."""
    restricted = bool(
        watermark_config.get("tie_restricted")
        or watermark_config.get("entropy_restricted")
        or watermark_config.get("topk_restricted")
        or watermark_config.get("neartie_wrap")
    )
    return "elig_z" if restricted else "all_z"


def missing_verification_modes(cell: str, detector_type: str) -> list[tuple[str, str]]:
    """Modes whose run status must be represented when a generation file is absent."""
    if cell == "kgw_d4":
        return [("SCW_original", "SCW_KGW"), ("NearTie_compatible_all_tokens", detector_type)]
    return [("NearTie_eligible", detector_type), ("NearTie_all_tokens_secondary", detector_type)]


def scw_repetition_mask(input_ids: torch.Tensor, k: int) -> torch.Tensor:
    """SCW reference mask: each repeated (k+1)-gram is ignored after its first occurrence."""
    if input_ids.ndim != 1:
        raise ValueError("SCW flattened input_ids must be one-dimensional")
    if k <= 0:
        raise ValueError("k must be positive")
    mask = torch.ones_like(input_ids, dtype=torch.bool)
    tokens = input_ids.tolist()
    seen: set[tuple[int, ...]] = set()
    for i in range(len(tokens) - k):
        gram = tuple(tokens[i : i + k + 1])
        if gram in seen:
            mask[i + k] = False
        else:
            seen.add(gram)
    return mask


def scw_token_counts(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    greenlist_masks,
    k: int,
    gamma: float,
) -> dict:
    """Reproduce SCW detect() counts after compute_ours_decision's flattening step."""
    if input_ids.ndim != 1 or attention_mask.ndim != 1:
        raise ValueError("input_ids and attention_mask must be flattened one-dimensional tensors")
    if input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids and attention_mask must have matching shapes")
    if len(input_ids) <= k:
        return {"G": 0, "T": 0, "eligible_fraction": 1.0}
    # GreenList stores its table bit-packed. Accepting the object itself avoids
    # materializing its full (context, vocabulary) boolean matrix during SCW
    # evaluation; keep dense tensors supported for callers and small tests.
    packed_greenlist = not isinstance(greenlist_masks, torch.Tensor)
    device = greenlist_masks.device
    ids = input_ids.to(device)
    attention = attention_mask.to(device).bool()
    contexts = ids.unfold(0, k, 1).sum(dim=-1)[:-1]
    targets = ids[k:]
    if contexts.numel() != targets.numel():
        raise ValueError("SCW context and target token lengths are inconsistent")
    if packed_greenlist:
        context_count = greenlist_masks.k * greenlist_masks.vocab_size
        vocab_size = greenlist_masks.vocab_size
    else:
        context_count, vocab_size = greenlist_masks.shape
    if contexts.numel() and int(contexts.max()) >= context_count:
        raise ValueError("token context exceeds this green-list's hash table")
    if targets.numel() and int(targets.max()) >= vocab_size:
        raise ValueError("token ID exceeds this green-list vocabulary")
    is_green = (greenlist_masks.is_green(contexts, targets) if packed_greenlist
                else greenlist_masks[contexts, targets])
    valid = scw_repetition_mask(input_ids, k)[k:].to(device) & attention[k:]
    return {
        "G": int((is_green & valid).sum().item()),
        "T": int(valid.sum().item()),
        "eligible_fraction": 1.0,
    }

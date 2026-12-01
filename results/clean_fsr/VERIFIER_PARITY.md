# Verifier parity audit

## Reference paths inspected

- SCW `scripts/compute_decision.py::compute_ours_decision()` tokenizes all completion strings as a padded batch, samples a row permutation, selects the first `N`, flattens IDs and attention masks into one sequence, and calls the original KGW detector. The decision is `pvalue < 1e-3`.
- SCW `KGWWatermark.detect()` counts green tokens with the normal approximation, masks repeated `(k+1)`-grams using `mask_k_gram_repetition`, applies the attention mask, and returns the p-value. Its CUDA green-list masks exclude tokenizer special-token rows and columns for `simple_1`.
- SCW `WatermarkBase` uses `simple_1` additive PRF with context width 1 and hash key 15485863; it seeds the generator on the configured device before `torch.randperm`.
- SCW `scripts/eval_fingerprints.py` sets temperature .7, top-p .9, max tokens 200, repetition penalty 1.1 and min tokens 25, with no explicit top-k. The installed project's vLLM floor is 0.10, whose `SamplingParams` default is `top_k=0`, meaning no top-k filter.
- Near-Tie `GreenList` uses `simple_1`, the same hash key and context width, and a CUDA generator/device for the green-list table. Its special-token mask also clears special-token rows and columns.
- Near-Tie's `scripts/detection/generate.py` uses the same temperature/top-p/token-count/repetition settings but defaults to top-k 50.
- Near-Tie `Detector` reconstructs prompt and completion with the tokenizer's chat template, keeps a bounded prompt context for its base-model eligibility pass, scores only completion positions after the available KGW context, and exposes `all_z` or `elig_z` according to the YAML teacher. `PooledCounts` deduplicates completion-only `(k+1)`-grams across responses.

## What this implementation preserves

`SCW_original` follows the reference batch tokenize → left-pad → fixed seeded permutation → select prefix → flatten → repetition mask/attention → green count sequence. One fixed permutation is shared across nested budgets so N=100 and N=500 are prefixes of the same N=1,000 generation set. It uses direct indexed green-mask lookup instead of SCW's large temporary `(batch, time, vocabulary)` tensor; that changes memory use but not selected token flags/count semantics. It uses the local KGW green-list implementation with CUDA generation and the same `simple_1` seed parameters; it does not load or change the fingerprinted weights.

All modes calculate `Z=(G-gamma*T)/sqrt(gamma*(1-gamma)*T)` and a float64 one-sided normal survival probability, then decide per run using `p<alpha`. T=0 is explicitly unscorable. The baseline has both `SCW_original` and `NearTie_compatible_all_tokens` rows on the same generated responses. Near-Tie cells have primary `NearTie_eligible` (`elig_z`) and a separately named all-token diagnostic.

## Material differences; do not call these token scores identical

1. **Tokenization and boundaries:** SCW tokenizes each completion alone, pads the batch, then flattens it. Near-Tie rebuilds the prompt and assistant turn through the chat template and identifies the completion start. Prompt/chat special tokens therefore do not align.
2. **Deduplication scope:** SCW's repetition mask runs on the flattened padded sequence. With `simple_1` (`k=1`) it drops later repeated bigrams; it can also form contexts across response and padding boundaries. Near-Tie deduplicates completion-only n-grams globally across responses and never forms a cross-response gram.
3. **Evidence selection:** SCW KGW scores every valid detector position. Near-Tie KGW-NT scores only base-model-selected eligible positions (`elig_z`, from `tau_gap`). Its negative-control FPR is measured separately because the nominal 0.1% level need not hold for this selected-position statistic.
4. **Decision precision:** SCW computes p-values in torch float32; this evaluator uses float64 `erfc` for stable unrounded output. The decision protocol and alpha are the same, but a result exactly at the cutoff could differ by floating-point rounding.
5. **Row ordering:** SCW uses an unseeded `torch.randperm`; this runner seeds one permutation per run and reuses its nested prefixes for reproducibility.

## Parity result

The code-level audit confirms the seed formula, CUDA RNG/device requirement, gamma, k, special-token exclusion, original repetition rule, padding and flattening decisions. The evaluator records both baseline scoring paths on the same SCW/KGW generation files, which will expose G/T/Z/p-value discrepancies when run. **No GPU token-level score comparison has been run on this machine, and no score parity is claimed.** The available 16 GB GPU is below the current full green-list table footprint for Qwen's vocabulary, before loading the base model. A large-memory CUDA run is required to populate actual discrepancy values. The local `SCW_original` path is a source-faithful reproduction of the inspected decision logic, not a binary import of the external SCW repository.

## Sources

- SCW reference: [compute_decision.py](https://github.com/eth-sri/robust-llm-fingerprints/blob/main/scripts/compute_decision.py), [kgw_watermark.py](https://github.com/eth-sri/robust-llm-fingerprints/blob/main/src/robust_fp/watermarks/kgw/kgw_watermark.py), [watermark_processor.py](https://github.com/eth-sri/robust-llm-fingerprints/blob/main/src/robust_fp/watermarks/kgw/watermark_processor.py).
- Generation settings: [SCW eval_fingerprints.py](https://github.com/eth-sri/robust-llm-fingerprints/blob/main/scripts/eval_fingerprints.py); vLLM 0.10 [`SamplingParams`](https://docs.vllm.ai/en/v0.10.0/api/vllm/sampling_params.html) documents top-k 0 as disabled.
- Near-Tie source: `src/robust_fp/detection.py`, `src/robust_fp/watermarks/greenlist.py`, and `src/robust_fp/watermarks/selectors.py` at source commit `62ac37d87959620e541ac3f756a25f2abe2c26ac`.

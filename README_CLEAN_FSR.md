# Clean SCW vs. Near-Tie FSR

This clean-only workflow compares the supplied Qwen2.5-3B fingerprints with five independent generations. Its primary statistic is model-level Fingerprint Success Rate (FSR): for each independent generation run and query budget, make one one-sided normal-test decision (`p_value < 0.001`), then report the fraction of detected runs. Mean Z is secondary. The base model's detection rate is an observed negative-control FPR, not a fingerprint FSR.

## Environment and hardware

Use Linux/Ubuntu, Python 3.10+, the CUDA build of PyTorch, and one CUDA-capable GPU. From the repository root:

```bash
pip install -r requirements.txt
pip install -e .
```

The green-list uses an exact bit-packed CUDA table, about 2.9 GiB for a 152k-token vocabulary instead of a 21.5 GiB boolean table. Training still keeps frozen-teacher and trainable-student Qwen models resident, along with activations; a 16 GB GPU is insufficient for the configured full reproduction. The Qwen2.5-32B-Instruct PPL oracle also needs substantially more than 16 GB in BF16; utility scoring is opt-in and disabled in both launchers.

## Train and evaluate

Each method has its own directory and one shell launcher. The launcher contains only a relative Python command; it does not set up an environment or choose a Python executable.

```bash
cd methods/scw_kgw && bash run_clean.sh
cd ../kgw_neartie && bash run_clean.sh
```

Each command trains only its missing checkpoint(s), reuses complete checkpoints and validated generation files, generates 1,000 prompts for the base and that method, then scores N=100, 500, and 1,000. Results are isolated under `results/scw_kgw/clean_fsr/` and `results/kgw_neartie/clean_fsr/`. When upgrading from the former shared output folder, valid generations are copied into the matching method folder and reused. An incomplete checkpoint directory left by a failed training attempt is removed automatically before retrying that cell. The launchers opt in to downloading the configured Qwen2.5-3B base model when it is not cached. The Qwen model family is fixed by the supplied training configs; changing the base model requires matching configs and checkpoints. Training commands, if needed, are:

```bash
python -m robust_fp.train --config configs/qwen2.5-3b/kgw_d4.yaml --output_dir models/Qwen2.5-3B-Instruct_kgw_d4
python -m robust_fp.train --config configs/qwen2.5-3b/kgwnt_q30_d4.yaml --output_dir models/Qwen2.5-3B-Instruct_kgwnt_q30_d4
python -m robust_fp.train --config configs/qwen2.5-3b/kgwnt_q50_d4.yaml --output_dir models/Qwen2.5-3B-Instruct_kgwnt_q50_d4
```

The YAML training settings and watermark keys are unchanged. Generation uses the same settings for the base and each checkpoint: temperature 0.7, top-p 0.9, top-k 0 (disabled), 200 maximum new tokens, 25 minimum new tokens, and repetition penalty 1.1. The SCW generation script does not set top-k; the project's vLLM 0.10+ dependency defaults to `top_k=0`. Near-Tie's existing generator defaults to 50, so this runner explicitly sets 0 to match SCW. vLLM documents top-k 0 as considering all tokens, so it disables that filter ([vLLM 0.10 SamplingParams](https://docs.vllm.ai/en/v0.10.0/api/vllm/sampling_params.html)). Generation does not add an inference-time watermark.

For a later 20-run analysis, change `--runs 5` to `--runs 20` in the method launcher. All budgets are nested prefixes of each run's 1,000 responses after one fixed seeded row permutation; the estimates at 100/500/1,000 are therefore dependent, not three independent samples.

The Python orchestrator also supports:

```bash
python scripts/experiments/run_clean_fsr.py --method scw_kgw --generate-only --skip-utility
python scripts/experiments/run_clean_fsr.py --method scw_kgw --score-only --skip-utility
python scripts/experiments/run_clean_fsr.py --method kgw_neartie --runs 20 --train-missing --skip-utility
```

`--score-only` requires all generation runs to already exist. Every cached run must contain exactly 1,000 nonempty, unique prompt/response rows in the same prompt order. Partial or invalid files are regenerated as one complete run set; no lower-N fallback is used. The evaluator also writes explicit `missing_generation` or `unscorable_T0` statuses rather than calling them detections.

## Optional perplexity ratio

The runner uses the repository's utility generator on the shared `data/writingprompts_fr_500.json` corpus with identical settings for the base and all cells, then the existing `score_ppl.py` Qwen2.5-32B-Instruct oracle. Run it only when the oracle is available and memory permits:

```bash
python scripts/experiments/run_clean_fsr.py --method scw_kgw --score-only --utility --allow-model-download
python scripts/experiments/run_clean_fsr.py --method kgw_neartie --score-only --utility --allow-model-download
```

This writes corpus PPL ratios against the same base-model generations to `results/<method>/clean_fsr/ppl_ratio.csv`. Without the oracle, leave utility disabled; no scores are estimated or fabricated.

## Outputs

- `results/scw_kgw/clean_fsr/` and `results/kgw_neartie/clean_fsr/`: separate output trees for each method.
- Each method's `generations/`: one JSONL per model and run.
- Each method's `fsr_per_run.csv`: raw G, T, Z, p-value and binary decision per run/budget, plus provenance and elapsed scoring time.
- Each method's `fsr_summary.csv`: successful/scored/attempted runs, FSR, mean/std Z, and observed base false positives.
- Each method's `run_metadata.json`: model family, tokenizer revision, source commit, CUDA/device, key scheme, alpha, budgets, and generation settings.
- `results/clean_fsr/VERIFIER_PARITY.md`: shared verifier semantics and parity status.
- `results/clean_fsr/VERIFIER_PARITY.md`: verifier semantics and parity status.

With five runs, one decision changes FSR by 20 percentage points. This is a coarse estimate and the base row has very low power to validate a nominal 0.1% false-positive rate.

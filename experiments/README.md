# Experiments & Reproduction Guide

This directory contains all training, ablation, baseline, evaluation, and intervention scripts in a flat layout (preserving sibling imports, relative `results/` / `data_cache/` paths, and source-hashing checks) alongside all 31 machine-readable JSON result files reported in the paper.

## Quick Table Reproduction

From the repository root (no GPU required):

```bash
python experiments/reproduce_tables.py
```

This generates `experiments/results/tables.md` and `experiments/results/tables.tex` directly from the archived JSON outputs.

## Running Training & Evaluation Scripts

Run all experiment scripts from inside `experiments/` so relative paths (`results/`, `data_cache/`, `third_party/`) and source-hashing checks resolve cleanly without extra `PYTHONPATH` configuration:

```bash
cd experiments
export TRITON_DEFAULT_FP_FUSION=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
```

> **Hardware guard note:** Several runners enforce single-GPU isolation and check for our original workstation GPUs (RTX 4080 SUPER on `gpu1`, RTX 4070 Ti SUPER on `gpu0`). On other CUDA GPUs, pass `--allow-any-gpu` where supported (`run_suite.py`, `mamba2_baseline.py`, `v3_ablations.py`, `v2a_ablations.py`, `diagnostics.py`, `run_factorial_2x2.py`).

### 1. Cache Datasets (`FineWeb-Edu`, `WikiText-103`, `LAMBADA`, Zero-Shot)

```bash
python data_prep.py
python run_scaling_1b.py --prep-1b-cache
python exp4_long_context_eval.py --prep-heldout
```

### 2. Main Scaling Suites (125M / 87.4M non-embedding)

```bash
# 300M tokens (seed 42; torch.compile enabled by default on run_v3_probe.py)
CUDA_VISIBLE_DEVICES=1 python run_v3_probe.py --suite1
CUDA_VISIBLE_DEVICES=1 python run_suite.py --worker gpu1 --suites 1 --suite1-tokens 300000000 --compile
CUDA_VISIBLE_DEVICES=1 python mamba2_baseline.py --verify --suite1 --suite6 --gpu gpu1 --compile

# Multi-seed (seeds 123, 456)
CUDA_VISIBLE_DEVICES=0 python run_suite1_multiseed.py --models grn_v3 transformer gdn2 --seeds 123 456 --gpu gpu0

# 1B tokens (seed 42)
CUDA_VISIBLE_DEVICES=1 python run_scaling_1b.py --models grn_v3 transformer gdn2 --gpu gpu1 --compile
```

### 3. Official NVIDIA `GatedDeltaNet-2` Baseline

To run the unmodified official `NVlabs/GatedDeltaNet-2` implementation (pinned commit `de8476de0fecae08fc16f0bf3154900244c61c73`), clone it into `experiments/third_party/NVlabs_GatedDeltaNet2` (excluded under NVIDIA Source Code Licence-NC) in an environment with `torch==2.9.0+cu128`, `triton==3.5.0`, and `flash-linear-attention==0.6.1`:

```bash
git clone https://github.com/NVlabs/GatedDeltaNet-2 third_party/NVlabs_GatedDeltaNet2
git -C third_party/NVlabs_GatedDeltaNet2 checkout de8476de0fecae08fc16f0bf3154900244c61c73

CUDA_VISIBLE_DEVICES=0 python run_gdn2_official.py --suite verify --gpu gpu0
CUDA_VISIBLE_DEVICES=1 python run_gdn2_official.py --suite suite1_300m --seeds 42 --gpu gpu1 --compile
CUDA_VISIBLE_DEVICES=0 python run_gdn2_official.py --suite suite1_300m --seeds 123 456 --gpu gpu0 --compile
CUDA_VISIBLE_DEVICES=1 python run_gdn2_official.py --suite scaling_1b --gpu gpu1 --compile
CUDA_VISIBLE_DEVICES=1 python run_gdn2_official.py --suite exp4 --exp4-tags gdn2_official_300m_s42 gdn2_official_1b_s42 --gpu gpu1
```

**Documented adaptations from upstream `NVlabs/GatedDeltaNet-2`:**
- Only backbone dimensions (`d_model=768, H=12, L=12, head_dim=64`) and SwiGLU FFN width (`d_ff=1536`, giving `87,443,088` non-embedding parameters = `-0.021%` vs GRN's `87,461,112`) are adapted for our shared `RelayLM` backbone; all official mixer projections, `A_log`/`dt_bias` (`_no_weight_decay=True`), `ShortConvolution`, `FusedRMSNormSwishGate(eps=1e-5)`, `xavier_uniform_(gain=2**-2.5)` initialisation, and `beta_guard=True` Triton kernels are preserved verbatim without additional stabilisation constraints.
- Under AdamW (`wd=0.1`), `{q,k,v}_conv1d.weight` (`0.127%` of non-embedding parameters) receive `wd=0.1` matching upstream NVlabs `pretrain.py` and FLA's `_no_weight_decay` contract, whereas GRN's `qkv_conv_weight` receives `wd=0.0`.
- Earlier factorised low-rank GDN-2 runs (without NVIDIA's `beta_guard`) are preserved separately in `results/suite1.json`, `results/suite1_multiseed.json`, `results/scaling_1b.json`, and `results/exp4_long_context_eval.json`.

### 4. Ablations, Interventions & Triton Microbenchmarks

```bash
# Triton v2 throughput & VRAM benchmark (512-65K vs compiled SDPA Transformer)
CUDA_VISIBLE_DEVICES=1 python triton_grn_v2.py --verify --bench --gpu gpu1

# Component ablations, high-Chinchilla scaling, 3-seed stability, and sweeps
CUDA_VISIBLE_DEVICES=0 python v3_ablations.py --tasks suite3_full suite5 --variant grn_v3 --gpu gpu0 --compile
CUDA_VISIBLE_DEVICES=1 python v3_ablations.py --tasks suite4 --variant grn_v3 --gpu gpu1 --compile
CUDA_VISIBLE_DEVICES=0 python v3_extras.py --ratio-sweep --lr-sweep --gpu gpu0 --compile
CUDA_VISIBLE_DEVICES=1 python v3_extras.py --diagnostics --suite6 --gpu gpu1

# Experiment 1: Readout-matched All-Relay vs Dual-Lag (125M, 3 paired seeds)
CUDA_VISIBLE_DEVICES=1 python exp1_matched_all_relay.py --seeds 42 456 --gpu gpu1
CUDA_VISIBLE_DEVICES=0 python exp1_matched_all_relay.py --seeds 123 --gpu gpu0

# Experiment 2: Full 3x2 factorial ablation (all 6 cells A-F regenerated independently on any CUDA GPU)
CUDA_VISIBLE_DEVICES=0 python run_factorial_2x2.py --standalone --allow-any-gpu

# (Or verify paired provenance and regenerate only new cells E & F on the original GPU against archived A-D)
CUDA_VISIBLE_DEVICES=0 python run_factorial_2x2.py --variants factorial_e_lag1_qonly factorial_f_lag1_halfblend --gpu gpu0

# Experiments 3 & 4: Causal bank interventions and identical-suffix / spaced retrieval
CUDA_VISIBLE_DEVICES=1 python exp3_bank_interventions.py --gpu gpu1
CUDA_VISIBLE_DEVICES=1 python exp4_long_context_eval.py --gpu gpu1
```

## Archived JSON Results (`experiments/results/`)

| File(s) | Scope |
|---|---|
| `grn_v3_probe.json`, `suite1.json`, `mamba2_suite1.json`, `gdn2_official_suite1.json`, `suite1_multiseed.json` | 125M language modelling at 300M tokens (seed 42 and 3-seed runs) |
| `scaling_1b.json`, `gdn2_official_scaling1b.json` | 125M 1B-token scaling trajectories and evaluations |
| `suite2.json`, `suite2_triton.json`, `suite2_triton_v2.json` | Throughput, VRAM, and $O(1)$ decode microbenchmarks (512–65K) |
| `exp1_matched_all_relay.json` | Readout-matched All-Relay vs Dual-Lag ($n=3$ paired seeds) |
| `factorial_2x2.json`, `exp2_factorial_3x2.json` | Write alignment × readout factorial ablations (2×2 and 3×2) |
| `exp3_bank_interventions.json` | Causal Relay/Semantic bank zeroing and activation-energy-matched controls |
| `exp4_long_context_eval.json`, `gdn2_official_exp4.json` | Identical-suffix long-context perplexity and distance-controlled spaced retrieval |
| `diagnostics_suite1.json`, `diagnostics_v3_mamba2.json` | Mechanistic diagnostics and decay spectra |
| `v3_suite3.json`, `suite3.json`, `v3_suite4.json`, `suite4.json`, `v3_suite5.json`, `suite5.json`, `v3_suite6.json`, `suite6.json`, `mamba2_suite6.json` | Component ablations, high-Chinchilla scaling, 3-seed stability, and synthetic associative recall |
| `v3_ratio_sweep.json`, `lr_sensitivity.json`, `probe_qvx_gate.json`, `grn_v2a_validation.json` | Bank ratio sweep, learning-rate sensitivity, auxiliary gate probe, and GRN-v2a validation |

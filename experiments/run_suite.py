"""Resumable experimental runner for Gated RelayNet Suites 1-6.

Addresses ALL Audit Pass 1 findings:
  - C01: Uses chunked LM-head cross-entropy in `evals.py` (32K Transformer fits in <2.5 GB VRAM).
  - C02: Suite 4 uses `micro_bs=16, grad_accum=8` (<5 GB VRAM, never 32K-token vocab OOM).
  - H03: Anti-Cheese Multi-Token Key (4x4) uses exact 2x2x2x2 Cartesian product (16 keys, last-token ceiling 12.5%,
         3-token-suffix ceiling 50%), reporting token acc, first-value-token acc, and exact-4-token acc.
  - H04: Suite 2 runs EVERY benchmark config in an isolated fresh subprocess (zero OOM memory contamination).
  - H05: Transformer decode uses preallocated zero-copy `StaticAttnState` KV cache.
  - H06: Immutable experiment manifest hash (source hashes + cache manifest + config + GPU) validated on resume.
  - H07: Strict GPU worker isolation: verifies CUDA_DEVICE_ORDER=PCI_BUS_ID, 1 visible GPU, and expected GPU model.
  - M03: Reports logical state bytes, deduplicated backing storage bytes, and peak VRAM in Suite 2.
  - M04: Genuine atomic mid-training recovery checkpoint (removed cleanly on completion to preserve disk hygiene).
  - M05: `--dry-run` respected across ALL suites 1-6 with separate `*_dryrun.json` outputs.
  - M06: Strict finiteness checks on loss & gradients (`error_if_nonfinite=True`) and `allow_nan=False` JSON.
  - L05: Guarded compilation warmup before setting `compiled_ok=True`, with deterministic rollback to eager on error.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint as grad_checkpoint

from data_prep import verify_cache_manifest
from evals import (
    eval_copy_probe,
    eval_lambada,
    eval_length_extrapolation,
    eval_val_and_bigram,
    eval_wikitext103,
    eval_zeroshot_benchmarks,
)
from mixers import RelayLM, StaticAttnState, build_lm


CACHE_DIR = Path("data_cache")
RESULTS_DIR = Path("results")
CKPT_DIR = RESULTS_DIR / "checkpoints"
RESUME_DIR = RESULTS_DIR / ".resume_tmp"
VOCAB_SIZE = 50257


# =============================================================================
# Utilities: GPU isolation, manifest hashing, atomic JSON, optimizer, data
# =============================================================================

def resolve_expected_worker(worker: str, suites: list[int] | None) -> str:
    """Resolve required GPU role from explicit worker or suite list, rejecting cross-GPU mixes (M2-03)."""
    if worker in ("gpu1", "gpu0"):
        return worker
    if not suites:
        return "none"
    s_set = set(suites)
    has_g1 = bool(s_set & {1, 2})
    has_g0 = bool(s_set & {3, 4, 5, 6})
    if has_g1 and has_g0:
        raise RuntimeError(f"Cannot mix GPU 1 suites ({s_set & {1,2}}) and GPU 0 suites ({s_set & {3,4,5,6}}) in one process.")
    if has_g1:
        return "gpu1"
    if has_g0:
        return "gpu0"
    return "none"


def setup_and_verify_gpu(expected_worker: str, allow_any_gpu: bool = False) -> torch.device:
    """Enforce GPU isolation, exact hardware match, and >=15 GB VRAM before training (H07, M2-03)."""
    if not torch.cuda.is_available():
        if expected_worker in ("gpu1", "gpu0") and not allow_any_gpu:
            raise RuntimeError(f"Expected CUDA GPU for {expected_worker}")
        return torch.device("cpu")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if expected_worker in ("gpu1", "gpu0") and not allow_any_gpu:
        order = os.environ.get("CUDA_DEVICE_ORDER", "")
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        dev_count = torch.cuda.device_count()
        dev_name = torch.cuda.get_device_name(0)
        vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024**2)

        if order != "PCI_BUS_ID":
            raise RuntimeError(f"GPU isolation error: CUDA_DEVICE_ORDER must be 'PCI_BUS_ID' (got {order!r}).")
        if dev_count != 1:
            raise RuntimeError(f"GPU isolation error: expected 1 visible GPU via CUDA_VISIBLE_DEVICES, got {dev_count} ({vis!r}).")
        if vram_mb < 15000.0:
            raise RuntimeError(f"GPU VRAM too small for 16 GB target: {vram_mb:.0f} MB on {dev_name!r}")
        if expected_worker == "gpu1" and "4080" not in dev_name:
            raise RuntimeError(f"gpu1 (Suites 1-2) expected RTX 4080 / 4080 SUPER, got {dev_name!r} (CVD={vis!r})")
        if expected_worker == "gpu0" and "4070 Ti" not in dev_name:
            raise RuntimeError(f"gpu0 (Suites 3-6) expected RTX 4070 Ti SUPER, got {dev_name!r} (CVD={vis!r})")

    return torch.device("cuda")


def compute_source_hash() -> str:
    h = hashlib.sha256()
    for fname in ("gated_relaynet.py", "mixers.py", "evals.py", "run_suite.py"):
        p = Path(fname)
        if p.exists():
            h.update(fname.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def compute_run_manifest(config: dict[str, Any], cache_hash: str, device: torch.device) -> tuple[str, dict[str, Any]]:
    manifest = {
        "source_hash": compute_source_hash(),
        "cache_hash": cache_hash,
        "gpu": gpu_info_dict(device),
        "config": config,
    }
    mhash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return mhash, manifest


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def gpu_info_dict(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"device": "cpu"}
    return {
        "device_name": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER", "unset"),
        "total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1),
        "torch_version": torch.__version__,
    }


def can_skip_completed(runs: dict[str, Any], key: str, expected_manifest_hash: str) -> bool:
    """Validate manifest hash before skipping a completed run (H06)."""
    if key not in runs:
        return False
    entry = runs[key]
    if entry.get("status") != "done":
        return False
    prev_hash = entry.get("manifest_hash")
    if prev_hash != expected_manifest_hash:
        raise RuntimeError(
            f"Incompatible resume detected for {key}: existing manifest_hash={prev_hash!r} "
            f"!= requested {expected_manifest_hash!r}. Move old results or run with matching config."
        )
    return True


def make_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.1) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name or "conv_weight" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    fused = torch.cuda.is_available()
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=fused)


def get_cosine_lr(step: int, total_steps: int, lr_max: float, warmup_frac: float = 0.05, min_ratio: float = 0.1) -> float:
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    if step < warmup_steps:
        return lr_max * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_max * (min_ratio + (1.0 - min_ratio) * cosine)


def load_cached_tokens(cache_dir: Path) -> tuple[np.memmap, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    train_mm = np.memmap(cache_dir / "fineweb_train.bin", dtype=np.uint16, mode="r")
    val_arr = np.fromfile(cache_dir / "fineweb_val.bin", dtype=np.uint16)
    wiki_arr = np.fromfile(cache_dir / "wikitext103_test.bin", dtype=np.uint16)
    lambada_items = json.loads((cache_dir / "lambada_512.json").read_text(encoding="utf-8"))
    return train_mm, val_arr, wiki_arr, lambada_items


class TokenBatchIterator:
    """Deterministic, non-overlapping, zero-off-by-one window sampler over uint16 memmap."""

    def __init__(self, tokens: np.memmap, seq_len: int, seed: int) -> None:
        self.tokens = tokens
        self.seq_len = seq_len
        self.n_windows = (len(tokens) - 1) // seq_len
        if self.n_windows <= 0:
            raise ValueError(f"Train memmap too small: len={len(tokens)}, seq_len={seq_len}")
        rng = np.random.default_rng(seed)
        self.perm = rng.permutation(self.n_windows)
        self.cursor = 0

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx_list = [int(self.perm[(self.cursor + i) % self.n_windows]) for i in range(batch_size)]
        self.cursor += batch_size
        L = self.seq_len
        buf = np.empty((batch_size, L + 1), dtype=np.int64)
        for bi, w in enumerate(idx_list):
            off = w * L
            buf[bi] = self.tokens[off : off + L + 1]
        return torch.from_numpy(buf[:, :-1]), torch.from_numpy(buf[:, 1:])


def _save_resume_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _fmt_opt(val: float | None, fmt: str = ".3f") -> str:
    """Safe formatter for nullable metrics like bigram_ind_loss (L3-01)."""
    if val is None:
        return "None"
    return format(val, fmt)


def _run_compile_warmup_once(raw_model: RelayLM, micro_bs: int, seq_len: int, device: torch.device) -> None:
    """Isolated scope so warmup tensors are released immediately on exception (M2-10)."""
    raw_model.compile_blocks()
    raw_model.train()
    dummy_x = torch.zeros((micro_bs, seq_len), dtype=torch.long, device=device)
    dummy_y = torch.zeros((micro_bs, seq_len), dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits = raw_model(dummy_x)
        loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), dummy_y.reshape(-1))
    loss.backward()
    raw_model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)


def _warmup_compile_or_fallback(
    raw_model: RelayLM, micro_bs: int, seq_len: int, device: torch.device, mixer_name: str
) -> bool:
    """Safely trigger compilation; release exception traceback BEFORE cleanup and rollback (M2-10, M3-05)."""
    saved_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    err_msg: str | None = None
    try:
        _run_compile_warmup_once(raw_model, micro_bs, seq_len, device)
    except Exception as e:
        err_msg = str(e)

    if err_msg is None:
        raw_model.load_state_dict(saved_state)
        return True

    # Outside `except` block so no live exception frame/traceback pins GPU tensors (M3-05)
    print(f"  [warn] torch.compile warmup failed for {mixer_name}: {err_msg}; rolling back to eager.", flush=True)
    raw_model.clear_compiled_blocks()
    raw_model.zero_grad(set_to_none=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    raw_model.load_state_dict(saved_state)
    return False


def train_lm_run(
    mixer_name: str,
    d_model: int,
    n_heads: int,
    n_layers: int,
    seq_len: int,
    total_tokens: int,
    batch_tokens: int,
    micro_bs: int,
    lr_max: float,
    seed: int,
    train_mm: np.memmap,
    device: torch.device,
    manifest_hash: str,
    grad_checkpointing: bool = False,
    use_compile: bool = False,
    dry_run_steps: int | None = None,
    checkpoint_callback: Any = None,
    checkpoint_every_steps: int | None = None,
    resume_file: Path | None = None,
    resume_save_every: int = 500,
    log_every: int = 100,
    tag: str = "",
) -> tuple[RelayLM, dict[str, Any]]:
    """Train a parameter-matched RelayLM with strict finiteness checks and atomic mid-run recovery (M04, M06)."""
    seed_everything(seed)
    assert batch_tokens % (micro_bs * seq_len) == 0, (
        f"batch_tokens={batch_tokens} must be divisible by micro_bs*seq_len={micro_bs * seq_len}"
    )
    grad_accum = batch_tokens // (micro_bs * seq_len)
    total_steps = math.ceil(total_tokens / batch_tokens)
    actual_steps = min(total_steps, dry_run_steps) if dry_run_steps is not None else total_steps
    exact_tokens = actual_steps * batch_tokens

    raw_model = build_lm(
        mixer_name=mixer_name,
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        grad_checkpointing=grad_checkpointing,
    ).to(device)
    total_params, non_emb_params = raw_model.count_params()
    d_ff = raw_model.d_ff

    compiled_ok = False
    if use_compile and device.type == "cuda":
        compiled_ok = _warmup_compile_or_fallback(raw_model, micro_bs, seq_len, device, mixer_name)

    optimizer = make_optimizer(raw_model, lr=lr_max, weight_decay=0.1)
    loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=seed)

    start_step = 0
    trajectory: list[dict[str, Any]] = []
    elapsed_prior = 0.0
    prior_peak_vram_mb = 0.0
    prior_steady_tokens = 0
    prior_steady_time_s = 0.0
    final_train_loss = float("nan")

    # Genuine interrupted-training recovery on CPU with cumulative steady-state counters (M04, M2-04, M2-05, M3-04)
    if resume_file is not None and resume_file.exists():
        ck = torch.load(resume_file, map_location="cpu", weights_only=False)
        if ck.get("manifest_hash") == manifest_hash and ck.get("step", 0) <= actual_steps:
            raw_model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            loader.cursor = int(ck["cursor"])
            start_step = int(ck["step"])
            trajectory = list(ck.get("trajectory", []))
            elapsed_prior = float(ck.get("elapsed_s", 0.0))
            prior_peak_vram_mb = float(ck.get("peak_vram_mb", 0.0))
            prior_steady_tokens = int(ck.get("steady_tokens", 0))
            prior_steady_time_s = float(ck.get("steady_time_s", 0.0))
            final_train_loss = float(ck.get("final_train_loss", float("nan")))
            print(f"[{tag}] RESUMED {mixer_name} from step {start_step}/{actual_steps}", flush=True)
        else:
            print(f"[{tag}] Ignoring stale resume file {resume_file} (manifest mismatch)", flush=True)
        del ck
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.time()
    t_after_warmup: float | None = None
    warmup_measure_step = start_step + min(5, max(1, (actual_steps - start_step) // 10))
    running_loss = 0.0
    running_count = 0

    print(
        f"[{tag}] START {mixer_name} | d={d_model} H={n_heads} L={n_layers} d_ff={d_ff} "
        f"| non_emb={non_emb_params/1e6:.3f}M total={total_params/1e6:.2f}M "
        f"| steps={start_step}->{actual_steps} ({exact_tokens/1e6:.2f}M tok) micro_bs={micro_bs} accum={grad_accum} "
        f"ckpt={grad_checkpointing} compile={compiled_ok} seed={seed}",
        flush=True,
    )

    raw_model.train()
    for step in range(start_step, actual_steps):
        lr = get_cosine_lr(step, total_steps, lr_max)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x, y = loader.next_batch(micro_bs)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = raw_model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), y.reshape(-1))
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"[{tag} {mixer_name}] Non-finite loss {loss_val} at step {step + 1}")
            (loss / grad_accum).backward()
            step_loss += loss_val / grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0, error_if_nonfinite=True).item())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"[{tag} {mixer_name}] Non-finite grad norm {grad_norm} at step {step + 1}")
        optimizer.step()

        running_loss += step_loss
        running_count += 1
        final_train_loss = step_loss

        if step == warmup_measure_step - 1:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_after_warmup = time.time()

        if (step + 1) % log_every == 0 or (step + 1) == actual_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.time() - t0
            tok_this_sess = (step + 1 - start_step) * batch_tokens
            tok_seen = (step + 1) * batch_tokens
            tok_s = tok_this_sess / max(1e-6, elapsed)
            avg_l = running_loss / max(1, running_count)
            running_loss = 0.0
            running_count = 0
            print(
                f"  [{tag} {mixer_name}] step {step+1}/{actual_steps} ({tok_seen/1e6:.2f}M tok) "
                f"| loss={avg_l:.4f} | lr={lr:.2e} | gnorm={grad_norm:.2f} | {tok_s/1e3:.1f}k tok/s",
                flush=True,
            )

        if (
            checkpoint_callback is not None
            and checkpoint_every_steps is not None
            and ((step + 1) % checkpoint_every_steps == 0 or (step + 1) == actual_steps)
        ):
            tok_seen = (step + 1) * batch_tokens
            ckpt_metrics = checkpoint_callback(raw_model, step + 1, tok_seen)
            trajectory.append(ckpt_metrics)
            raw_model.train()

        if resume_file is not None and ((step + 1) % resume_save_every == 0 or (step + 1) == actual_steps):
            cur_peak = (
                round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
            )
            sess_st_tok = (
                (step + 1 - warmup_measure_step) * batch_tokens
                if (t_after_warmup is not None and (step + 1) > warmup_measure_step)
                else 0
            )
            sess_st_time = (
                max(0.0, time.time() - t_after_warmup)
                if (t_after_warmup is not None and (step + 1) > warmup_measure_step)
                else 0.0
            )
            _save_resume_state(
                resume_file,
                {
                    "manifest_hash": manifest_hash,
                    "step": step + 1,
                    "cursor": loader.cursor,
                    "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "trajectory": trajectory,
                    "elapsed_s": elapsed_prior + (time.time() - t0),
                    "peak_vram_mb": max(prior_peak_vram_mb, cur_peak),
                    "steady_tokens": prior_steady_tokens + sess_st_tok,
                    "steady_time_s": prior_steady_time_s + sess_st_time,
                    "final_train_loss": final_train_loss,
                },
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_time = elapsed_prior + (time.time() - t0)
    session_peak_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    )
    peak_vram_mb = max(prior_peak_vram_mb, session_peak_mb) if start_step < actual_steps else prior_peak_vram_mb

    sess_steady_tokens = (
        (actual_steps - warmup_measure_step) * batch_tokens
        if (t_after_warmup is not None and actual_steps > warmup_measure_step)
        else 0
    )
    sess_steady_time = (
        max(0.0, time.time() - t_after_warmup)
        if (t_after_warmup is not None and actual_steps > warmup_measure_step)
        else 0.0
    )
    cum_steady_tokens = prior_steady_tokens + sess_steady_tokens
    cum_steady_time = prior_steady_time_s + sess_steady_time
    if cum_steady_tokens > 0 and cum_steady_time > 0.0:
        steady_tok_s = cum_steady_tokens / cum_steady_time
    else:
        steady_tok_s = exact_tokens / max(1e-6, total_time)

    stats = {
        "mixer": mixer_name,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "d_ff": d_ff,
        "seq_len": seq_len,
        "total_params": total_params,
        "non_emb_params": non_emb_params,
        "batch_tokens": batch_tokens,
        "micro_bs": micro_bs,
        "grad_accum": grad_accum,
        "grad_checkpointing": grad_checkpointing,
        "compiled": compiled_ok,
        "lr_max": lr_max,
        "seed": seed,
        "steps_run": actual_steps,
        "planned_steps": total_steps,
        "tokens_trained": exact_tokens,
        "final_train_loss": final_train_loss,
        "wall_time_s": round(total_time, 2),
        "avg_tok_s": round(exact_tokens / max(1e-6, total_time), 1),
        "steady_tok_s": round(steady_tok_s, 1),
        "peak_vram_mb": peak_vram_mb,
    }
    if trajectory:
        stats["trajectory"] = trajectory

    del optimizer
    raw_model.clear_compiled_blocks()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return raw_model, stats


# =============================================================================
# Suite 1: Headline Scaling (GPU 1, RTX 4080 SUPER)
# =============================================================================

def run_suite1(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    out_path = RESULTS_DIR / ("suite1_dryrun.json" if args.dry_run else "suite1.json")
    data = load_json(out_path)
    data.setdefault("meta", {"suite": 1, "gpu": gpu_info_dict(device), "dry_run": args.dry_run, "cache_hash": cache_hash})
    runs = data.setdefault("runs", {})

    train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
    models = ["grn", "gdn2", "falcon1", "transformer"]
    total_tokens = args.suite1_tokens
    batch_tokens = 65_536
    seq_len = 1024
    dry_steps = 50 if args.dry_run else None

    for mixer in models:
        # H3-01 FIX: GDN-2 uses block grad_checkpointing=True so it stays <7 GB VRAM even under uncompiled eager fallback!
        # GRN, Falcon-1, Transformer stay ckpt=False (~8.4 GB VRAM, 41-65k tok/s on 4080 SUPER).
        use_grad_ckpt = mixer == "gdn2"
        micro_bs = 4
        cfg = {
            "suite": 1, "mixer": mixer, "d_model": 768, "n_heads": 12, "n_layers": 12,
            "seq_len": seq_len, "total_tokens": total_tokens, "batch_tokens": batch_tokens,
            "lr_max": 6e-4, "seed": 42, "dry_run": args.dry_run, "compile": args.compile,
        }
        mhash, manifest = compute_run_manifest(cfg, cache_hash, device)
        if can_skip_completed(runs, mixer, mhash):
            print(f"[Suite 1] Skipping already-completed {mixer} (manifest={mhash})")
            continue

        resume_file = None if args.dry_run else (RESUME_DIR / f"suite1_{mixer}.pt")
        model, train_stats = train_lm_run(
            mixer_name=mixer,
            d_model=768,
            n_heads=12,
            n_layers=12,
            seq_len=seq_len,
            total_tokens=total_tokens,
            batch_tokens=batch_tokens,
            micro_bs=micro_bs,
            lr_max=6e-4,
            seed=42,
            train_mm=train_mm,
            device=device,
            manifest_hash=mhash,
            grad_checkpointing=use_grad_ckpt,
            use_compile=args.compile,
            dry_run_steps=dry_steps,
            resume_file=resume_file,
            resume_save_every=1000,
            log_every=25 if args.dry_run else 200,
            tag="Suite1",
        )

        # Save final model weights only (no optimizer state) for non-dry-run Suite 1
        ckpt_path = None
        if not args.dry_run:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            ckpt_file = CKPT_DIR / f"suite1_{mixer}.pt"
            tmp_ck = ckpt_file.with_suffix(".pt.tmp")
            torch.save(
                {
                    "manifest_hash": mhash,
                    "mixer": mixer,
                    "d_model": 768,
                    "n_heads": 12,
                    "n_layers": 12,
                    "d_ff": model.d_ff,
                    "vocab_size": VOCAB_SIZE,
                    "state_dict": model.state_dict(),
                },
                tmp_ck,
            )
            os.replace(tmp_ck, ckpt_file)
            ckpt_path = str(ckpt_file)

        print(f"  [Suite 1 {mixer}] Running full evaluations (including 32K extrapolation)...", flush=True)
        eval_t0 = time.time()
        val_res = eval_val_and_bigram(model, val_arr, seq_len=seq_len, batch_size=8, device=device)
        copy_res = eval_copy_probe(model, val_arr, lengths=(512, 1024, 2048), n_samples=16, device=device)
        # Always test up to 32K even in dry-run (at least 1 sequence) to validate C01 fix!
        extrap_lengths = (1024, 32768) if args.dry_run else (1024, 2048, 4096, 8192, 16384, 32768)
        extrap_max = 32_768 if args.dry_run else 262_144
        extrap_res = eval_length_extrapolation(model, val_arr, lengths=extrap_lengths, device=device, max_tokens=extrap_max)
        wiki_res = eval_wikitext103(model, wiki_arr, seq_len=seq_len, batch_size=8, device=device)
        lambada_res = eval_lambada(model, lambada_items, max_seq_len=seq_len, batch_size=16, device=device)
        zs_res = {} if args.dry_run else eval_zeroshot_benchmarks(model, CACHE_DIR, max_seq_len=seq_len, batch_size=32, device=device)

        runs[mixer] = {
            "status": "done",
            "manifest_hash": mhash,
            "manifest": manifest,
            "train": train_stats,
            "checkpoint": ckpt_path,
            "eval_time_s": round(time.time() - eval_t0, 2),
            "val": val_res,
            "copy_probe": copy_res,
            "extrapolation": extrap_res,
            "wikitext103": wiki_res,
            "lambada": lambada_res,
            "zeroshot": zs_res,
        }
        save_json_atomic(out_path, data)
        # Clean temporary optimizer resume file on completion (disk hygiene)
        if resume_file is not None and resume_file.exists():
            resume_file.unlink(missing_ok=True)

        print(
            f"  [Suite 1 {mixer}] DONE | val_ppl={val_res['val_ppl']:.2f} "
            f"| ppl32k={extrap_res['32768']['ppl']:.2f} | bigram={_fmt_opt(val_res['bigram_ind_loss'])} "
            f"| wt103={wiki_res['ppl']:.2f} | lambada_ppl={lambada_res['ppl']:.1f} "
            f"| steady={train_stats['steady_tok_s']/1e3:.1f}k tok/s | vram={train_stats['peak_vram_mb']:.0f}MB",
            flush=True,
        )

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# =============================================================================
# Suite 2: Subprocess-Isolated Throughput, VRAM & Static-Cache Decode (GPU 1)
# =============================================================================

def _state_memory_stats(states: list[Any]) -> tuple[int, int]:
    """Return (logical_used_bytes, deduplicated_storage_bytes) across states (M03, L2-02)."""
    logical = 0
    seen_ptrs: dict[int, int] = {}
    for st in states:
        if st is None:
            continue
        if isinstance(st, StaticAttnState):
            # Logical KV memory counts ONLY populated positions [0:pos], not unused headroom (L2-02)
            B, H, _, E = st.k_buf.shape
            logical += 2 * B * H * st.pos * E * st.k_buf.element_size()
            for f in (st.k_buf, st.v_buf):
                stor = f.untyped_storage()
                seen_ptrs[stor.data_ptr()] = stor.nbytes()
            continue
        fields = st if isinstance(st, tuple) else (st,)
        for f in fields:
            if torch.is_tensor(f):
                logical += f.numel() * f.element_size()
                stor = f.untyped_storage()
                seen_ptrs[stor.data_ptr()] = stor.nbytes()
    return logical, sum(seen_ptrs.values())


def _chunked_train_ce_loss(lm_head: nn.Linear, h: torch.Tensor, y: torch.Tensor, chunk_tokens: int = 2048) -> torch.Tensor:
    """Memory-bounded exact cross-entropy for Suite 2 so shared vocab CE does not dominate mixer VRAM (M2-11)."""
    h_f = h.reshape(-1, h.shape[-1])
    y_f = y.reshape(-1)
    n = h_f.shape[0]
    total = h_f.new_zeros((), dtype=torch.float32)
    for s in range(0, n, chunk_tokens):
        e = min(s + chunk_tokens, n)
        def _ce_fn(hc: torch.Tensor, yc: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(lm_head(hc).float(), yc, reduction="sum")
        total = total + grad_checkpoint(_ce_fn, h_f[s:e], y_f[s:e], use_reentrant=False)
    return total / float(n)


def _suite2_single_worker(mode: str, mixer: str, length: int, ckpt: bool, dry_run: bool, allow_any_gpu: bool) -> dict[str, Any]:
    """Executed inside a fresh isolated subprocess so OOMs never contaminate other measurements (H04, M2-03, M2-06)."""
    device = setup_and_verify_gpu("gpu1", allow_any_gpu=allow_any_gpu)
    torch.cuda.reset_peak_memory_stats(device)

    if mode == "train":
        target_toks = 16384
        B = max(1, target_toks // length)
        try:
            model = build_lm(mixer, VOCAB_SIZE, d_model=768, n_heads=12, n_layers=12, grad_checkpointing=ckpt).to(device)
            model.train()
            opt = make_optimizer(model, lr=6e-4)
            x = torch.randint(0, VOCAB_SIZE, (B, length), device=device)
            y = torch.randint(0, VOCAB_SIZE, (B, length), device=device)
            warmup = 1 if dry_run else 3
            n_iters = 2 if dry_run else (8 if length <= 2048 else 5)
            for _ in range(warmup):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    h = model.forward_hidden(x)
                    loss = _chunked_train_ce_loss(model.lm_head, h, y, chunk_tokens=2048)
                lv = float(loss.item())
                if not math.isfinite(lv):
                    return {"oom": False, "numerical_error": f"non-finite warmup loss: {lv}"}
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            # M3-02: Validate parameter finiteness right after warmup updates
            if any(not torch.isfinite(p).all().item() for p in model.parameters()):
                return {"oom": False, "numerical_error": "non-finite parameters after warmup updates"}
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            times = []
            loss_tensors = []
            grad_finite_flags = []
            for _ in range(n_iters):
                # Time fwd+bwd and optimizer step in two clean regions, excluding gradient validation (M4-02)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    h = model.forward_hidden(x)
                    loss = _chunked_train_ce_loss(model.lm_head, h, y, chunk_tokens=2048)
                loss.backward()
                torch.cuda.synchronize(device)
                t_bwd = time.perf_counter() - t0

                # Diagnostic checks strictly OUTSIDE timed intervals (M4-02)
                loss_tensors.append(loss.detach())
                g_ok = torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all()
                grad_finite_flags.append(g_ok)

                t1 = time.perf_counter()
                opt.step()
                torch.cuda.synchronize(device)
                t_opt = time.perf_counter() - t1
                times.append(t_bwd + t_opt)

            # Capture benchmark peak VRAM BEFORE post-run validation allocations (M4-02)
            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)

            # Post-timing finiteness validation of EVERY timed loss, EVERY timed grad, and final params
            all_losses_ok = all(torch.isfinite(lt).item() for lt in loss_tensors)
            all_grads_ok = all(bool(gf.item()) for gf in grad_finite_flags)
            all_params_ok = all(torch.isfinite(p).all().item() for p in model.parameters())
            if not (all_losses_ok and all_grads_ok and all_params_ok):
                return {
                    "oom": False,
                    "numerical_error": f"non-finite timed run (losses_ok={all_losses_ok}, grads_ok={all_grads_ok}, params_ok={all_params_ok})",
                }
            med_t = float(np.median(times))
            return {
                "oom": False,
                "batch_size": B,
                "tokens_per_iter": B * length,
                "chunked_lm_head_ce": True,
                "tok_s": round((B * length) / med_t, 1),
                "ms_per_iter": round(med_t * 1000.0, 2),
                "peak_vram_mb": peak_vram_mb,
            }
        except torch.cuda.OutOfMemoryError:
            return {"oom": True, "batch_size": B, "tokens_per_iter": B * length}
        except (FloatingPointError, RuntimeError) as e:
            if "non-finite" in str(e).lower() or "nan" in str(e).lower() or "inf" in str(e).lower():
                return {"oom": False, "numerical_error": str(e)}
            raise

    # mode == "decode" — fair zero-copy static KV cache for Transformer (H05, L2-01, L2-02)
    n_warmup = 4 if dry_run else 8
    n_steps = 16 if dry_run else 64
    try:
        model = build_lm(mixer, VOCAB_SIZE, d_model=768, n_heads=12, n_layers=12).to(device).eval()
        with torch.no_grad():
            max_len = length + n_warmup + n_steps + 4
            states = model.init_static_states(1, max_len=max_len, device=device, dtype=torch.bfloat16)
            seg = 2048
            for pos in range(0, length, seg):
                cl = min(seg, length - pos)
                inp = torch.randint(0, VOCAB_SIZE, (1, cl), device=device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, states = model.forward_hidden(inp, states=states, detach_state=True, return_states=True)
            del inp
            torch.cuda.synchronize(device)

            logical_b, storage_b = _state_memory_stats(states)
            tok = torch.randint(0, VOCAB_SIZE, (1,), device=device)

            for _ in range(n_warmup):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out_w, states = model.step(tok, states=states)
            if not torch.isfinite(out_w).all().item():
                return {"oom": False, "numerical_error": "non-finite decode logits during warmup"}
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            t0 = time.perf_counter()
            for _ in range(n_steps):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out_d, states = model.step(tok, states=states)
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            if not torch.isfinite(out_d).all().item():
                return {"oom": False, "numerical_error": "non-finite decode logits after timed steps"}
            ms_per_tok = (dt * 1000.0) / n_steps
            return {
                "oom": False,
                "cache_type": "static_bf16_kv" if mixer == "transformer" else "fixed_fp32_recurrent",
                "ms_per_tok": round(ms_per_tok, 3),
                "tok_per_s": round(1000.0 / ms_per_tok, 1),
                "state_logical_mb": round(logical_b / (1024**2), 3),
                "state_storage_mb": round(storage_b / (1024**2), 3),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
            }
    except torch.cuda.OutOfMemoryError:
        return {"oom": True}


def _invoke_suite2_subprocess(mode: str, mixer: str, length: int, ckpt: bool, dry_run: bool, allow_any_gpu: bool) -> dict[str, Any]:
    cmd = [
        sys.executable,
        __file__,
        "--_suite2-worker",
        mode,
        mixer,
        str(length),
        "1" if ckpt else "0",
        "1" if dry_run else "0",
        "1" if allow_any_gpu else "0",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.startswith("__S2_RESULT__:"):
            return json.loads(line[len("__S2_RESULT__:") :])
    raise RuntimeError(f"Suite 2 worker failed ({mode} {mixer} L={length} ckpt={ckpt}):\n{proc.stderr[-1000:]}")


def run_suite2(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    out_path = RESULTS_DIR / ("suite2_dryrun.json" if args.dry_run else "suite2.json")
    data = load_json(out_path)
    data.setdefault("meta", {"suite": 2, "gpu": gpu_info_dict(device), "dry_run": args.dry_run})
    results = data.setdefault("models", {})

    models = ["grn", "gdn2", "falcon1", "transformer"]
    train_lengths = [512, 2048] if args.dry_run else [512, 2048, 8192, 16384]
    decode_lengths = [1024, 32768] if args.dry_run else [1024, 8192, 32768]

    for mixer in models:
        cfg = {"suite": 2, "mixer": mixer, "train_lengths": train_lengths, "decode_lengths": decode_lengths, "dry_run": args.dry_run}
        mhash, _ = compute_run_manifest(cfg, cache_hash, device)
        if can_skip_completed(results, mixer, mhash):
            print(f"[Suite 2] Skipping already-completed {mixer}")
            continue

        print(f"[Suite 2] Isolated subprocess benchmarks for {mixer}...", flush=True)
        model_res: dict[str, Any] = {"train": {}, "decode": {}, "manifest_hash": mhash}

        for L in train_lengths:
            eg = _invoke_suite2_subprocess("train", mixer, L, ckpt=False, dry_run=args.dry_run, allow_any_gpu=args.allow_any_gpu)
            ck = _invoke_suite2_subprocess("train", mixer, L, ckpt=True, dry_run=args.dry_run, allow_any_gpu=args.allow_any_gpu)
            model_res["train"][str(L)] = {"seq_len": L, "eager": eg, "grad_ckpt": ck}
            print(f"  [Suite 2 {mixer} train L={L}] eager={eg} | ckpt={ck}", flush=True)

        for t in decode_lengths:
            dec = _invoke_suite2_subprocess("decode", mixer, t, ckpt=False, dry_run=args.dry_run, allow_any_gpu=args.allow_any_gpu)
            model_res["decode"][str(t)] = dec
            print(f"  [Suite 2 {mixer} decode t={t}] {dec}", flush=True)

        model_res["status"] = "done"
        results[mixer] = model_res
        save_json_atomic(out_path, data)


# =============================================================================
# Suite 3: Complete 9-Arm Surgical Component Ablation (GPU 0)
# =============================================================================

def run_suite3(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    out_path = RESULTS_DIR / ("suite3_dryrun.json" if args.dry_run else "suite3.json")
    data = load_json(out_path)
    data.setdefault("meta", {"suite": 3, "gpu": gpu_info_dict(device), "dry_run": args.dry_run, "cache_hash": cache_hash})
    runs = data.setdefault("runs", {})

    train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
    arms = [
        "grn",
        "grn_no_decay",
        "grn_dual_readout",
        "grn_c_gate",
        "grn_unfact_qv_gate",
        "grn_no_conv",
        "falcon1_no_conv",
        "falcon1_key_read",
        "falcon1",
    ]
    if args.dry_run:
        arms = ["grn", "falcon1"]
    total_tokens = 100_000_000
    batch_tokens = 65_536
    seq_len = 512
    dry_steps = 50 if args.dry_run else None

    for mixer in arms:
        cfg = {
            "suite": 3, "mixer": mixer, "d_model": 512, "n_heads": 8, "n_layers": 8,
            "seq_len": seq_len, "total_tokens": total_tokens, "batch_tokens": batch_tokens,
            "lr_max": 6e-4, "seed": 42, "dry_run": args.dry_run, "compile": args.compile,
        }
        mhash, manifest = compute_run_manifest(cfg, cache_hash, device)
        if can_skip_completed(runs, mixer, mhash):
            print(f"[Suite 3] Skipping already-completed {mixer}")
            continue

        resume_file = None if args.dry_run else (RESUME_DIR / f"suite3_{mixer}.pt")
        model, train_stats = train_lm_run(
            mixer_name=mixer,
            d_model=512,
            n_heads=8,
            n_layers=8,
            seq_len=seq_len,
            total_tokens=total_tokens,
            batch_tokens=batch_tokens,
            micro_bs=16,
            lr_max=6e-4,
            seed=42,
            train_mm=train_mm,
            device=device,
            manifest_hash=mhash,
            grad_checkpointing=False,
            use_compile=args.compile,
            dry_run_steps=dry_steps,
            resume_file=resume_file,
            resume_save_every=500,
            log_every=25 if args.dry_run else 200,
            tag="Suite3",
        )

        val_res = eval_val_and_bigram(model, val_arr, seq_len=seq_len, batch_size=16, device=device)
        copy_res = eval_copy_probe(model, val_arr, lengths=(512, 2048), n_samples=16, device=device)
        extrap_lens = (2048, 16384) if args.dry_run else (2048, 4096, 8192, 16384)
        extrap_max = 32_768 if args.dry_run else 262_144
        extrap_res = eval_length_extrapolation(model, val_arr, lengths=extrap_lens, device=device, max_tokens=extrap_max)
        wiki_res = eval_wikitext103(model, wiki_arr, seq_len=seq_len, batch_size=16, device=device)
        lambada_res = eval_lambada(model, lambada_items, max_seq_len=seq_len, batch_size=16, device=device)

        runs[mixer] = {
            "status": "done",
            "manifest_hash": mhash,
            "manifest": manifest,
            "train": train_stats,
            "val": val_res,
            "copy_probe": copy_res,
            "extrapolation": extrap_res,
            "wikitext103": wiki_res,
            "lambada": lambada_res,
        }
        save_json_atomic(out_path, data)
        if resume_file is not None and resume_file.exists():
            resume_file.unlink(missing_ok=True)
        s16 = extrap_res.get("16384", {})
        print(
            f"  [Suite 3 {mixer}] DONE | val_ppl={val_res['val_ppl']:.2f} "
            f"| bigram={_fmt_opt(val_res['bigram_ind_loss'])} | copy2k={copy_res['2048']['loss']:.3f} "
            f"| ppl16k={s16.get('ppl', float('nan')):.2f} | norm16k={s16.get('state_norm')} "
            f"| wt103={wiki_res['ppl']:.2f} | lambada={lambada_res['ppl']:.1f}",
            flush=True,
        )

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# =============================================================================
# Suite 4: High-Chinchilla 5x Overtraining Scaling Curve (GPU 0)
# =============================================================================

def run_suite4(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    out_path = RESULTS_DIR / ("suite4_dryrun.json" if args.dry_run else "suite4.json")
    data = load_json(out_path)
    data.setdefault("meta", {"suite": 4, "gpu": gpu_info_dict(device), "dry_run": args.dry_run, "cache_hash": cache_hash})
    runs = data.setdefault("runs", {})

    train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
    models = ["grn", "gdn2"] if args.dry_run else ["grn", "gdn2", "falcon1_key_read", "falcon1"]
    batch_tokens = 65_536
    seq_len = 512
    steps_per_ckpt = 25 if args.dry_run else 382  # ~25.03M tokens/ckpt x 14 = 350.5M tokens
    total_tokens = steps_per_ckpt * (2 if args.dry_run else 14) * batch_tokens
    dry_steps = 50 if args.dry_run else None

    for mixer in models:
        # C02 FIX: micro_bs=16 (8,192 tokens/microbatch, grad_accum=8) -> <5 GB VRAM instead of 15.3 GiB OOM!
        micro_bs = 16
        cfg = {
            "suite": 4, "mixer": mixer, "d_model": 256, "n_heads": 4, "n_layers": 4,
            "seq_len": seq_len, "total_tokens": total_tokens, "batch_tokens": batch_tokens,
            "lr_max": 8e-4, "seed": 42, "dry_run": args.dry_run, "compile": args.compile,
        }
        mhash, manifest = compute_run_manifest(cfg, cache_hash, device)
        if can_skip_completed(runs, mixer, mhash):
            print(f"[Suite 4] Skipping already-completed {mixer}")
            continue

        def _ckpt_cb(raw_m: RelayLM, step: int, tok_seen: int) -> dict[str, Any]:
            v = eval_val_and_bigram(raw_m, val_arr, seq_len=seq_len, batch_size=16, device=device)
            cp = eval_copy_probe(raw_m, val_arr, lengths=(512, 1024), n_samples=16, device=device)
            print(
                f"    [Suite 4 {mixer} @ {tok_seen/1e6:.1f}M] val_ppl={v['val_ppl']:.2f} "
                f"| bigram={_fmt_opt(v['bigram_ind_loss'])} | copy512={cp['512']['loss']:.3f}",
                flush=True,
            )
            return {
                "step": step,
                "tokens": tok_seen,
                "val_ppl": v["val_ppl"],
                "val_loss": v["val_loss"],
                "bigram_ind_loss": v["bigram_ind_loss"],
                "copy_512_loss": cp["512"]["loss"],
                "copy_512_acc": cp["512"]["acc"],
                "copy_1024_loss": cp["1024"]["loss"],
                "copy_1024_acc": cp["1024"]["acc"],
            }

        resume_file = None if args.dry_run else (RESUME_DIR / f"suite4_{mixer}.pt")
        model, train_stats = train_lm_run(
            mixer_name=mixer,
            d_model=256,
            n_heads=4,
            n_layers=4,
            seq_len=seq_len,
            total_tokens=total_tokens,
            batch_tokens=batch_tokens,
            micro_bs=micro_bs,
            lr_max=8e-4,
            seed=42,
            train_mm=train_mm,
            device=device,
            manifest_hash=mhash,
            grad_checkpointing=False,
            use_compile=args.compile,
            dry_run_steps=dry_steps,
            checkpoint_callback=_ckpt_cb,
            checkpoint_every_steps=steps_per_ckpt,
            resume_file=resume_file,
            resume_save_every=steps_per_ckpt,
            log_every=25 if args.dry_run else 382,
            tag="Suite4",
        )

        extrap_max = 32_768 if args.dry_run else 262_144
        extrap_res = eval_length_extrapolation(model, val_arr, lengths=(512, 8192, 16384), device=device, max_tokens=extrap_max)
        wiki_res = eval_wikitext103(model, wiki_arr, seq_len=seq_len, batch_size=16, device=device)
        lambada_res = eval_lambada(model, lambada_items, max_seq_len=seq_len, batch_size=16, device=device)

        runs[mixer] = {
            "status": "done",
            "manifest_hash": mhash,
            "manifest": manifest,
            "train": train_stats,
            "extrapolation": extrap_res,
            "wikitext103": wiki_res,
            "lambada": lambada_res,
        }
        save_json_atomic(out_path, data)
        if resume_file is not None and resume_file.exists():
            resume_file.unlink(missing_ok=True)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# =============================================================================
# Suite 5: 3-Seed Statistical Stability (GPU 0)
# =============================================================================

def run_suite5(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    out_path = RESULTS_DIR / ("suite5_dryrun.json" if args.dry_run else "suite5.json")
    data = load_json(out_path)
    data.setdefault("meta", {"suite": 5, "gpu": gpu_info_dict(device), "dry_run": args.dry_run, "cache_hash": cache_hash})
    runs = data.setdefault("runs", {})

    train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
    models = ["grn"] if args.dry_run else ["grn", "gdn2", "falcon1"]
    seeds = [42] if args.dry_run else [42, 123, 456]
    total_tokens = 50_000_000
    batch_tokens = 65_536
    seq_len = 512
    dry_steps = 50 if args.dry_run else None

    for mixer in models:
        for seed in seeds:
            key = f"{mixer}_seed{seed}"
            cfg = {
                "suite": 5, "mixer": mixer, "d_model": 384, "n_heads": 6, "n_layers": 6,
                "seq_len": seq_len, "total_tokens": total_tokens, "batch_tokens": batch_tokens,
                "lr_max": 6e-4, "seed": seed, "dry_run": args.dry_run, "compile": args.compile,
            }
            mhash, manifest = compute_run_manifest(cfg, cache_hash, device)
            if can_skip_completed(runs, key, mhash):
                print(f"[Suite 5] Skipping already-completed {key}")
                continue

            # H3-01 FIX: GDN-2 uses grad_checkpointing=True in Suite 5 to keep VRAM <6 GB even in eager fallback
            micro_bs = 16
            use_grad_ckpt_s5 = mixer == "gdn2"
            resume_file = None if args.dry_run else (RESUME_DIR / f"suite5_{key}.pt")
            model, train_stats = train_lm_run(
                mixer_name=mixer,
                d_model=384,
                n_heads=6,
                n_layers=6,
                seq_len=seq_len,
                total_tokens=total_tokens,
                batch_tokens=batch_tokens,
                micro_bs=micro_bs,
                lr_max=6e-4,
                seed=seed,
                train_mm=train_mm,
                device=device,
                manifest_hash=mhash,
                grad_checkpointing=use_grad_ckpt_s5,
                use_compile=args.compile,
                dry_run_steps=dry_steps,
                resume_file=resume_file,
                resume_save_every=400,
                log_every=25 if args.dry_run else 200,
                tag="Suite5",
            )

            val_res = eval_val_and_bigram(model, val_arr, seq_len=seq_len, batch_size=16, device=device)
            extrap_max = 32_768 if args.dry_run else 262_144
            extrap_res = eval_length_extrapolation(model, val_arr, lengths=(512, 16384), device=device, max_tokens=extrap_max)
            wiki_res = eval_wikitext103(model, wiki_arr, seq_len=seq_len, batch_size=16, device=device)
            lambada_res = eval_lambada(model, lambada_items, max_seq_len=seq_len, batch_size=16, device=device)

            runs[key] = {
                "status": "done",
                "manifest_hash": mhash,
                "manifest": manifest,
                "mixer": mixer,
                "seed": seed,
                "train": train_stats,
                "val": val_res,
                "extrapolation": extrap_res,
                "wikitext103": wiki_res,
                "lambada": lambada_res,
            }
            save_json_atomic(out_path, data)
            if resume_file is not None and resume_file.exists():
                resume_file.unlink(missing_ok=True)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


# =============================================================================
# Suite 6: Synthetic Associative Recall & Anti-Cheese Suite (GPU 0)
# =============================================================================

def _gen_mqar_batch(rng: np.random.Generator, B: int, num_kv: int, seq_len: int, vocab_size: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    half_v = vocab_size // 2
    x = np.zeros((B, seq_len), dtype=np.int64)
    y = np.full((B, seq_len), -100, dtype=np.int64)
    ctx_len = 2 * num_kv
    body_slots = (seq_len - ctx_len) // 2
    assert body_slots >= num_kv, f"seq_len={seq_len} too short for num_kv={num_kv}"

    for b in range(B):
        keys = rng.choice(np.arange(1, half_v), size=num_kv, replace=False)
        vals = rng.choice(np.arange(half_v, vocab_size), size=num_kv, replace=False)
        x[b, 0:ctx_len:2] = keys
        x[b, 1:ctx_len:2] = vals

        q_order = rng.permutation(num_kv)
        slot_pos = np.sort(rng.choice(body_slots, size=num_kv, replace=False))
        for q_idx, sl in zip(q_order, slot_pos):
            pos = ctx_len + 2 * sl
            x[b, pos] = keys[q_idx]
            y[b, pos] = vals[q_idx]
    return x, y


def _gen_lagk_batch(rng: np.random.Generator, B: int, lag_k: int, num_kv: int = 16, seq_len: int = 128, vocab_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    stride = lag_k + 1
    ctx_len = num_kv * stride
    assert ctx_len + 1 + 2 * num_kv <= seq_len, f"seq_len={seq_len} too short for lag_k={lag_k}, num_kv={num_kv}"

    x = np.zeros((B, seq_len), dtype=np.int64)
    y = np.full((B, seq_len), -100, dtype=np.int64)
    for b in range(B):
        keys = rng.choice(np.arange(1, 100), size=num_kv, replace=False)
        vals = rng.choice(np.arange(100, 200), size=num_kv, replace=False)
        pos = 0
        for i in range(num_kv):
            x[b, pos] = keys[i]
            for d in range(1, lag_k):
                x[b, pos + d] = rng.integers(200, 255)
            x[b, pos + lag_k] = vals[i]
            pos += stride
        x[b, pos] = 255
        pos += 1
        for qi in rng.permutation(num_kv):
            x[b, pos] = keys[qi]
            y[b, pos] = vals[qi]
            x[b, pos + 1] = rng.integers(200, 255)
            pos += 2
    return x, y


def _gen_ac_shared_vocab_batch(rng: np.random.Generator, B: int, seq_len: int = 256, vocab_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    BIND, QUERY = 1, 2
    n_keys = 24
    n_overwrites = 16
    x = np.zeros((B, seq_len), dtype=np.int64)
    y = np.full((B, seq_len), -100, dtype=np.int64)

    for b in range(B):
        keys = rng.choice(np.arange(4, vocab_size), size=n_keys, replace=False)
        vals = rng.integers(4, vocab_size, size=n_keys)
        mapping = {int(k): int(v) for k, v in zip(keys, vals)}
        pos = 0
        for k, v in zip(keys, vals):
            x[b, pos] = BIND
            x[b, pos + 1] = k
            x[b, pos + 2] = v
            pos += 3
        ow_keys = rng.choice(keys, size=n_overwrites, replace=False)
        for k in ow_keys:
            v_new = int(rng.integers(4, vocab_size))
            while v_new == mapping[int(k)]:
                v_new = int(rng.integers(4, vocab_size))
            mapping[int(k)] = v_new
            x[b, pos] = BIND
            x[b, pos + 1] = k
            x[b, pos + 2] = v_new
            pos += 3
        for _ in range(24):
            x[b, pos] = int(rng.integers(4, vocab_size))
            pos += 1
        for k in rng.permutation(keys):
            if pos + 2 >= seq_len:
                break
            x[b, pos] = QUERY
            x[b, pos + 1] = k
            y[b, pos + 1] = mapping[int(k)]
            x[b, pos + 2] = mapping[int(k)]
            pos += 3
    return x, y


def _gen_ac_multitoken_4x4_batch(
    rng: np.random.Generator, B: int, seq_len: int = 256, vocab_size: int = 64, return_ow_flags: bool = False
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Anti-Cheese 2 (H03 + H2-01 FIX): Balanced 2x2x2x2 Cartesian 4-token keys with UNIFORM query sampling.

    Binds all 16 Cartesian keys, overwrites 4 random keys, then samples 5 queries UNIFORMLY across all 16 keys
    (completely independent of overwrite status!). Exact suffix-only ceilings:
      - Last token k4 alone     : 12.5%
      - Last 2 tokens (k3, k4)  : 25.0%
      - Last 3 tokens (k2..k4)  : 50.0%
    Total length: 16*10 + 4*10 + 5*10 = 250 <= 256.
    """
    BIND, QUERY, SEP = 1, 2, 3
    x = np.zeros((B, seq_len), dtype=np.int64)
    y = np.full((B, seq_len), -100, dtype=np.int64)
    ow_flags = np.zeros((B, 5), dtype=bool)

    for b in range(B):
        toks = rng.choice(np.arange(4, vocab_size), size=8, replace=False)
        pairs = [(int(toks[2 * i]), int(toks[2 * i + 1])) for i in range(4)]
        keys = [
            (a, b_t, c_t, d_t)
            for a in pairs[0]
            for b_t in pairs[1]
            for c_t in pairs[2]
            for d_t in pairs[3]
        ]
        order = rng.permutation(len(keys))
        keys = [keys[i] for i in order]

        mapping: dict[tuple[int, ...], tuple[int, ...]] = {}
        pos = 0
        for k in keys:
            v = tuple(int(z) for z in rng.integers(4, vocab_size, size=4))
            mapping[k] = v
            x[b, pos] = BIND
            x[b, pos + 1 : pos + 5] = k
            x[b, pos + 5] = SEP
            x[b, pos + 6 : pos + 10] = v
            pos += 10

        ow_set = set(int(i) for i in rng.choice(len(keys), size=4, replace=False))
        for idx in ow_set:
            k = keys[idx]
            old_v = mapping[k]
            v = tuple(int(z) for z in rng.integers(4, vocab_size, size=4))
            while v == old_v:
                v = tuple(int(z) for z in rng.integers(4, vocab_size, size=4))
            mapping[k] = v
            x[b, pos] = BIND
            x[b, pos + 1 : pos + 5] = k
            x[b, pos + 5] = SEP
            x[b, pos + 6 : pos + 10] = v
            pos += 10

        # H2-01 + H3-03 FIX: Uniform independent sampling WITH REPLACEMENT across all 16 keys!
        # Earlier query answers give ZERO elimination signal for subsequent queries:
        # exact sequential ceilings remain 12.5% (1-tok), 25.0% (2-tok), 50.0% (3-tok).
        q_idx = rng.integers(0, len(keys), size=5)
        for qi, idx in enumerate(q_idx):
            ow_flags[b, qi] = int(idx) in ow_set
            k = keys[int(idx)]
            v = mapping[k]
            x[b, pos] = QUERY
            x[b, pos + 1 : pos + 5] = k
            x[b, pos + 5] = SEP
            x[b, pos + 6 : pos + 10] = v
            y[b, pos + 5 : pos + 9] = v
            pos += 10
    if return_ow_flags:
        return x, y, ow_flags
    return x, y


def _gen_ac_docswitch_batch(rng: np.random.Generator, B: int, seq_len: int = 256, vocab_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    DOC, BIND, QUERY = 1, 2, 3
    n_docs = 4
    doc_len = seq_len // n_docs
    n_keys = 8
    x = np.zeros((B, seq_len), dtype=np.int64)
    y = np.full((B, seq_len), -100, dtype=np.int64)

    for b in range(B):
        keys = rng.choice(np.arange(4, vocab_size), size=n_keys, replace=False)
        prev_vals = np.full(n_keys, -1, dtype=np.int64)
        for d in range(n_docs):
            pos = d * doc_len
            x[b, pos] = DOC
            pos += 1
            vals = rng.integers(4, vocab_size, size=n_keys)
            for i in range(n_keys):
                while vals[i] == prev_vals[i]:
                    vals[i] = int(rng.integers(4, vocab_size))
            prev_vals = vals.copy()

            for idx in rng.permutation(n_keys):
                x[b, pos] = BIND
                x[b, pos + 1] = keys[idx]
                x[b, pos + 2] = vals[idx]
                pos += 3
            for _ in range(15):
                x[b, pos] = int(rng.integers(4, vocab_size))
                pos += 1
            for idx in rng.permutation(n_keys):
                if pos + 2 >= (d + 1) * doc_len:
                    break
                x[b, pos] = QUERY
                x[b, pos + 1] = keys[idx]
                y[b, pos + 1] = vals[idx]
                x[b, pos + 2] = vals[idx]
                pos += 3
    return x, y


def _train_eval_synthetic_task(
    mixer_name: str,
    task_name: str,
    seed: int,
    device: torch.device,
    manifest_hash: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    seed_everything(seed)
    train_rng = np.random.default_rng(seed * 1000 + 17)
    eval_rng = np.random.default_rng(999_999 + seed)

    if task_name.startswith("mqar_"):
        num_kv = int(task_name.split("_")[1])
        seq_len = {16: 128, 32: 256, 64: 512, 128: 512}[num_kv]
        vocab_size = 8192
        d_model, n_heads, n_layers = 128, 4, 2
        steps = 60 if dry_run else 1000
        batch_size = 64
        lr_max = 2e-3
        gen_fn = lambda rng, bs: _gen_mqar_batch(rng, bs, num_kv=num_kv, seq_len=seq_len, vocab_size=vocab_size)
    elif task_name.startswith("lag_"):
        lag_k = int(task_name.split("_")[1])
        seq_len = 128
        vocab_size = 256
        d_model, n_heads, n_layers = 128, 4, 2
        steps = 60 if dry_run else 1000
        batch_size = 64
        lr_max = 2e-3
        gen_fn = lambda rng, bs: _gen_lagk_batch(rng, bs, lag_k=lag_k, num_kv=16, seq_len=seq_len, vocab_size=vocab_size)
    elif task_name == "ac_shared_vocab_mqar":
        seq_len, vocab_size = 256, 256
        d_model, n_heads, n_layers = 256, 4, 2
        steps = 60 if dry_run else 3000
        batch_size = 64
        lr_max = 1e-3
        gen_fn = lambda rng, bs: _gen_ac_shared_vocab_batch(rng, bs, seq_len=seq_len, vocab_size=vocab_size)
    elif task_name == "ac_multitoken_4x4":
        seq_len, vocab_size = 256, 64
        d_model, n_heads, n_layers = 256, 4, 2
        steps = 60 if dry_run else 3000
        batch_size = 64
        lr_max = 1e-3
        gen_fn = lambda rng, bs: _gen_ac_multitoken_4x4_batch(rng, bs, seq_len=seq_len, vocab_size=vocab_size)
    elif task_name == "ac_docswitch":
        seq_len, vocab_size = 256, 256
        d_model, n_heads, n_layers = 256, 4, 2
        steps = 60 if dry_run else 3000
        batch_size = 64
        lr_max = 1e-3
        gen_fn = lambda rng, bs: _gen_ac_docswitch_batch(rng, bs, seq_len=seq_len, vocab_size=vocab_size)
    else:
        raise ValueError(f"Unknown Suite 6 task: {task_name}")

    model = build_lm(
        mixer_name=mixer_name,
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        chunk_size=min(64, seq_len),
    ).to(device)
    total_params, non_emb_params = model.count_params()
    opt = make_optimizer(model, lr=lr_max, weight_decay=0.05)

    t0 = time.time()
    model.train()
    final_loss = float("nan")
    for step in range(steps):
        lr = get_cosine_lr(step, steps, lr_max, warmup_frac=0.05, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        xb_np, yb_np = gen_fn(train_rng, batch_size)
        xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
        yb = torch.from_numpy(yb_np).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(xb)
            loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), yb.reshape(-1), ignore_index=-100)
        lv = float(loss.item())
        if not math.isfinite(lv):
            raise FloatingPointError(f"[Suite 6 {task_name} {mixer_name}] Non-finite loss {lv} at step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        final_loss = lv

    model.eval()
    eval_batches = 8
    total_correct = 0
    total_toks = 0
    total_nll = 0.0
    exact_groups_correct = 0
    first_tok_correct = 0
    exact_groups_total = 0
    ow_correct = 0
    ow_total = 0
    untouched_correct = 0
    untouched_total = 0

    with torch.no_grad():
        for _ in range(eval_batches):
            if task_name == "ac_multitoken_4x4":
                xb_np, yb_np, ow_flags = _gen_ac_multitoken_4x4_batch(eval_rng, batch_size, seq_len=seq_len, vocab_size=vocab_size, return_ow_flags=True)
            else:
                xb_np, yb_np = gen_fn(eval_rng, batch_size)
                ow_flags = None
            xb = torch.from_numpy(xb_np).to(device)
            yb = torch.from_numpy(yb_np).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(xb)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"[Suite 6 {task_name} {mixer_name}] Non-finite eval logits")
            mask = yb != -100
            if mask.any():
                l_m = logits.float()[mask]
                y_m = yb[mask]
                total_nll += float(F.cross_entropy(l_m, y_m, reduction="sum").item())
                preds = l_m.argmax(dim=-1)
                total_correct += int((preds == y_m).sum().item())
                total_toks += int(y_m.numel())

            if task_name == "ac_multitoken_4x4":
                assert ow_flags is not None
                all_preds = logits.float().argmax(dim=-1)
                for b in range(batch_size):
                    pos_idx = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)
                    for qi, g0 in enumerate(range(0, len(pos_idx) - 3, 4)):
                        grp = pos_idx[g0 : g0 + 4]
                        hit4 = int((all_preds[b, grp] == yb[b, grp]).all().item())
                        first_tok_correct += int((all_preds[b, grp[0]] == yb[b, grp[0]]).item())
                        exact_groups_correct += hit4
                        exact_groups_total += 1
                        if ow_flags[b, qi]:
                            ow_correct += hit4
                            ow_total += 1
                        else:
                            untouched_correct += hit4
                            untouched_total += 1

    res: dict[str, Any] = {
        "status": "done",
        "manifest_hash": manifest_hash,
        "mixer": mixer_name,
        "task": task_name,
        "seed": seed,
        "non_emb_params": non_emb_params,
        "total_params": total_params,
        "steps": steps,
        "train_loss": round(final_loss, 4),
        "eval_loss": round(total_nll / max(1, total_toks), 4),
        "eval_acc": round(total_correct / max(1, total_toks), 4),
        "wall_time_s": round(time.time() - t0, 2),
    }
    if exact_groups_total > 0:
        res["eval_first_tok_acc"] = round(first_tok_correct / exact_groups_total, 4)
        res["eval_exact4_acc"] = round(exact_groups_correct / exact_groups_total, 4)
        if ow_total > 0:
            res["eval_exact4_overwritten_acc"] = round(ow_correct / ow_total, 4)
        if untouched_total > 0:
            res["eval_exact4_untouched_acc"] = round(untouched_correct / untouched_total, 4)

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def run_suite6(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    out_path = RESULTS_DIR / ("suite6_dryrun.json" if args.dry_run else "suite6.json")
    data = load_json(out_path)
    data.setdefault("meta", {"suite": 6, "gpu": gpu_info_dict(device), "dry_run": args.dry_run})
    runs = data.setdefault("runs", {})

    models = ["grn", "grn_no_decay", "falcon1", "falcon1_key_read", "gdn2", "transformer"]
    seeds = [42] if args.dry_run else [42, 123, 456]
    tasks = [
        "mqar_16",
        "mqar_32",
        "mqar_64",
        "mqar_128",
        "lag_1",
        "lag_2",
        "lag_3",
        "ac_shared_vocab_mqar",
        "ac_multitoken_4x4",
        "ac_docswitch",
    ]
    if args.dry_run:
        tasks = ["mqar_16", "lag_2", "ac_multitoken_4x4", "ac_docswitch"]

    for task in tasks:
        for mixer in models:
            for seed in seeds:
                key = f"{task}__{mixer}__seed{seed}"
                cfg = {"suite": 6, "task": task, "mixer": mixer, "seed": seed, "dry_run": args.dry_run}
                mhash, _ = compute_run_manifest(cfg, cache_hash, device)
                if can_skip_completed(runs, key, mhash):
                    continue
                res = _train_eval_synthetic_task(mixer, task, seed, device, mhash, dry_run=args.dry_run)
                runs[key] = res
                save_json_atomic(out_path, data)
                extra = ""
                if "eval_exact4_acc" in res:
                    extra = f" tok1={res['eval_first_tok_acc']*100:.1f}% exact4={res['eval_exact4_acc']*100:.1f}%"
                print(
                    f"  [Suite 6] {task:21s} | {mixer:16s} | seed={seed} | acc={res['eval_acc']*100:5.1f}%{extra} "
                    f"| loss={res['eval_loss']:.3f} | {res['wall_time_s']:.1f}s",
                    flush=True,
                )


# =============================================================================
# CLI Entrypoint
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gated RelayNet experimental suites 1-6.")
    parser.add_argument("--worker", choices=["gpu1", "gpu0", "none"], default="none")
    parser.add_argument("--suites", type=int, nargs="+", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--allow-any-gpu", action="store_true", help="Dev opt-out for strict GPU hardware checks")
    parser.add_argument("--suite1-tokens", type=int, default=500_000_000)
    parser.add_argument("--_suite2-worker", nargs=6, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._suite2_worker is not None:
        mode, mixer, length_s, ckpt_s, dry_s, any_s = args._suite2_worker
        res = _suite2_single_worker(mode, mixer, int(length_s), ckpt_s == "1", dry_s == "1", any_s == "1")
        print("__S2_RESULT__:" + json.dumps(res, allow_nan=False), flush=True)
        return

    if args.worker == "gpu1":
        suites = [1, 2]
    elif args.worker == "gpu0":
        suites = [3, 4, 5, 6]
    elif args.suites is not None:
        suites = args.suites
    else:
        raise SystemExit("Specify --worker {gpu1,gpu0} or --suites {1..6}")

    expected_worker = resolve_expected_worker(args.worker, suites)
    device = setup_and_verify_gpu(expected_worker, allow_any_gpu=args.allow_any_gpu)
    cache_hash = verify_cache_manifest(CACHE_DIR)
    info = gpu_info_dict(device)
    print(f"=== Gated RelayNet Experiment Runner | GPU: {info} | cache={cache_hash} ===", flush=True)

    t_all = time.time()
    for s in suites:
        print(f"\n================ STARTING SUITE {s} ================", flush=True)
        if s == 1:
            run_suite1(args, device, cache_hash)
        elif s == 2:
            run_suite2(args, device, cache_hash)
        elif s == 3:
            run_suite3(args, device, cache_hash)
        elif s == 4:
            run_suite4(args, device, cache_hash)
        elif s == 5:
            run_suite5(args, device, cache_hash)
        elif s == 6:
            run_suite6(args, device, cache_hash)
        else:
            raise ValueError(f"Unknown suite {s}")

    print(f"\n=== ALL REQUESTED SUITES {suites} FINISHED IN {(time.time() - t_all)/3600:.2f}h ===", flush=True)


if __name__ == "__main__":
    main()

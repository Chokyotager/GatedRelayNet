"""Official NVIDIA GatedDeltaNet-2 (NVlabs/GatedDeltaNet-2) Baseline Runner.

Runs parameter-matched official NVlabs `GatedDeltaNet2` baselines (pinned commit
`de8476de0fecae08fc16f0bf3154900244c61c73`, d_model=768, H=12, L=12, d_ff=1536 -> 87,443,088
non-emb params, -0.021% vs GRN-v3's 87,461,112) under exact shared training/evaluation protocols:

  1. `--suite suite1_300m`: 300,023,808 FineWeb-Edu tokens (4,578 steps x 65,536 tok/step, seq_len=1024,
     lr_max=6e-4, seeds 42/123/456), trajectory evals at 100M/200M/300M, full Suite 1 evals + 1K..32K
     extrapolation & ||S||_F, saved to `results/gdn2_official_suite1.json` + final weights in
     `results/checkpoints_gdn2_official/suite1_gdn2_official_seed{seed}.pt`.
  2. `--suite scaling_1b`: 1,000,013,824 FineWeb-Edu tokens (15,259 steps x 65,536 tok/step, seq_len=1024,
     lr_max=6e-4, seed=42), trajectory evals at 300M/500M/750M/1000M, full 1B evals + 1K..32K extrapolation
     & ||S||_F, saved to `results/gdn2_official_scaling1b.json` + final weights in
     `results/checkpoints_gdn2_official/scaling1b_gdn2_official_seed42.pt`.
  3. `--suite exp4`: Experiment 4 identical-suffix long-context perplexity (packed n=128 + within-doc) and
     distance-controlled spaced retrieval (n=128, D=512..32K) on verified completed official GDN-2 checkpoints
     using the exact verified v3 decontaminated `fineweb_val_long.bin` cache and functions from
     `exp4_long_context_eval.py`, saved to `results/gdn2_official_exp4.json`.

Preserves all prior low-rank GDN-2 results and checkpoints untouched. Supports safe concurrent execution
across GPU 0 and GPU 1 via per-run + physical-GPU locks and serialized atomic JSON merges.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from data_prep import CACHE_DIR, verify_cache_manifest
from evals import (
    eval_copy_probe,
    eval_lambada,
    eval_length_extrapolation,
    eval_val_and_bigram,
    eval_wikitext103,
    eval_zeroshot_benchmarks,
)
from gdn2_official import (
    OfficialGDN2LM,
    build_official_gdn2_lm,
    make_official_gdn2_optimizer,
    verify_nvlabs_checkout,
    verify_official_gdn2,
    verify_triton_block_ptr_runtime,
)
from run_scaling_1b import SCALING_1B_TOTAL_TOKENS, TRAJ_STEPS as TRAJ_STEPS_1B, _open_verified_1b_cache
from run_suite import (
    RESULTS_DIR,
    VOCAB_SIZE,
    TokenBatchIterator,
    _fmt_opt,
    get_cosine_lr,
    load_cached_tokens,
    seed_everything,
    setup_and_verify_gpu,
)
from v3_ablations import (
    _atomic_write_json,
    _capture_rng,
    _check,
    _device_info,
    _fsync_dir,
    _read_json_or_empty,
    _restore_rng,
    _sha256_file_stream,
    _suite_and_gpu_lock,
)

REPO_ROOT = Path(__file__).resolve().parent
CKPT_OFF_DIR = RESULTS_DIR / "checkpoints_gdn2_official"
RESUME_OFF_DIR = RESULTS_DIR / "resume_gdn2_official"

OUT_SUITE1 = RESULTS_DIR / "gdn2_official_suite1.json"
OUT_SCALING1B = RESULTS_DIR / "gdn2_official_scaling1b.json"
OUT_EXP4 = RESULTS_DIR / "gdn2_official_exp4.json"

TRAJ_STEPS_300M = (1526, 3052, 4578)  # ~100M, 200M, 300M tokens

SOURCE_DEPS = (
    "mixers.py",
    "evals.py",
    "run_suite.py",
    "data_prep.py",
    "v3_ablations.py",
    "run_scaling_1b.py",
    "exp4_long_context_eval.py",
    "gdn2_official.py",
    "run_gdn2_official.py",
)


class NonFiniteNumericalError(FloatingPointError):
    """Explicit numerical failure class (never misclassifies unrelated RuntimeErrors via substring matching)."""


def _source_hash() -> str:
    h = hashlib.sha256()
    for rel in SOURCE_DEPS:
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update((REPO_ROOT / rel).read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:16]


STARTUP_HASH = _source_hash()


def _is_hex_sha256(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _mkdir_durable(path: Path) -> None:
    existed = path.exists()
    path.mkdir(parents=True, exist_ok=True)
    if not existed:
        _fsync_dir(path.parent)


@contextmanager
def _json_merge_lock(lock_path: Path) -> Iterator[None]:
    """Short exclusive lock for atomic read-modify-write merges into shared result JSONs."""
    _mkdir_durable(lock_path.parent)
    with open(lock_path, "a+") as fd:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)


def _runtime_meta() -> dict[str, Any]:
    rt = verify_triton_block_ptr_runtime()
    prov = verify_nvlabs_checkout(require_clean=True)
    return {
        "nvlabs_provenance": prov,
        "fla_version": rt["fla_version"],
        "triton_version": rt["triton_version"],
        "torch_version": rt["torch_version"],
        "cuda_version": rt["cuda_version"],
        "source_hash": STARTUP_HASH,
    }


def _check_all_finite_params_and_opt(model: OfficialGDN2LM, optimizer: torch.optim.Optimizer, step_done: int) -> None:
    """Verify every model parameter and optimizer state tensor is finite before continuing or checkpointing."""
    for name, p in model.named_parameters():
        if not bool(torch.isfinite(p).all().item()):
            raise NonFiniteNumericalError(f"Non-finite parameter {name} after optimizer step {step_done}")
    for st in optimizer.state.values():
        if isinstance(st, dict):
            for k, v in st.items():
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    if not bool(torch.isfinite(v).all().item()):
                        raise NonFiniteNumericalError(f"Non-finite optimizer state '{k}' after step {step_done}")


def _validate_trajectory_prefix(
    trajectory: Any,
    traj_steps: tuple[int, ...],
    start_step: int,
    batch_tokens: int,
) -> list[dict[str, Any]]:
    """Validate that restored trajectory matches the exact ordered milestone prefix before/at `start_step`."""
    _check(isinstance(trajectory, list), "Resume payload trajectory must be a list")
    expected_before = [int(s) for s in traj_steps if s < start_step]
    expected_incl = [int(s) for s in traj_steps if s <= start_step]
    actual_steps: list[int] = []
    for pt in trajectory:
        _check(isinstance(pt, dict), "Malformed trajectory point in resume")
        st = pt.get("step")
        toks = pt.get("tokens")
        _check(_is_strict_int(st) and _is_strict_int(toks), f"Non-integer trajectory step/tokens: {pt}")
        _check(toks == st * batch_tokens, f"Trajectory tokens mismatch at step {st}: {toks} != {st * batch_tokens}")
        _check(math.isfinite(float(pt.get("val_loss", float("nan")))), f"Non-finite val_loss in trajectory step {st}")
        _check(math.isfinite(float(pt.get("val_ppl", float("nan")))), f"Non-finite val_ppl in trajectory step {st}")
        actual_steps.append(st)
    _check(
        actual_steps == expected_before or actual_steps == expected_incl,
        f"Invalid trajectory milestone prefix at step {start_step}: got {actual_steps}, "
        f"expected {expected_before} or {expected_incl}",
    )
    return list(trajectory)


def _commit_resume(
    out_path: Path, merge_lock: Path, key: str, step: int, mhash: str, payload: dict[str, Any]
) -> None:
    _mkdir_durable(RESUME_OFF_DIR)
    with _json_merge_lock(merge_lock):
        doc = _read_json_or_empty(out_path)
        rmap = doc.setdefault("resume_state", {})
        prev = rmap.get(key)
        gen = (int(prev.get("gen", 0)) if isinstance(prev, dict) else 0) + 1

        ck_p = RESUME_OFF_DIR / f".resume_{key}_step{step:06d}_g{gen:04d}.pt"
        tmp_p = RESUME_OFF_DIR / f".resume_{key}_step{step:06d}_g{gen:04d}.pt.tmp.{os.getpid()}"
        try:
            torch.save(payload, tmp_p)
            with open(tmp_p, "rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp_p, ck_p)
            _fsync_dir(RESUME_OFF_DIR)
        except BaseException:
            tmp_p.unlink(missing_ok=True)
            raise

        sha = _sha256_file_stream(ck_p)
        rmap[key] = {"path": str(ck_p.resolve()), "sha256": sha, "step": int(step), "gen": gen, "manifest_hash": mhash}
        _atomic_write_json(out_path, doc)

    ck_res = ck_p.resolve()
    removed = False
    for cand in RESUME_OFF_DIR.glob(f".resume_{key}_*"):
        if cand.resolve() != ck_res and cand.is_file():
            cand.unlink(missing_ok=True)
            removed = True
    if removed:
        _fsync_dir(RESUME_OFF_DIR)


def _load_resume(
    out_path: Path,
    merge_lock: Path,
    key: str,
    mhash: str,
    total_steps: int,
    grad_accum: int,
    micro_bs: int,
    traj_steps: tuple[int, ...],
    batch_tokens: int,
) -> dict[str, Any] | None:
    with _json_merge_lock(merge_lock):
        doc = _read_json_or_empty(out_path)
        rmap = doc.get("resume_state", {})
        _check(isinstance(rmap, dict), f"Malformed resume_state in {out_path}")
        if key not in rmap:
            return None
        entry = dict(rmap[key])

    _check(isinstance(entry, dict), f"Malformed resume entry for {key}")
    if entry.get("manifest_hash") != mhash:
        raise RuntimeError(f"Incompatible resume for {key}: {entry.get('manifest_hash')} != {mhash}")
    expected_sha = entry.get("sha256")
    _check(_is_hex_sha256(expected_sha), f"Invalid resume SHA for {key}")
    p = Path(entry["path"])
    _check(p.is_file(), f"Missing resume file: {p}")

    # Single-FD read + hash + load to prevent TOCTOU races
    raw_bytes = p.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    _check(actual_sha == expected_sha, f"Resume SHA mismatch: {p}")
    obj = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
    del raw_bytes

    _check(isinstance(obj, dict) and obj.get("manifest_hash") == mhash, f"Resume manifest mismatch in {p}")
    raw_step, raw_entry_step, raw_gen, raw_cursor = obj.get("step"), entry.get("step"), entry.get("gen"), obj.get("cursor")
    _check(
        _is_strict_int(raw_step) and _is_strict_int(raw_entry_step) and _is_strict_int(raw_gen) and _is_strict_int(raw_cursor),
        f"Non-integer resume fields in {p}",
    )
    _check(raw_gen >= 1 and 0 < raw_step <= total_steps and raw_step == raw_entry_step, f"Invalid resume step {raw_step}")
    _check(raw_cursor == raw_step * grad_accum * micro_bs, "Resume cursor mismatch")
    _check(isinstance(obj.get("optimizer", {}).get("state", {}), dict) and len(obj["optimizer"]["state"]) > 0, "Empty optimizer state")
    _check(math.isfinite(float(obj.get("final_train_loss", float("nan")))), "Non-finite final_train_loss in resume")
    _check(isinstance(obj.get("compiled"), bool), "Resume payload missing boolean compiled flag")
    obj["trajectory"] = _validate_trajectory_prefix(obj.get("trajectory"), traj_steps, raw_step, batch_tokens)
    return obj


@torch.no_grad()
def _eval_traj_milestone(
    model: OfficialGDN2LM,
    label: str,
    step_done: int,
    batch_tokens: int,
    val_arr: np.ndarray,
    lambada_items: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    try:
        v = eval_val_and_bigram(model, val_arr, seq_len=1024, batch_size=8, device=device)
        lam = eval_lambada(model, lambada_items, max_seq_len=1024, batch_size=16, device=device)
    finally:
        model.train(was_training)
    pt = {
        "step": int(step_done),
        "tokens": int(step_done * batch_tokens),
        "val_loss": v["val_loss"],
        "val_ppl": v["val_ppl"],
        "bigram_ind_loss": v["bigram_ind_loss"],
        "lambada_ppl": lam["ppl"],
        "lambada_acc": lam["acc"],
    }
    print(
        f"  [Traj {label}] {pt['tokens']/1e6:6.1f}M tok | Val={pt['val_ppl']:.2f} | "
        f"Bigram={_fmt_opt(pt['bigram_ind_loss'])} | LAM={pt['lambada_ppl']:.1f} ({pt['lambada_acc']*100:.1f}%)",
        flush=True,
    )
    return pt


@torch.no_grad()
def _eval_extrapolation_per_length(
    model: OfficialGDN2LM,
    val_arr: np.ndarray,
    lengths: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 32768),
    device: torch.device | None = None,
    max_tokens: int = 262_144,
) -> dict[str, dict[str, Any]]:
    """Evaluate 1K..32K one length at a time, validating both NLL/PPL AND state_norm finiteness cleanly."""
    out: dict[str, dict[str, Any]] = {}
    for L in lengths:
        try:
            res = eval_length_extrapolation(model, val_arr, lengths=(L,), device=device, max_tokens=max_tokens)
            entry = dict(res[str(L)])
            sn = entry.get("state_norm")
            if sn is not None and not math.isfinite(float(sn)):
                entry["state_norm"] = None
                entry["state_norm_non_finite"] = True
                entry["state_norm_raw"] = str(sn)
                print(f"  [WARN] Non-finite state_norm at L={L}: {sn} (PPL={entry.get('ppl')})", flush=True)
            out[str(L)] = entry
        except FloatingPointError as e:
            out[str(L)] = {"loss": None, "ppl": None, "state_norm": None, "non_finite": True, "error": str(e)}
            print(f"  [WARN] Non-finite extrapolation at L={L}: {e}", flush=True)
    return out


def _extract_metrics_for_summary(rec: dict[str, Any]) -> dict[str, float | None]:
    zs = rec.get("zeroshot", {})
    zs_norm = (
        float(np.mean([zs[k]["acc_norm"] for k in ("piqa", "hellaswag", "winogrande", "arc_easy")]))
        if len(zs) == 4
        else None
    )
    zs_raw = (
        float(np.mean([zs[k]["acc"] for k in ("piqa", "hellaswag", "winogrande", "arc_easy")]))
        if len(zs) == 4
        else None
    )
    e32 = rec.get("extrapolation", {}).get("32768", {})
    p32 = e32.get("ppl")
    sn32 = e32.get("state_norm")
    return {
        "val_loss": float(rec["val"]["val_loss"]),
        "val_ppl": float(rec["val"]["val_ppl"]),
        "bigram_ind_loss": float(rec["val"]["bigram_ind_loss"]) if rec["val"]["bigram_ind_loss"] is not None else None,
        "copy_512_loss": float(rec["copy_probe"]["512"]["loss"]),
        "copy_1024_loss": float(rec["copy_probe"]["1024"]["loss"]),
        "copy_2048_loss": float(rec["copy_probe"]["2048"]["loss"]),
        "ppl_32k": float(p32) if (p32 is not None and math.isfinite(float(p32))) else None,
        "state_norm_32k": float(sn32) if (sn32 is not None and math.isfinite(float(sn32))) else None,
        "wikitext103_ppl": float(rec["wikitext103"]["ppl"]),
        "lambada_ppl": float(rec["lambada"]["ppl"]),
        "lambada_acc": float(rec["lambada"]["acc"]),
        "zeroshot_norm_avg": zs_norm,
        "zeroshot_raw_avg": zs_raw,
    }


def _recompute_suite1_summary(doc: dict[str, Any]) -> dict[str, Any]:
    runs = doc.get("runs", {})
    done_pairs: list[tuple[int, dict[str, Any]]] = []
    for rk, r in runs.items():
        if isinstance(r, dict) and r.get("status") == "done" and rk.startswith("gdn2_official_seed"):
            sd = int(r["config"]["seed"])
            done_pairs.append((sd, r))
    done_pairs.sort(key=lambda x: x[0])
    if not done_pairs:
        return {}

    ms = [(sd, _extract_metrics_for_summary(r)) for sd, r in done_pairs]
    agg: dict[str, Any] = {"seeds": [sd for sd, _ in done_pairs], "n_seeds": len(done_pairs)}
    for k in ms[0][1]:
        pairs = [(sd, x[k]) for sd, x in ms if x[k] is not None and math.isfinite(float(x[k]))]
        if not pairs:
            agg[k] = None
        else:
            vals = [float(v) for _, v in pairs]
            agg[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                "n": len(vals),
                "seeds": [sd for sd, _ in pairs],
                "values": vals,
            }
    return agg


def _save_final_checkpoint(
    ck_file: Path,
    model: OfficialGDN2LM,
    mhash: str,
    run_key: str,
    seed: int,
    nvlabs_prov: dict[str, str],
) -> str:
    _mkdir_durable(ck_file.parent)
    tmp_ck = ck_file.with_name(f".{ck_file.name}.tmp.{os.getpid()}")
    try:
        torch.save(
            {
                "manifest_hash": mhash,
                "mixer": "gdn2_official",
                "model": run_key,
                "seed": int(seed),
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "n_layers": model.n_layers,
                "d_ff": model.d_ff,
                "vocab_size": model.vocab_size,
                "nvlabs_commit": nvlabs_prov["commit"],
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            },
            tmp_ck,
        )
        with open(tmp_ck, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_ck, ck_file)
        _fsync_dir(ck_file.parent)
    except BaseException:
        tmp_ck.unlink(missing_ok=True)
        raise
    return _sha256_file_stream(ck_file)


def _train_and_eval_single_run(
    *,
    suite_name: str,
    out_path: Path,
    merge_lock: Path,
    run_key: str,
    ckpt_filename: str,
    seed: int,
    total_tokens_target: int,
    traj_steps: tuple[int, ...],
    train_mm: np.memmap,
    train_cache_digest: str,
    eval_cache_hash: str,
    val_arr: np.ndarray,
    wiki_arr: np.ndarray,
    lambada_items: list[dict[str, Any]],
    device: torch.device,
    use_compile: bool,
    grad_checkpointing: bool,
    dry_run_steps: int | None = None,
) -> None:
    rt = _runtime_meta()
    env = _device_info(device)

    seq_len = 1024
    batch_tokens = 65_536
    micro_bs = 4
    _check(batch_tokens % (micro_bs * seq_len) == 0, "batch_tokens divisibility failed")
    grad_accum = batch_tokens // (micro_bs * seq_len)
    total_steps = math.ceil(total_tokens_target / batch_tokens)
    if dry_run_steps is not None:
        total_steps = int(dry_run_steps)
        traj_steps = ()
    traj_set = set(traj_steps)
    if traj_steps:
        _check(traj_steps[-1] == total_steps, f"traj_steps[-1]={traj_steps[-1]} != total_steps={total_steps}")

    cfg: dict[str, Any] = {
        "suite": suite_name,
        "model": "gdn2_official",
        "run_key": run_key,
        "seed": int(seed),
        "d_model": 768,
        "n_heads": 12,
        "n_layers": 12,
        "head_dim": 64,
        "expand_v": 1.0,
        "allow_neg_eigval": False,
        "use_short_conv": True,
        "conv_size": 4,
        "conv_bias": False,
        "norm_eps": 1e-5,
        "beta_guard": True,
        "seq_len": seq_len,
        "total_tokens": total_steps * batch_tokens,
        "batch_tokens": batch_tokens,
        "micro_bs": micro_bs,
        "grad_checkpointing": bool(grad_checkpointing),
        "lr_max": 6e-4,
        "weight_decay": 0.1,
        "betas": [0.9, 0.95],
        "grad_clip": 1.0,
        "warmup_frac": 0.05,
        "min_lr_ratio": 0.1,
        "compile": bool(use_compile),
        "train_cache_digest": train_cache_digest,
        "eval_cache_hash": eval_cache_hash,
        "nvlabs_commit": rt["nvlabs_provenance"]["commit"],
        "gdn2_py_sha256": rt["nvlabs_provenance"]["gdn2_py_sha256"],
        "chunk_gdn2_py_sha256": rt["nvlabs_provenance"]["chunk_gdn2_py_sha256"],
        "source_hash": STARTUP_HASH,
        "gpu": env.get("device_name", "cpu"),
        "uuid": env.get("gpu_uuid", ""),
        "torch": rt["torch_version"],
        "triton": rt["triton_version"],
        "cuda": rt["cuda_version"],
        "fla": rt["fla_version"],
    }
    mhash = hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]

    if dry_run_steps is None:
        with _json_merge_lock(merge_lock):
            doc = _read_json_or_empty(out_path)
            prev = doc.get("runs", {}).get(run_key)
        if isinstance(prev, dict) and prev.get("status") == "done":
            if prev.get("manifest_hash") != mhash:
                raise RuntimeError(f"Incompatible completed record for {run_key}: {prev.get('manifest_hash')} != {mhash}")
            ck_p = Path(str(prev.get("checkpoint", "")))
            ck_sha_exp = prev.get("checkpoint_sha256")
            if not (ck_p.is_file() and _is_hex_sha256(ck_sha_exp) and _sha256_file_stream(ck_p) == ck_sha_exp):
                raise RuntimeError(f"Completed record {run_key} has missing/corrupted checkpoint: {ck_p}")
            print(f"[{suite_name}] Skipping already-completed {run_key} (checkpoint SHA verified)", flush=True)
            return

    seed_everything(seed)
    model = build_official_gdn2_lm(
        vocab_size=VOCAB_SIZE,
        d_model=768,
        n_heads=12,
        n_layers=12,
        grad_checkpointing=grad_checkpointing,
    ).to(device)
    total_params, non_emb_params = model.count_params()
    optimizer = make_official_gdn2_optimizer(model, lr=6e-4, weight_decay=0.1)
    loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=seed)

    rkey = f"{suite_name}_{run_key}"
    ck = (
        None
        if dry_run_steps is not None
        else _load_resume(out_path, merge_lock, rkey, mhash, total_steps, grad_accum, micro_bs, traj_steps, batch_tokens)
    )
    start_step = int(ck["step"]) if ck is not None else 0
    ckpt_compiled = bool(ck["compiled"]) if (ck is not None and "compiled" in ck) else None

    compiled_ok = False
    if start_step < total_steps and use_compile:
        _check(device.type == "cuda", "--compile requires CUDA")
        if ckpt_compiled is not None:
            _check(ckpt_compiled is True, f"Resume for {run_key} has compiled=False but --compile requested")
        torch._dynamo.reset()
        with torch.random.fork_rng(devices=[device]):
            model.compile_blocks()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            xw = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
            yw = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                lw = F.cross_entropy(model(xw).float().reshape(-1, VOCAB_SIZE), yw.reshape(-1))
            _check(bool(torch.isfinite(lw).item()), "Non-finite compile warmup loss")
            lw.backward()
            for pn, p in model.named_parameters():
                _check(p.grad is not None and bool(torch.isfinite(p.grad).all().item()), f"Non-finite warmup grad: {pn}")
            optimizer.zero_grad(set_to_none=True)
            del xw, yw, lw
            torch.cuda.synchronize(device)
        compiled_ok = True
    elif ckpt_compiled is not None:
        _check(ckpt_compiled is bool(use_compile), f"Resume compile flag mismatch for {run_key}")
        compiled_ok = ckpt_compiled

    train_wall_s, steady_steps, steady_s, peak_mb = 0.0, 0, 0.0, 0.0
    last_loss = float("nan")
    trajectory: list[dict[str, Any]] = []
    if ck is not None:
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        loader.cursor = int(ck["cursor"])
        train_wall_s = float(ck.get("elapsed_s", 0.0))
        steady_steps = int(ck.get("steady_steps", 0))
        steady_s = float(ck.get("steady_s", 0.0))
        peak_mb = float(ck.get("peak_vram_mb", 0.0))
        last_loss = float(ck["final_train_loss"])
        trajectory = list(ck["trajectory"])
        _restore_rng(ck["rng"], device)
        del ck
        gc.collect()
        print(f"[{suite_name} {run_key}] Resumed from step {start_step}/{total_steps}", flush=True)

    def _save_resume(step_done: int) -> None:
        nonlocal peak_mb
        if dry_run_steps is not None:
            return
        _check_all_finite_params_and_opt(model, optimizer, step_done)
        cpeak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        peak_mb = max(peak_mb, cpeak)
        _commit_resume(
            out_path,
            merge_lock,
            rkey,
            step_done,
            mhash,
            {
                "manifest_hash": mhash,
                "compiled": compiled_ok,
                "step": step_done,
                "cursor": loader.cursor,
                "elapsed_s": train_wall_s,
                "steady_steps": steady_steps,
                "steady_s": steady_s,
                "peak_vram_mb": peak_mb,
                "final_train_loss": last_loss,
                "trajectory": trajectory,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "rng": _capture_rng(device),
            },
        )

    def _record_nonfinite_failure(step_idx: int, phase: str, err: BaseException) -> None:
        if dry_run_steps is not None:
            return
        with _json_merge_lock(merge_lock):
            doc = _read_json_or_empty(out_path)
            doc["meta"] = {"suite": suite_name, **rt}
            doc.setdefault("runs", {})[run_key] = {
                "status": "failed_nonfinite",
                "manifest_hash": mhash,
                "config": cfg,
                "env": env,
                "failed_phase": phase,
                "failed_step": int(step_idx),
                "tokens_before_failure": int(max(0, step_idx - 1) * batch_tokens),
                "last_finite_train_loss": last_loss if math.isfinite(last_loss) else None,
                "error": str(err),
                "trajectory": trajectory,
            }
            _atomic_write_json(out_path, doc)

    # Complete pending trajectory eval if resumed right after step save
    if start_step in traj_set and not any(int(pt["step"]) == start_step for pt in trajectory):
        trajectory.append(_eval_traj_milestone(model, run_key, start_step, batch_tokens, val_arr, lambada_items, device))
        _save_resume(start_step)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    print(
        f"[{suite_name}] START {run_key} | d_ff={model.d_ff} non_emb={non_emb_params:,} ({non_emb_params/1e6:.2f}M) "
        f"total={total_params/1e6:.2f}M grad_ckpt={model.grad_checkpointing} | "
        f"steps={start_step}->{total_steps} ({total_steps*batch_tokens/1e6:.2f}M tok) compiled={compiled_ok}",
        flush=True,
    )

    warm_step = start_step + 5
    model.train()
    for step in range(start_step, total_steps):
        t_step0 = time.perf_counter()
        lr = get_cosine_lr(step, total_steps, 6e-4)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        la = 0.0
        try:
            for _ in range(grad_accum):
                inp, tgt = loader.next_batch(micro_bs)
                inp = inp.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(inp).float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1))
                lv = float(loss.item())
                if not math.isfinite(lv):
                    raise NonFiniteNumericalError(f"Non-finite loss={lv} at step {step + 1}")
                (loss / grad_accum).backward()
                la += lv / grad_accum
            try:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
            except RuntimeError as clip_err:
                if "non-finite" in str(clip_err).lower():
                    raise NonFiniteNumericalError(f"Non-finite gradient norm at step {step + 1}: {clip_err}") from clip_err
                raise
            if not math.isfinite(gn):
                raise NonFiniteNumericalError(f"Non-finite grad_norm={gn} at step {step + 1}")
            optimizer.step()
        except NonFiniteNumericalError as e:
            _record_nonfinite_failure(step + 1, "train_step", e)
            raise

        torch.cuda.synchronize(device)
        step_dt = time.perf_counter() - t_step0

        last_loss = la
        done = step + 1
        train_wall_s += step_dt
        if done > warm_step:
            steady_steps += 1
            steady_s += step_dt

        log_every = 10 if dry_run_steps is not None else 500
        if done % log_every == 0 or done == total_steps:
            try:
                _check_all_finite_params_and_opt(model, optimizer, done)
            except NonFiniteNumericalError as e:
                _record_nonfinite_failure(done, "post_optimizer_check", e)
                raise
            tps = (
                (steady_steps * batch_tokens) / steady_s
                if (steady_steps > 0 and steady_s > 0)
                else (done * batch_tokens) / max(1e-6, train_wall_s)
            )
            cpeak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
            print(
                f"  [{suite_name} {run_key}] step {done:5d}/{total_steps} ({done*batch_tokens/1e6:6.2f}M tok) | "
                f"loss={la:.4f} | lr={lr:.2e} | gn={gn:.2f} | {tps/1e3:5.1f}k tok/s | vram={cpeak:.0f}MiB",
                flush=True,
            )

        if done in traj_set:
            _save_resume(done)
            try:
                trajectory.append(_eval_traj_milestone(model, run_key, done, batch_tokens, val_arr, lambada_items, device))
            except FloatingPointError as e:
                _record_nonfinite_failure(done, "trajectory_eval", e)
                raise
            _save_resume(done)
        elif done % 1000 == 0 and done < total_steps:
            _save_resume(done)

    torch.cuda.synchronize(device)
    steady_tps = (
        (steady_steps * batch_tokens) / steady_s
        if (steady_steps > 0 and steady_s > 0)
        else (total_steps * batch_tokens) / max(1e-6, train_wall_s)
    )
    peak_mb = max(peak_mb, round(torch.cuda.max_memory_allocated(device) / (1024**2), 1))

    if dry_run_steps is not None:
        est_300m_h = (300_023_808 / max(1.0, steady_tps)) / 3600.0
        est_1b_h = (1_000_013_824 / max(1.0, steady_tps)) / 3600.0
        print(
            f"[DRY-RUN DONE {run_key}] steady={steady_tps/1e3:.2f}k tok/s | peak_vram={peak_mb:.1f} MiB | "
            f"est 300M={est_300m_h:.2f}h | est 1B={est_1b_h:.2f}h",
            flush=True,
        )
        del optimizer, model
        gc.collect()
        torch.cuda.empty_cache()
        return

    _check_all_finite_params_and_opt(model, optimizer, total_steps)
    del optimizer
    model.clear_compiled_blocks()
    gc.collect()
    torch.cuda.empty_cache()

    ck_file = CKPT_OFF_DIR / ckpt_filename
    ck_sha = _save_final_checkpoint(ck_file, model, mhash, run_key, seed, rt["nvlabs_provenance"])

    _check(verify_cache_manifest(CACHE_DIR) == eval_cache_hash, "Eval cache manifest changed during training!")

    t_eval0 = time.perf_counter()
    model.eval()
    val_res = eval_val_and_bigram(model, val_arr, seq_len=1024, batch_size=8, device=device)
    copy_res = eval_copy_probe(model, val_arr, lengths=(512, 1024, 2048), n_samples=16, device=device)
    extrap_res = _eval_extrapolation_per_length(
        model, val_arr, lengths=(1024, 2048, 4096, 8192, 16384, 32768), device=device, max_tokens=262_144
    )
    wiki_res = eval_wikitext103(model, wiki_arr, seq_len=1024, batch_size=8, device=device)
    lam_res = eval_lambada(model, lambada_items, max_seq_len=1024, batch_size=16, device=device)
    zs_res = eval_zeroshot_benchmarks(model, CACHE_DIR, max_seq_len=1024, batch_size=32, device=device)
    eval_time_s = round(time.perf_counter() - t_eval0, 2)

    record = {
        "status": "done",
        "manifest_hash": mhash,
        "config": cfg,
        "env": env,
        "checkpoint": str(ck_file),
        "checkpoint_sha256": ck_sha,
        "train": {
            "model": "gdn2_official",
            "seed": int(seed),
            "d_ff": model.d_ff,
            "grad_checkpointing": bool(model.grad_checkpointing),
            "total_params": total_params,
            "non_emb_params": non_emb_params,
            "steps_run": total_steps,
            "tokens_trained": total_steps * batch_tokens,
            "compiled": compiled_ok,
            "final_train_loss": round(last_loss, 5),
            "wall_time_s": round(train_wall_s, 2),
            "steady_tok_s": round(steady_tps, 1),
            "peak_vram_mb": peak_mb,
            "trajectory": trajectory,
        },
        "eval_time_s": eval_time_s,
        "val": val_res,
        "copy_probe": copy_res,
        "extrapolation": extrap_res,
        "wikitext103": wiki_res,
        "lambada": lam_res,
        "zeroshot": zs_res,
    }

    stale: Any = None
    with _json_merge_lock(merge_lock):
        doc = _read_json_or_empty(out_path)
        doc["meta"] = {"suite": suite_name, **rt}
        doc.setdefault("runs", {})[run_key] = record
        stale = doc.get("resume_state", {}).pop(rkey, None)
        if suite_name == "gdn2_official_suite1":
            doc["summary"] = _recompute_suite1_summary(doc)
        _atomic_write_json(out_path, doc)

    if isinstance(stale, dict) and stale.get("path"):
        Path(stale["path"]).unlink(missing_ok=True)
        _fsync_dir(RESUME_OFF_DIR)

    s32 = extrap_res.get("32768", {})
    zs_avg = float(np.mean([zs_res[k]["acc_norm"] for k in ("piqa", "hellaswag", "winogrande", "arc_easy")])) * 100.0
    print(
        f"[{suite_name} DONE {run_key}] Val={val_res['val_ppl']:.2f} | 32K={_fmt_opt(s32.get('ppl'), '.2f')} "
        f"(||S||={_fmt_opt(s32.get('state_norm'), '.1f')}) | Bigram={_fmt_opt(val_res['bigram_ind_loss'])} | "
        f"Copy512={copy_res['512']['loss']:.3f} Copy2K={copy_res['2048']['loss']:.3f} | "
        f"WT103={wiki_res['ppl']:.2f} | LAM={lam_res['ppl']:.1f} ({lam_res['acc']*100:.1f}%) | "
        f"ZS={zs_avg:.2f}% | {steady_tps/1e3:.1f}k tok/s | eval={eval_time_s:.1f}s",
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()


def run_suite1_300m(
    seeds: tuple[int, ...],
    device: torch.device,
    use_compile: bool,
    grad_checkpointing: bool,
    dry_run_steps: int | None = None,
) -> None:
    merge_lock = RESULTS_DIR / ".merge_gdn2_official_suite1.lock"
    for seed in seeds:
        run_key = f"gdn2_official_seed{seed}"
        run_lock = RESULTS_DIR / f".exec_gdn2_official_suite1_s{seed}.lock"
        with _suite_and_gpu_lock(run_lock, device):
            cache_hash = verify_cache_manifest(CACHE_DIR)
            train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
            _train_and_eval_single_run(
                suite_name="gdn2_official_suite1",
                out_path=OUT_SUITE1,
                merge_lock=merge_lock,
                run_key=run_key,
                ckpt_filename=f"suite1_{run_key}.pt",
                seed=seed,
                total_tokens_target=300_000_000,
                traj_steps=TRAJ_STEPS_300M,
                train_mm=train_mm,
                train_cache_digest=cache_hash,
                eval_cache_hash=cache_hash,
                val_arr=val_arr,
                wiki_arr=wiki_arr,
                lambada_items=lambada_items,
                device=device,
                use_compile=use_compile,
                grad_checkpointing=grad_checkpointing,
                dry_run_steps=dry_run_steps,
            )


def run_scaling_1b(
    device: torch.device,
    use_compile: bool,
    grad_checkpointing: bool,
    dry_run_steps: int | None = None,
) -> None:
    merge_lock = RESULTS_DIR / ".merge_gdn2_official_scaling1b.lock"
    run_lock = RESULTS_DIR / ".exec_gdn2_official_scaling1b_s42.lock"
    with _suite_and_gpu_lock(run_lock, device):
        eval_cache_hash = verify_cache_manifest(CACHE_DIR)
        with _open_verified_1b_cache() as (train_1b_sha, train_mm):
            _, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
            _train_and_eval_single_run(
                suite_name="gdn2_official_scaling1b",
                out_path=OUT_SCALING1B,
                merge_lock=merge_lock,
                run_key="gdn2_official_1b_seed42",
                ckpt_filename="scaling1b_gdn2_official_seed42.pt",
                seed=42,
                total_tokens_target=SCALING_1B_TOTAL_TOKENS,
                traj_steps=TRAJ_STEPS_1B,
                train_mm=train_mm,
                train_cache_digest=train_1b_sha,
                eval_cache_hash=eval_cache_hash,
                val_arr=val_arr,
                wiki_arr=wiki_arr,
                lambada_items=lambada_items,
                device=device,
                use_compile=use_compile,
                grad_checkpointing=grad_checkpointing,
                dry_run_steps=dry_run_steps,
            )


def _resolve_completed_checkpoint_record(tag: str) -> tuple[Path, str, str]:
    """Resolve checkpoint path & pinned SHA-256 exclusively from completed training result records."""
    spec_map: dict[str, tuple[Path, Path, str]] = {
        "gdn2_official_300m_s42": (OUT_SUITE1, RESULTS_DIR / ".merge_gdn2_official_suite1.lock", "gdn2_official_seed42"),
        "gdn2_official_300m_s123": (OUT_SUITE1, RESULTS_DIR / ".merge_gdn2_official_suite1.lock", "gdn2_official_seed123"),
        "gdn2_official_300m_s456": (OUT_SUITE1, RESULTS_DIR / ".merge_gdn2_official_suite1.lock", "gdn2_official_seed456"),
        "gdn2_official_1b_s42": (OUT_SCALING1B, RESULTS_DIR / ".merge_gdn2_official_scaling1b.lock", "gdn2_official_1b_seed42"),
    }
    _check(tag in spec_map, f"Unknown Exp 4 checkpoint tag: {tag}")
    res_path, mlock, run_key = spec_map[tag]
    with _json_merge_lock(mlock):
        doc = _read_json_or_empty(res_path)
        rec = doc.get("runs", {}).get(run_key)
    _check(
        isinstance(rec, dict) and rec.get("status") == "done",
        f"Exp 4 tag {tag} requires completed training record '{run_key}' in {res_path}",
    )
    ck_path = Path(str(rec.get("checkpoint", "")))
    ck_sha = str(rec.get("checkpoint_sha256", ""))
    train_mhash = str(rec.get("manifest_hash", ""))
    _check(ck_path.is_file() and _is_hex_sha256(ck_sha), f"Invalid checkpoint record for {tag}: {ck_path}")
    return ck_path, ck_sha, train_mhash


def _assert_no_oom(obj: Any, path: str = "root") -> None:
    """Ensure recurrent Exp 4 evaluation did not silently record any OOM entry as 'done'."""
    if isinstance(obj, dict):
        if obj.get("oom") is True:
            raise RuntimeError(f"Unexpected CUDA OOM in recurrent Exp 4 result at {path}")
        for k, v in obj.items():
            _assert_no_oom(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_oom(v, f"{path}[{i}]")


def _assert_all_json_finite(obj: Any, path: str = "root") -> None:
    """Recursively verify no NaN or +/-inf leaked into an Exp 4 evaluation result before publishing."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise NonFiniteNumericalError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_json_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_json_finite(v, f"{path}[{i}]")


def run_exp4_official(
    checkpoint_tags: tuple[str, ...],
    device: torch.device,
    n_examples: int = 128,
) -> None:
    """Run exact Experiment 4 (Part A identical-suffix + Part B spaced retrieval) on completed official GDN-2 checkpoints."""
    from exp4_long_context_eval import (
        LONG_VAL_BIN,
        LONG_VAL_LOCK,
        LONG_VAL_META,
        _build_part_a_windows,
        _build_part_b_retrieval,
        _eval_part_a_model,
        _eval_part_b_model,
        prepare_disjoint_long_val_cache,
    )

    merge_lock = RESULTS_DIR / ".merge_gdn2_official_exp4.lock"
    rt = _runtime_meta()

    for tag in checkpoint_tags:
        run_lock = RESULTS_DIR / f".exec_gdn2_official_exp4_{tag}.lock"
        with _suite_and_gpu_lock(run_lock, device):
            # 1. Resolve completed training record & read+hash+load checkpoint from a single atomic buffer (zero TOCTOU)
            ck_path, expected_ck_sha, train_mhash = _resolve_completed_checkpoint_record(tag)
            raw_ck = ck_path.read_bytes()
            actual_ck_sha = hashlib.sha256(raw_ck).hexdigest()
            _check(actual_ck_sha == expected_ck_sha, f"Checkpoint SHA mismatch for {tag}: {actual_ck_sha} != {expected_ck_sha}")

            # 2. Verify and read long-val cache snapshot under LONG_VAL_LOCK and assert exact match to verified prep metadata
            prep_meta = prepare_disjoint_long_val_cache(force_rebuild=False)
            with open(LONG_VAL_LOCK, "a+") as lv_fd:
                fcntl.flock(lv_fd.fileno(), fcntl.LOCK_SH)
                try:
                    long_meta = json.loads(LONG_VAL_META.read_text(encoding="utf-8"))
                    _check(
                        long_meta == prep_meta,
                        "Long-val metadata changed between preparation verification and locked snapshot read!",
                    )
                    raw_val = LONG_VAL_BIN.read_bytes()
                    actual_val_sha = hashlib.sha256(raw_val).hexdigest()
                    _check(
                        actual_val_sha == long_meta.get("sha256"),
                        f"Long-val binary SHA mismatch under lock: {actual_val_sha} != {long_meta.get('sha256')}",
                    )
                    arr = np.frombuffer(raw_val, dtype=np.uint16).copy()
                    del raw_val
                finally:
                    fcntl.flock(lv_fd.fileno(), fcntl.LOCK_UN)

            cfg = {
                "suite": "gdn2_official_exp4",
                "tag": tag,
                "train_manifest_hash": train_mhash,
                "checkpoint_sha256": actual_ck_sha,
                "long_val_sha256": long_meta["sha256"],
                "n_examples": int(n_examples),
                "nvlabs_commit": rt["nvlabs_provenance"]["commit"],
                "source_hash": STARTUP_HASH,
            }
            mhash = hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]

            with _json_merge_lock(merge_lock):
                doc = _read_json_or_empty(OUT_EXP4)
                prev = doc.get("models", {}).get(tag)
            if isinstance(prev, dict) and prev.get("status") == "done" and prev.get("manifest_hash") == mhash:
                print(f"[Exp4-Official] Skipping already-completed {tag}", flush=True)
                continue

            part_a = _build_part_a_windows(arr, long_meta, n_packed=n_examples, suffix_len=512)
            part_b = _build_part_b_retrieval(arr, n_per_dist=n_examples, needle_len=8)
            del arr

            ck = torch.load(io.BytesIO(raw_ck), map_location="cpu", weights_only=True)
            del raw_ck
            model = build_official_gdn2_lm(
                vocab_size=int(ck.get("vocab_size", VOCAB_SIZE)),
                d_model=int(ck["d_model"]),
                n_heads=int(ck["n_heads"]),
                n_layers=int(ck["n_layers"]),
                d_ff=int(ck["d_ff"]),
                grad_checkpointing=False,
            ).to(device)
            model.load_state_dict(ck["state_dict"], strict=True)
            model.eval()
            tot_p, ne_p = model.count_params()

            t0 = time.perf_counter()
            try:
                pa_res = _eval_part_a_model(model, tag, is_transformer=False, part_a=part_a, device=device)
                _assert_no_oom(pa_res, f"exp4.{tag}.part_a")
                _assert_all_json_finite(pa_res, f"exp4.{tag}.part_a")
                pb_res = _eval_part_b_model(model, tag, is_transformer=False, part_b=part_b, needle_len=8, device=device)
                _assert_no_oom(pb_res, f"exp4.{tag}.part_b")
                _assert_all_json_finite(pb_res, f"exp4.{tag}.part_b")
            except FloatingPointError as e:
                with _json_merge_lock(merge_lock):
                    doc = _read_json_or_empty(OUT_EXP4)
                    doc["meta"] = {
                        "suite": "gdn2_official_exp4",
                        "long_val_meta_path": str(LONG_VAL_META),
                        "long_val_sha256": long_meta["sha256"],
                        "n_examples": int(n_examples),
                        **rt,
                    }
                    doc.setdefault("models", {})[tag] = {
                        "status": "failed_nonfinite",
                        "manifest_hash": mhash,
                        "checkpoint": str(ck_path),
                        "checkpoint_sha256": actual_ck_sha,
                        "error": str(e),
                    }
                    _atomic_write_json(OUT_EXP4, doc)
                raise

            elapsed = round(time.perf_counter() - t0, 2)
            with _json_merge_lock(merge_lock):
                doc = _read_json_or_empty(OUT_EXP4)
                doc["meta"] = {
                    "suite": "gdn2_official_exp4",
                    "long_val_meta_path": str(LONG_VAL_META),
                    "long_val_sha256": long_meta["sha256"],
                    "n_examples": int(n_examples),
                    **rt,
                }
                doc.setdefault("models", {})[tag] = {
                    "status": "done",
                    "manifest_hash": mhash,
                    "train_manifest_hash": train_mhash,
                    "checkpoint": str(ck_path),
                    "checkpoint_sha256": actual_ck_sha,
                    "d_ff": model.d_ff,
                    "total_params": tot_p,
                    "non_emb_params": ne_p,
                    "env": _device_info(device),
                    "eval_time_s": elapsed,
                    "part_a_identical_suffix": pa_res,
                    "part_b_distance_retrieval": pb_res,
                }
                _atomic_write_json(OUT_EXP4, doc)

            print(f"[Exp4-Official DONE {tag}] elapsed={elapsed:.1f}s", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Official NVIDIA GDN-2 Baseline Runner")
    parser.add_argument(
        "--suite",
        type=str,
        required=True,
        choices=("verify", "suite1_300m", "scaling_1b", "exp4"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--exp4-tags",
        nargs="+",
        type=str,
        default=["gdn2_official_300m_s42"],
    )
    parser.add_argument("--gpu", type=str, default="gpu1", choices=("gpu1", "gpu0"))
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--dry-run-steps", type=int, default=None)
    parser.add_argument("--n-examples", type=int, default=128)
    args = parser.parse_args()

    # Fail fast on incompatible Triton/FLA runtime before touching GPU locks or data caches
    verify_triton_block_ptr_runtime()
    device = setup_and_verify_gpu(args.gpu)

    if args.suite == "verify":
        vlock = RESULTS_DIR / f".exec_gdn2_official_verify_{args.gpu}.lock"
        with _suite_and_gpu_lock(vlock, device):
            verify_official_gdn2(device)
        return

    if args.suite == "suite1_300m":
        run_suite1_300m(
            tuple(args.seeds),
            device=device,
            use_compile=args.compile,
            grad_checkpointing=args.grad_ckpt,
            dry_run_steps=args.dry_run_steps,
        )
    elif args.suite == "scaling_1b":
        run_scaling_1b(
            device=device,
            use_compile=args.compile,
            grad_checkpointing=args.grad_ckpt,
            dry_run_steps=args.dry_run_steps,
        )
    elif args.suite == "exp4":
        run_exp4_official(
            tuple(args.exp4_tags),
            device=device,
            n_examples=args.n_examples,
        )


if __name__ == "__main__":
    main()

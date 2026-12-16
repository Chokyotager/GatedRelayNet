"""Suite 1 Multi-Seed Extension (seeds 123, 456) for Headline 125M Models: GRN-v3, Transformer, GDN-2.

Completes n=3 seed statistics (mean +/- std combining seed=42 from `results/grn_v3_probe.json` and
`results/suite1.json` with seeds 123 and 456 here) at exact Suite 1 protocol:
  - d=768, H=12, L=12, seq_len=1024, chunk_size=64, 300,023,808 tokens (4,578 steps x 65,536 tok/step)
  - AdamW (betas=(0.9, 0.95), wd=0.1, grad clip 1.0, 5% warmup + cosine to 0.1*lr_max, lr_max=6e-4)
  - Exact parameter matching (grn_v3 d_ff=1792, transformer d_ff=2128, gdn2 d_ff=1744 + grad_ckpt=True)
  - Full Suite 1 evaluations (Val, BigramInd, Copy 512/1K/2K, Extrap 1K..32K + ||S||_F, WT-103, LAMBADA, 4 Zero-Shot)
  - Crash-consistent generational resume every 1,000 steps + strict Dynamo compile & grad verification

Writes exclusively to `results/suite1_multiseed.json` (metrics only, no duplicate checkpoints).
Note: Extra seeds may run on GPU 0 (RTX 4070 Ti SUPER) for quality mean+/-std while seed-42 runs
on GPU 1 (RTX 4080 SUPER) and Suite 2 remain the sole apples-to-apples throughput/VRAM references.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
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
from mixers import build_lm
from run_suite import (
    RESULTS_DIR,
    VOCAB_SIZE,
    TokenBatchIterator,
    _fmt_opt,
    get_cosine_lr,
    load_cached_tokens,
    make_optimizer,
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
    build_v3_lm,
)

REPO_ROOT = Path(__file__).resolve().parent
RESUME_MS_DIR = RESULTS_DIR / "resume_s1_ms"
MODELS = ("grn_v3", "transformer", "gdn2")
EXTRA_SEEDS = (123, 456)
SOURCE_DEPS = (
    "gated_relaynet.py",
    "gated_relaynet_v3.py",
    "mixers.py",
    "evals.py",
    "run_suite.py",
    "data_prep.py",
    "v3_ablations.py",
    "run_suite1_multiseed.py",
)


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


def _build_s1_model(model_name: str) -> nn.Module:
    if model_name == "grn_v3":
        return build_v3_lm("grn_v3", VOCAB_SIZE, d_model=768, n_heads=12, n_layers=12, chunk_size=64, grad_checkpointing=False)
    return build_lm(
        model_name, VOCAB_SIZE, d_model=768, n_heads=12, n_layers=12, chunk_size=64, grad_checkpointing=(model_name == "gdn2")
    )


def _commit_resume_ms(out_path: Path, key: str, step: int, mhash: str, payload: dict[str, Any]) -> None:
    _mkdir_durable(RESUME_MS_DIR)
    doc = _read_json_or_empty(out_path)
    rmap = doc.setdefault("resume_state", {})
    prev = rmap.get(key)
    gen = (int(prev.get("gen", 0)) if isinstance(prev, dict) else 0) + 1

    ck_p = RESUME_MS_DIR / f".resume_{key}_step{step:06d}_g{gen:04d}.pt"
    tmp_p = RESUME_MS_DIR / f".resume_{key}_step{step:06d}_g{gen:04d}.pt.tmp.{os.getpid()}"
    try:
        torch.save(payload, tmp_p)
        with open(tmp_p, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_p, ck_p)
        _fsync_dir(RESUME_MS_DIR)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise

    sha = _sha256_file_stream(ck_p)
    rmap[key] = {"path": str(ck_p.resolve()), "sha256": sha, "step": int(step), "gen": gen, "manifest_hash": mhash}
    _atomic_write_json(out_path, doc)

    ck_res = ck_p.resolve()
    removed = False
    for cand in RESUME_MS_DIR.glob(f".resume_{key}_*"):
        if cand.resolve() != ck_res and cand.is_file():
            cand.unlink(missing_ok=True)
            removed = True
    if removed:
        _fsync_dir(RESUME_MS_DIR)


def _load_resume_ms(
    out_path: Path, key: str, mhash: str, total_steps: int, grad_accum: int, micro_bs: int
) -> dict[str, Any] | None:
    doc = _read_json_or_empty(out_path)
    rmap = doc.get("resume_state", {})
    _check(isinstance(rmap, dict), f"Malformed resume_state in {out_path}")
    if key not in rmap:
        return None
    entry = rmap[key]
    _check(isinstance(entry, dict), f"Malformed committed resume entry for {key} in {out_path}")
    if entry.get("manifest_hash") != mhash:
        raise RuntimeError(f"Incompatible multi-seed resume for {key}: {entry.get('manifest_hash')} != {mhash}")
    expected_sha = entry.get("sha256")
    _check(_is_hex_sha256(expected_sha), f"Invalid resume SHA for {key}")
    p = Path(entry["path"])
    _check(p.is_file() and _sha256_file_stream(p) == expected_sha, f"Resume SHA mismatch: {p}")

    obj = torch.load(p, map_location="cpu", weights_only=True)
    _check(isinstance(obj, dict) and obj.get("manifest_hash") == mhash, f"Resume manifest mismatch in {p}")
    raw_step, raw_entry_step, raw_gen, raw_cursor = obj.get("step"), entry.get("step"), entry.get("gen"), obj.get("cursor")
    _check(
        _is_strict_int(raw_step) and _is_strict_int(raw_entry_step) and _is_strict_int(raw_gen) and _is_strict_int(raw_cursor),
        f"Non-integer resume metadata/payload fields in {p}",
    )
    _check(raw_gen >= 1, f"Invalid resume gen {raw_gen}")
    _check(0 < raw_step <= total_steps and raw_step == raw_entry_step, f"Invalid step {raw_step}")
    _check(raw_cursor == raw_step * grad_accum * micro_bs, "Resume cursor mismatch")
    _check(isinstance(obj.get("optimizer", {}).get("state", {}), dict) and len(obj["optimizer"]["state"]) > 0, "Empty optimizer state")
    _check(math.isfinite(float(obj.get("final_train_loss", float("nan")))), "Non-finite final_train_loss in resume")
    _check(isinstance(obj.get("compiled"), bool), "Resume payload missing boolean compiled flag")
    return obj


def _load_verified_seed42_baselines(cache_hash: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load and pin seed-42 Suite 1 references once, verifying exact cache parity and capturing digests."""
    s1_p = RESULTS_DIR / "suite1.json"
    v3_p = RESULTS_DIR / "grn_v3_probe.json"
    _check(s1_p.is_file() and v3_p.is_file(), "Missing seed-42 Suite 1 baselines (suite1.json / grn_v3_probe.json)")
    s1_bytes = s1_p.read_bytes()
    v3_bytes = v3_p.read_bytes()
    s1 = json.loads(s1_bytes.decode("utf-8"))
    v3 = json.loads(v3_bytes.decode("utf-8"))
    _check(s1.get("meta", {}).get("cache_hash") == cache_hash, "Cache hash mismatch vs results/suite1.json")
    _check(v3.get("meta", {}).get("cache_hash") == cache_hash, "Cache hash mismatch vs results/grn_v3_probe.json")

    seed42_map: dict[str, dict[str, Any]] = {
        "grn_v3": v3["suite1"],
        "transformer": s1["runs"]["transformer"],
        "gdn2": s1["runs"]["gdn2"],
    }
    manifests: dict[str, str] = {}
    for m, rec in seed42_map.items():
        _check(isinstance(rec, dict) and rec.get("status") == "done", f"Seed-42 baseline {m} is not complete")
        _check(rec.get("train", {}).get("compiled") is True, f"Seed-42 baseline {m} expected compiled=True")
        mh = rec.get("manifest_hash")
        _check(isinstance(mh, str) and len(mh) >= 8, f"Seed-42 baseline {m} missing valid manifest_hash")
        manifests[m] = mh

    s1_gpu = str(s1.get("meta", {}).get("gpu", {}).get("device_name") or v3.get("meta", {}).get("gpu_name") or "")
    _check(len(s1_gpu) > 0, "Could not resolve seed-42 GPU device name from baseline metadata")
    provenance = {
        "suite1_json_sha256": hashlib.sha256(s1_bytes).hexdigest(),
        "grn_v3_probe_json_sha256": hashlib.sha256(v3_bytes).hexdigest(),
        "seed42_manifests": manifests,
        "seed42_gpu": s1_gpu,
    }
    return seed42_map, provenance


def _extract_metrics(rec: dict[str, Any]) -> dict[str, float | None]:
    zs = rec.get("zeroshot", {})
    zs_norm_avg = (
        float(np.mean([zs[k]["acc_norm"] for k in ("piqa", "hellaswag", "winogrande", "arc_easy")]))
        if len(zs) == 4
        else None
    )
    zs_raw_avg = (
        float(np.mean([zs[k]["acc"] for k in ("piqa", "hellaswag", "winogrande", "arc_easy")]))
        if len(zs) == 4
        else None
    )
    sn32 = rec["extrapolation"]["32768"].get("state_norm")
    return {
        "val_ppl": float(rec["val"]["val_ppl"]),
        "bigram_ind_loss": float(rec["val"]["bigram_ind_loss"]),
        "copy_2048_loss": float(rec["copy_probe"]["2048"]["loss"]),
        "ppl_32k": float(rec["extrapolation"]["32768"]["ppl"]),
        "state_norm_32k": float(sn32) if sn32 is not None else None,
        "wikitext103_ppl": float(rec["wikitext103"]["ppl"]),
        "lambada_ppl": float(rec["lambada"]["ppl"]),
        "lambada_acc": float(rec["lambada"]["acc"]),
        "zeroshot_norm_avg": zs_norm_avg,
        "zeroshot_raw_avg": zs_raw_avg,
    }


def _recompute_summary(
    doc: dict[str, Any],
    seed42_map: dict[str, dict[str, Any]],
    cache_hash: str,
    use_compile: bool,
) -> dict[str, Any]:
    """Aggregate seed-42 baselines with all compatible completed extra-seed runs in `doc`."""
    summary: dict[str, Any] = {}
    runs = doc.get("runs", {})
    for m in MODELS:
        recs: list[tuple[int, dict[str, Any]]] = [(42, seed42_map[m])]
        seen_seeds: set[int] = {42}
        extra_pairs: list[tuple[int, dict[str, Any]]] = []
        prefix = f"{m}_seed"
        for rk, r in runs.items():
            if not (rk.startswith(prefix) and isinstance(r, dict) and r.get("status") == "done"):
                continue
            rcfg = r.get("config", {})
            rtr = r.get("train", {})
            _check(
                rcfg.get("cache_hash") == cache_hash
                and rcfg.get("source_hash") == STARTUP_HASH
                and isinstance(rtr.get("compiled"), bool)
                and rtr.get("compiled") is True
                and use_compile is True,
                f"Incompatible completed record {rk} cannot be aggregated with compiled seed-42 baseline",
            )
            sd = rtr.get("seed")
            _check(_is_strict_int(sd) and rk == f"{m}_seed{sd}", f"Key/seed mismatch for {rk} (seed={sd!r})")
            _check(sd not in seen_seeds, f"Duplicate seed {sd} for {m} in {rk}")
            seen_seeds.add(sd)
            extra_pairs.append((sd, r))
        extra_pairs.sort(key=lambda pair: pair[0])
        recs.extend(extra_pairs)

        ms = [(sd, _extract_metrics(r)) for sd, r in recs]
        agg: dict[str, Any] = {"seeds": [sd for sd, _ in recs], "n_seeds": len(recs)}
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
        summary[m] = agg
    return summary


def run_multiseed(models: tuple[str, ...], seeds: tuple[int, ...], device: torch.device, use_compile: bool) -> None:
    out_path = RESULTS_DIR / "suite1_multiseed.json"
    exec_lock = RESULTS_DIR / ".exec_suite1_multiseed.lock"
    _check(use_compile is True, "Multi-seed Suite 1 requires compiled=True to match all compiled seed-42 baselines")
    with _suite_and_gpu_lock(exec_lock, device):
        cache_hash = verify_cache_manifest(CACHE_DIR)
        seed42_map, seed42_prov = _load_verified_seed42_baselines(cache_hash)
        existing_doc = _read_json_or_empty(out_path)
        prev_prov = existing_doc.get("meta", {}).get("seed42_provenance")
        if prev_prov is not None:
            _check(prev_prov == seed42_prov, "Seed-42 baseline provenance changed since previous suite1_multiseed.json write")
        train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)

        seq_len = 1024
        total_tokens = 300_000_000
        batch_tokens = 65_536
        micro_bs = 4
        _check(batch_tokens % (micro_bs * seq_len) == 0, "batch_tokens divisibility check failed")
        grad_accum = batch_tokens // (micro_bs * seq_len)
        total_steps = math.ceil(total_tokens / batch_tokens)  # 4,578 -> 300,023,808 tok

        schedule = [(m, s) for m in models for s in seeds]
        for model_name, seed in schedule:
            run_key = f"{model_name}_seed{seed}"
            env = _device_info(device)
            cfg = {
                "suite": "suite1_multiseed",
                "model": model_name,
                "seed": int(seed),
                "d_model": 768,
                "n_heads": 12,
                "n_layers": 12,
                "seq_len": seq_len,
                "total_tokens": total_steps * batch_tokens,
                "batch_tokens": batch_tokens,
                "micro_bs": micro_bs,
                "grad_checkpointing": bool(model_name == "gdn2"),
                "lr_max": 6e-4,
                "compile": bool(use_compile),
                "cache_hash": cache_hash,
                "source_hash": STARTUP_HASH,
                "gpu": env.get("device_name", "cpu"),
                "uuid": env.get("gpu_uuid", ""),
                "torch": env.get("torch", ""),
                "cuda": env.get("cuda", ""),
            }
            mhash = hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]

            rkey = f"s1ms_{run_key}"
            doc = _read_json_or_empty(out_path)
            prev = doc.get("runs", {}).get(run_key)
            if isinstance(prev, dict) and prev.get("status") == "done":
                prev_c = prev.get("train", {}).get("compiled")
                if prev.get("manifest_hash") == mhash and isinstance(prev_c, bool) and prev_c is bool(use_compile):
                    if RESUME_MS_DIR.is_dir() and rkey not in doc.get("resume_state", {}):
                        removed = False
                        for orphan in RESUME_MS_DIR.glob(f".resume_{rkey}_*"):
                            orphan.unlink(missing_ok=True)
                            removed = True
                        if removed:
                            _fsync_dir(RESUME_MS_DIR)
                    print(f"[Suite1-MS] Skipping already-completed {run_key}", flush=True)
                    continue
                raise RuntimeError(f"Incompatible completed record for {run_key}: {prev.get('manifest_hash')} != {mhash}")

            seed_everything(seed)
            model = _build_s1_model(model_name).to(device)
            total_params, non_emb_params = model.count_params()
            optimizer = make_optimizer(model, lr=6e-4, weight_decay=0.1)
            loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=seed)

            ck = _load_resume_ms(out_path, rkey, mhash, total_steps, grad_accum, micro_bs)
            start_step = int(ck["step"]) if ck is not None else 0
            ckpt_compiled = bool(ck["compiled"]) if ck is not None else None

            compiled_ok = False
            if start_step < total_steps and use_compile:
                _check(device.type == "cuda", "--compile requires CUDA")
                if ckpt_compiled is not None:
                    _check(ckpt_compiled is True, f"Resume for {run_key} recorded compiled=False but --compile requested")
                torch._dynamo.reset()
                before_ok = int(torch._dynamo.utils.counters["frames"]["ok"])
                before_calls = int(torch._dynamo.utils.counters["stats"]["calls_captured"])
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
                after_ok = int(torch._dynamo.utils.counters["frames"]["ok"])
                after_calls = int(torch._dynamo.utils.counters["stats"]["calls_captured"])
                _check(
                    after_ok > before_ok and after_calls > before_calls,
                    f"torch.compile captured insufficient Dynamo graphs for {run_key} (ok={after_ok-before_ok}, calls={after_calls-before_calls})",
                )
                compiled_ok = True
            elif start_step >= total_steps and ckpt_compiled is not None:
                _check(ckpt_compiled is bool(use_compile), f"Completed resume compile mismatch for {run_key}")
                compiled_ok = ckpt_compiled
            elif ckpt_compiled is not None:
                _check(ckpt_compiled is False, f"Resume for {run_key} recorded compiled=True but eager requested")

            train_wall_s, steady_steps, steady_s, peak_mb = 0.0, 0, 0.0, 0.0
            last_loss = float("nan")
            if ck is not None:
                model.load_state_dict(ck["model"])
                optimizer.load_state_dict(ck["optimizer"])
                loader.cursor = int(ck["cursor"])
                train_wall_s = float(ck.get("elapsed_s", 0.0))
                steady_steps = int(ck.get("steady_steps", 0))
                steady_s = float(ck.get("steady_s", 0.0))
                peak_mb = float(ck.get("peak_vram_mb", 0.0))
                last_loss = float(ck["final_train_loss"])
                _restore_rng(ck["rng"], device)
                del ck
                gc.collect()
                print(f"[Suite1-MS {run_key}] Resumed from step {start_step}/{total_steps}", flush=True)

            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            print(
                f"[Suite1-MS] START {run_key} | d_ff={model.d_ff} non_emb={non_emb_params/1e6:.2f}M "
                f"grad_ckpt={model.grad_checkpointing} | steps={start_step}->{total_steps} ({total_steps*batch_tokens/1e6:.2f}M tok) "
                f"compiled={compiled_ok}",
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
                for _ in range(grad_accum):
                    inp, tgt = loader.next_batch(micro_bs)
                    inp = inp.to(device, non_blocking=True)
                    tgt = tgt.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = F.cross_entropy(model(inp).float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1))
                    lv = float(loss.item())
                    _check(math.isfinite(lv), f"Non-finite loss {run_key} step {step + 1}")
                    (loss / grad_accum).backward()
                    la += lv / grad_accum
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
                optimizer.step()
                torch.cuda.synchronize(device)
                step_dt = time.perf_counter() - t_step0

                last_loss = la
                done = step + 1
                train_wall_s += step_dt
                if done > warm_step:
                    steady_steps += 1
                    steady_s += step_dt

                if done % 500 == 0 or done == total_steps:
                    tps = (steady_steps * batch_tokens) / steady_s if (steady_steps > 0 and steady_s > 0) else (done * batch_tokens) / max(1e-6, train_wall_s)
                    print(
                        f"  [Suite1-MS {run_key}] step {done:4d}/{total_steps} ({done*batch_tokens/1e6:6.2f}M tok) | "
                        f"loss={la:.4f} | lr={lr:.2e} | gn={gn:.2f} | {tps/1e3:5.1f}k tok/s",
                        flush=True,
                    )

                if done == total_steps or done % 1000 == 0:
                    cpeak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
                    peak_mb = max(peak_mb, cpeak)
                    _commit_resume_ms(
                        out_path,
                        rkey,
                        done,
                        mhash,
                        {
                            "manifest_hash": mhash,
                            "compiled": compiled_ok,
                            "step": done,
                            "cursor": loader.cursor,
                            "elapsed_s": train_wall_s,
                            "steady_steps": steady_steps,
                            "steady_s": steady_s,
                            "peak_vram_mb": peak_mb,
                            "final_train_loss": last_loss,
                            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "optimizer": optimizer.state_dict(),
                            "rng": _capture_rng(device),
                        },
                    )

            steady_tps = (steady_steps * batch_tokens) / steady_s if (steady_steps > 0 and steady_s > 0) else (total_steps * batch_tokens) / max(1e-6, train_wall_s)
            peak_mb = max(peak_mb, round(torch.cuda.max_memory_allocated(device) / (1024**2), 1))

            del optimizer
            model.clear_compiled_blocks()
            gc.collect()
            torch.cuda.empty_cache()

            _check(verify_cache_manifest(CACHE_DIR) == cache_hash, "Eval cache manifest changed during multi-seed run")
            model.eval()
            t_ev0 = time.perf_counter()
            val_res = eval_val_and_bigram(model, val_arr, seq_len=1024, batch_size=8, device=device)
            copy_res = eval_copy_probe(model, val_arr, lengths=(512, 1024, 2048), n_samples=16, device=device)
            extrap_res = eval_length_extrapolation(model, val_arr, lengths=(1024, 2048, 4096, 8192, 16384, 32768), device=device, max_tokens=262_144)
            wiki_res = eval_wikitext103(model, wiki_arr, seq_len=1024, batch_size=8, device=device)
            lam_res = eval_lambada(model, lambada_items, max_seq_len=1024, batch_size=16, device=device)
            zs_res = eval_zeroshot_benchmarks(model, CACHE_DIR, max_seq_len=1024, batch_size=32, device=device)
            eval_time_s = round(time.perf_counter() - t_ev0, 2)

            doc = _read_json_or_empty(out_path)
            doc["meta"] = {
                "suite": "suite1_multiseed",
                "source_hash": STARTUP_HASH,
                "cache_hash": cache_hash,
                "timing_protocol": "step_only_excl_io",
                "hardware_note": (
                    f"Extra seeds run on {env.get('device_name', 'unknown')} for quality mean+/-std; "
                    f"seed-42 tok/s & VRAM remain {seed42_prov['seed42_gpu']}."
                ),
                "seed42_provenance": seed42_prov,
            }
            doc.setdefault("runs", {})[run_key] = {
                "status": "done",
                "manifest_hash": mhash,
                "config": cfg,
                "env": env,
                "train": {
                    "model": model_name,
                    "seed": int(seed),
                    "d_ff": model.d_ff,
                    "grad_checkpointing": bool(model.grad_checkpointing),
                    "total_params": total_params,
                    "non_emb_params": non_emb_params,
                    "steps_run": total_steps,
                    "tokens_trained": total_steps * batch_tokens,
                    "compiled": compiled_ok,
                    "timing_protocol": "step_only_excl_io",
                    "final_train_loss": round(last_loss, 5),
                    "wall_time_s": round(train_wall_s, 2),
                    "steady_tok_s": round(steady_tps, 1),
                    "peak_vram_mb": peak_mb,
                },
                "eval_time_s": eval_time_s,
                "val": val_res,
                "copy_probe": copy_res,
                "extrapolation": extrap_res,
                "wikitext103": wiki_res,
                "lambada": lam_res,
                "zeroshot": zs_res,
            }
            doc["summary_n3"] = _recompute_summary(doc, seed42_map, cache_hash, use_compile)
            stale = doc.get("resume_state", {}).pop(rkey, None)
            _atomic_write_json(out_path, doc)
            if isinstance(stale, dict) and stale.get("path"):
                Path(stale["path"]).unlink(missing_ok=True)
                _fsync_dir(RESUME_MS_DIR)

            s32 = extrap_res.get("32768", {})
            print(
                f"[Suite1-MS DONE {run_key}] Val={val_res['val_ppl']:.2f} | 32K={_fmt_opt(s32.get('ppl'), '.2f')} | "
                f"Bigram={_fmt_opt(val_res['bigram_ind_loss'])} | Copy2K={copy_res['2048']['loss']:.3f} | "
                f"WT103={wiki_res['ppl']:.2f} | LAM={lam_res['ppl']:.1f} ({lam_res['acc']*100:.1f}%) | {steady_tps/1e3:.1f}k tok/s",
                flush=True,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Suite 1 Multi-Seed Extension (seeds 123, 456) for GRN-v3, Transformer, GDN-2")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(EXTRA_SEEDS))
    parser.add_argument("--gpu", type=str, default="gpu0", choices=("gpu0", "gpu1"))
    args = parser.parse_args()

    device = setup_and_verify_gpu(args.gpu)
    run_multiseed(tuple(args.models), tuple(args.seeds), device, use_compile=True)


if __name__ == "__main__":
    main()

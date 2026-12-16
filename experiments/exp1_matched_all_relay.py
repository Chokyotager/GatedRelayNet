"""Experiment 1 — Readout-Matched All-Relay Comparison at 125M Parameters (seeds 42, 123, 456).

Tests whether retaining Lag-0 heads (heads 6-11) in canonical Dual-Lag GRN-v3 improves language
modeling independently of readout architecture and decay initialization:

  Condition A (Canonical Dual-Lag GRN-v3, reused after compatibility verification):
    - Heads 0-5:  Lag-1 writes (k_{t-1}), blended key-query readout
    - Heads 6-11: Lag-0 writes (k_t),     query-only readout
    - Sources: results/grn_v3_probe.json (seed=42), results/suite1_multiseed.json (seeds=123, 456)

  Condition B (Readout-Matched All-Relay GRN, trained here):
    - Heads 0-5:  Lag-1 writes (k_{t-1}), blended key-query readout
    - Heads 6-11: Lag-1 writes (k_{t-1}), query-only readout
    - Identical d_model=768, H=12, L=12, d_ff=1792, 87,461,112 non-emb params, per-bank decay init,
      readout gate dimensions, optimizer, LR schedule, token order, and bit-exact paired weights.

Supports concurrent execution across GPUs (e.g. GPU 1 running --seeds 42 123 while GPU 0 runs
--seeds 456): acquires a physical-GPU lock + per-seed lock for training, and a short JSON lock
around atomic read-modify-write commits into `results/exp1_matched_all_relay.json`.

Saves final checkpoints durably to `results/checkpoints_exp1/matched_all_relay_s{seed}.pt`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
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
from gated_relaynet_v3 import GRN3State
from run_factorial_2x2 import (
    GatedRelayNetV3Factorial,
    RelayLMFactorial,
    build_factorial_lm,
)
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
CKPT_EXP1_DIR = RESULTS_DIR / "checkpoints_exp1"
RESUME_EXP1_DIR = RESULTS_DIR / "resume_exp1"
OUT_EXP1_PATH = RESULTS_DIR / "exp1_matched_all_relay.json"
JSON_EXP1_LOCK = RESULTS_DIR / ".json_exp1_matched_all_relay.lock"
SEEDS_ALL = (42, 123, 456)
TRAJ_STEPS = (1526, 3052, 4578)  # ~100M, 200M, 300M tokens

SOURCE_DEPS = (
    "gated_relaynet.py",
    "gated_relaynet_v3.py",
    "mixers.py",
    "evals.py",
    "run_suite.py",
    "data_prep.py",
    "v3_ablations.py",
    "run_factorial_2x2.py",
    "exp1_matched_all_relay.py",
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


def _manifest_hash_dict(d: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]


def _mkdir_durable(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _fsync_dir(path.parent)


@contextmanager
def _json_lock() -> Iterator[None]:
    _mkdir_durable(RESULTS_DIR)
    with open(JSON_EXP1_LOCK, "a+") as fd:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)


def build_matched_all_relay_125m(seed: int) -> RelayLMFactorial:
    """Build Condition B (Readout-Matched All-Relay 125M) with bit-exact paired weights from canonical GRN-v3."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        canon = build_v3_lm("grn_v3", VOCAB_SIZE, d_model=768, n_heads=12, n_layers=12, chunk_size=64)
    model = build_factorial_lm(
        "factorial_f_lag1_halfblend",
        d_model=768,
        n_heads=12,
        n_layers=12,
        chunk_size=64,
        pair_init_seed=seed,
    )
    # Programmatic 100% parameter equality verification against canonical Dual-Lag GRN-v3
    c_params = dict(canon.named_parameters())
    m_params = dict(model.named_parameters())
    _check(set(c_params.keys()) == set(m_params.keys()), "Parameter key set mismatch vs canonical GRN-v3!")
    _check(model.d_ff == 1792 and canon.d_ff == 1792, f"Expected d_ff=1792, got {model.d_ff}")
    _check(model.count_params() == canon.count_params() == (126_058_488, 87_461_112), f"Param count mismatch: {model.count_params()}")
    for pn, p in m_params.items():
        _check(torch.equal(p, c_params[pn]), f"Initial parameter mismatch on {pn} for seed={seed}!")
    del canon, c_params, m_params
    return model


def verify_exp1(device: torch.device) -> None:
    print("=== Verification Gate: Experiment 1 (Readout-Matched All-Relay 125M) ===", flush=True)
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(0)
        B, L, D, H = 2, 137, 192, 12
        layer = GatedRelayNetV3Factorial(D, H, write_mode="all_lag1", read_mode="half_blended", n_layers=4, chunk_size=32).to(device)
        with torch.no_grad():
            if layer.qkv_conv_weight is not None:
                layer.qkv_conv_weight.normal_(0.0, 0.25)
            for pn, p in layer.named_parameters():
                if any(k in pn for k in ("erase_gate", "write_b", "decay_proj", "read_gate")) and p.ndim >= 2:
                    p.normal_(0.0, 0.05)

        x = torch.randn(B, L, D, device=device)
        x_mod = x.clone()
        x_mod[:, 65:, :] += 1.0
        init_st = GRN3State(
            S=torch.randn(B, H, D // H, D // H, device=device) * 0.1,
            k_prev=F.normalize(torch.randn(B, H, D // H, device=device), dim=-1),
            conv_hist=torch.randn(B, 3, 3 * D, device=device) * 0.1,
        )
        layer.eval()
        with torch.no_grad():
            y_full, st_full = layer(x, state=init_st)
            st = init_st
            ys = []
            for t in range(L):
                yt, st = layer.step(x[:, t], st)
                ys.append(yt)
            y_step = torch.stack(ys, dim=1)
            step_diff = (y_full - y_step).abs().max().item()
            s_diff = (st_full.S - st.S).abs().max().item()
            k_diff = (st_full.k_prev - st.k_prev).abs().max().item()
            c_diff = (st_full.conv_hist - st.conv_hist).abs().max().item()

            y1, s1 = layer(x[:, :45], state=init_st)
            y2, s2 = layer(x[:, 45:103], state=s1)
            y3, s3 = layer(x[:, 103:], state=s2)
            mc_diff = (y_full - torch.cat([y1, y2, y3], dim=1)).abs().max().item()
            mc_s_diff = (st_full.S - s3.S).abs().max().item()
            mc_k_diff = (st_full.k_prev - s3.k_prev).abs().max().item()
            mc_c_diff = (st_full.conv_hist - s3.conv_hist).abs().max().item()

            y_mod, _ = layer(x_mod, state=init_st)
            causal_diff = (y_full[:, :65] - y_mod[:, :65]).abs().max().item()

            # Verify heads 6-11 really use Lag-1 k_prev on write and query-only on read
            st_base = layer.init_state(B, device=device)
            yb0, _ = layer(x[:, :8], state=st_base)
            kp_hi = st_base.k_prev.clone()
            kp_hi[:, 6:, :] = F.normalize(torch.randn_like(kp_hi[:, 6:, :]), dim=-1)
            yb1, _ = layer(x[:, :8], state=GRN3State(st_base.S, kp_hi, st_base.conv_hist))
            _check((yb0 - yb1).abs().max().item() > 1e-6, "Heads 6-11 did not use Lag-1 k_prev!")
            _check(layer.read_gate is not None and layer.read_gate.out_features == 6, "Expected 6 blended read_gate heads")

        for nm, v in (
            ("step_diff", step_diff),
            ("s_diff", s_diff),
            ("k_diff", k_diff),
            ("c_diff", c_diff),
            ("mc_diff", mc_diff),
            ("mc_s_diff", mc_s_diff),
            ("mc_k_diff", mc_k_diff),
            ("mc_c_diff", mc_c_diff),
        ):
            _check(math.isfinite(v) and v < 1e-5, f"Exp1 verify failed: {nm}={v}")
        _check(causal_diff == 0.0, f"Exp1 causality failed: {causal_diff}")

        layer.train()
        layer.zero_grad(set_to_none=True)
        xb = x.detach().clone().requires_grad_(True)
        use_bf16 = device.type == "cuda"
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            yb, _ = layer(xb, state=init_st)
            loss = yb.float().pow(2).mean()
        loss.backward()
        for pn, p in layer.named_parameters():
            _check(p.grad is not None and torch.isfinite(p.grad).all().item() and p.grad.abs().max().item() > 0.0, f"bad grad {pn}")

        # Verify 100% bit-exact paired init at full 125M geometry across all 3 seeds (CPU)
        for sd in SEEDS_ALL:
            m = build_matched_all_relay_125m(sd)
            del m
        print(
            f"  [PASS Exp1 125M] step={step_diff:.2e} | S={s_diff:.2e} | k={k_diff:.2e} | c={c_diff:.2e} | "
            f"mc={mc_diff:.2e} | causal={causal_diff:.1e} | 3-seed bit-exact paired init (87.461M) = PASS",
            flush=True,
        )
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _commit_resume_exp1(key: str, step: int, mhash: str, payload: dict[str, Any]) -> None:
    _mkdir_durable(RESUME_EXP1_DIR)
    with _json_lock():
        doc = _read_json_or_empty(OUT_EXP1_PATH)
        rmap = doc.setdefault("resume_state", {})
        prev = rmap.get(key)
        gen = (int(prev["gen"]) if isinstance(prev, dict) and _is_strict_int(prev.get("gen")) else 0) + 1

        ck_p = RESUME_EXP1_DIR / f".resume_{key}_step{step:06d}_g{gen:04d}.pt"
        tmp_p = RESUME_EXP1_DIR / f".resume_{key}_step{step:06d}_g{gen:04d}.pt.tmp.{os.getpid()}"
        try:
            torch.save(payload, tmp_p)
            with open(tmp_p, "rb") as f:
                os.fsync(f.fileno())
            os.replace(tmp_p, ck_p)
            _fsync_dir(RESUME_EXP1_DIR)
        except BaseException:
            tmp_p.unlink(missing_ok=True)
            raise

        sha = _sha256_file_stream(ck_p)
        rmap[key] = {"path": str(ck_p.resolve()), "sha256": sha, "step": int(step), "gen": gen, "manifest_hash": mhash}
        _atomic_write_json(OUT_EXP1_PATH, doc)

        ck_res = ck_p.resolve()
        removed = False
        for cand in RESUME_EXP1_DIR.glob(f".resume_{key}_*"):
            if cand.resolve() != ck_res and cand.is_file():
                cand.unlink(missing_ok=True)
                removed = True
        if removed:
            _fsync_dir(RESUME_EXP1_DIR)


def _load_resume_exp1(key: str, mhash: str, total_steps: int, grad_accum: int, micro_bs: int) -> dict[str, Any] | None:
    with _json_lock():
        doc = _read_json_or_empty(OUT_EXP1_PATH)
        rmap = doc.get("resume_state", {})
        _check(isinstance(rmap, dict), f"Malformed resume_state in {OUT_EXP1_PATH}")
        if key not in rmap:
            return None
        entry = rmap[key]
        _check(isinstance(entry, dict), f"Malformed resume entry for {key}")
        if entry.get("manifest_hash") != mhash:
            raise RuntimeError(f"Incompatible Exp1 resume for {key}: {entry.get('manifest_hash')} != {mhash}")
        expected_sha = entry.get("sha256")
        _check(_is_hex_sha256(expected_sha), f"Invalid resume SHA for {key}")
        p = Path(entry["path"])
        _check(
            not p.is_symlink()
            and p.parent.resolve() == RESUME_EXP1_DIR.resolve()
            and p.name.startswith(f".resume_{key}_"),
            f"Exp1 resume path outside owned namespace or symlink: {p}",
        )
        _check(p.is_file() and _sha256_file_stream(p) == expected_sha, f"Exp1 resume SHA mismatch: {p}")

    obj = torch.load(p, map_location="cpu", weights_only=True)
    _check(isinstance(obj, dict) and obj.get("manifest_hash") == mhash, f"Exp1 resume manifest mismatch in {p}")
    rs, res, rg, rc = obj.get("step"), entry.get("step"), entry.get("gen"), obj.get("cursor")
    _check(_is_strict_int(rs) and _is_strict_int(res) and _is_strict_int(rg) and _is_strict_int(rc), "Non-integer Exp1 resume fields")
    _check(rg >= 1 and 0 < rs <= total_steps and rs == res and rc == rs * grad_accum * micro_bs, "Exp1 resume step/cursor mismatch")
    _check(obj.get("compiled") is True, "Exp1 resume must have compiled=True")
    _check(isinstance(obj.get("trajectory"), list), "Exp1 resume missing trajectory list")
    return obj


def _load_available_canonical_duallag(cache_hash: str) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Load all verified completed canonical Dual-Lag GRN-v3 runs with full protocol & manifest validation."""
    found: dict[int, dict[str, Any]] = {}
    prov: dict[str, Any] = {"admitted_manifests": {}}

    v3_p = RESULTS_DIR / "grn_v3_probe.json"
    if v3_p.is_file():
        b = v3_p.read_bytes()
        v3 = json.loads(b.decode("utf-8"))
        meta = v3.get("meta", {})
        rec = v3.get("suite1", {})
        if meta.get("cache_hash") == cache_hash and rec.get("status") == "done":
            tr = rec.get("train", {})
            scfg = meta.get("suite1_cfg", {})
            mh_s42 = rec.get("manifest_hash")
            meta_core = {k: v for k, v in meta.items() if k not in ("gpu", "manifest_hash")}
            recomp_s42_mh = _manifest_hash_dict(meta_core)
            _check(
                isinstance(mh_s42, str)
                and len(mh_s42) == 16
                and mh_s42 == meta.get("manifest_hash")
                and mh_s42 == recomp_s42_mh
                and meta.get("suite1_n_sem") == 6
                and meta.get("compile_requested") is True
                and tr.get("mixer") == "grn_v3"
                and tr.get("n_relay_heads") == 6
                and tr.get("n_semantic_heads") == 6
                and tr.get("d_model") == 768
                and tr.get("n_heads") == 12
                and tr.get("n_layers") == 12
                and tr.get("d_ff") == 1792
                and tr.get("seq_len") == 1024
                and tr.get("non_emb_params") == 87_461_112
                and tr.get("tokens_trained") == 300_023_808
                and tr.get("compiled") is True
                and scfg.get("seed") == 42
                and scfg.get("lr_max") == 6e-4
                and scfg.get("batch_tokens") == 65_536
                and scfg.get("micro_bs") == 4
                and scfg.get("total_steps") == 4578
                and scfg.get("n_relay_heads") == 6
                and scfg.get("n_semantic_heads") == 6,
                "Canonical seed-42 grn_v3_probe.json failed full Suite 1 protocol check",
            )
            ck_p = Path(str(rec.get("checkpoint", "")))
            ck_sha = rec.get("checkpoint_sha256")
            _check(ck_p.is_file() and _is_hex_sha256(ck_sha) and _sha256_file_stream(ck_p) == ck_sha, "Canonical s42 checkpoint SHA mismatch")
            found[42] = rec
            prov["grn_v3_probe_sha256"] = hashlib.sha256(b).hexdigest()
            prov["admitted_manifests"]["42"] = mh_s42
            prov.setdefault("checkpoint_verified", {})["42"] = True

    ms_p = RESULTS_DIR / "suite1_multiseed.json"
    if ms_p.is_file():
        b = ms_p.read_bytes()
        ms = json.loads(b.decode("utf-8"))
        if ms.get("meta", {}).get("cache_hash") == cache_hash and ms.get("meta", {}).get("suite") == "suite1_multiseed":
            ms_s42_manifests = ms.get("meta", {}).get("seed42_provenance", {}).get("seed42_manifests", {})
            for sd in (123, 456):
                rec = ms.get("runs", {}).get(f"grn_v3_seed{sd}")
                if isinstance(rec, dict) and rec.get("status") == "done":
                    tr = rec.get("train", {})
                    cfg = rec.get("config", {})
                    _check(isinstance(cfg, dict), f"Canonical seed-{sd} missing config dict")
                    recomp_mh = _manifest_hash_dict(cfg)
                    _check(
                        rec.get("manifest_hash") == recomp_mh
                        and cfg.get("suite") == "suite1_multiseed"
                        and cfg.get("model") == "grn_v3"
                        and cfg.get("seed") == sd
                        and cfg.get("cache_hash") == cache_hash
                        and cfg.get("d_model") == 768
                        and cfg.get("n_heads") == 12
                        and cfg.get("n_layers") == 12
                        and cfg.get("seq_len") == 1024
                        and cfg.get("total_tokens") == 300_023_808
                        and cfg.get("batch_tokens") == 65_536
                        and cfg.get("micro_bs") == 4
                        and cfg.get("grad_checkpointing") is False
                        and cfg.get("lr_max") == 6e-4
                        and cfg.get("compile") is True
                        and ("42" not in prov["admitted_manifests"] or ms_s42_manifests.get("grn_v3") == prov["admitted_manifests"]["42"])
                        and tr.get("d_ff") == 1792
                        and tr.get("non_emb_params") == 87_461_112
                        and tr.get("tokens_trained") == 300_023_808
                        and tr.get("steps_run") == 4578
                        and tr.get("compiled") is True,
                        f"Canonical seed-{sd} suite1_multiseed.json failed full Suite 1 protocol check",
                    )
                    # suite1_multiseed.py saves JSON metrics only by design; verify checkpoint SHA if present
                    if rec.get("checkpoint"):
                        ck_p = Path(str(rec["checkpoint"]))
                        ck_sha = rec.get("checkpoint_sha256")
                        _check(ck_p.is_file() and _is_hex_sha256(ck_sha) and _sha256_file_stream(ck_p) == ck_sha, f"Canonical s{sd} ckpt SHA mismatch")
                        prov.setdefault("checkpoint_verified", {})[str(sd)] = True
                    else:
                        prov.setdefault("checkpoint_verified", {})[str(sd)] = "metrics_only_by_design"
                    found[sd] = rec
                    prov["admitted_manifests"][str(sd)] = recomp_mh
            prov["suite1_multiseed_sha256"] = hashlib.sha256(b).hexdigest()

    return found, prov


def _extract_s1_metrics(rec: dict[str, Any]) -> dict[str, float]:
    zs = rec.get("zeroshot", {})
    return {
        "val_ce": float(rec["val"]["val_loss"]),
        "val_ppl": float(rec["val"]["val_ppl"]),
        "bigram_ce": float(rec["val"]["bigram_ind_loss"]),
        "copy512_ce": float(rec["copy_probe"]["512"]["loss"]),
        "copy1024_ce": float(rec["copy_probe"]["1024"]["loss"]),
        "copy2048_ce": float(rec["copy_probe"]["2048"]["loss"]),
        "extrap32k_ce": float(rec["extrapolation"]["32768"]["loss"]),
        "extrap32k_ppl": float(rec["extrapolation"]["32768"]["ppl"]),
        "state_norm_32k": float(rec["extrapolation"]["32768"]["state_norm"]),
        "wt103_ce": float(rec["wikitext103"]["loss"]),
        "wt103_ppl": float(rec["wikitext103"]["ppl"]),
        "lambada_nll": float(rec["lambada"]["word_nll"]),
        "lambada_ppl": float(rec["lambada"]["ppl"]),
        "lambada_acc": float(rec["lambada"]["acc"]),
        "zeroshot_norm_avg": float(np.mean([zs[k]["acc_norm"] for k in ("piqa", "hellaswag", "winogrande", "arc_easy")])),
        "zeroshot_raw_avg": float(np.mean([zs[k]["acc"] for k in ("piqa", "hellaswag", "winogrande", "arc_easy")])),
    }


def _build_paired_comparison(doc: dict[str, Any], cache_hash: str) -> dict[str, Any]:
    """Compute validated unpaired and paired per-seed comparison (Condition B Matched All-Relay minus Condition A Dual-Lag)."""
    canon_a, prov_a = _load_available_canonical_duallag(cache_hash)
    runs_b = doc.get("runs", {})
    avail_b: dict[int, dict[str, Any]] = {}
    b_manifests: dict[str, str] = {}
    for sd in SEEDS_ALL:
        r = runs_b.get(f"matched_all_relay_seed{sd}")
        if isinstance(r, dict) and r.get("status") == "done":
            rcfg = r.get("config", {})
            rtr = r.get("train", {})
            _check(isinstance(rcfg, dict), f"Missing config dict on matched_all_relay_seed{sd}")
            recomp_b_mh = _manifest_hash_dict(rcfg)
            _check(
                r.get("manifest_hash") == recomp_b_mh
                and rcfg.get("suite") == "exp1_matched_all_relay"
                and rcfg.get("condition") == "B_readout_matched_all_relay"
                and rcfg.get("cache_hash") == cache_hash
                and rcfg.get("source_hash") == STARTUP_HASH
                and rcfg.get("write_mode") == "all_lag1"
                and rcfg.get("read_mode") == "half_blended"
                and rcfg.get("seed") == sd
                and rcfg.get("d_model") == 768
                and rcfg.get("n_heads") == 12
                and rcfg.get("n_layers") == 12
                and rcfg.get("d_ff") == 1792
                and rcfg.get("seq_len") == 1024
                and rcfg.get("total_tokens") == 300_023_808
                and rcfg.get("batch_tokens") == 65_536
                and rcfg.get("micro_bs") == 4
                and rcfg.get("grad_checkpointing") is False
                and rcfg.get("lr_max") == 6e-4
                and rcfg.get("pair_init") is True
                and rcfg.get("compile") is True
                and rtr.get("d_ff") == 1792
                and rtr.get("non_emb_params") == 87_461_112
                and rtr.get("tokens_trained") == 300_023_808
                and rtr.get("steps_run") == 4578
                and rtr.get("pair_init") is True
                and rtr.get("compiled") is True,
                f"Incompatible Condition B record matched_all_relay_seed{sd}",
            )
            b_ck_p = Path(str(r.get("checkpoint", "")))
            b_ck_sha = r.get("checkpoint_sha256")
            _check(
                b_ck_p.is_file() and _is_hex_sha256(b_ck_sha) and _sha256_file_stream(b_ck_p) == b_ck_sha,
                f"Condition B checkpoint missing/corrupt for seed={sd}: {b_ck_p}",
            )
            avail_b[sd] = r
            b_manifests[str(sd)] = recomp_b_mh

    paired_seeds = sorted(set(canon_a.keys()) & set(avail_b.keys()))
    higher_is_better = {"lambada_acc", "zeroshot_norm_avg", "zeroshot_raw_avg"}
    undirected_metrics = {"state_norm_32k"}

    def _agg_cond(cmap: dict[int, dict[str, Any]]) -> dict[str, Any]:
        sds = sorted(cmap.keys())
        if not sds:
            return {"seeds": [], "n_seeds": 0}
        ms = {sd: _extract_s1_metrics(cmap[sd]) for sd in sds}
        out: dict[str, Any] = {"seeds": sds, "n_seeds": len(sds), "per_seed": ms, "summary": {}}
        for mk in next(iter(ms.values())):
            vals = [ms[sd][mk] for sd in sds]
            out["summary"][mk] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            }
        return out

    paired: dict[str, Any] = {"seeds": paired_seeds, "n_pairs": len(paired_seeds), "deltas_B_minus_A": {}}
    if paired_seeds:
        ma = {sd: _extract_s1_metrics(canon_a[sd]) for sd in paired_seeds}
        mb = {sd: _extract_s1_metrics(avail_b[sd]) for sd in paired_seeds}
        for mk in next(iter(ma.values())):
            diffs = [mb[sd][mk] - ma[sd][mk] for sd in paired_seeds]
            if mk in undirected_metrics:
                fav_a: int | None = None
                fav_b: int | None = None
            elif mk in higher_is_better:
                fav_a = sum(1 for d in diffs if d < 0.0)
                fav_b = sum(1 for d in diffs if d > 0.0)
            else:
                fav_a = sum(1 for d in diffs if d > 0.0)
                fav_b = sum(1 for d in diffs if d < 0.0)
            paired["deltas_B_minus_A"][mk] = {
                "per_seed": {str(sd): mb[sd][mk] - ma[sd][mk] for sd in paired_seeds},
                "mean": float(np.mean(diffs)),
                "std": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else None,
                "n_favoring_duallag_A": fav_a,
                "n_favoring_matched_all_relay_B": fav_b,
            }

    return {
        "canonical_duallag_provenance": prov_a,
        "matched_all_relay_manifests": b_manifests,
        "condition_A_canonical_duallag": _agg_cond(canon_a),
        "condition_B_matched_all_relay": _agg_cond(avail_b),
        "paired_B_minus_A": paired,
    }


def _eval_traj_point(model: RelayLMFactorial, seed: int, step: int, batch_tokens: int, val_arr: np.ndarray, lambada_items: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    was_train = model.training
    model.eval()
    try:
        vr = eval_val_and_bigram(model, val_arr, seq_len=1024, batch_size=8, device=device)
        lr_ev = eval_lambada(model, lambada_items, max_seq_len=1024, batch_size=16, device=device)
    finally:
        if was_train:
            model.train()
    pt = {
        "step": int(step),
        "tokens": int(step * batch_tokens),
        "val_ce": float(vr["val_loss"]),
        "val_ppl": float(vr["val_ppl"]),
        "bigram_ce": float(vr["bigram_ind_loss"]),
        "lambada_nll": float(lr_ev["word_nll"]),
        "lambada_ppl": float(lr_ev["ppl"]),
        "lambada_acc": float(lr_ev["acc"]),
    }
    print(
        f"    [Exp1 TRAJ s={seed} @ {step*batch_tokens/1e6:.0f}M] val={vr['val_ppl']:.2f} (CE={vr['val_loss']:.4f}) | "
        f"bigram={_fmt_opt(vr['bigram_ind_loss'])} | LAM={lr_ev['ppl']:.1f} ({lr_ev['acc']*100:.1f}%)",
        flush=True,
    )
    return pt


def run_exp1(seeds: tuple[int, ...], device: torch.device, run_verify: bool) -> None:
    cache_hash = verify_cache_manifest(CACHE_DIR)
    train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
    seq_len = 1024
    total_tokens = 300_000_000
    batch_tokens = 65_536
    micro_bs = 4
    _check(batch_tokens % (micro_bs * seq_len) == 0, "batch_tokens divisibility failed")
    grad_accum = batch_tokens // (micro_bs * seq_len)
    total_steps = math.ceil(total_tokens / batch_tokens)  # 4,578 -> 300,023,808 tok
    traj_set = set(TRAJ_STEPS)

    verified_done = False
    for seed in seeds:
        run_key = f"matched_all_relay_seed{seed}"
        seed_lock = RESULTS_DIR / f".exec_exp1_s{seed}.lock"
        # Acquire per-seed lock + physical GPU lock ONLY (allows concurrent GPU 0 + GPU 1 on disjoint seeds!)
        with _suite_and_gpu_lock(seed_lock, device):
            if run_verify and not verified_done:
                verify_exp1(device)
                verified_done = True

            env = _device_info(device)
            cfg = {
                "suite": "exp1_matched_all_relay",
                "condition": "B_readout_matched_all_relay",
                "write_mode": "all_lag1",
                "read_mode": "half_blended",
                "seed": int(seed),
                "d_model": 768,
                "n_heads": 12,
                "n_layers": 12,
                "d_ff": 1792,
                "seq_len": seq_len,
                "total_tokens": total_steps * batch_tokens,
                "batch_tokens": batch_tokens,
                "micro_bs": micro_bs,
                "grad_checkpointing": False,
                "lr_max": 6e-4,
                "pair_init": True,
                "compile": True,
                "cache_hash": cache_hash,
                "source_hash": STARTUP_HASH,
                "gpu": env.get("device_name", "cpu"),
                "uuid": env.get("gpu_uuid", ""),
                "torch": env.get("torch", ""),
                "cuda": env.get("cuda", ""),
            }
            mhash = _manifest_hash_dict(cfg)

            with _json_lock():
                doc = _read_json_or_empty(OUT_EXP1_PATH)
                prev = doc.get("runs", {}).get(run_key)
                if isinstance(prev, dict) and prev.get("status") == "done":
                    if (
                        prev.get("manifest_hash") != mhash
                        or prev.get("config") != cfg
                        or prev.get("train", {}).get("compiled") is not True
                        or prev.get("train", {}).get("tokens_trained") != total_steps * batch_tokens
                    ):
                        raise RuntimeError(f"Incompatible Exp1 record for {run_key}: {prev.get('manifest_hash')} != {mhash}")
                    ckp = Path(str(prev.get("checkpoint", "")))
                    cks = prev.get("checkpoint_sha256")
                    try:
                        ck_valid = ckp.is_file() and _is_hex_sha256(cks) and _sha256_file_stream(ckp) == cks
                    except Exception as ck_err:
                        doc.pop("paired_comparison", None)
                        doc["paired_comparison_error"] = f"{type(ck_err).__name__}: {ck_err}"
                        _atomic_write_json(OUT_EXP1_PATH, doc)
                        raise
                    if not ck_valid:
                        doc.pop("paired_comparison", None)
                        doc["paired_comparison_error"] = f"RuntimeError: Missing/corrupt Exp1 ckpt: {ckp}"
                        _atomic_write_json(OUT_EXP1_PATH, doc)
                        raise RuntimeError(f"Missing/corrupt Exp1 ckpt: {ckp}")
                    # Refresh paired comparison safely; clear stale comparison on error just like new-completion path
                    try:
                        doc["paired_comparison"] = _build_paired_comparison(doc, cache_hash)
                        doc.pop("paired_comparison_error", None)
                    except Exception as comp_err:
                        doc.pop("paired_comparison", None)
                        doc["paired_comparison_error"] = f"{type(comp_err).__name__}: {comp_err}"
                        print(f"  [warn] Paired comparison refresh failed on skip path: {comp_err}", flush=True)
                    _atomic_write_json(OUT_EXP1_PATH, doc)
                    print(f"[Exp1] Skipping already-completed {run_key} (checkpoint verified)", flush=True)
                    continue

            model = build_matched_all_relay_125m(seed).to(device)
            seed_everything(seed)
            total_params, non_emb_params = model.count_params()
            optimizer = make_optimizer(model, lr=6e-4, weight_decay=0.1)
            loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=seed)

            rkey = f"exp1_s{seed}"
            ck = _load_resume_exp1(rkey, mhash, total_steps, grad_accum, micro_bs)
            start_step = int(ck["step"]) if ck is not None else 0

            if start_step < total_steps:
                _check(device.type == "cuda", "CUDA required for Exp1 training")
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
                _check(after_ok > before_ok and after_calls > before_calls, f"torch.compile captured 0 graphs for {run_key}")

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
                print(f"[Exp1 {run_key}] Resumed from step {start_step}/{total_steps}", flush=True)

            if start_step in traj_set and not any(int(pt["step"]) == start_step for pt in trajectory):
                trajectory.append(_eval_traj_point(model, seed, start_step, batch_tokens, val_arr, lambada_items, device))
                _commit_resume_exp1(
                    rkey,
                    start_step,
                    mhash,
                    {
                        "manifest_hash": mhash,
                        "compiled": True,
                        "step": start_step,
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

            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            print(
                f"[Exp1] START {run_key} | d_ff={model.d_ff} non_emb={non_emb_params/1e6:.3f}M | "
                f"steps={start_step}->{total_steps} ({total_steps*batch_tokens/1e6:.2f}M tok) compiled=True gpu={env.get('device_name')}",
                flush=True,
            )

            warm_step = start_step + 5
            model.train()

            def _save_res(step_done: int) -> None:
                nonlocal peak_mb
                cpeak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
                peak_mb = max(peak_mb, cpeak)
                _commit_resume_exp1(
                    rkey,
                    step_done,
                    mhash,
                    {
                        "manifest_hash": mhash,
                        "compiled": True,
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
                        f"  [Exp1 {run_key}] step {done:4d}/{total_steps} ({done*batch_tokens/1e6:6.2f}M tok) | "
                        f"loss={la:.4f} | lr={lr:.2e} | gn={gn:.2f} | {tps/1e3:5.1f}k tok/s",
                        flush=True,
                    )
                if done in traj_set:
                    _save_res(done)
                    trajectory.append(_eval_traj_point(model, seed, done, batch_tokens, val_arr, lambada_items, device))
                    _save_res(done)
                elif done % 1000 == 0:
                    _save_res(done)

            steady_tps = (steady_steps * batch_tokens) / steady_s if (steady_steps > 0 and steady_s > 0) else (total_steps * batch_tokens) / max(1e-6, train_wall_s)
            peak_mb = max(peak_mb, round(torch.cuda.max_memory_allocated(device) / (1024**2), 1))

            del optimizer
            model.clear_compiled_blocks()
            gc.collect()
            torch.cuda.empty_cache()

            # Save durable final checkpoint in dedicated results/checkpoints_exp1/
            _mkdir_durable(CKPT_EXP1_DIR)
            ck_file = CKPT_EXP1_DIR / f"matched_all_relay_s{seed}.pt"
            tmp_ck = ck_file.with_name(f".{ck_file.name}.tmp.{os.getpid()}")
            try:
                torch.save(
                    {
                        "manifest_hash": mhash,
                        "mixer": "matched_all_relay",
                        "write_mode": "all_lag1",
                        "read_mode": "half_blended",
                        "seed": int(seed),
                        "d_model": 768,
                        "n_heads": 12,
                        "n_layers": 12,
                        "d_ff": model.d_ff,
                        "vocab_size": VOCAB_SIZE,
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    },
                    tmp_ck,
                )
                with open(tmp_ck, "rb") as f:
                    os.fsync(f.fileno())
                os.replace(tmp_ck, ck_file)
                _fsync_dir(CKPT_EXP1_DIR)
            except BaseException:
                tmp_ck.unlink(missing_ok=True)
                raise
            ck_sha = _sha256_file_stream(ck_file)

            _check(verify_cache_manifest(CACHE_DIR) == cache_hash, "Eval cache manifest changed during Exp1 run")
            model.eval()
            t_ev0 = time.perf_counter()
            val_res = eval_val_and_bigram(model, val_arr, seq_len=1024, batch_size=8, device=device)
            copy_res = eval_copy_probe(model, val_arr, lengths=(512, 1024, 2048), n_samples=16, device=device)
            extrap_res = eval_length_extrapolation(model, val_arr, lengths=(1024, 2048, 4096, 8192, 16384, 32768), device=device, max_tokens=262_144)
            wiki_res = eval_wikitext103(model, wiki_arr, seq_len=1024, batch_size=8, device=device)
            lam_res = eval_lambada(model, lambada_items, max_seq_len=1024, batch_size=16, device=device)
            zs_res = eval_zeroshot_benchmarks(model, CACHE_DIR, max_seq_len=1024, batch_size=32, device=device)
            eval_time_s = round(time.perf_counter() - t_ev0, 2)

            with _json_lock():
                doc = _read_json_or_empty(OUT_EXP1_PATH)
                doc["meta"] = {"suite": "exp1_matched_all_relay", "source_hash": STARTUP_HASH, "cache_hash": cache_hash}
                doc.setdefault("runs", {})[run_key] = {
                    "status": "done",
                    "manifest_hash": mhash,
                    "config": cfg,
                    "env": env,
                    "checkpoint": str(ck_file),
                    "checkpoint_sha256": ck_sha,
                    "train": {
                        "condition": "B_readout_matched_all_relay",
                        "seed": int(seed),
                        "d_ff": model.d_ff,
                        "total_params": total_params,
                        "non_emb_params": non_emb_params,
                        "steps_run": total_steps,
                        "tokens_trained": total_steps * batch_tokens,
                        "pair_init": True,
                        "compiled": True,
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
                # Invalidate any stale paired_comparison BEFORE durable write of newer Condition B record
                doc.pop("paired_comparison", None)
                doc.pop("paired_comparison_error", None)
                stale = doc.get("resume_state", {}).pop(rkey, None)
                _atomic_write_json(OUT_EXP1_PATH, doc)
                if isinstance(stale, dict) and stale.get("path"):
                    stale_p = Path(stale["path"])
                    if stale_p.parent.resolve() == RESUME_EXP1_DIR.resolve() and stale_p.name.startswith(f".resume_{rkey}_"):
                        stale_p.unlink(missing_ok=True)
                        _fsync_dir(RESUME_EXP1_DIR)
                try:
                    doc["paired_comparison"] = _build_paired_comparison(doc, cache_hash)
                    doc.pop("paired_comparison_error", None)
                except Exception as comp_err:
                    doc["paired_comparison_error"] = f"{type(comp_err).__name__}: {comp_err}"
                    print(f"  [warn] Paired comparison skipped (B record already saved): {comp_err}", flush=True)
                _atomic_write_json(OUT_EXP1_PATH, doc)

            s32 = extrap_res.get("32768", {})
            print(
                f"[Exp1 DONE {run_key}] Val={val_res['val_ppl']:.2f} (CE={val_res['val_loss']:.4f}) | "
                f"32K={_fmt_opt(s32.get('ppl'), '.2f')} | Bigram={_fmt_opt(val_res['bigram_ind_loss'])} | "
                f"Copy2K={copy_res['2048']['loss']:.3f} | WT103={wiki_res['ppl']:.2f} | "
                f"LAM={lam_res['ppl']:.1f} ({lam_res['acc']*100:.1f}%) | {steady_tps/1e3:.1f}k tok/s",
                flush=True,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: Readout-Matched All-Relay at 125M (seeds 42, 123, 456)")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS_ALL, default=list(SEEDS_ALL))
    parser.add_argument("--gpu", type=str, default="gpu1", choices=("gpu0", "gpu1"))
    args = parser.parse_args()

    if args.verify_only:
        if args.cpu:
            verify_exp1(torch.device("cpu"))
        else:
            dev = setup_and_verify_gpu(args.gpu)
            with _suite_and_gpu_lock(RESULTS_DIR / ".exec_exp1_verify.lock", dev):
                verify_exp1(dev)
        return

    device = setup_and_verify_gpu(args.gpu)
    run_exp1(tuple(args.seeds), device, run_verify=bool(args.verify))


if __name__ == "__main__":
    main()

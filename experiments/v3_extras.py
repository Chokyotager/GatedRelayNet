"""GRN-v3 Proactive Diagnostics, Suite 6 + MQAR Capacity Law, Dual-Lag Ratio Sweep & LR Sensitivity.

Standalone companion runner that does NOT modify core files or `v3_ablations.py` (preserving
`v3_ablations.py`'s STARTUP_SOURCE_HASH so Suite 3a resume/skip stays 100% intact).

Tasks:
  --diagnostics : Per-bank gate mechanics (Relay vs. Semantic ||S||_F, half-lives, Relay rho_t,
                  r(beta, w)), 32K position-bucketed PPL, and Spaced Needle Retrieval (D=512..16K)
                  on `suite1_grn_v3.pt` and `suite1_mamba2.pt` -> `results/diagnostics_v3_mamba2.json`.
  --suite6      : Full Suite 6 (all 10 exact tasks x 3 seeds) for canonical GRN-v3 (H_sem = H//2)
                  + MQAR-64/128 capacity-law check (`3R+1S` and `4R+0S` x 3 seeds) -> `results/v3_suite6.json`.
  --ratio-sweep : Remaining 2 Dual-Lag ratio points (`grn_v3_2sem` 6R+2S, `grn_v3_6sem` 2R+6S)
                  under exact Suite 3 protocol (d=512, H=8, L=8, 100M tok, paired init with grn_v3)
                  completing the 5-point Pareto curve {0/8, 2/8, 4/8, 6/8, 8/8} -> `results/v3_ratio_sweep.json`.
  --lr-sweep    : 3-point LR sensitivity (`lr_max in {3e-4, 6e-4, 1.2e-3}`) for `grn_v3`, `gdn2`,
                  and `transformer` at Suite 5 scale (d=384, H=6, L=6, 50M tok, seed=42) -> `results/lr_sensitivity.json`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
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
from diagnostics import (
    _safe_paired_t,
    eval_position_bucketed_32k,
    eval_spaced_needle_retrieval,
)
from evals import (
    _compute_bigram_induction_mask,
    eval_copy_probe,
    eval_lambada,
    eval_length_extrapolation,
    eval_val_and_bigram,
    eval_wikitext103,
)
from gated_relaynet_v3 import GatedRelayNetV3
from mamba2_baseline import Mamba2LM, SUITE6_TASKS, _suite6_task_spec
from mixers import DEFAULT_GRN_DFF, RMSNorm, SwiGLU, build_lm, build_mixer
from run_suite import (
    CKPT_DIR,
    RESULTS_DIR,
    VOCAB_SIZE,
    TokenBatchIterator,
    _fmt_opt,
    _gen_ac_multitoken_4x4_batch,
    get_cosine_lr,
    load_cached_tokens,
    make_optimizer,
    seed_everything,
    setup_and_verify_gpu,
)
from v3_ablations import (
    _atomic_write_json,
    _check,
    _device_info,
    _format_suite3_summary,
    _read_json_or_empty,
    _suite_and_gpu_lock,
)

REPO_ROOT = Path(__file__).resolve().parent


def _source_hash() -> str:
    h = hashlib.sha256()
    for rel in (
        "data_prep.py",
        "gated_relaynet.py",
        "gated_relaynet_v3.py",
        "mixers.py",
        "evals.py",
        "run_suite.py",
        "diagnostics.py",
        "mamba2_baseline.py",
        "v3_ablations.py",
        "v3_extras.py",
    ):
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update((REPO_ROOT / rel).read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:16]


STARTUP_HASH = _source_hash()


def _extras_manifest(cfg: dict[str, Any], cache_hash: str, device: torch.device) -> str:
    env = _device_info(device)
    payload = {
        "cfg": cfg,
        "source_hash": STARTUP_HASH,
        "cache_hash": cache_hash,
        "gpu": env.get("device_name", "cpu"),
        "uuid": env.get("gpu_uuid", ""),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]


def _skip_or_reject(doc: dict[str, Any], key: str, expected_mhash: str) -> bool:
    prev = doc.get("runs", {}).get(key)
    if not isinstance(prev, dict) or prev.get("status") != "done":
        return False
    if prev.get("manifest_hash") == expected_mhash:
        return True
    raise RuntimeError(
        f"Incompatible completed record for {key}: stored manifest={prev.get('manifest_hash')} != {expected_mhash}"
    )


# =============================================================================
# Parametric GRN-v3 LM Builder (arbitrary n_semantic_heads)
# =============================================================================

class _V3CustomBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int, n_semantic_heads: int, chunk_size: int = 64) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = GatedRelayNetV3(
            d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size, n_semantic_heads=n_semantic_heads
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff, n_layers=n_layers)

    def forward_train(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.mixer(self.norm1(x), state=None, detach_state=True)
        x = x + y
        return x + self.mlp(self.norm2(x))

    def forward(self, x: torch.Tensor, state: Any = None, detach_state: bool = True) -> tuple[torch.Tensor, Any]:
        y, nst = self.mixer(self.norm1(x), state=state, detach_state=detach_state)
        x = x + y
        return x + self.mlp(self.norm2(x)), nst

    def step(self, x_t: torch.Tensor, state: Any = None) -> tuple[torch.Tensor, Any]:
        y_t, nst = self.mixer.step(self.norm1(x_t), state=state)
        x_t = x_t + y_t
        return x_t + self.mlp(self.norm2(x_t)), nst


class V3ParametricLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        n_semantic_heads: int,
        chunk_size: int = 64,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.mixer_name = f"grn_v3_nsem{n_semantic_heads}"
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.n_semantic_heads = n_semantic_heads
        self.grad_checkpointing = grad_checkpointing

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [
                _V3CustomBlock(d_model, n_heads, d_ff, n_layers, n_semantic_heads=n_semantic_heads, chunk_size=chunk_size)
                for _ in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self._compiled_blocks: list[Any] | None = None

    def compile_blocks(self) -> None:
        self._compiled_blocks = [torch.compile(blk.forward_train) for blk in self.blocks]

    def clear_compiled_blocks(self) -> None:
        self._compiled_blocks = None

    def count_params(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        return total, total - self.tok_emb.weight.numel()

    def init_states(self, batch_size: int, device: torch.device | None = None) -> list[Any]:
        return [blk.mixer.init_state(batch_size, device=device) for blk in self.blocks]

    def forward_hidden(self, input_ids: torch.Tensor, states: list[Any] | None = None, detach_state: bool = True, return_states: bool = False):
        x = self.tok_emb(input_ids)
        if states is None and not return_states:
            for idx, blk in enumerate(self.blocks):
                fn = self._compiled_blocks[idx] if (self._compiled_blocks is not None and self.training) else blk.forward_train
                x = fn(x)
            return self.norm_f(x)
        new_states = []
        for idx, blk in enumerate(self.blocks):
            st = None if states is None else states[idx]
            x, nst = blk(x, state=st, detach_state=detach_state)
            new_states.append(nst)
        h = self.norm_f(x)
        return (h, new_states) if return_states else h

    def forward(self, input_ids: torch.Tensor, states: list[Any] | None = None, detach_state: bool = True, return_states: bool = False):
        out = self.forward_hidden(input_ids, states=states, detach_state=detach_state, return_states=return_states)
        if return_states:
            h, ns = out
            return self.lm_head(h), ns
        return self.lm_head(out)


def match_v3_custom_dff(d_model: int, n_heads: int, n_layers: int, n_semantic_heads: int, chunk_size: int = 64) -> tuple[int, int, int]:
    base_grn_dff = DEFAULT_GRN_DFF.get((d_model, n_heads, n_layers), max(64, int(round((8.0 * d_model / 3.0) / 32.0) * 32)))
    with torch.device("meta"):
        ref_m = sum(p.numel() for p in build_mixer("grn", d_model, n_heads, n_layers, chunk_size=chunk_size).parameters())
        cand_m = sum(p.numel() for p in GatedRelayNetV3(d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size, n_semantic_heads=n_semantic_heads).parameters())
    norm_p = n_layers * 2 * d_model + d_model
    ref_ne = n_layers * (ref_m + 3 * d_model * base_grn_dff) + norm_p
    raw = base_grn_dff + (ref_m - cand_m) / (3.0 * d_model)
    gran = 8 if d_model <= 128 else 16
    d_ff = max(gran, int(round(raw / gran) * gran))
    act_ne = n_layers * (cand_m + 3 * d_model * d_ff) + norm_p
    if abs(act_ne - ref_ne) / ref_ne > 0.01:
        d_ff = max(4, int(round(raw / 4.0) * 4))
        act_ne = n_layers * (cand_m + 3 * d_model * d_ff) + norm_p
    _check(abs(act_ne - ref_ne) / ref_ne <= 0.01, f"nsem={n_semantic_heads} param mismatch")
    return d_ff, act_ne, ref_ne


def _pair_init_ratio_model(model: V3ParametricLM, seed: int) -> None:
    """Copy ALL shape-matching weights including canonical decay_proj.bias from 50/50 GRN-v3 (zero decay-init confound)."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        dff_c, _, _ = match_v3_custom_dff(model.d_model, model.n_heads, model.n_layers, model.n_heads // 2)
        canon = V3ParametricLM(
            model.vocab_size, model.d_model, model.n_heads, model.n_layers, dff_c, n_semantic_heads=model.n_heads // 2
        )
    csd = canon.state_dict()
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in csd and csd[k].shape == p.shape:
                p.copy_(csd[k].to(dtype=p.dtype, device=p.device))
    del canon, csd


# =============================================================================
# 1. GRN-v3 & Mamba-2 Suite 1 Diagnostics (--diagnostics)
# =============================================================================

@torch.no_grad()
def _run_v3_per_bank_mechanics(model: V3ParametricLM, val_arr: np.ndarray, lambada_items: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """Per-bank (Relay h<H_r vs Semantic h>=H_r) gate mechanics, half-lives, r(beta,w), and 32K bank ||S||_F."""
    model.eval()
    L = 1024
    n_seqs = 64
    seqs_lp1 = np.stack([val_arr[i * L : i * L + L + 1] for i in range(n_seqs)], axis=0).astype(np.int64)
    seqs = seqs_lp1[:, :-1]
    H = model.n_heads
    H_r = model.blocks[0].mixer.n_relay_heads
    H_s = model.blocks[0].mixer.n_semantic_heads
    n_layers = model.n_layers

    # Exact evals.py bigram-induction mask on (L + 1) windows (100% identical to eval_val_and_bigram!)
    ind_mask_np = _compute_bigram_induction_mask(seqs_lp1)

    # Accumulators per layer x head (exact log-alpha mean for half-life matching diagnostics.py!)
    log_alpha_sum = torch.zeros(n_layers, H, dtype=torch.float64)
    beta_sum = torch.zeros(n_layers, H, dtype=torch.float64)
    w_sum = torch.zeros(n_layers, H, dtype=torch.float64)
    bw_cov_sum = torch.zeros(n_layers, H, dtype=torch.float64)
    b2_sum = torch.zeros(n_layers, H, dtype=torch.float64)
    w2_sum = torch.zeros(n_layers, H, dtype=torch.float64)
    rho_all_sum = torch.zeros(n_layers, H_r, dtype=torch.float64)
    rho_ind_sum = torch.zeros(n_layers, H_r, dtype=torch.float64)
    rho_non_sum = torch.zeros(n_layers, H_r, dtype=torch.float64)
    tok_cnt = 0
    ind_cnt = 0
    non_cnt = 0

    bs = 8
    for s0 in range(0, n_seqs, bs):
        xb = torch.from_numpy(seqs[s0 : s0 + bs]).to(device)
        im = torch.from_numpy(ind_mask_np[s0 : s0 + bs]).to(device)
        B_c, N_c = xb.shape
        tok_cnt += B_c * N_c
        ind_cnt += int(im.sum().item())
        non_cnt += int((~im).sum().item())

        x = model.tok_emb(xb)
        for li, blk in enumerate(model.blocks):
            xn = blk.norm1(x)
            mx = blk.mixer
            st0 = mx.init_state(B_c, device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, _, _, beta, w_gate, alpha, _ = mx._project_qkv_and_gates(xn, st0.conv_hist)
                y, _ = mx(xn, state=None, detach_state=True)
                x = x + y
                x = x + blk.mlp(blk.norm2(x))
            with torch.amp.autocast(device_type="cuda", enabled=False):
                if mx.read_gate is not None:
                    rho = torch.sigmoid(F.linear(xn.float(), mx.read_gate.weight.float(), mx.read_gate.bias.float()))
                else:
                    rho = torch.zeros(B_c, N_c, H_r, device=device)

            w_mean_h = w_gate.float().mean(dim=-1)  # (B, N, H)
            b_f = beta.float()
            a_f = alpha.float()
            log_alpha_sum[li] += torch.log(a_f.double().clamp(min=1e-12)).sum(dim=(0, 1)).cpu()
            beta_sum[li] += b_f.double().sum(dim=(0, 1)).cpu()
            w_sum[li] += w_mean_h.double().sum(dim=(0, 1)).cpu()
            bw_cov_sum[li] += (b_f.double() * w_mean_h.double()).sum(dim=(0, 1)).cpu()
            b2_sum[li] += (b_f.double() ** 2).sum(dim=(0, 1)).cpu()
            w2_sum[li] += (w_mean_h.double() ** 2).sum(dim=(0, 1)).cpu()
            if H_r > 0:
                rho_all_sum[li] += rho.double().sum(dim=(0, 1)).cpu()
                if im.any():
                    rho_ind_sum[li] += rho[im].double().sum(dim=0).cpu()
                if (~im).any():
                    rho_non_sum[li] += rho[~im].double().sum(dim=0).cpu()

    mean_log_alpha = (log_alpha_sum / tok_cnt).clamp(max=-1e-12)
    half_lives = (-math.log(2.0) / mean_log_alpha).numpy()  # (L, H), exact diagnostics.py formula!
    b_m = beta_sum / tok_cnt
    w_m = w_sum / tok_cnt
    cov = bw_cov_sum / tok_cnt - b_m * w_m
    std_b = (b2_sum / tok_cnt - b_m ** 2).clamp(min=1e-12).sqrt()
    std_w = (w2_sum / tok_cnt - w_m ** 2).clamp(min=1e-12).sqrt()
    corr_lh = (cov / (std_b * std_w)).numpy()

    # LAMBADA paired t-test on Relay rho_t (trigger vs prefix, exact FP32 outside autocast!)
    lam_diffs: list[float] = []
    lam_pref_vals: list[float] = []
    lam_trig_vals: list[float] = []
    for item in lambada_items:
        ids = item["prefix_ids"] + item["target_ids"]
        trig_pos = len(item["prefix_ids"]) - 1
        if trig_pos < 1 or len(ids) > 1024:
            continue
        xb = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        x = model.tok_emb(xb)
        pref_r, trig_r = [], []
        for blk in model.blocks:
            xn = blk.norm1(x)
            mx = blk.mixer
            with torch.amp.autocast(device_type="cuda", enabled=False):
                if mx.read_gate is not None:
                    rho = torch.sigmoid(F.linear(xn.float(), mx.read_gate.weight.float(), mx.read_gate.bias.float()))[0]
                    pref_r.append(float(rho[:trig_pos].mean().item()))
                    trig_r.append(float(rho[trig_pos].mean().item()))
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                y, _ = mx(xn, state=None, detach_state=True)
                x = x + y
                x = x + blk.mlp(blk.norm2(x))
        if pref_r:
            pm = float(np.mean(pref_r))
            tm = float(np.mean(trig_r))
            lam_pref_vals.append(pm)
            lam_trig_vals.append(tm)
            lam_diffs.append(tm - pm)
    diff_mean, diff_se, t_stat = _safe_paired_t(lam_diffs)

    # Per-bank 32K state Frobenius norm (Relay bank h<H_r vs Semantic bank h>=H_r)
    L32 = 32768
    n32 = min(8, (len(val_arr) - 1) // L32)
    s32_relay_norms: list[float] = []
    s32_sem_norms: list[float] = []
    s32_total_norms: list[float] = []
    for si in range(n32):
        seq = torch.from_numpy(val_arr[si * L32 : (si + 1) * L32].astype(np.int64))[None, :].to(device)
        states = model.init_states(1, device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            for pos in range(0, L32, 2048):
                _, states = model.forward_hidden(seq[:, pos : pos + 2048], states=states, detach_state=True, return_states=True)
        for st in states:
            S = st.S[0].float()  # (H, E, E)
            s32_total_norms.append(float(S.norm().item()))
            if H_r > 0:
                s32_relay_norms.append(float(S[:H_r].norm().item()))
            if H_s > 0:
                s32_sem_norms.append(float(S[H_r:].norm().item()))

    relay_hl = half_lives[:, :H_r]
    sem_hl = half_lives[:, H_r:]
    return {
        "n_relay_heads": H_r,
        "n_semantic_heads": H_s,
        "relay_bank": {
            "rho_overall_mean": round(float((rho_all_sum / tok_cnt).mean().item()), 5),
            "rho_induction_mean": round(float((rho_ind_sum / max(1, ind_cnt)).mean().item()), 5),
            "rho_non_induction_mean": round(float((rho_non_sum / max(1, non_cnt)).mean().item()), 5),
            "rho_per_layer": [round(float(x), 4) for x in (rho_all_sum / tok_cnt).mean(dim=1).tolist()],
            "lambada_rho_prefix": round(float(np.mean(lam_pref_vals)), 5) if lam_pref_vals else None,
            "lambada_rho_trigger": round(float(np.mean(lam_trig_vals)), 5) if lam_trig_vals else None,
            "lambada_paired_t": round(float(t_stat), 3) if t_stat is not None else None,
            "half_life_min_med_max": [round(float(relay_hl.min()), 2), round(float(np.median(relay_hl)), 2), round(float(relay_hl.max()), 2)],
            "beta_mean": round(float(b_m[:, :H_r].mean().item()), 4),
            "w_mean": round(float(w_m[:, :H_r].mean().item()), 4),
            "within_head_r_bw": round(float(corr_lh[:, :H_r].mean()), 4),
            "state_norm_32k_mean": round(float(np.mean(s32_relay_norms)), 2) if s32_relay_norms else None,
        },
        "semantic_bank": {
            "half_life_min_med_max": [round(float(sem_hl.min()), 2), round(float(np.median(sem_hl)), 2), round(float(sem_hl.max()), 2)],
            "beta_mean": round(float(b_m[:, H_r:].mean().item()), 4),
            "w_mean": round(float(w_m[:, H_r:].mean().item()), 4),
            "within_head_r_bw": round(float(corr_lh[:, H_r:].mean()), 4),
            "state_norm_32k_mean": round(float(np.mean(s32_sem_norms)), 2) if s32_sem_norms else None,
        },
        "total_state_norm_32k_mean": round(float(np.mean(s32_total_norms)), 2) if s32_total_norms else None,
    }


def run_diagnostics_extras(device: torch.device) -> None:
    out_path = RESULTS_DIR / "diagnostics_v3_mamba2.json"
    exec_lock = RESULTS_DIR / ".exec_diag_v3_m2.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        cache_hash = verify_cache_manifest(CACHE_DIR)
        _, val_arr, _, lambada_items = load_cached_tokens(CACHE_DIR)
        doc = _read_json_or_empty(out_path)
        doc["meta"] = {"env": _device_info(device), "cache_hash": cache_hash, "source_hash": STARTUP_HASH}

        # 1. GRN-v3 checkpoint (single-read bytes -> SHA-256 + weights_only load)
        v3_ck = CKPT_DIR / "suite1_grn_v3.pt"
        if v3_ck.is_file():
            print("\n================ DIAGNOSTICS: grn_v3 ================", flush=True)
            raw_v3 = v3_ck.read_bytes()
            v3_sha = hashlib.sha256(raw_v3).hexdigest()
            obj = torch.load(io.BytesIO(raw_v3), map_location="cpu", weights_only=True)
            del raw_v3
            m = V3ParametricLM(
                vocab_size=int(obj["vocab_size"]),
                d_model=int(obj["d_model"]),
                n_heads=int(obj["n_heads"]),
                n_layers=int(obj["n_layers"]),
                d_ff=int(obj["d_ff"]),
                n_semantic_heads=int(obj.get("n_semantic_heads", int(obj["n_heads"]) // 2)),
            ).to(device)
            m.load_state_dict(obj["state_dict"], strict=True)
            m.eval()

            gm = _run_v3_per_bank_mechanics(m, val_arr, lambada_items, device)
            rb, sb = gm["relay_bank"], gm["semantic_bank"]
            print(
                f"  [Per-Bank Mechanics grn_v3] Relay: rho={rb['rho_overall_mean']:.4f} (ind={rb['rho_induction_mean']:.4f}/non={rb['rho_non_induction_mean']:.4f}, LAM t={rb['lambada_paired_t']}), "
                f"HL={rb['half_life_min_med_max']}, ||S||_32K={rb['state_norm_32k_mean']} | "
                f"Semantic: HL={sb['half_life_min_med_max']}, ||S||_32K={sb['state_norm_32k_mean']} | Total ||S||_32K={gm['total_state_norm_32k_mean']}",
                flush=True,
            )
            b32 = eval_position_bucketed_32k(m, "grn_v3", val_arr, device)
            print("  [32K Buckets grn_v3]", b32["overall_ppl"], {k: v["ppl"] for k, v in b32["buckets"].items()}, flush=True)
            ndl = eval_spaced_needle_retrieval(m, "grn_v3", val_arr, device)
            print(
                "  [Needle Retrieval grn_v3]",
                " | ".join(f"D={d}:+{v['retrieval_gain_nats']:.2f}({v['primed_acc']*100:.1f}%)" for d, v in ndl.items()),
                flush=True,
            )
            doc["grn_v3"] = {
                "checkpoint_sha256": v3_sha,
                "cache_hash": cache_hash,
                "source_hash": STARTUP_HASH,
                "gate_mechanics": gm,
                "position_bucketed_32k": b32,
                "spaced_needle_retrieval": ndl,
            }
            _atomic_write_json(out_path, doc)
            del m, obj
            gc.collect()
            torch.cuda.empty_cache()

        # 2. Mamba-2 checkpoint (single-read bytes -> SHA-256 + weights_only load)
        m2_ck = CKPT_DIR / "suite1_mamba2.pt"
        if m2_ck.is_file():
            print("\n================ DIAGNOSTICS: mamba2 ================", flush=True)
            raw_m2 = m2_ck.read_bytes()
            m2_sha = hashlib.sha256(raw_m2).hexdigest()
            obj = torch.load(io.BytesIO(raw_m2), map_location="cpu", weights_only=True)
            del raw_m2
            m = Mamba2LM(
                vocab_size=int(obj["vocab_size"]),
                d_model=int(obj["d_model"]),
                n_heads=int(obj["n_heads"]),
                n_layers=int(obj["n_layers"]),
                d_ff=int(obj["d_ff"]),
            ).to(device)
            m.load_state_dict(obj["state_dict"], strict=True)
            m.eval()

            b32 = eval_position_bucketed_32k(m, "mamba2", val_arr, device)
            print("  [32K Buckets mamba2]", b32["overall_ppl"], {k: v["ppl"] for k, v in b32["buckets"].items()}, flush=True)
            ndl = eval_spaced_needle_retrieval(m, "mamba2", val_arr, device)
            print(
                "  [Needle Retrieval mamba2]",
                " | ".join(f"D={d}:+{v['retrieval_gain_nats']:.2f}({v['primed_acc']*100:.1f}%)" for d, v in ndl.items()),
                flush=True,
            )
            doc["mamba2"] = {
                "checkpoint_sha256": m2_sha,
                "cache_hash": cache_hash,
                "source_hash": STARTUP_HASH,
                "position_bucketed_32k": b32,
                "spaced_needle_retrieval": ndl,
            }
            _atomic_write_json(out_path, doc)
            del m, obj
            gc.collect()
            torch.cuda.empty_cache()


# =============================================================================
# 2. Full GRN-v3 Suite 6 + MQAR-64/128 H_r x E Capacity Law (--suite6)
# =============================================================================

def _run_suite6_v3_one(task_name: str, n_sem: int, seed: int, device: torch.device, label: str, steps_override: int | None = None, eval_batches: int = 8) -> dict[str, Any]:
    seed_everything(seed)
    train_rng = np.random.default_rng(seed * 1000 + 17)
    eval_rng = np.random.default_rng(999_999 + seed)
    seq_len, vocab_size, d_m, n_h, n_l, steps_def, bs, lr_max, gen_fn = _suite6_task_spec(task_name)
    steps = steps_def if steps_override is None else steps_override

    d_ff, _, _ = match_v3_custom_dff(d_m, n_h, n_l, n_semantic_heads=n_sem, chunk_size=min(64, seq_len))
    model = V3ParametricLM(vocab_size, d_m, n_h, n_l, d_ff, n_semantic_heads=n_sem, chunk_size=min(64, seq_len)).to(device)
    tot_p, ne_p = model.count_params()
    opt = make_optimizer(model, lr=lr_max, weight_decay=0.05)

    t0 = time.perf_counter()
    model.train()
    last_loss = float("nan")
    for st in range(steps):
        lr = get_cosine_lr(st, steps, lr_max, warmup_frac=0.05, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        x_np, y_np = gen_fn(train_rng, bs)
        x = torch.from_numpy(x_np).to(device, non_blocking=True)
        y = torch.from_numpy(y_np).to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1), ignore_index=-100)
        last_loss = float(loss.item())
        _check(math.isfinite(last_loss), f"Non-finite loss {label} {task_name} s={seed}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    model.eval()
    correct, tot_tok, tot_nll = 0, 0, 0.0
    ex4_ok, f1_ok, ex4_tot, ow_ok, ow_tot, un_ok, un_tot = 0, 0, 0, 0, 0, 0, 0
    with torch.no_grad():
        for _ in range(eval_batches):
            if task_name == "ac_multitoken_4x4":
                x_np, y_np, ow_flags = _gen_ac_multitoken_4x4_batch(eval_rng, bs, seq_len=seq_len, vocab_size=vocab_size, return_ow_flags=True)
            else:
                x_np, y_np = gen_fn(eval_rng, bs)
                ow_flags = None
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(x)
            _check(bool(torch.isfinite(logits).all().item()), f"Non-finite eval logits {label} {task_name}")
            mask = y != -100
            if mask.any():
                lm, ym = logits.float()[mask], y[mask]
                tot_nll += float(F.cross_entropy(lm, ym, reduction="sum").item())
                correct += int((lm.argmax(dim=-1) == ym).sum().item())
                tot_tok += int(ym.numel())
            if task_name == "ac_multitoken_4x4":
                assert ow_flags is not None
                ap = logits.float().argmax(dim=-1)
                for b in range(bs):
                    pidx = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)
                    for qi, g0 in enumerate(range(0, len(pidx) - 3, 4)):
                        grp = pidx[g0 : g0 + 4]
                        h4 = int((ap[b, grp] == y[b, grp]).all().item())
                        f1_ok += int((ap[b, grp[0]] == y[b, grp[0]]).item())
                        ex4_ok += h4
                        ex4_tot += 1
                        if ow_flags[b, qi]:
                            ow_ok += h4
                            ow_tot += 1
                        else:
                            un_ok += h4
                            un_tot += 1
    res: dict[str, Any] = {
        "status": "done",
        "mixer": label,
        "task": task_name,
        "n_semantic_heads": n_sem,
        "n_relay_heads": n_h - n_sem,
        "seed": seed,
        "non_emb_params": ne_p,
        "total_params": tot_p,
        "steps": steps,
        "train_loss": round(last_loss, 4),
        "eval_loss": round(tot_nll / max(1, tot_tok), 4),
        "eval_acc": round(correct / max(1, tot_tok), 4),
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    if ex4_tot > 0:
        res["eval_first_tok_acc"] = round(f1_ok / ex4_tot, 4)
        res["eval_exact4_acc"] = round(ex4_ok / ex4_tot, 4)
        if ow_tot > 0:
            res["eval_exact4_overwritten_acc"] = round(ow_ok / ow_tot, 4)
        if un_tot > 0:
            res["eval_exact4_untouched_acc"] = round(un_ok / un_tot, 4)
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def run_suite6_extras(device: torch.device) -> None:
    out_path = RESULTS_DIR / "v3_suite6.json"
    exec_lock = RESULTS_DIR / ".exec_v3_suite6.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        # 1. All 10 Suite 6 tasks for canonical GRN-v3 (2R+2S at H=4)
        plan: list[tuple[str, int, str]] = [(t, 2, "grn_v3") for t in SUITE6_TASKS]
        # 2. MQAR-64 & MQAR-128 H_r x E Capacity-Law Check (3R+1S = 96 slots, 4R+0S = 128 slots)
        for t in ("mqar_64", "mqar_128"):
            plan.append((t, 1, "grn_v3_3r1s"))
            plan.append((t, 0, "grn_v3_4r0s"))

        for tname, n_sem, label in plan:
            for seed in (42, 123, 456):
                key = f"{tname}__{label}__seed{seed}"
                mhash = _extras_manifest({"suite": 6, "task": tname, "label": label, "n_sem": n_sem, "seed": seed}, "synthetic", device)
                doc = _read_json_or_empty(out_path)
                if _skip_or_reject(doc, key, mhash):
                    continue
                rec = _run_suite6_v3_one(tname, n_sem, seed, device, label)
                rec["manifest_hash"] = mhash
                doc = _read_json_or_empty(out_path)
                doc["meta"] = {"suite": "6_v3_and_caplaw", "env": _device_info(device), "source_hash": STARTUP_HASH}
                doc.setdefault("runs", {})[key] = rec
                _atomic_write_json(out_path, doc)
                ex = f" exact4={rec['eval_exact4_acc']*100:.1f}%" if "eval_exact4_acc" in rec else ""
                print(f"  [Suite6 {label:12s} {tname:20s} s={seed}] acc={rec['eval_acc']*100:5.1f}%{ex} ({rec['wall_time_s']:.1f}s)", flush=True)


# =============================================================================
# 3. Queue #2: Dual-Lag Ratio Pareto Sweep (6R+2S and 2R+6S) (--ratio-sweep)
# =============================================================================

def _train_simple_lm(
    model: nn.Module,
    label: str,
    seq_len: int,
    total_tokens: int,
    batch_tokens: int,
    micro_bs: int,
    lr_max: float,
    seed: int,
    train_mm: np.memmap,
    device: torch.device,
    use_compile: bool = True,
    log_every: int = 200,
) -> dict[str, Any]:
    grad_accum = batch_tokens // (micro_bs * seq_len)
    total_steps = math.ceil(total_tokens / batch_tokens)
    total_params, non_emb_params = model.count_params()
    opt = make_optimizer(model, lr=lr_max, weight_decay=0.1)
    loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=seed)

    compiled_ok = False
    if use_compile and device.type == "cuda" and hasattr(model, "compile_blocks"):
        try:
            with torch.random.fork_rng(devices=[device]):
                model.compile_blocks()
                model.train()
                opt.zero_grad(set_to_none=True)
                xw = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
                yw = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lw = F.cross_entropy(model(xw).float().reshape(-1, VOCAB_SIZE), yw.reshape(-1))
                _check(bool(torch.isfinite(lw).item()), "Non-finite compile warmup")
                lw.backward()
                opt.zero_grad(set_to_none=True)
                del xw, yw, lw
                torch.cuda.synchronize(device)
            compiled_ok = True
        except Exception as e:
            print(f"[warn] compile failed for {label}: {e}", flush=True)
            model.clear_compiled_blocks()
            opt.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    t_warm: float | None = None
    last_loss = float("nan")
    model.train()
    for step in range(total_steps):
        lr = get_cosine_lr(step, total_steps, lr_max)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        la = 0.0
        for _ in range(grad_accum):
            inp, tgt = loader.next_batch(micro_bs)
            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1))
            lv = float(loss.item())
            _check(math.isfinite(lv), f"Non-finite loss {label} step {step + 1}")
            (loss / grad_accum).backward()
            la += lv / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        last_loss = la
        done = step + 1
        if done == 5:
            torch.cuda.synchronize(device)
            t_warm = time.perf_counter()
        if done % log_every == 0 or done == total_steps:
            torch.cuda.synchronize(device)
            now = time.perf_counter()
            tps = ((done - 5) * batch_tokens) / max(1e-6, now - t_warm) if t_warm else (done * batch_tokens) / max(1e-6, now - t0)
            print(f"  [{label}] step {done:4d}/{total_steps} | loss={la:.4f} | lr={lr:.2e} | {tps/1e3:5.1f}k tok/s", flush=True)

    torch.cuda.synchronize(device)
    t_end = time.perf_counter()
    wall = t_end - t0
    exact_tok = total_steps * batch_tokens
    steady_tps = ((total_steps - 5) * batch_tokens) / max(1e-6, t_end - t_warm) if t_warm else exact_tok / max(1e-6, wall)
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
    del opt
    if hasattr(model, "clear_compiled_blocks"):
        model.clear_compiled_blocks()
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "label": label,
        "total_params": total_params,
        "non_emb_params": non_emb_params,
        "steps_run": total_steps,
        "tokens_trained": exact_tok,
        "lr_max": lr_max,
        "seed": seed,
        "compiled": compiled_ok,
        "final_train_loss": round(last_loss, 5),
        "wall_time_s": round(wall, 2),
        "steady_tok_s": round(steady_tps, 1),
        "peak_vram_mb": peak_mb,
    }


def run_ratio_sweep(device: torch.device, use_compile: bool) -> None:
    out_path = RESULTS_DIR / "v3_ratio_sweep.json"
    exec_lock = RESULTS_DIR / ".exec_v3_ratio.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        cache_hash = verify_cache_manifest(CACHE_DIR)
        train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
        for label, n_sem in (("grn_v3_2sem_6r2s", 2), ("grn_v3_6sem_2r6s", 6)):
            mhash = _extras_manifest({"suite": "ratio_sweep", "label": label, "n_sem": n_sem, "compile": use_compile}, cache_hash, device)
            doc = _read_json_or_empty(out_path)
            if _skip_or_reject(doc, label, mhash):
                print(f"[RatioSweep] Skipping already-completed {label}", flush=True)
                continue
            seed_everything(42)
            dff, _, _ = match_v3_custom_dff(512, 8, 8, n_semantic_heads=n_sem)
            model = V3ParametricLM(VOCAB_SIZE, 512, 8, 8, dff, n_semantic_heads=n_sem).to(device)
            _pair_init_ratio_model(model, 42)
            print(f"[RatioSweep] START {label} (n_sem={n_sem}/8, d_ff={dff})", flush=True)
            tstats = _train_simple_lm(model, label, 512, 100_000_000, 65_536, 16, 6e-4, 42, train_mm, device, use_compile=use_compile)
            model.eval()
            val_res = eval_val_and_bigram(model, val_arr, seq_len=512, batch_size=16, device=device)
            copy_res = eval_copy_probe(model, val_arr, lengths=(512, 2048), n_samples=16, device=device)
            extrap_res = eval_length_extrapolation(model, val_arr, lengths=(2048, 4096, 8192, 16384), device=device, max_tokens=262_144)
            wiki_res = eval_wikitext103(model, wiki_arr, seq_len=512, batch_size=16, device=device)
            lam_res = eval_lambada(model, lambada_items, max_seq_len=512, batch_size=16, device=device)

            doc = _read_json_or_empty(out_path)
            doc["meta"] = {"suite": "ratio_sweep", "env": _device_info(device), "cache_hash": cache_hash, "source_hash": STARTUP_HASH}
            doc.setdefault("runs", {})[label] = {
                "status": "done",
                "manifest_hash": mhash,
                "n_semantic_heads": n_sem,
                "n_relay_heads": 8 - n_sem,
                "train": tstats,
                "val": val_res,
                "copy_probe": copy_res,
                "extrapolation": extrap_res,
                "wikitext103": wiki_res,
                "lambada": lam_res,
            }
            _atomic_write_json(out_path, doc)
            print(_format_suite3_summary(label, val_res, copy_res, extrap_res, wiki_res, lam_res, tstats), flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()


# =============================================================================
# 4. Learning-Rate Sensitivity Check (lr in {3e-4, 6e-4, 1.2e-3}) (--lr-sweep)
# =============================================================================

def run_lr_sweep(device: torch.device, use_compile: bool) -> None:
    out_path = RESULTS_DIR / "lr_sensitivity.json"
    exec_lock = RESULTS_DIR / ".exec_lr_sweep.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        cache_hash = verify_cache_manifest(CACHE_DIR)
        train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
        for model_name in ("grn_v3", "gdn2", "transformer"):
            for lr_max in (3e-4, 6e-4, 1.2e-3):
                key = f"{model_name}__lr{lr_max:.0e}"
                mhash = _extras_manifest({"suite": "lr_sensitivity", "model": model_name, "lr_max": lr_max, "compile": use_compile}, cache_hash, device)
                doc = _read_json_or_empty(out_path)
                if _skip_or_reject(doc, key, mhash):
                    print(f"[LR-Sweep] Skipping already-completed {key}", flush=True)
                    continue
                seed_everything(42)
                if model_name == "grn_v3":
                    dff, _, _ = match_v3_custom_dff(384, 6, 6, n_semantic_heads=3)
                    model: nn.Module = V3ParametricLM(VOCAB_SIZE, 384, 6, 6, dff, n_semantic_heads=3).to(device)
                else:
                    model = build_lm(
                        model_name, VOCAB_SIZE, d_model=384, n_heads=6, n_layers=6, grad_checkpointing=(model_name == "gdn2")
                    ).to(device)
                print(f"[LR-Sweep] START {key}", flush=True)
                tstats = _train_simple_lm(model, key, 512, 50_000_000, 65_536, 16, lr_max, 42, train_mm, device, use_compile=use_compile)
                model.eval()
                val_res = eval_val_and_bigram(model, val_arr, seq_len=512, batch_size=16, device=device)
                extrap_res = eval_length_extrapolation(model, val_arr, lengths=(512, 16384), device=device, max_tokens=262_144)
                wiki_res = eval_wikitext103(model, wiki_arr, seq_len=512, batch_size=16, device=device)
                lam_res = eval_lambada(model, lambada_items, max_seq_len=512, batch_size=16, device=device)
                doc = _read_json_or_empty(out_path)
                doc["meta"] = {"suite": "lr_sensitivity", "env": _device_info(device), "cache_hash": cache_hash, "source_hash": STARTUP_HASH}
                doc.setdefault("runs", {})[key] = {
                    "status": "done",
                    "manifest_hash": mhash,
                    "model": model_name,
                    "lr_max": lr_max,
                    "train": tstats,
                    "val": val_res,
                    "extrapolation": extrap_res,
                    "wikitext103": wiki_res,
                    "lambada": lam_res,
                }
                _atomic_write_json(out_path, doc)
                print(
                    f"  [LR-Sweep DONE {key}] val_ppl={val_res['val_ppl']:.2f} | bigram={_fmt_opt(val_res['bigram_ind_loss'])} | "
                    f"16K={_fmt_opt(extrap_res.get('16384', {}).get('ppl'), '.2f')} | wt103={wiki_res['ppl']:.2f} | lambada={lam_res['ppl']:.1f}",
                    flush=True,
                )
                del model
                gc.collect()
                torch.cuda.empty_cache()


def verify_extras(device: torch.device) -> None:
    print(f"=== v3_extras Verification (device={device}) ===", flush=True)
    for n_sem in (0, 1, 2, 4, 6, 8):
        if n_sem <= 8:
            dff, act, ref = match_v3_custom_dff(512, 8, 8, n_semantic_heads=n_sem)
            print(f"  [Suite3 n_sem={n_sem}/8] d_ff={dff} non_emb={act:,} ({(act-ref)/ref*100:+.2f}%)", flush=True)
    r6 = _run_suite6_v3_one("ac_multitoken_4x4", 2, 42, device, "smoke", steps_override=1, eval_batches=1)
    _check("eval_exact4_acc" in r6, "Missing exact4 key")
    r_m = _run_suite6_v3_one("mqar_64", 1, 42, device, "smoke_3r1s", steps_override=1, eval_batches=1)
    _check(r_m["n_relay_heads"] == 3 and r_m["n_semantic_heads"] == 1, "Bad 3R+1S split")
    print("=== v3_extras Verification PASSED ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="GRN-v3 Proactive Diagnostics, Suite 6, Ratio Sweep & LR Sensitivity")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--suite6", action="store_true")
    parser.add_argument("--ratio-sweep", action="store_true")
    parser.add_argument("--lr-sweep", action="store_true")
    parser.add_argument("--gpu", type=str, default="gpu1", choices=("gpu0", "gpu1"))
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    if args.verify and args.cpu and not any((args.diagnostics, args.suite6, args.ratio_sweep, args.lr_sweep)):
        verify_extras(torch.device("cpu"))
        return

    device = setup_and_verify_gpu(args.gpu)
    if args.verify:
        verify_extras(device)
    if args.diagnostics:
        run_diagnostics_extras(device)
    if args.suite6:
        run_suite6_extras(device)
    if args.ratio_sweep:
        run_ratio_sweep(device, use_compile=args.compile)
    if args.lr_sweep:
        run_lr_sweep(device, use_compile=args.compile)


if __name__ == "__main__":
    main()

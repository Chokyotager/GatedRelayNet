"""Gated RelayNet v2a (GRN-v2a) Ablation Variants, Verification Gate, and Experimental Runners.

Standalone module that does NOT modify core files (`gated_relaynet.py`, `mixers.py`, `evals.py`,
`run_suite.py`, `data_prep.py`) while resolving all Astra 6.3 Pass 1 findings (H01, M01-M06, L01-L05):
  1. Confound-free leave-one-out (LOO) ablation family isolating all 4 upgrades of canonical GRN-v2a:
       - `grn_v2a`                        : Canonical GRN-v2a (GatedRelayNetV2)
       - `grn_v2a_pre_conv`               : Placement-only control (H01): linear shared pre-QKV conv4 -> qkv_proj -> SiLU
                                            (identical to canonical when conv taps are identity!)
       - `grn_v2a_no_read_blend`          : Ablates query-key readout blend (rho_t = 0, pure key-basis S_t k_t)
       - `grn_v2a_coupled_write`          : Ablates decoupled channel-wise value write (w_t = beta_t, param-matched d_ff)
       - `grn_v2a_coupled_write_fixed_dff`: M01 control: coupled write keeping canonical d_ff fixed (no MLP expansion)
       - `grn_v2a_uniform_decay`          : Historical GRN-v1 uniform decay bias (-5.3)
       - `grn_v2a_uniform_decay_matched`  : M03 control: uniform decay bias matched to canonical geometric-mean log-decay
     plus MQAR decay sensitivity controls (M04):
       - `grn_v2a_head0_slow`             : Only head 0 shifted (-2.0 -> -3.5); heads 1..H-1 identical to canonical
       - `grn_v2a_decay_range_35_75`      : Full linearly spaced decay range [-3.5, -7.5]
  2. Paired canonical initialization (`pair_init_from_canonical`, M02) across Suite 3 LOO arms so shared
     weights start identically across arms under the same seed.
  3. Complete Verification Gate (`--verify`, L01-L05): FP32 step/streaming parity on ALL state tensors
     (S, k_prev, conv_hist) with non-identity conv taps & nonzero incoming state, B=1 step() storage hygiene,
     exact causality == 0.0, identity-conv equivalence for `grn_v2a_pre_conv` vs `grn_v2a` (H01 proof),
     explicit `.bfloat16()` test (L04), CUDA BF16+TF32 adversarial stress with perturbed gates/conv,
     and +/-1% non-emb param matching across all Suite geometries.
  4. Complete 7-file manifest hashing (M05) & GPU provenance enforcement (M06).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from data_prep import CACHE_DIR, verify_cache_manifest
from evals import (
    eval_copy_probe,
    eval_lambada,
    eval_length_extrapolation,
    eval_val_and_bigram,
    eval_wikitext103,
)
from gated_relaynet_v2 import (
    GRN2State,
    GatedRelayNetV2,
    _apply_depthwise_conv4,
    _apply_depthwise_conv4_linear,
    _head_rms_norm,
)
from mixers import RMSNorm, SwiGLU, build_mixer, compute_matched_dff
from run_suite import (
    RESULTS_DIR,
    RESUME_DIR,
    VOCAB_SIZE,
    TokenBatchIterator,
    _chunked_train_ce_loss,
    _fmt_opt,
    _gen_ac_docswitch_batch,
    _gen_ac_multitoken_4x4_batch,
    _gen_ac_shared_vocab_batch,
    _gen_lagk_batch,
    _gen_mqar_batch,
    _save_resume_state,
    _state_memory_stats,
    can_skip_completed,
    get_cosine_lr,
    gpu_info_dict,
    load_cached_tokens,
    load_json,
    make_optimizer,
    save_json_atomic,
    seed_everything,
    setup_and_verify_gpu,
)


V2A_LOO_ARMS = (
    "grn_v2a",
    "grn_v2a_pre_conv",
    "grn_v2a_no_read_blend",
    "grn_v2a_coupled_write",
    "grn_v2a_coupled_write_fixed_dff",
    "grn_v2a_uniform_decay",
    "grn_v2a_uniform_decay_matched",
)

V2A_SENS_VARIANTS = (
    "grn_v2a_head0_slow",
    "grn_v2a_decay_range_35_75",
)

V2A_ALL_VARIANTS = V2A_LOO_ARMS + V2A_SENS_VARIANTS

# Centralized task -> GPU worker map (M06):
# GPU 1 (RTX 4080 SUPER): Suite 2, Suite 3a (v2a LOO ablation), Suite 6, mqar_sens
# GPU 0 (RTX 4070 Ti SUPER): Suite 5 (100% homogeneous with results/suite5.json)
TASK_TO_GPU_WORKER = {
    "suite2": "gpu1",
    "suite3": "gpu1",
    "suite6": "gpu1",
    "mqar_sens": "gpu1",
    "suite5": "gpu0",
}


def compute_matched_uniform_decay_bias(
    n_heads: int, decay_bias_range: tuple[float, float] = (-2.0, -7.5)
) -> float:
    """Compute uniform decay bias matching canonical geometric-mean retention factor (M03)."""
    if n_heads <= 0:
        raise ValueError(f"n_heads must be positive, got {n_heads}")
    if n_heads == 1:
        biases = np.array([0.5 * (decay_bias_range[0] + decay_bias_range[1])], dtype=np.float64)
    else:
        biases = np.linspace(decay_bias_range[0], decay_bias_range[1], n_heads, dtype=np.float64)
    # Numerically stable softplus(x) = log1p(exp(-|x|)) + max(x, 0)
    rates = np.log1p(np.exp(-np.abs(biases))) + np.maximum(biases, 0.0)
    mean_rate = float(rates.mean())
    return float(math.log(math.expm1(mean_rate)))


# =============================================================================
# Parameterized GRN-v2a Ablation Mixer
# =============================================================================

class GatedRelayNetV2Ablation(nn.Module):
    """Surgical ablation wrapper isolating each of GRN-v2a's four upgrades.

    Args:
        conv_placement:
          - 'post_qkv': canonical v2a separate conv4 + SiLU on Q, K, V: SiLU(C_{3D}(W_qkv x))
          - 'pre_qkv': placement-only control (H01): linear shared conv4 on x followed by qkv_proj and
            identical post-projection SiLU: SiLU(W_qkv C_D(x)). Reduces identically to canonical when
            conv taps are identity [0, 0, 0, 1].
        use_read_blend: If True, r_t = normalize((1-rho_t)k_t + rho_t q_t); if False, r_t = k_t.
        use_decoupled_write: If True, decoupled low-rank channel-wise write w_t; if False, w_t = beta_t.
        decay_bias_range: Per-head linear endpoints for initial decay bias (ignored if decay_bias_override set).
        decay_bias_override: Optional explicit per-head decay bias vector of length n_heads (M04).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        chunk_size: int = 64,
        conv_placement: str = "post_qkv",
        use_read_blend: bool = True,
        use_decoupled_write: bool = True,
        decay_bias_range: tuple[float, float] = (-2.0, -7.5),
        decay_bias_override: list[float] | None = None,
        erase_bias_init: float = -2.0,
        write_bias_init: float = -2.5,
        read_bias_init: float = -2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or chunk_size <= 0:
            raise ValueError(
                f"d_model ({d_model}), n_heads ({n_heads}), and chunk_size ({chunk_size}) must all be positive."
            )
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        if conv_placement not in ("post_qkv", "pre_qkv"):
            raise ValueError(f"Unknown conv_placement: {conv_placement!r}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.conv_placement = conv_placement
        self.use_read_blend = use_read_blend
        self.use_decoupled_write = use_decoupled_write
        self.eps = eps

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        nn.init.normal_(self.qkv_proj.weight, std=0.02)

        if conv_placement == "post_qkv":
            cw = torch.zeros(3 * d_model, 4)
            cw[:, 3] = 1.0
            self.qkv_conv_weight: nn.Parameter | None = nn.Parameter(cw)
            self.pre_conv_weight: nn.Parameter | None = None
        else:
            cw = torch.zeros(d_model, 4)
            cw[:, 3] = 1.0
            self.pre_conv_weight = nn.Parameter(cw)
            self.qkv_conv_weight = None

        self.erase_gate = nn.Linear(2 * d_model, 2 * n_heads, bias=True)
        nn.init.zeros_(self.erase_gate.weight)
        eb = torch.zeros(2 * n_heads)
        eb[:n_heads] = erase_bias_init
        self.erase_gate.bias = nn.Parameter(eb)

        if use_decoupled_write:
            gate_rank = max(16, self.head_dim)
            self.write_a: nn.Linear | None = nn.Linear(2 * d_model, gate_rank, bias=False)
            self.write_b: nn.Linear | None = nn.Linear(gate_rank, d_model, bias=True)
            nn.init.normal_(self.write_a.weight, std=0.02)
            nn.init.zeros_(self.write_b.weight)
            nn.init.constant_(self.write_b.bias, write_bias_init)
        else:
            self.write_a = None
            self.write_b = None

        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.decay_proj.weight)
        if decay_bias_override is not None:
            if len(decay_bias_override) != n_heads:
                raise ValueError(f"decay_bias_override length {len(decay_bias_override)} != n_heads {n_heads}")
            decay_bias = torch.tensor(decay_bias_override, dtype=torch.float32)
        elif n_heads == 1:
            decay_bias = torch.tensor([0.5 * (decay_bias_range[0] + decay_bias_range[1])], dtype=torch.float32)
        else:
            decay_bias = torch.linspace(decay_bias_range[0], decay_bias_range[1], n_heads, dtype=torch.float32)
        self.decay_proj.bias = nn.Parameter(decay_bias)

        if use_read_blend:
            self.read_gate: nn.Linear | None = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.read_gate.weight)
            nn.init.constant_(self.read_gate.bias, read_bias_init)
        else:
            self.read_gate = None

        self.out_norm = nn.Parameter(torch.ones(n_heads, self.head_dim))
        self.out_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_gate.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2 * max(1, n_layers)))

    def init_state(self, batch_size: int, device: torch.device | None = None) -> GRN2State:
        dev = device if device is not None else self.out_proj.weight.device
        conv_dim = 3 * self.d_model if self.conv_placement == "post_qkv" else self.d_model
        return GRN2State(
            S=torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=dev),
            k_prev=torch.zeros(batch_size, self.n_heads, self.head_dim, dtype=torch.float32, device=dev),
            conv_hist=torch.zeros(batch_size, 3, conv_dim, dtype=torch.float32, device=dev),
        )

    def _project_qkv_and_gates(
        self, x: Tensor, conv_hist: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        B, N, D = x.shape
        H, E = self.n_heads, self.head_dim

        if self.conv_placement == "post_qkv":
            qkv_raw = self.qkv_proj(x)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                qkv_act, new_conv_hist = _apply_depthwise_conv4(qkv_raw.float(), conv_hist, self.qkv_conv_weight)
                q, k, v = qkv_act.view(B, N, 3, H, E).unbind(dim=2)
        else:
            # H01 FIX: Placement-only control — linear pre-QKV conv4 followed by IDENTICAL post-QKV SiLU!
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                c_lin, new_conv_hist = _apply_depthwise_conv4_linear(x.float(), conv_hist, self.pre_conv_weight)
            qkv_raw = self.qkv_proj(c_lin.to(x.dtype))
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                qkv_act = F.silu(qkv_raw.float())
                q, k, v = qkv_act.view(B, N, 3, H, E).unbind(dim=2)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            k_norm = F.normalize(k, dim=-1, eps=self.eps)
            qv = torch.cat([q.reshape(B, N, D), v.reshape(B, N, D)], dim=-1)
            gl = F.linear(qv, self.erase_gate.weight.float(), self.erase_gate.bias.float())
            beta = torch.sigmoid(gl[..., :H]) * torch.sigmoid(gl[..., H:])  # (B, N, H)

            if self.use_decoupled_write:
                assert self.write_a is not None and self.write_b is not None
                wa = F.linear(qv, self.write_a.weight.float(), None)
                w_gate = torch.sigmoid(
                    F.linear(wa, self.write_b.weight.float(), self.write_b.bias.float())
                ).view(B, N, H, E)
            else:
                w_gate = beta[..., None].expand(B, N, H, E)

            x_fp32 = x.float()
            d_logits = F.linear(x_fp32, self.decay_proj.weight.float(), self.decay_proj.bias.float())
            alpha = torch.exp(-F.softplus(d_logits)).clamp(min=1e-4)

            if self.use_read_blend:
                assert self.read_gate is not None
                q_norm = F.normalize(q, dim=-1, eps=self.eps)
                r_logits = F.linear(x_fp32, self.read_gate.weight.float(), self.read_gate.bias.float())
                rho = torch.sigmoid(r_logits)
                read_vec = F.normalize((1.0 - rho[..., None]) * k_norm + rho[..., None] * q_norm, dim=-1, eps=self.eps)
            else:
                read_vec = k_norm

        return k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist

    def forward(
        self,
        x: Tensor,
        state: GRN2State | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, GRN2State]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, N, D), got shape {tuple(x.shape)}.")
        B, N, D = x.shape
        if N <= 0:
            raise ValueError(f"Empty sequence length N={N} is not supported.")
        H, E, C = self.n_heads, self.head_dim, self.chunk_size
        if state is None:
            state = self.init_state(B, x.device)
        S, k_prev, conv_hist = state

        k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist = self._project_qkv_and_gates(x, conv_hist)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            last_k = k_norm[:, N - 1]
            pad = (-N) % C
            T = N + pad
            n_chunks = T // C
            if pad > 0:
                k_norm = F.pad(k_norm, (0, 0, 0, 0, 0, pad))
                read_vec = F.pad(read_vec, (0, 0, 0, 0, 0, pad))
                v = F.pad(v, (0, 0, 0, 0, 0, pad))
                w_gate = F.pad(w_gate, (0, 0, 0, 0, 0, pad))
                beta = F.pad(beta, (0, 0, 0, pad))
                alpha = F.pad(alpha, (0, 0, 0, pad), value=1.0)

            k_shift = torch.cat([k_prev[:, None, :, :], k_norm[:, :-1, :, :]], dim=1)
            Kw = k_shift.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            R = read_vec.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            V = v.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            W_c = w_gate.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            B_c = beta.view(B, n_chunks, C, H).permute(0, 3, 1, 2)
            A_c = alpha.view(B, n_chunks, C, H).permute(0, 3, 1, 2)

            G = torch.log(A_c).cumsum(dim=-1)
            gexp = G.exp()
            Dm = (G[..., :, None] - G[..., None, :]).clamp(max=0.0).exp()
            KwKw = Kw @ Kw.transpose(-1, -2)

            eye = torch.eye(C, dtype=torch.float32, device=x.device)
            L_mat = (B_c[..., None] * Dm * KwKw).tril(diagonal=-1) + eye
            rhs_both = torch.cat([W_c * V, (B_c * gexp)[..., None] * Kw], dim=-1)
            sol_both = torch.linalg.solve_triangular(L_mat, rhs_both, upper=False)
            U_all, P_all = sol_both.split(E, dim=-1)

            d_end = Dm[..., -1, :]
            g_end = gexp[..., -1]
            Kw_dec = Kw * d_end[..., None]

            S_list = []
            Z_list = []
            for i in range(n_chunks):
                S_list.append(S)
                Z_i = U_all[:, :, i] - P_all[:, :, i] @ S.transpose(-1, -2)
                Z_list.append(Z_i)
                S = g_end[:, :, i, None, None] * S + Z_i.transpose(-1, -2) @ Kw_dec[:, :, i]

            S_hist = torch.stack(S_list, dim=2)
            Z_all = torch.stack(Z_list, dim=2)

            RKw = R @ Kw.transpose(-1, -2)
            out_all = gexp[..., None] * (R @ S_hist.transpose(-1, -2)) + (Dm * RKw).tril(diagonal=0) @ Z_all
            O = out_all.reshape(B, H, T, E)[:, :, :N]
            O = _head_rms_norm(O, self.out_norm.float()[None, :, None, :], eps=self.eps)
            O_flat = O.permute(0, 2, 1, 3).reshape(B, N, D)

        gate_act = F.silu(self.out_gate(x))
        y = self.out_proj(O_flat.to(gate_act.dtype) * gate_act)

        new_state = GRN2State(S, last_k, new_conv_hist)
        return y.to(x.dtype), (new_state.detach() if detach_state else new_state)

    def step(self, x_t: Tensor, state: GRN2State | None = None) -> tuple[Tensor, GRN2State]:
        if x_t.ndim == 2:
            squeeze_seq = True
            x_in = x_t.unsqueeze(1)
        elif x_t.ndim == 3 and x_t.shape[1] == 1:
            squeeze_seq = False
            x_in = x_t
        else:
            raise ValueError(f"step() expects shape (B, D) or (B, 1, D), got {tuple(x_t.shape)}.")
        B, _, D = x_in.shape
        if state is None:
            state = self.init_state(B, x_in.device)
        S, k_prev, conv_hist = state

        k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist = self._project_qkv_and_gates(x_in, conv_hist)

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            kt = k_norm[:, 0]
            rt = read_vec[:, 0]
            vt = v[:, 0]
            bt = beta[:, 0]
            wt = w_gate[:, 0]
            at = alpha[:, 0]

            S = at[..., None, None] * S
            pred = torch.einsum("bhef,bhf->bhe", S, k_prev)
            zt = wt * vt - bt[..., None] * pred
            S = S + torch.einsum("bhe,bhf->bhef", zt, k_prev)

            o_t = torch.einsum("bhef,bhf->bhe", S, rt)
            o_t = _head_rms_norm(o_t, self.out_norm.float()[None, :, :], eps=self.eps)
            o_flat = o_t.reshape(B, 1, D)

        gate_act = F.silu(self.out_gate(x_in))
        y = self.out_proj(o_flat.to(gate_act.dtype) * gate_act)

        new_state = GRN2State(S, kt, new_conv_hist.clone(memory_format=torch.contiguous_format))
        out = y[:, 0] if squeeze_seq else y
        return out.to(x_t.dtype), new_state


def build_v2a_mixer(
    variant_name: str,
    d_model: int,
    n_heads: int,
    n_layers: int = 1,
    chunk_size: int = 64,
) -> nn.Module:
    if variant_name == "grn_v2a":
        return GatedRelayNetV2(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size,
            use_conv=True, decay_bias_range=(-2.0, -7.5),
        )
    if variant_name == "grn_v2a_uniform_decay":
        return GatedRelayNetV2(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size,
            use_conv=True, decay_bias_range=(-5.3, -5.3),
        )
    if variant_name == "grn_v2a_uniform_decay_matched":
        b_m = compute_matched_uniform_decay_bias(n_heads, (-2.0, -7.5))
        return GatedRelayNetV2(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size,
            use_conv=True, decay_bias_range=(b_m, b_m),
        )
    if variant_name == "grn_v2a_decay_range_35_75":
        return GatedRelayNetV2(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size,
            use_conv=True, decay_bias_range=(-3.5, -7.5),
        )
    if variant_name == "grn_v2a_head0_slow":
        # M2-02 FIX: Use canonical GatedRelayNetV2 FP32 linspace directly and overwrite ONLY head 0!
        if n_heads < 2:
            raise ValueError(f"grn_v2a_head0_slow requires n_heads >= 2 (got {n_heads}).")
        layer = GatedRelayNetV2(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size,
            use_conv=True, decay_bias_range=(-2.0, -7.5),
        )
        with torch.no_grad():
            layer.decay_proj.bias[0] = -3.5
        return layer
    if variant_name == "grn_v2a_pre_conv":
        return GatedRelayNetV2Ablation(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size,
            conv_placement="pre_qkv", use_read_blend=True, use_decoupled_write=True,
            decay_bias_range=(-2.0, -7.5),
        )
    if variant_name == "grn_v2a_no_read_blend":
        return GatedRelayNetV2Ablation(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size,
            conv_placement="post_qkv", use_read_blend=False, use_decoupled_write=True,
            decay_bias_range=(-2.0, -7.5),
        )
    if variant_name in ("grn_v2a_coupled_write", "grn_v2a_coupled_write_fixed_dff"):
        return GatedRelayNetV2Ablation(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size,
            conv_placement="post_qkv", use_read_blend=True, use_decoupled_write=False,
            decay_bias_range=(-2.0, -7.5),
        )
    raise ValueError(f"Unknown v2a variant: {variant_name!r}. Expected one of {V2A_ALL_VARIANTS}.")


def match_v2a_variant_dff(
    variant_name: str,
    d_model: int,
    n_heads: int,
    n_layers: int,
    chunk_size: int = 64,
) -> tuple[int, int, int]:
    """Match non-embedding parameter count of any v2a variant to canonical GRN within +/-1%.

    Exception (M01): `grn_v2a_coupled_write_fixed_dff` intentionally retains the EXACT `d_ff` of
    canonical `grn_v2a` to separate write-gate decoupling from MLP parameter reallocation.
    """
    base_grn_dff, grn_non_emb, _ = compute_matched_dff("grn", d_model, n_heads, n_layers, chunk_size=chunk_size)
    with torch.device("meta"):
        grn_m = sum(p.numel() for p in build_mixer("grn", d_model, n_heads, n_layers, chunk_size=chunk_size).parameters())
        cand_m = sum(p.numel() for p in build_v2a_mixer(variant_name, d_model, n_heads, n_layers, chunk_size=chunk_size).parameters())
    norm_params = n_layers * 2 * d_model + d_model

    if variant_name == "grn_v2a_coupled_write_fixed_dff":
        v2a_dff, _, _ = match_v2a_variant_dff("grn_v2a", d_model, n_heads, n_layers, chunk_size=chunk_size)
        cand_non_emb = n_layers * (cand_m + 3 * d_model * v2a_dff) + norm_params
        return v2a_dff, cand_non_emb, grn_non_emb

    raw_dff = base_grn_dff + (grn_m - cand_m) / (3.0 * d_model)
    gran = 8 if d_model <= 128 else 16
    cand_dff = max(gran, int(round(raw_dff / gran) * gran))
    cand_non_emb = n_layers * (cand_m + 3 * d_model * cand_dff) + norm_params
    rel_err = abs(cand_non_emb - grn_non_emb) / grn_non_emb
    if rel_err >= 0.01:
        cand_dff = max(4, int(round(raw_dff / 4) * 4))
        cand_non_emb = n_layers * (cand_m + 3 * d_model * cand_dff) + norm_params
        rel_err = abs(cand_non_emb - grn_non_emb) / grn_non_emb
    if rel_err >= 0.01:
        raise ValueError(
            f"Param matching failed for {variant_name} (d={d_model}, H={n_heads}, L={n_layers}): "
            f"{cand_non_emb} vs {grn_non_emb} ({rel_err * 100:.3f}%)"
        )
    return cand_dff, cand_non_emb, grn_non_emb


class BlockV2Variant(nn.Module):
    def __init__(
        self, variant_name: str, d_model: int, n_heads: int, d_ff: int, n_layers: int, chunk_size: int = 64
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = build_v2a_mixer(variant_name, d_model, n_heads, n_layers, chunk_size=chunk_size)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff, n_layers=n_layers)

    def forward_train(self, x: Tensor) -> Tensor:
        h, _ = self.mixer(self.norm1(x), state=None, detach_state=True)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x

    def forward(self, x: Tensor, state: Any = None, detach_state: bool = True) -> tuple[Tensor, Any]:
        h, new_state = self.mixer(self.norm1(x), state=state, detach_state=detach_state)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, new_state

    def step(self, x_t: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        h, new_state = self.mixer.step(self.norm1(x_t), state=state)
        x_t = x_t + h
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, new_state


class RelayLMV2Variant(nn.Module):
    """Full API-compatible RelayLM backbone for any GRN-v2a variant (matches mixers.RelayLM)."""

    def __init__(
        self,
        variant_name: str,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        chunk_size: int = 64,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.mixer_name = variant_name
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.grad_checkpointing = grad_checkpointing

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [BlockV2Variant(variant_name, d_model, n_heads, d_ff, n_layers, chunk_size=chunk_size) for _ in range(n_layers)]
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
        emb = self.tok_emb.weight.numel()
        return total, total - emb

    def init_states(self, batch_size: int, device: torch.device | None = None) -> list[Any]:
        return [blk.mixer.init_state(batch_size, device=device) for blk in self.blocks]

    def init_static_states(
        self, batch_size: int, max_len: int, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
    ) -> list[Any]:
        del max_len, dtype
        return self.init_states(batch_size, device=device)

    def forward_hidden(
        self,
        input_ids: Tensor,
        states: list[Any] | None = None,
        detach_state: bool = True,
        return_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[Any]]:
        x = self.tok_emb(input_ids)
        if states is None and not return_states:
            for idx, blk in enumerate(self.blocks):
                fn = (
                    self._compiled_blocks[idx]
                    if (self._compiled_blocks is not None and self.training)
                    else blk.forward_train
                )
                if self.grad_checkpointing and self.training:
                    x = grad_checkpoint(fn, x, use_reentrant=False)
                else:
                    x = fn(x)
            return self.norm_f(x)

        new_states: list[Any] = []
        for idx, blk in enumerate(self.blocks):
            st = None if states is None else states[idx]
            x, nst = blk(x, state=st, detach_state=detach_state)
            new_states.append(nst)
        h = self.norm_f(x)
        if return_states:
            return h, new_states
        return h

    def forward(
        self,
        input_ids: Tensor,
        states: list[Any] | None = None,
        detach_state: bool = True,
        return_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[Any]]:
        out = self.forward_hidden(input_ids, states=states, detach_state=detach_state, return_states=return_states)
        if return_states:
            h, new_states = out
            return self.lm_head(h), new_states
        return self.lm_head(out)

    def step(self, token_id: Tensor, states: list[Any] | None = None) -> tuple[Tensor, list[Any]]:
        x = self.tok_emb(token_id)
        if states is None:
            states = self.init_states(x.shape[0], device=x.device)
        new_states: list[Any] = []
        for idx, blk in enumerate(self.blocks):
            x, nst = blk.step(x, state=states[idx])
            new_states.append(nst)
        logits = self.lm_head(self.norm_f(x))
        return logits, new_states


def pair_init_from_canonical(model: RelayLMV2Variant, seed: int) -> None:
    """Copy all shape-matching shared tensors from canonical `grn_v2a` under isolated CPU RNG `seed` (M02, M2-01).

    Preserves arm-specific deliberate differences (`decay_proj.bias`, `pre_conv_weight`, and wider
    MLP projections when `d_ff` differs) without mutating global Python/NumPy/CUDA RNG state.
    """
    if model.mixer_name == "grn_v2a":
        return
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        dff_c, _, _ = match_v2a_variant_dff(
            "grn_v2a", model.d_model, model.n_heads, model.n_layers, chunk_size=model.blocks[0].mixer.chunk_size
        )
        canon = RelayLMV2Variant(
            variant_name="grn_v2a",
            vocab_size=model.vocab_size,
            d_model=model.d_model,
            n_heads=model.n_heads,
            n_layers=model.n_layers,
            d_ff=dff_c,
            chunk_size=model.blocks[0].mixer.chunk_size,
            grad_checkpointing=False,
        )
    canon_sd = canon.state_dict()
    preserve_suffixes = ("decay_proj.bias", "pre_conv_weight")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(preserve_suffixes):
                continue
            if name in canon_sd and canon_sd[name].shape == param.shape:
                param.copy_(canon_sd[name].to(dtype=param.dtype, device=param.device))
    del canon, canon_sd


def build_v2a_lm(
    variant_name: str,
    vocab_size: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    chunk_size: int = 64,
    grad_checkpointing: bool = False,
    pair_init_seed: int | None = None,
) -> RelayLMV2Variant:
    dff, _, _ = match_v2a_variant_dff(variant_name, d_model, n_heads, n_layers, chunk_size=chunk_size)
    if pair_init_seed is not None:
        # M2-01 FIX: Deterministically seed EVERY variant (including canonical `grn_v2a`) under isolated CPU RNG!
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(pair_init_seed)
            model = RelayLMV2Variant(
                variant_name=variant_name,
                vocab_size=vocab_size,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff=dff,
                chunk_size=chunk_size,
                grad_checkpointing=grad_checkpointing,
            )
            if variant_name != "grn_v2a":
                pair_init_from_canonical(model, pair_init_seed)
        return model

    return RelayLMV2Variant(
        variant_name=variant_name,
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=dff,
        chunk_size=chunk_size,
        grad_checkpointing=grad_checkpointing,
    )


# =============================================================================
# Manifest Hashing (M05) & Compile Rollback Utilities
# =============================================================================

SOURCE_DEPS = (
    "gated_relaynet.py",
    "gated_relaynet_v2.py",
    "mixers.py",
    "data_prep.py",
    "evals.py",
    "run_suite.py",
    "v2a_ablations.py",
)


def compute_v2a_source_hash() -> str:
    """Hash all 7 required source dependencies relative to module directory (M05)."""
    base_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in SOURCE_DEPS:
        p = base_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Required source dependency missing for manifest hash: {p}")
        h.update(fname.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def compute_v2a_manifest(config: dict[str, Any], cache_hash: str, device: torch.device) -> tuple[str, dict[str, Any]]:
    manifest = {
        "source_hash": compute_v2a_source_hash(),
        "cache_hash": cache_hash,
        "gpu": gpu_info_dict(device),
        "config": config,
    }
    mhash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return mhash, manifest


def _verify_suite6_gpu_alignment(device: torch.device, allow_any_gpu: bool) -> None:
    """Verify Suite 6 / MQAR sensitivity runs on the exact same GPU model as `results/suite6.json` (M06, H2-02)."""
    if allow_any_gpu or device.type != "cuda":
        return
    s6_path = RESULTS_DIR / "suite6.json"
    if not s6_path.exists():
        return
    s6_gpu = load_json(s6_path).get("meta", {}).get("gpu", {}).get("device_name")
    cur_gpu = torch.cuda.get_device_name(0)
    if not isinstance(s6_gpu, str) or not s6_gpu.strip():
        raise RuntimeError("Suite 6 GPU provenance missing in existing results/suite6.json (H2-02).")
    if s6_gpu != cur_gpu:
        raise RuntimeError(
            f"Suite 6 GPU provenance mismatch (M06): existing results/suite6.json ran on {s6_gpu!r}, "
            f"but current GPU is {cur_gpu!r}."
        )


def _run_v2a_compile_warmup_once(raw_model: RelayLMV2Variant, micro_bs: int, seq_len: int, device: torch.device) -> None:
    raw_model.compile_blocks()
    raw_model.train()
    dx = torch.zeros((micro_bs, seq_len), dtype=torch.long, device=device)
    dy = torch.zeros((micro_bs, seq_len), dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits = raw_model(dx)
        loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), dy.reshape(-1))
    loss.backward()
    raw_model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _warmup_v2a_compile_or_fallback(
    raw_model: RelayLMV2Variant, micro_bs: int, seq_len: int, device: torch.device, variant_name: str
) -> bool:
    saved_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    err_msg: str | None = None
    try:
        _run_v2a_compile_warmup_once(raw_model, micro_bs, seq_len, device)
    except Exception as e:
        err_msg = str(e)

    if err_msg is None:
        raw_model.load_state_dict(saved_state)
        return True

    print(f"  [warn] torch.compile warmup failed for {variant_name}: {err_msg}; rolling back to eager.", flush=True)
    raw_model.clear_compiled_blocks()
    raw_model.zero_grad(set_to_none=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    raw_model.load_state_dict(saved_state)
    return False


# =============================================================================
# Strengthened Full Verification Gate for ALL GRN-v2a Variants (H01, L01-L05)
# =============================================================================

def _perturb_mixer_for_test(layer: nn.Module) -> None:
    """Randomize gate weights AND non-identity conv taps to exercise full recurrent + conv paths (L05)."""
    with torch.no_grad():
        for pn, p in layer.named_parameters():
            if any(k in pn for k in ("erase_gate", "write_b", "decay_proj", "read_gate")) and p.ndim >= 2:
                p.normal_(0.0, 0.05)
            elif "conv_weight" in pn:
                p.normal_(0.0, 0.25)
                p[:, 3] += 0.8


def run_v2a_verification_gate(device: torch.device) -> None:
    print(f"=== GRN-v2a Variant Verification Gate (device={device}) ===", flush=True)
    prev_mm = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    prev_cu = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        B, L, D, H = 2, 140, 256, 4
        torch.manual_seed(0)
        x = torch.randn(B, L, D, device=device)
        x_mod = x.clone()
        x_mod[:, 70:, :] += 1.0

        # 0a. Exact equivalence check between GatedRelayNetV2 and full-feature GatedRelayNetV2Ablation
        ref = GatedRelayNetV2(D, H, n_layers=6, chunk_size=32).to(device).eval()
        ab_full = GatedRelayNetV2Ablation(
            D, H, n_layers=6, chunk_size=32,
            conv_placement="post_qkv", use_read_blend=True, use_decoupled_write=True,
            decay_bias_range=(-2.0, -7.5),
        ).to(device).eval()
        ab_full.load_state_dict(ref.state_dict(), strict=True)
        with torch.no_grad():
            y_ref, s_ref = ref(x)
            y_ab, s_ab = ab_full(x)
            eq_diff = (y_ref - y_ab).abs().max().item()
            eq_st = (s_ref.S - s_ab.S).abs().max().item()
        assert eq_diff == 0.0 and eq_st == 0.0, f"Reference mismatch: out={eq_diff}, S={eq_st}"
        print(f"  [Ref equivalence] GatedRelayNetV2 == GatedRelayNetV2Ablation(full): diff={eq_diff:.1e}", flush=True)

        # 0b. H01 PROOF: With identity conv weights [0,0,0,1], grn_v2a_pre_conv == grn_v2a identically!
        pre_id = GatedRelayNetV2Ablation(
            D, H, n_layers=6, chunk_size=32,
            conv_placement="pre_qkv", use_read_blend=True, use_decoupled_write=True,
            decay_bias_range=(-2.0, -7.5),
        ).to(device).eval()
        with torch.no_grad():
            ref_sd = ref.state_dict()
            for pn, p in pre_id.named_parameters():
                if pn in ref_sd and ref_sd[pn].shape == p.shape:
                    p.copy_(ref_sd[pn])
            y_pre_id, s_pre_id = pre_id(x)
            h01_diff = (y_ref - y_pre_id).abs().max().item()
            h01_st = (s_ref.S - s_pre_id.S).abs().max().item()
        assert h01_diff < 1e-6 and h01_st < 1e-6, f"H01 identity-conv equivalence failed: {h01_diff}, {h01_st}"
        print(f"  [H01 identity-conv proof] grn_v2a_pre_conv == grn_v2a (id conv): out={h01_diff:.1e} | S={h01_st:.1e}", flush=True)

        # 0c. M2-01 & M2-02 regression tests: paired init order-independence & exact head-0-only bias isolation
        m_c1 = build_v2a_lm("grn_v2a", vocab_size=64, d_model=64, n_heads=4, n_layers=2, chunk_size=16, pair_init_seed=42)
        m_c2 = build_v2a_lm("grn_v2a", vocab_size=64, d_model=64, n_heads=4, n_layers=2, chunk_size=16, pair_init_seed=42)
        assert torch.equal(m_c1.tok_emb.weight, m_c2.tok_emb.weight), "M2-01: canonical pair_init_seed not deterministic"
        m_h0 = build_v2a_lm("grn_v2a_head0_slow", vocab_size=64, d_model=64, n_heads=4, n_layers=2, chunk_size=16, pair_init_seed=42)
        assert torch.equal(m_h0.tok_emb.weight, m_c1.tok_emb.weight), "M2-01: head0_slow tok_emb not paired"
        b_c = m_c1.blocks[0].mixer.decay_proj.bias
        b_h = m_h0.blocks[0].mixer.decay_proj.bias
        assert b_h[0].item() == -3.5 and torch.equal(b_h[1:], b_c[1:]), (
            f"M2-02: head0_slow modified non-zero heads: {b_h.tolist()} vs {b_c.tolist()}"
        )
        print("  [M2-01/M2-02 proof] pair_init_seed deterministic & head0_slow exact torch.equal on heads 1..H-1", flush=True)

        # 0d. L02/L03 input validation checks
        try:
            ref.step(x[:, :2])
            raise AssertionError("step() should reject T=2 input")
        except ValueError:
            pass
        try:
            ref(x[:, :0])
            raise AssertionError("forward() should reject N=0 input")
        except ValueError:
            pass

        # 1. Per-variant parity (ALL 3 state fields S, k_prev, conv_hist), non-identity conv taps,
        #    nonzero incoming state, chunk_size=32 AND 64, B=1 step() storage hygiene, causality, BF16 grads & explicit bf16
        for vname in V2A_ALL_VARIANTS:
            for cs in (32, 64):
                layer = build_v2a_mixer(vname, D, H, n_layers=6, chunk_size=cs).to(device)
                _perturb_mixer_for_test(layer)
                layer.eval()

                init_st = layer.init_state(B, device=device)
                nz_state = GRN2State(
                    S=torch.randn_like(init_st.S) * 0.25,
                    k_prev=F.normalize(torch.randn_like(init_st.k_prev), dim=-1),
                    conv_hist=torch.randn_like(init_st.conv_hist) * 0.25,
                )

                with torch.no_grad():
                    y_full, st_full = layer(x, state=nz_state)

                    st = nz_state
                    ys = []
                    for t in range(L):
                        yt, st = layer.step(x[:, t], st)
                        ys.append(yt)
                    y_step = torch.stack(ys, dim=1)
                    step_diff = (y_full - y_step).abs().max().item()
                    st_S_diff = (st_full.S - st.S).abs().max().item()
                    st_k_diff = (st_full.k_prev - st.k_prev).abs().max().item()
                    st_c_diff = (st_full.conv_hist - st.conv_hist).abs().max().item()

                    y1, s1 = layer(x[:, :53], state=nz_state)
                    y2, s2 = layer(x[:, 53:109], state=s1)
                    y3, s3 = layer(x[:, 109:], state=s2)
                    mc_diff = (y_full - torch.cat([y1, y2, y3], dim=1)).abs().max().item()
                    mc_st = max(
                        (st_full.S - s3.S).abs().max().item(),
                        (st_full.k_prev - s3.k_prev).abs().max().item(),
                        (st_full.conv_hist - s3.conv_hist).abs().max().item(),
                    )
                    for f in s3:
                        assert f.untyped_storage().nbytes() == f.numel() * f.element_size()

                    # L01: B=1 step() storage hygiene
                    st_b1 = layer.init_state(1, device=device)
                    _, st_b1 = layer.step(x[:1, 0], st_b1)
                    for f in st_b1:
                        assert f.untyped_storage().nbytes() == f.numel() * f.element_size(), (
                            f"B=1 step() oversized storage in {vname}: {f.untyped_storage().nbytes()} != {f.numel() * f.element_size()}"
                        )

                    y_mod, _ = layer(x_mod, state=nz_state)
                    causal_diff = (y_full[:, :70] - y_mod[:, :70]).abs().max().item()

                assert step_diff < 1e-5, f"{vname}(C={cs}) step_diff={step_diff}"
                assert st_S_diff < 1e-5 and st_k_diff < 1e-5 and st_c_diff < 1e-5, (
                    f"{vname}(C={cs}) state diffs S={st_S_diff}, k={st_k_diff}, conv={st_c_diff}"
                )
                assert mc_diff < 1e-5 and mc_st < 1e-5, f"{vname}(C={cs}) mc={mc_diff}, mc_st={mc_st}"
                assert causal_diff == 0.0, f"{vname}(C={cs}) causal_diff={causal_diff}"

            # Backward pass & finite gradients under BF16 autocast
            layer.train()
            layer.zero_grad(set_to_none=True)
            xb = x.detach().clone().requires_grad_(True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                yt, _ = layer(xb)
                yt.float().pow(2).mean().backward()
            grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in layer.parameters())
            grad_ok = grad_ok and (xb.grad is not None and torch.isfinite(xb.grad).all().item())
            assert grad_ok, f"{vname} non-finite or missing grads"

            # L04: Explicit model.bfloat16() smoke test
            layer_bf16 = build_v2a_mixer(vname, D, H, n_layers=6, chunk_size=32).to(device=device, dtype=torch.bfloat16).eval()
            with torch.no_grad():
                y_bf, _ = layer_bf16(x[:1, :40].to(torch.bfloat16))
            assert torch.isfinite(y_bf).all(), f"{vname} explicit bfloat16 failed"

            # Full LM step() vs forward() parity check
            lm = build_v2a_lm(vname, vocab_size=128, d_model=64, n_heads=4, n_layers=2, chunk_size=16, pair_init_seed=42).to(device).eval()
            toks = torch.randint(0, 128, (2, 23), device=device)
            with torch.no_grad():
                lf = lm(toks)
                sts = lm.init_static_states(2, max_len=32, device=device)
                lsteps = []
                for t in range(toks.shape[1]):
                    lt, sts = lm.step(toks[:, t], sts)
                    lsteps.append(lt)
                lm_step_diff = (lf - torch.stack(lsteps, dim=1)).abs().max().item()
            assert lm_step_diff < 1e-5, f"{vname} RelayLM step parity failed: {lm_step_diff}"

            print(
                f"  [FP32 {vname:31s}] step={step_diff:.2e} | st(S,k,c)=({st_S_diff:.1e},{st_k_diff:.1e},{st_c_diff:.1e}) "
                f"| mc={mc_diff:.2e} | lm={lm_step_diff:.2e} | causal={causal_diff:.1e} | grad={grad_ok}",
                flush=True,
            )

        # 2. CUDA BF16 + TF32 adversarial stress test WITH perturbed non-identity conv & gates (L05)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            x_adv = torch.randn(1, 1, D, device=device) + 0.05 * torch.randn(1, 192, D, device=device)
            for vname in V2A_ALL_VARIANTS:
                layer = build_v2a_mixer(vname, D, H, n_layers=6, chunk_size=64).to(device)
                _perturb_mixer_for_test(layer)
                layer.eval()
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    yf, _ = layer(x_adv)
                    st = layer.init_state(1, device=device)
                    ys = []
                    for t in range(x_adv.shape[1]):
                        yt, st = layer.step(x_adv[:, t], st)
                        ys.append(yt)
                    diff_bf = (yf.float() - torch.stack(ys, dim=1).float()).abs().max().item()
                assert torch.isfinite(yf).all() and diff_bf < 5e-2, f"{vname} BF16 stress failed: {diff_bf}"
                print(f"  [CUDA BF16+TF32 {vname:31s}] max_diff={diff_bf:.2e} | finite=True", flush=True)

        # 3. Parameter matching across all Suite geometries
        geoms = (
            ("Suite1", 768, 12, 12),
            ("Suite3", 512, 8, 8),
            ("Suite4", 256, 4, 4),
            ("Suite5", 384, 6, 6),
            ("Suite6-L", 256, 4, 2),
            ("Suite6-S", 128, 4, 2),
        )
        for label, dm, nh, nl in geoms:
            parts = []
            for vname in V2A_ALL_VARIANTS:
                dff, ne, tgt = match_v2a_variant_dff(vname, dm, nh, nl)
                pct = 100.0 * (ne - tgt) / tgt
                if vname != "grn_v2a_coupled_write_fixed_dff":
                    assert abs(pct) < 1.0, f"{vname} {label} param mismatch {pct:+.3f}%"
                parts.append(f"{vname.replace('grn_v2a_', 'v2a_')}:dff={dff}({pct:+.2f}%)")
            print(f"  [Param match {label:8s}] " + " | ".join(parts[:4]), flush=True)
            print(f"  {'':22s} " + " | ".join(parts[4:]), flush=True)

        print("=== ALL GRN-v2a VARIANT VERIFICATION CHECKS PASSED ===\n", flush=True)
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cu


# =============================================================================
# Training Helper (Resumable, Paired-Init Capable, Matching run_suite.py)
# =============================================================================

def train_v2a_variant_lm(
    variant_name: str,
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
    use_compile: bool = True,
    pair_init: bool = False,
    dry_run_steps: int | None = None,
    resume_file: Path | None = None,
    resume_save_every: int = 500,
    log_every: int = 200,
    tag: str = "",
) -> tuple[RelayLMV2Variant, dict[str, Any]]:
    seed_everything(seed)
    assert batch_tokens % (micro_bs * seq_len) == 0
    grad_accum = batch_tokens // (micro_bs * seq_len)
    total_steps = math.ceil(total_tokens / batch_tokens)
    actual_steps = min(total_steps, dry_run_steps) if dry_run_steps is not None else total_steps
    exact_tokens = actual_steps * batch_tokens

    raw_model = build_v2a_lm(
        variant_name=variant_name,
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        chunk_size=64,
        grad_checkpointing=grad_checkpointing,
        pair_init_seed=(seed if pair_init else None),
    ).to(device)
    total_params, non_emb_params = raw_model.count_params()
    d_ff = raw_model.d_ff

    compiled_ok = False
    if use_compile and device.type == "cuda":
        compiled_ok = _warmup_v2a_compile_or_fallback(raw_model, micro_bs, seq_len, device, variant_name)

    optimizer = make_optimizer(raw_model, lr=lr_max, weight_decay=0.1)
    loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=seed)

    start_step = 0
    elapsed_prior = 0.0
    prior_peak_vram_mb = 0.0
    prior_steady_tokens = 0
    prior_steady_time_s = 0.0
    prior_ckpt_io_s = 0.0
    prior_resume_saves = 0
    final_train_loss = float("nan")

    if resume_file is not None and resume_file.exists():
        ck = torch.load(resume_file, map_location="cpu", weights_only=False)
        if ck.get("manifest_hash") == manifest_hash and ck.get("step", 0) <= actual_steps:
            raw_model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            loader.cursor = int(ck["cursor"])
            start_step = int(ck["step"])
            elapsed_prior = float(ck.get("elapsed_s", 0.0))
            prior_peak_vram_mb = float(ck.get("peak_vram_mb", 0.0))
            prior_steady_tokens = int(ck.get("steady_tokens", 0))
            prior_steady_time_s = float(ck.get("steady_time_s", 0.0))
            prior_ckpt_io_s = float(ck.get("ckpt_io_s", 0.0))
            prior_resume_saves = int(ck.get("resume_saves", 0))
            final_train_loss = float(ck.get("final_train_loss", float("nan")))
            print(f"[{tag}] RESUMED {variant_name} from step {start_step}/{actual_steps}", flush=True)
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
    sess_ckpt_io_total_s = 0.0
    sess_ckpt_io_after_warm_s = 0.0
    sess_resume_saves = 0
    warmup_measure_step = start_step + min(5, max(1, (actual_steps - start_step) // 10))
    running_loss = 0.0
    running_count = 0

    print(
        f"[{tag}] START {variant_name} | d={d_model} H={n_heads} L={n_layers} d_ff={d_ff} "
        f"| non_emb={non_emb_params/1e6:.3f}M total={total_params/1e6:.2f}M "
        f"| steps={start_step}->{actual_steps} ({exact_tokens/1e6:.2f}M tok) micro_bs={micro_bs} accum={grad_accum} "
        f"ckpt={grad_checkpointing} compile={compiled_ok} pair_init={pair_init} seed={seed}",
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
            lv = float(loss.item())
            if not math.isfinite(lv):
                raise FloatingPointError(f"[{tag} {variant_name}] Non-finite loss {lv} at step {step + 1}")
            (loss / grad_accum).backward()
            step_loss += lv / grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0, error_if_nonfinite=True).item())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"[{tag} {variant_name}] Non-finite grad norm {grad_norm} at step {step + 1}")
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
                f"  [{tag} {variant_name}] step {step+1}/{actual_steps} ({tok_seen/1e6:.2f}M tok) "
                f"| loss={avg_l:.4f} | lr={lr:.2e} | gnorm={grad_norm:.2f} | {tok_s/1e3:.1f}k tok/s",
                flush=True,
            )

        if resume_file is not None and ((step + 1) % resume_save_every == 0 or (step + 1) == actual_steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_io0 = time.time()
            cur_peak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
            sess_st_tok = (
                (step + 1 - warmup_measure_step) * batch_tokens
                if (t_after_warmup is not None and (step + 1) > warmup_measure_step)
                else 0
            )
            sess_st_time = (
                max(0.0, (t_io0 - t_after_warmup) - sess_ckpt_io_after_warm_s)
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
                    "elapsed_s": elapsed_prior + (t_io0 - t0),
                    "peak_vram_mb": max(prior_peak_vram_mb, cur_peak),
                    "steady_tokens": prior_steady_tokens + sess_st_tok,
                    "steady_time_s": prior_steady_time_s + sess_st_time,
                    "ckpt_io_s": prior_ckpt_io_s + sess_ckpt_io_total_s,
                    "resume_saves": prior_resume_saves + sess_resume_saves + 1,
                    "final_train_loss": final_train_loss,
                },
            )
            io_dt = max(0.0, time.time() - t_io0)
            sess_ckpt_io_total_s += io_dt
            if t_after_warmup is not None:
                sess_ckpt_io_after_warm_s += io_dt
            sess_resume_saves += 1

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_end = time.time()
    total_time = elapsed_prior + (t_end - t0)
    total_io_s = prior_ckpt_io_s + sess_ckpt_io_total_s
    total_saves = prior_resume_saves + sess_resume_saves
    session_peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    peak_vram_mb = max(prior_peak_vram_mb, session_peak_mb) if start_step < actual_steps else prior_peak_vram_mb

    sess_st_tok = (
        (actual_steps - warmup_measure_step) * batch_tokens
        if (t_after_warmup is not None and actual_steps > warmup_measure_step)
        else 0
    )
    sess_st_time = (
        max(0.0, (t_end - t_after_warmup) - sess_ckpt_io_after_warm_s)
        if (t_after_warmup is not None and actual_steps > warmup_measure_step)
        else 0.0
    )
    cum_tok = prior_steady_tokens + sess_st_tok
    cum_time = prior_steady_time_s + sess_st_time
    steady_tok_s = (cum_tok / cum_time) if (cum_tok > 0 and cum_time > 0.0) else (exact_tokens / max(1e-6, total_time - total_io_s))

    stats = {
        "mixer": variant_name,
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
        "paired_init": pair_init,
        "lr_max": lr_max,
        "seed": seed,
        "steps_run": actual_steps,
        "planned_steps": total_steps,
        "tokens_trained": exact_tokens,
        "final_train_loss": final_train_loss,
        "wall_time_s": round(total_time, 2),
        "checkpoint_io_s": round(total_io_s, 3),
        "resume_save_count": total_saves,
        "timing_protocol": "v2_io_subtracted_steady_compute",
        "avg_tok_s": round(exact_tokens / max(1e-6, total_time), 1),
        "steady_tok_s": round(steady_tok_s, 1),
        "peak_vram_mb": peak_vram_mb,
    }

    del optimizer
    raw_model.clear_compiled_blocks()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return raw_model, stats


# =============================================================================
# Task 1 (GPU 1): Subprocess-Isolated Suite 2 Microbenchmark for GRN-v2a
# =============================================================================

def _suite2_v2a_worker(mode: str, variant: str, length: int, ckpt: bool, dry_run: bool, allow_any_gpu: bool) -> dict[str, Any]:
    device = setup_and_verify_gpu("gpu1", allow_any_gpu=allow_any_gpu)
    torch.cuda.reset_peak_memory_stats(device)

    if mode == "train":
        target_toks = 16384
        B = max(1, target_toks // length)
        try:
            model = build_v2a_lm(variant, VOCAB_SIZE, d_model=768, n_heads=12, n_layers=12, grad_checkpointing=ckpt).to(device)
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
            if any(not torch.isfinite(p).all().item() for p in model.parameters()):
                return {"oom": False, "numerical_error": "non-finite parameters after warmup"}
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            times = []
            loss_tensors = []
            grad_flags = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    h = model.forward_hidden(x)
                    loss = _chunked_train_ce_loss(model.lm_head, h, y, chunk_tokens=2048)
                loss.backward()
                torch.cuda.synchronize(device)
                t_bwd = time.perf_counter() - t0

                loss_tensors.append(loss.detach())
                g_ok = torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all()
                grad_flags.append(g_ok)
                torch.cuda.synchronize(device)  # M3-06: finish async finiteness check before starting opt timer!

                t1 = time.perf_counter()
                opt.step()
                torch.cuda.synchronize(device)
                t_opt = time.perf_counter() - t1
                times.append(t_bwd + t_opt)

            peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
            all_l = all(torch.isfinite(lt).item() for lt in loss_tensors)
            all_g = all(bool(gf.item()) for gf in grad_flags)
            all_p = all(torch.isfinite(p).all().item() for p in model.parameters())
            if not (all_l and all_g and all_p):
                return {"oom": False, "numerical_error": f"non-finite timed run (l={all_l}, g={all_g}, p={all_p})"}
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
            if any(k in str(e).lower() for k in ("non-finite", "nan", "inf")):
                return {"oom": False, "numerical_error": str(e)}
            raise

    n_warmup = 4 if dry_run else 8
    n_steps = 16 if dry_run else 64
    try:
        model = build_v2a_lm(variant, VOCAB_SIZE, d_model=768, n_heads=12, n_layers=12).to(device).eval()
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
                return {"oom": False, "numerical_error": "non-finite decode warmup"}
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            t0 = time.perf_counter()
            for _ in range(n_steps):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out_d, states = model.step(tok, states=states)
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            if not torch.isfinite(out_d).all().item():
                return {"oom": False, "numerical_error": "non-finite decode timed"}
            ms_per_tok = (dt * 1000.0) / n_steps
            return {
                "oom": False,
                "cache_type": "fixed_fp32_recurrent",
                "ms_per_tok": round(ms_per_tok, 3),
                "tok_per_s": round(1000.0 / ms_per_tok, 1),
                "state_logical_mb": round(logical_b / (1024**2), 3),
                "state_storage_mb": round(storage_b / (1024**2), 3),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1),
            }
    except torch.cuda.OutOfMemoryError:
        return {"oom": True}


def _invoke_suite2_v2a_subprocess(
    mode: str, variant: str, length: int, ckpt: bool, dry_run: bool, allow_any_gpu: bool
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        __file__,
        "--_suite2-v2a-worker",
        mode,
        variant,
        str(length),
        "1" if ckpt else "0",
        "1" if dry_run else "0",
        "1" if allow_any_gpu else "0",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.startswith("__S2V2A_RESULT__:"):
            return json.loads(line[len("__S2V2A_RESULT__:") :])
    raise RuntimeError(f"Suite 2 v2a worker failed ({mode} {variant} L={length} ckpt={ckpt}):\n{proc.stderr[-1000:]}")


def run_suite2_v2a(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    out_path = RESULTS_DIR / ("suite2_v2a_dryrun.json" if args.dry_run else "suite2_v2a.json")
    data = load_json(out_path)
    cur_gpu = gpu_info_dict(device)
    if data:
        prev_gpu = data.get("meta", {}).get("gpu", {}).get("device_name")
        if not isinstance(prev_gpu, str) or prev_gpu.strip() != cur_gpu.get("device_name"):
            raise RuntimeError(f"M4-02: Existing {out_path} has missing or mismatched GPU ({prev_gpu!r}) != current ({cur_gpu.get('device_name')!r})")
    data["meta"] = {"suite": "2_v2a", "gpu": cur_gpu, "dry_run": args.dry_run}
    results = data.setdefault("models", {})

    variant = "grn_v2a"
    train_lengths = [512, 2048] if args.dry_run else [512, 2048, 8192, 16384]
    decode_lengths = [1024, 32768] if args.dry_run else [1024, 8192, 32768]

    cfg = {"suite": "2_v2a", "mixer": variant, "train_lengths": train_lengths, "decode_lengths": decode_lengths, "dry_run": args.dry_run}
    mhash, manifest = compute_v2a_manifest(cfg, cache_hash, device)
    if can_skip_completed(results, variant, mhash):
        print(f"[Suite 2 v2a] Skipping already-completed {variant}")
        return

    print(f"[Suite 2 v2a] Isolated subprocess benchmarks for {variant}...", flush=True)
    model_res: dict[str, Any] = {"train": {}, "decode": {}, "manifest_hash": mhash, "manifest": manifest}

    for L in train_lengths:
        eg = _invoke_suite2_v2a_subprocess("train", variant, L, ckpt=False, dry_run=args.dry_run, allow_any_gpu=args.allow_any_gpu)
        ck = _invoke_suite2_v2a_subprocess("train", variant, L, ckpt=True, dry_run=args.dry_run, allow_any_gpu=args.allow_any_gpu)
        model_res["train"][str(L)] = {"seq_len": L, "eager": eg, "grad_ckpt": ck}
        print(f"  [Suite 2 v2a train L={L}] eager={eg} | ckpt={ck}", flush=True)

    for t in decode_lengths:
        dec = _invoke_suite2_v2a_subprocess("decode", variant, t, ckpt=False, dry_run=args.dry_run, allow_any_gpu=args.allow_any_gpu)
        model_res["decode"][str(t)] = dec
        print(f"  [Suite 2 v2a decode t={t}] {dec}", flush=True)

    model_res["status"] = "done"
    results[variant] = model_res
    save_json_atomic(out_path, data)


# =============================================================================
# Task 2 (GPU 1): Suite 3a — 7-Arm Confound-Free LOO Ablation of GRN-v2a (L3-03)
# =============================================================================

def run_suite3_v2a(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    out_path = RESULTS_DIR / ("suite3_v2a_dryrun.json" if args.dry_run else "suite3_v2a.json")
    data = load_json(out_path)
    data.setdefault("meta", {"suite": "3_v2a", "gpu": gpu_info_dict(device), "dry_run": args.dry_run, "cache_hash": cache_hash})
    runs = data.setdefault("runs", {})

    train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
    arms = list(V2A_LOO_ARMS[:2]) if args.dry_run else list(V2A_LOO_ARMS)
    total_tokens = 100_000_000
    batch_tokens = 65_536
    seq_len = 512
    dry_steps = 50 if args.dry_run else None

    for variant in arms:
        cfg = {
            "suite": "3_v2a", "mixer": variant, "d_model": 512, "n_heads": 8, "n_layers": 8,
            "seq_len": seq_len, "total_tokens": total_tokens, "batch_tokens": batch_tokens,
            "lr_max": 6e-4, "seed": 42, "paired_init": True, "dry_run": args.dry_run, "compile": args.compile,
        }
        mhash, manifest = compute_v2a_manifest(cfg, cache_hash, device)
        if can_skip_completed(runs, variant, mhash):
            print(f"[Suite 3 v2a] Skipping already-completed {variant}")
            continue

        resume_file = None if args.dry_run else (RESUME_DIR / f"suite3_v2a_{variant}.pt")
        model, train_stats = train_v2a_variant_lm(
            variant_name=variant,
            d_model=512, n_heads=8, n_layers=8, seq_len=seq_len,
            total_tokens=total_tokens, batch_tokens=batch_tokens, micro_bs=16,
            lr_max=6e-4, seed=42, train_mm=train_mm, device=device, manifest_hash=mhash,
            grad_checkpointing=False, use_compile=args.compile, pair_init=True, dry_run_steps=dry_steps,
            resume_file=resume_file, resume_save_every=500, log_every=25 if args.dry_run else 200,
            tag="Suite3-v2a",
        )

        val_res = eval_val_and_bigram(model, val_arr, seq_len=seq_len, batch_size=16, device=device)
        copy_res = eval_copy_probe(model, val_arr, lengths=(512, 2048), n_samples=16, device=device)
        extrap_lens = (2048, 16384) if args.dry_run else (2048, 4096, 8192, 16384)
        extrap_max = 32_768 if args.dry_run else 262_144
        extrap_res = eval_length_extrapolation(model, val_arr, lengths=extrap_lens, device=device, max_tokens=extrap_max)
        wiki_res = eval_wikitext103(model, wiki_arr, seq_len=seq_len, batch_size=16, device=device)
        lambada_res = eval_lambada(model, lambada_items, max_seq_len=seq_len, batch_size=16, device=device)

        runs[variant] = {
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
            f"  [Suite 3 v2a {variant}] DONE | val_ppl={val_res['val_ppl']:.2f} "
            f"| bigram={_fmt_opt(val_res['bigram_ind_loss'])} | copy2k={copy_res['2048']['loss']:.3f} "
            f"| ppl16k={s16.get('ppl', float('nan')):.2f} | wt103={wiki_res['ppl']:.2f} "
            f"| lambada={lambada_res['ppl']:.1f} ({lambada_res['acc']*100:.1f}%)",
            flush=True,
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# =============================================================================
# Task 3 (GPU 0): Suite 5 — 3-Seed Statistical Stability for GRN-v2a
# =============================================================================

def run_suite5_v2a(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    out_path = RESULTS_DIR / ("suite5_v2a_dryrun.json" if args.dry_run else "suite5_v2a.json")
    data = load_json(out_path)
    data.setdefault("meta", {"suite": "5_v2a", "gpu": gpu_info_dict(device), "dry_run": args.dry_run, "cache_hash": cache_hash})
    runs = data.setdefault("runs", {})

    train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
    variant = "grn_v2a"
    seeds = [42] if args.dry_run else [42, 123, 456]
    total_tokens = 50_000_000
    batch_tokens = 65_536
    seq_len = 512
    dry_steps = 50 if args.dry_run else None

    for seed in seeds:
        key = f"{variant}_seed{seed}"
        cfg = {
            "suite": "5_v2a", "mixer": variant, "d_model": 384, "n_heads": 6, "n_layers": 6,
            "seq_len": seq_len, "total_tokens": total_tokens, "batch_tokens": batch_tokens,
            "lr_max": 6e-4, "seed": seed, "dry_run": args.dry_run, "compile": args.compile,
        }
        mhash, manifest = compute_v2a_manifest(cfg, cache_hash, device)
        if can_skip_completed(runs, key, mhash):
            print(f"[Suite 5 v2a] Skipping already-completed {key}")
            continue

        resume_file = None if args.dry_run else (RESUME_DIR / f"suite5_v2a_{key}.pt")
        model, train_stats = train_v2a_variant_lm(
            variant_name=variant,
            d_model=384, n_heads=6, n_layers=6, seq_len=seq_len,
            total_tokens=total_tokens, batch_tokens=batch_tokens, micro_bs=16,
            lr_max=6e-4, seed=seed, train_mm=train_mm, device=device, manifest_hash=mhash,
            grad_checkpointing=False, use_compile=args.compile, pair_init=False, dry_run_steps=dry_steps,
            resume_file=resume_file, resume_save_every=400, log_every=25 if args.dry_run else 200,
            tag="Suite5-v2a",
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
            "mixer": variant,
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
        print(
            f"  [Suite 5 v2a {key}] DONE | 512={val_res['val_ppl']:.2f} | 16K={extrap_res['16384']['ppl']:.2f} "
            f"| bigram={_fmt_opt(val_res['bigram_ind_loss'])} | wt103={wiki_res['ppl']:.2f} "
            f"| lambada={lambada_res['ppl']:.1f} ({lambada_res['acc']*100:.1f}%)",
            flush=True,
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# =============================================================================
# Task 4 & 5 (GPU 1): Suite 6 (All 10 Tasks x 3 Seeds) & Decay Sensitivity (M04)
# =============================================================================

def _train_eval_v2a_synthetic(
    variant_name: str,
    task_name: str,
    seed: int,
    device: torch.device,
    manifest_hash: str,
    manifest: dict[str, Any],
    pair_init: bool = False,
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
        seq_len, vocab_size = 128, 256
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
        raise ValueError(f"Unknown synthetic task: {task_name}")

    model = build_v2a_lm(
        variant_name=variant_name,
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        chunk_size=min(64, seq_len),
        pair_init_seed=(seed if pair_init else None),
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
            raise FloatingPointError(f"[{task_name} {variant_name}] Non-finite loss {lv} at step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        final_loss = lv

    model.eval()
    eval_batches = 8
    total_correct, total_toks, total_nll = 0, 0, 0.0
    exact_groups_correct, first_tok_correct, exact_groups_total = 0, 0, 0
    ow_correct, ow_total, untouched_correct, untouched_total = 0, 0, 0, 0

    with torch.no_grad():
        for _ in range(eval_batches):
            if task_name == "ac_multitoken_4x4":
                xb_np, yb_np, ow_flags = _gen_ac_multitoken_4x4_batch(
                    eval_rng, batch_size, seq_len=seq_len, vocab_size=vocab_size, return_ow_flags=True
                )
            else:
                xb_np, yb_np = gen_fn(eval_rng, batch_size)
                ow_flags = None
            xb = torch.from_numpy(xb_np).to(device)
            yb = torch.from_numpy(yb_np).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(xb)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"[{task_name} {variant_name}] Non-finite eval logits")
            mask = yb != -100
            if mask.any():
                l_m = logits.float()[mask]
                y_m = yb[mask]
                total_nll += float(F.cross_entropy(l_m, y_m, reduction="sum").item())
                total_correct += int((l_m.argmax(dim=-1) == y_m).sum().item())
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
        "manifest": manifest,
        "mixer": variant_name,
        "task": task_name,
        "seed": seed,
        "paired_init": pair_init,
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


def run_suite6_v2a(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    _verify_suite6_gpu_alignment(device, args.allow_any_gpu)
    out_path = RESULTS_DIR / ("suite6_v2a_dryrun.json" if args.dry_run else "suite6_v2a.json")
    data = load_json(out_path)
    data.setdefault("meta", {"suite": "6_v2a", "gpu": gpu_info_dict(device), "dry_run": args.dry_run})
    runs = data.setdefault("runs", {})

    variant = "grn_v2a"
    seeds = [42] if args.dry_run else [42, 123, 456]
    tasks = (
        ["mqar_16", "lag_2", "ac_multitoken_4x4", "ac_docswitch"]
        if args.dry_run
        else [
            "mqar_16", "mqar_32", "mqar_64", "mqar_128",
            "lag_1", "lag_2", "lag_3",
            "ac_shared_vocab_mqar", "ac_multitoken_4x4", "ac_docswitch",
        ]
    )

    for task in tasks:
        for seed in seeds:
            key = f"{task}__{variant}__seed{seed}"
            cfg = {"suite": "6_v2a", "task": task, "mixer": variant, "seed": seed, "dry_run": args.dry_run}
            mhash, manifest = compute_v2a_manifest(cfg, cache_hash, device)
            if can_skip_completed(runs, key, mhash):
                print(f"[Suite 6 v2a] Skipping already-completed {key}")
                continue
            res = _train_eval_v2a_synthetic(variant, task, seed, device, mhash, manifest, pair_init=False, dry_run=args.dry_run)
            runs[key] = res
            save_json_atomic(out_path, data)
            extra = ""
            if "eval_exact4_acc" in res:
                extra = (
                    f" | exact4={res['eval_exact4_acc']*100:.1f}% "
                    f"(ow={res.get('eval_exact4_overwritten_acc', float('nan'))*100:.1f}%, "
                    f"keep={res.get('eval_exact4_untouched_acc', float('nan'))*100:.1f}%, "
                    f"tok1={res['eval_first_tok_acc']*100:.1f}%)"
                )
            print(
                f"  [Suite 6 v2a] {key:42s} | acc={res['eval_acc']*100:5.1f}%{extra} | {res['wall_time_s']}s",
                flush=True,
            )


def run_mqar_sensitivity(args: argparse.Namespace, device: torch.device, cache_hash: str) -> None:
    """Group 3 (M04): Compare canonical [-2.0,-7.5], head0-only (-3.5), and full-range [-3.5,-7.5] on MQAR-64/128."""
    _verify_suite6_gpu_alignment(device, args.allow_any_gpu)
    out_path = RESULTS_DIR / ("v2a_mqar128_sensitivity_dryrun.json" if args.dry_run else "v2a_mqar128_sensitivity.json")
    data = load_json(out_path)
    data.setdefault(
        "meta",
        {
            "experiment": "v2a_decay_init_mqar_sensitivity",
            "gpu": gpu_info_dict(device),
            "dry_run": args.dry_run,
            "variants": {
                "grn_v2a": "canonical linspace(-2.0, -7.5, H)",
                "grn_v2a_head0_slow": "head 0 only: -2.0 -> -3.5 (heads 1..H-1 identical to canonical)",
                "grn_v2a_decay_range_35_75": "full decay range linspace(-3.5, -7.5, H)",
            },
        },
    )
    runs = data.setdefault("runs", {})

    seeds = [42] if args.dry_run else [42, 123, 456]
    tasks = ["mqar_128"] if args.dry_run else ["mqar_64", "mqar_128"]
    variants = ["grn_v2a", "grn_v2a_head0_slow", "grn_v2a_decay_range_35_75"]

    for task in tasks:
        for variant in variants:
            for seed in seeds:
                key = f"{task}__{variant}__seed{seed}"
                cfg = {
                    "suite": "mqar_sens", "task": task, "mixer": variant,
                    "seed": seed, "paired_init": True, "dry_run": args.dry_run,
                }
                mhash, manifest = compute_v2a_manifest(cfg, cache_hash, device)
                if can_skip_completed(runs, key, mhash):
                    print(f"[MQAR-Sens] Skipping already-completed {key}")
                    continue
                res = _train_eval_v2a_synthetic(
                    variant, task, seed, device, mhash, manifest, pair_init=True, dry_run=args.dry_run
                )
                runs[key] = res
                save_json_atomic(out_path, data)
                print(
                    f"  [MQAR-Sens] {key:48s} | acc={res['eval_acc']*100:5.1f}% | loss={res['eval_loss']:.3f} | {res['wall_time_s']}s",
                    flush=True,
                )


# =============================================================================
# CLI Entrypoint
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="GRN-v2a Ablations, Verification Gate & Runners")
    parser.add_argument("--verify", action="store_true", help="Run full Verification Gate on all GRN-v2a variants")
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(TASK_TO_GPU_WORKER.keys()),
        default=None,
        help="GPU-isolated tasks (gpu1: suite2/suite3/suite6/mqar_sens; gpu0: suite5)",
    )
    parser.add_argument("--compile", action="store_true", help="Enable per-block torch.compile")
    parser.add_argument("--dry-run", action="store_true", help="Fast smoke test")
    parser.add_argument("--allow-any-gpu", action="store_true", help="Bypass strict GPU hardware check")
    parser.add_argument("--_suite2-v2a-worker", nargs=6, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._suite2_v2a_worker is not None:
        mode, variant, length_s, ckpt_s, dry_s, any_s = args._suite2_v2a_worker
        res = _suite2_v2a_worker(mode, variant, int(length_s), ckpt_s == "1", dry_s == "1", any_s == "1")
        print("__S2V2A_RESULT__:" + json.dumps(res, allow_nan=False), flush=True)
        return

    if not args.verify and not args.tasks:
        parser.error("Specify --verify and/or --tasks ...")

    expected_worker = "none"
    if args.tasks:
        workers = {TASK_TO_GPU_WORKER[t] for t in args.tasks}
        if len(workers) > 1:
            raise RuntimeError(f"Cannot mix tasks across GPUs in one process: {args.tasks}")
        expected_worker = next(iter(workers))

    device = setup_and_verify_gpu(expected_worker, allow_any_gpu=args.allow_any_gpu)
    print(f"Device: {device} | GPU info: {gpu_info_dict(device)}", flush=True)

    if args.verify:
        run_v2a_verification_gate(device)

    if args.tasks:
        cache_hash = verify_cache_manifest(CACHE_DIR)
        for task in args.tasks:
            if task == "suite2":
                run_suite2_v2a(args, device, cache_hash)
            elif task == "suite3":
                run_suite3_v2a(args, device, cache_hash)
            elif task == "suite5":
                run_suite5_v2a(args, device, cache_hash)
            elif task == "suite6":
                run_suite6_v2a(args, device, cache_hash)
            elif task == "mqar_sens":
                run_mqar_sensitivity(args, device, cache_hash)


if __name__ == "__main__":
    main()

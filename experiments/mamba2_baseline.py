"""Mamba-2 (SSD) Baseline — Faithful Pure-PyTorch Chunked Structured State Space Duality.

Implements canonical Mamba-2 (Dao & Gu, ICML 2024: "Transformers are SSMs: Generalized Models and
Efficient Algorithms Through Structured State Space Duality") as a standalone, zero-dependency
baseline module (does NOT modify core files: `gated_relaynet.py`, `mixers.py`, `evals.py`,
`run_suite.py`, `data_prep.py`).

Faithful Mamba-2 architecture (`expand=2`, `headdim=d_model//n_heads`, `d_state=headdim`, `ngroups=1`):
  1. Single fused input projection: `[z, x_ssm, B, C, dt_raw] = in_proj(x)`
  2. Causal depthwise conv4 + SiLU on `[x_ssm, B, C]` (identity-initialized at current tap)
  3. Learned negative scalar per-head decay `A = -exp(A_log) < 0` (`A_log ~ U(log 1, log 16)`)
     and softplus step size `dt = softplus(dt_raw + dt_bias)` (`dt_0 ~ log-uniform[0.001, 0.1]`)
  4. Exact FP32 SSD recurrence (chunked parallel Algorithm 1 + exact O(1) recurrent `step()`):
       da_t = dt_t * A_h < 0,  alpha_t = exp(da_t)
       S_t  = alpha_t * S_{t-1} + (dt_t * x_t) B_t^T      (additive SSM, no delta-rule erase)
       y_t  = S_t C_t + D_skip * x_t
  5. Gated RMSNorm (`RMSNorm(y_t * SiLU(z_t))`) followed by `out_proj`

Supports:
  - `--verify` (`--cpu` or CUDA): exact chunkwise vs `step()` parity (< 1e-5), streaming continuity,
    exact causality == 0.0, BF16 finite gradients, +/-1% non-emb parameter matching, and end-to-end
    production training + crash-consistent resume integration test.
  - `--suite1`: Exact Suite 1 (d=768, L=12, 300.02M FineWeb-Edu tokens, seed=42) on GPU 1 with
    full evaluation (Val PPL, BigramInd, Copy 512/1024/2048, Extrapolation 1K..32K + ||S||_F,
    WikiText-103, LAMBADA, Zero-Shot PIQA/HellaSwag/WinoGrande/ARC-Easy) -> `results/mamba2_suite1.json`
    and checkpoint `results/checkpoints/suite1_mamba2.pt`.
  - `--suite6`: Exact Suite 6 (all 10 synthetic associative recall & anti-cheese tasks x 3 seeds)
    matching `run_suite.py` 100% -> `results/mamba2_suite6.json`.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gc
import hashlib
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, NamedTuple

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
    eval_zeroshot_benchmarks,
)
from mixers import DEFAULT_GRN_DFF, RMSNorm, SwiGLU, build_mixer
from run_suite import (
    CKPT_DIR,
    RESULTS_DIR,
    VOCAB_SIZE,
    TokenBatchIterator,
    _fmt_opt,
    _gen_ac_docswitch_batch,
    _gen_ac_multitoken_4x4_batch,
    _gen_ac_shared_vocab_batch,
    _gen_lagk_batch,
    _gen_mqar_batch,
    get_cosine_lr,
    gpu_info_dict,
    load_cached_tokens,
    make_optimizer,
    seed_everything,
    setup_and_verify_gpu,
)

REPO_ROOT = Path(__file__).resolve().parent
RESUME_DIR = RESULTS_DIR / "resume_mamba2"

SOURCE_DEPS = (
    "gated_relaynet.py",
    "mixers.py",
    "evals.py",
    "run_suite.py",
    "data_prep.py",
    "mamba2_baseline.py",
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _fsync_dir(dir_path: Path) -> None:
    fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def compute_source_hash() -> str:
    h = hashlib.sha256()
    for rel in SOURCE_DEPS:
        p = REPO_ROOT / rel
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:16]


STARTUP_SOURCE_HASH: str = compute_source_hash()


def _device_info(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"device": "cpu", "torch": torch.__version__, "cuda": torch.version.cuda}
    idx = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    raw_uuid = getattr(props, "uuid", None)
    uuid_str = "" if raw_uuid is None else str(raw_uuid)
    info = gpu_info_dict(device)
    info.update(
        {
            "device_name": props.name,
            "gpu_uuid": uuid_str,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
    )
    return info


# =============================================================================
# Mamba-2 (SSD) Mixer & Backbone
# =============================================================================

class Mamba2State(NamedTuple):
    """Recurrent state for Mamba2SSD.

    Attributes:
        S: SSM hidden state of shape (B, H_ssm, P, d_state), float32.
        conv_hist: Last 3 pre-conv [x_ssm, B, C] frames of shape (B, 3, d_conv_ch), float32.
    """

    S: Tensor
    conv_hist: Tensor

    def detach(self) -> Mamba2State:
        return Mamba2State(
            self.S.detach().clone(memory_format=torch.contiguous_format),
            self.conv_hist.detach().clone(memory_format=torch.contiguous_format),
        )


def _apply_conv4_silu(x_fp32: Tensor, conv_hist: Tensor, conv_weight: Tensor) -> tuple[Tensor, Tensor]:
    """Causal depthwise 4-tap convolution followed by SiLU (returns activated output, FP32 3-step history)."""
    hist = conv_hist.float()
    N = x_fp32.shape[1]
    xp = torch.cat([hist, x_fp32], dim=1)  # (B, N + 3, C_conv)
    w = conv_weight.float()
    c = (
        xp[:, 0:N] * w[:, 0]
        + xp[:, 1 : N + 1] * w[:, 1]
        + xp[:, 2 : N + 2] * w[:, 2]
        + xp[:, 3 : N + 3] * w[:, 3]
    )
    return F.silu(c), xp[:, -3:]


def _segsum_stable(x: Tensor) -> Tensor:
    """Exact Dao & Gu (ICML 2024) numerically stable lower-triangular segment sum: L[i,j] = sum_{k=j+1}^i x_k."""
    T = x.size(-1)
    x_rep = x.unsqueeze(-1).expand(*x.shape, T)
    strict_lower = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x.device), diagonal=-1)
    x_masked = x_rep.masked_fill(~strict_lower, 0.0)
    x_segsum = torch.cumsum(x_masked, dim=-2)
    tril_mask = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x.device), diagonal=0)
    return x_segsum.masked_fill(~tril_mask, -torch.inf)


class Mamba2SSD(nn.Module):
    """Faithful Mamba-2 Structured State Space Duality sequence mixer (Dao & Gu, ICML 2024)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        chunk_size: int = 64,
        expand: int = 2,
        d_state: int | None = None,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        _check(d_model > 0 and n_heads > 0 and d_model % n_heads == 0, f"Invalid d_model={d_model}, n_heads={n_heads}")
        _check(chunk_size > 0 and expand >= 1, f"Invalid chunk_size={chunk_size}, expand={expand}")
        self.d_model = d_model
        self.head_dim = d_model // n_heads  # P = 64 for d=768/H=12, P = 32 for d=128/H=4
        self.d_inner = expand * d_model
        self.n_ssm_heads = self.d_inner // self.head_dim  # H_ssm = expand * n_heads
        self.d_state = self.head_dim if d_state is None else d_state
        self.chunk_size = chunk_size
        self.eps = eps

        self.d_conv_ch = self.d_inner + 2 * self.d_state
        proj_dim = self.d_inner + self.d_conv_ch + self.n_ssm_heads  # [z, x_ssm, B, C, dt_raw]
        self.in_proj = nn.Linear(d_model, proj_dim, bias=False)
        nn.init.normal_(self.in_proj.weight, std=0.02)

        cw = torch.zeros(self.d_conv_ch, 4)
        cw[:, 3] = 1.0  # Causal identity init at current tap
        self.conv_weight = nn.Parameter(cw)

        # Canonical Mamba-2 dt_bias init: log-uniform in [dt_min, dt_max] mapped via inverse softplus
        dt_grid = torch.exp(torch.linspace(math.log(dt_min), math.log(dt_max), self.n_ssm_heads, dtype=torch.float64))
        dt_bias = dt_grid + torch.log(-torch.expm1(-dt_grid))
        self.dt_bias = nn.Parameter(dt_bias.to(dtype=torch.float32))

        # Canonical Mamba-2 A_log init: log-spaced in [log(1), log(16)]
        a_log = torch.linspace(math.log(1.0), math.log(16.0), self.n_ssm_heads, dtype=torch.float64)
        self.A_log = nn.Parameter(a_log.to(dtype=torch.float32))

        self.D_skip = nn.Parameter(torch.ones(self.n_ssm_heads, dtype=torch.float32))
        self.norm_weight = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2 * max(1, n_layers)))

    def init_state(self, batch_size: int, device: torch.device | None = None) -> Mamba2State:
        dev = device if device is not None else self.out_proj.weight.device
        return Mamba2State(
            S=torch.zeros(batch_size, self.n_ssm_heads, self.head_dim, self.d_state, dtype=torch.float32, device=dev),
            conv_hist=torch.zeros(batch_size, 3, self.d_conv_ch, dtype=torch.float32, device=dev),
        )

    def _validate_state(self, state: Mamba2State, batch_size: int, device: torch.device) -> None:
        _check(isinstance(state, tuple) and len(state) == 2, f"Expected Mamba2State(S, conv_hist), got {type(state)}")
        S, ch = state
        _check(S.device == device and ch.device == device, "Mamba2State device mismatch")
        exp_S = (batch_size, self.n_ssm_heads, self.head_dim, self.d_state)
        exp_c = (batch_size, 3, self.d_conv_ch)
        _check(tuple(S.shape) == exp_S, f"Expected S shape {exp_S}, got {tuple(S.shape)}")
        _check(tuple(ch.shape) == exp_c, f"Expected conv_hist shape {exp_c}, got {tuple(ch.shape)}")

    def _gated_rmsnorm(self, y: Tensor, z: Tensor) -> Tensor:
        """Canonical Mamba-2 RMSNormGated: RMSNorm(y * SiLU(z)) in FP32."""
        yz = y * F.silu(z)
        return yz * torch.rsqrt(yz.pow(2).mean(-1, keepdim=True) + self.eps) * self.norm_weight.float()

    def forward(
        self,
        x: Tensor,
        state: Mamba2State | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, Mamba2State]:
        """Exact Chunked SSD parallel forward (Dao & Gu 2024, Algorithm 1 with stable segsum)."""
        _check(x.ndim == 3 and x.shape[2] == self.d_model, f"Expected (B, N, {self.d_model}), got {tuple(x.shape)}")
        B_sz, N, _ = x.shape
        _check(B_sz > 0 and N > 0, f"Batch size B={B_sz} and sequence length N={N} must be positive.")
        H, P, Ds, C = self.n_ssm_heads, self.head_dim, self.d_state, self.chunk_size

        if state is None:
            state = self.init_state(B_sz, x.device)
        else:
            self._validate_state(state, B_sz, x.device)
        S0, conv_hist = state

        zxbcdt = self.in_proj(x)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            z_raw, xbc_raw, dt_raw = zxbcdt.float().split([self.d_inner, self.d_conv_ch, H], dim=-1)
            xbc_act, new_conv_hist = _apply_conv4_silu(xbc_raw, conv_hist, self.conv_weight)
            x_ssm, B_ssm, C_ssm = xbc_act.split([self.d_inner, Ds, Ds], dim=-1)

            x_h = x_ssm.view(B_sz, N, H, P)                     # (B, N, H, P)
            dt = F.softplus(dt_raw + self.dt_bias.float())      # (B, N, H), > 0
            A = -torch.exp(self.A_log.float())                  # (H,), < 0 (exact Dao & Gu 2024)
            da = dt * A[None, None, :]                          # (B, N, H), <= 0

            # Pad sequence tail to multiple of chunk_size C with da=0, x_bar=0 (exact no-op steps)
            pad = (-N) % C
            T = N + pad
            M = T // C
            x_bar = (x_h * dt[..., None]).permute(0, 2, 1, 3)   # (B, H, N, P)
            da_h = da.permute(0, 2, 1)                          # (B, H, N)
            B_t = B_ssm                                         # (B, N, Ds)
            C_t = C_ssm                                         # (B, N, Ds)
            if pad > 0:
                x_bar = F.pad(x_bar, (0, 0, 0, pad))
                da_h = F.pad(da_h, (0, pad), value=0.0)
                B_t = F.pad(B_t, (0, 0, 0, pad))
                C_t = F.pad(C_t, (0, 0, 0, pad))

            x_c = x_bar.reshape(B_sz, H, M, C, P)
            da_c = da_h.reshape(B_sz, H, M, C)
            B_c = B_t.reshape(B_sz, 1, M, C, Ds)
            C_c = C_t.reshape(B_sz, 1, M, C, Ds)

            G = da_c.cumsum(dim=-1)                             # (B, H, M, C), <= 0
            tril_mask = torch.tril(torch.ones((C, C), dtype=torch.bool, device=x.device), diagonal=0)
            L_seg = torch.exp(_segsum_stable(da_c))             # (B, H, M, C, C), exact 0 above diagonal

            # 1. Intra-chunk diagonal contribution: strictly causal (NaN-safe via torch.where)
            CB = torch.matmul(C_c, B_c.transpose(-1, -2))       # (B, 1, M, C, C)
            M_diag = torch.where(tril_mask, L_seg * CB, torch.zeros_like(L_seg))
            Y_diag = torch.matmul(M_diag, x_c)                  # (B, H, M, C, P)

            # 2. Per-chunk state updates via shifted exclusive reverse cumsum of da (zero subtraction cancellation!)
            da_shifted = F.pad(da_c[..., 1:], (0, 1), value=0.0)
            da_tail = torch.flip(torch.cumsum(torch.flip(da_shifted, dims=[-1]), dim=-1), dims=[-1])
            d_end = torch.exp(da_tail)                          # exp(sum_{k=j+1}^{C-1} da_k)
            chunk_states = torch.matmul((x_c * d_end[..., None]).transpose(-1, -2), B_c)  # (B, H, M, P, Ds)

            # 3. Inter-chunk scalar state scan over M chunks
            chunk_decay = torch.exp(G[..., -1])                 # (B, H, M)
            S = S0.float()
            S_prev_list: list[Tensor] = []
            for m_idx in range(M):
                S_prev_list.append(S)
                S = chunk_decay[:, :, m_idx, None, None] * S + chunk_states[:, :, m_idx]
            S_prev = torch.stack(S_prev_list, dim=2)            # (B, H, M, P, Ds)

            # 4. Off-diagonal (inter-chunk) contribution: exp(G) * (C @ S_prev^T)
            Y_off = torch.exp(G)[..., None] * torch.matmul(C_c, S_prev.transpose(-1, -2))  # (B, H, M, C, P)

            Y_ssm = (Y_diag + Y_off).reshape(B_sz, H, T, P)[:, :, :N, :].permute(0, 2, 1, 3)  # (B, N, H, P)
            Y_tot = (Y_ssm + self.D_skip.float()[None, None, :, None] * x_h).reshape(B_sz, N, self.d_inner)
            Y_norm = self._gated_rmsnorm(Y_tot, z_raw)

        out = self.out_proj(Y_norm.to(x.dtype))
        if detach_state:
            new_state = Mamba2State(
                S.detach().clone(memory_format=torch.contiguous_format),
                new_conv_hist.detach().clone(memory_format=torch.contiguous_format),
            )
        else:
            new_state = Mamba2State(
                S.clone(memory_format=torch.contiguous_format),
                new_conv_hist.clone(memory_format=torch.contiguous_format),
            )
        return out.to(x.dtype), new_state

    def step(
        self,
        x_t: Tensor,
        state: Mamba2State | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, Mamba2State]:
        """Exact O(1) single-token recurrent decode step."""
        if x_t.ndim == 2:
            squeeze = True
            x_in = x_t.unsqueeze(1)
        elif x_t.ndim == 3 and x_t.shape[1] == 1:
            squeeze = False
            x_in = x_t
        else:
            raise ValueError(f"Expected (B, D) or (B, 1, D), got {tuple(x_t.shape)}")
        B_sz = x_in.shape[0]
        H, P, Ds = self.n_ssm_heads, self.head_dim, self.d_state
        if state is None:
            state = self.init_state(B_sz, x_in.device)
        else:
            self._validate_state(state, B_sz, x_in.device)
        S, conv_hist = state

        zxbcdt = self.in_proj(x_in)
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            z_raw, xbc_raw, dt_raw = zxbcdt.float().split([self.d_inner, self.d_conv_ch, H], dim=-1)
            xbc_act, new_conv_hist = _apply_conv4_silu(xbc_raw, conv_hist, self.conv_weight)
            x_ssm, B_ssm, C_ssm = xbc_act[:, 0].split([self.d_inner, Ds, Ds], dim=-1)

            x_h = x_ssm.view(B_sz, H, P)
            dt = F.softplus(dt_raw[:, 0] + self.dt_bias.float())            # (B, H)
            A = -torch.exp(self.A_log.float())                              # (H,)
            alpha = torch.exp(dt * A[None, :])                              # (B, H)

            S_new = alpha[:, :, None, None] * S.float() + (x_h * dt[:, :, None])[..., None] * B_ssm[:, None, None, :]
            y_ssm = torch.einsum("bhpn,bn->bhp", S_new, C_ssm)
            y_tot = (y_ssm + self.D_skip.float()[None, :, None] * x_h).reshape(B_sz, 1, self.d_inner)
            y_norm = self._gated_rmsnorm(y_tot, z_raw)

        out = self.out_proj(y_norm.to(x_t.dtype))
        out = out[:, 0] if squeeze else out
        if detach_state:
            new_state = Mamba2State(
                S_new.detach().clone(memory_format=torch.contiguous_format),
                new_conv_hist.detach().clone(memory_format=torch.contiguous_format),
            )
        else:
            new_state = Mamba2State(
                S_new.clone(memory_format=torch.contiguous_format),
                new_conv_hist.clone(memory_format=torch.contiguous_format),
            )
        return out.to(x_t.dtype), new_state


class Mamba2Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int, chunk_size: int = 64) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = Mamba2SSD(d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff, n_layers=n_layers)

    def forward_train(self, x: Tensor) -> Tensor:
        y, _ = self.mixer(self.norm1(x), state=None, detach_state=True)
        x = x + y
        return x + self.mlp(self.norm2(x))

    def forward(self, x: Tensor, state: Mamba2State | None = None, detach_state: bool = True) -> tuple[Tensor, Mamba2State]:
        y, nst = self.mixer(self.norm1(x), state=state, detach_state=detach_state)
        x = x + y
        return x + self.mlp(self.norm2(x)), nst

    def step(self, x_t: Tensor, state: Mamba2State | None = None) -> tuple[Tensor, Mamba2State]:
        y_t, nst = self.mixer.step(self.norm1(x_t), state=state)
        x_t = x_t + y_t
        return x_t + self.mlp(self.norm2(x_t)), nst


class Mamba2LM(nn.Module):
    """API-compatible Mamba-2 LM matching mixers.RelayLM."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        chunk_size: int = 64,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.mixer_name = "mamba2"
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.grad_checkpointing = grad_checkpointing

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [Mamba2Block(d_model, n_heads, d_ff, n_layers, chunk_size=chunk_size) for _ in range(n_layers)]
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

    def init_states(self, batch_size: int, device: torch.device | None = None) -> list[Mamba2State]:
        return [blk.mixer.init_state(batch_size, device=device) for blk in self.blocks]

    def init_static_states(
        self, batch_size: int, max_len: int, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
    ) -> list[Mamba2State]:
        del max_len, dtype
        return self.init_states(batch_size, device=device)

    def forward_hidden(
        self,
        input_ids: Tensor,
        states: list[Mamba2State] | None = None,
        detach_state: bool = True,
        return_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[Mamba2State]]:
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

        new_states: list[Mamba2State] = []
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
        states: list[Mamba2State] | None = None,
        detach_state: bool = True,
        return_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[Mamba2State]]:
        out = self.forward_hidden(input_ids, states=states, detach_state=detach_state, return_states=return_states)
        if return_states:
            h, new_states = out
            return self.lm_head(h), new_states
        return self.lm_head(out)

    def step(self, token_id: Tensor, states: list[Mamba2State] | None = None) -> tuple[Tensor, list[Mamba2State]]:
        x = self.tok_emb(token_id)
        if states is None:
            states = self.init_states(x.shape[0], device=x.device)
        new_states: list[Mamba2State] = []
        for idx, blk in enumerate(self.blocks):
            x, nst = blk.step(x, state=states[idx])
            new_states.append(nst)
        return self.lm_head(self.norm_f(x)), new_states


def match_mamba2_dff(
    d_model: int,
    n_heads: int,
    n_layers: int,
    chunk_size: int = 64,
    base_grn_dff: int | None = None,
) -> tuple[int, int, int]:
    """Match Mamba-2 non-embedding params to canonical GRN baseline within +/-1%."""
    if base_grn_dff is None:
        base_grn_dff = DEFAULT_GRN_DFF.get(
            (d_model, n_heads, n_layers),
            max(64, int(round((8.0 * d_model / 3.0) / 32.0) * 32)),
        )
    with torch.device("meta"):
        ref_mixer = build_mixer("grn", d_model, n_heads, n_layers, chunk_size=chunk_size)
        m2_mixer = Mamba2SSD(d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size)
    ref_m = sum(p.numel() for p in ref_mixer.parameters())
    cand_m = sum(p.numel() for p in m2_mixer.parameters())
    norm_params = n_layers * 2 * d_model + d_model
    ref_non_emb = n_layers * (ref_m + 3 * d_model * base_grn_dff) + norm_params

    raw_dff = base_grn_dff + (ref_m - cand_m) / (3.0 * d_model)
    gran = 8 if d_model <= 128 else 16
    d_ff = max(gran, int(round(raw_dff / gran) * gran))
    actual_non_emb = n_layers * (cand_m + 3 * d_model * d_ff) + norm_params
    rel_err = abs(actual_non_emb - ref_non_emb) / ref_non_emb
    if rel_err > 0.01:
        d_ff = max(4, int(round(raw_dff / 4.0) * 4))
        actual_non_emb = n_layers * (cand_m + 3 * d_model * d_ff) + norm_params
        rel_err = abs(actual_non_emb - ref_non_emb) / ref_non_emb
    _check(rel_err <= 0.01, f"mamba2 non-emb mismatch {rel_err*100:.2f}% > 1% ({actual_non_emb} vs {ref_non_emb})")
    return d_ff, actual_non_emb, ref_non_emb


# =============================================================================
# Locking, Atomic Persistence & Generational Resume Helpers
# =============================================================================

@contextlib.contextmanager
def _file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@contextlib.contextmanager
def _suite_and_gpu_lock(suite_lock: Path, device: torch.device):
    env = _device_info(device)
    gpu_tag = env.get("gpu_uuid") or env.get("device_name") or "cpu"
    safe_gpu = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(gpu_tag))
    gpu_lock = RESULTS_DIR / f".gpu_exec_{safe_gpu}.lock"
    with _file_lock(gpu_lock):
        with _file_lock(suite_lock):
            yield


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(obj, indent=2, sort_keys=False, allow_nan=False)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _read_json_or_empty(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _capture_rng(device: torch.device) -> dict[str, Any]:
    py_ver, py_state, py_gauss = random.getstate()
    np_st = np.random.get_state()
    out: dict[str, Any] = {
        "py_ver": int(py_ver),
        "py_state": list(py_state),
        "py_gauss": None if py_gauss is None else float(py_gauss),
        "torch_cpu": torch.random.get_rng_state(),
        "np_bitgen": str(np_st[0]),
        "np_keys": np_st[1].tolist(),
        "np_pos": int(np_st[2]),
        "np_has_gauss": int(np_st[3]),
        "np_cached_gauss": float(np_st[4]),
    }
    if device.type == "cuda":
        out["torch_cuda"] = torch.cuda.get_rng_state(device)
    return out


def _restore_rng(state: dict[str, Any], device: torch.device) -> None:
    random.setstate((int(state["py_ver"]), tuple(state["py_state"]), state["py_gauss"]))
    torch.random.set_rng_state(state["torch_cpu"])
    np.random.set_state(
        (
            state["np_bitgen"],
            np.array(state["np_keys"], dtype=np.uint32),
            int(state["np_pos"]),
            int(state["np_has_gauss"]),
            float(state["np_cached_gauss"]),
        )
    )
    if device.type == "cuda" and "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def _commit_resume(out_path: Path, resume_dir: Path, key: str, step: int, mhash: str, payload: dict[str, Any]) -> None:
    resume_dir.mkdir(parents=True, exist_ok=True)
    doc = _read_json_or_empty(out_path)
    rmap = doc.setdefault("resume_state", {})
    prev = rmap.get(key)
    prev_path = Path(prev["path"]) if isinstance(prev, dict) and prev.get("path") else None
    gen = (int(prev.get("gen", 0)) if isinstance(prev, dict) else 0) + 1

    ckpt_path = resume_dir / f".resume_{key}_step{step:06d}_g{gen:04d}.pt"
    tmp_path = resume_dir / f".resume_{key}_step{step:06d}_g{gen:04d}.pt.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    with open(tmp_path, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp_path, ckpt_path)
    _fsync_dir(resume_dir)
    digest = _sha256_file_stream(ckpt_path)

    rmap[key] = {"path": str(ckpt_path.resolve()), "sha256": digest, "step": int(step), "gen": gen, "manifest_hash": mhash}
    _atomic_write_json(out_path, doc)

    if prev_path is not None and prev_path.resolve() != ckpt_path.resolve() and prev_path.exists():
        prev_path.unlink(missing_ok=True)
        _fsync_dir(prev_path.parent)


def _load_resume(out_path: Path, key: str, mhash: str, total_steps: int, grad_accum: int, micro_bs: int) -> dict[str, Any] | None:
    doc = _read_json_or_empty(out_path)
    entry = doc.get("resume_state", {}).get(key)
    if not isinstance(entry, dict):
        return None
    if entry.get("manifest_hash") != mhash:
        raise RuntimeError(f"Incompatible resume for {key}: stored={entry.get('manifest_hash')} != {mhash}")
    p = Path(entry["path"])
    _check(p.exists() and _sha256_file_stream(p) == entry["sha256"], f"Resume SHA-256 mismatch for {p}")
    obj = torch.load(p, map_location="cpu", weights_only=True)
    step = int(obj["step"])
    _check(0 < step <= total_steps and step == int(entry["step"]), f"Invalid step {step}")
    _check(int(obj["cursor"]) == step * grad_accum * micro_bs, f"Cursor mismatch at step {step}")
    _check(len(obj.get("optimizer", {}).get("state", {})) > 0, "Empty optimizer state")
    _check(math.isfinite(float(obj["final_train_loss"])), "Non-finite final_train_loss")
    return obj


def _manifest_for(cfg: dict[str, Any], cache_hash: str, device: torch.device) -> tuple[str, dict[str, Any]]:
    env = _device_info(device)
    payload = {
        "cfg": cfg,
        "source_hash": STARTUP_SOURCE_HASH,
        "cache_hash": cache_hash,
        "gpu_name": env.get("device_name", "cpu"),
        "gpu_uuid": env.get("gpu_uuid", ""),
        "torch": env.get("torch"),
        "cuda": env.get("cuda"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16], payload


# =============================================================================
# Suite 1 Runner (Exact 300.02M-token Protocol on GPU 1)
# =============================================================================

def train_mamba2_suite1(
    train_mm: np.memmap,
    device: torch.device,
    mhash: str,
    out_path: Path,
    use_compile: bool = True,
    d_model: int = 768,
    n_heads: int = 12,
    n_layers: int = 12,
    seq_len: int = 1024,
    total_tokens: int = 300_023_808,
    batch_tokens: int = 65_536,
    micro_bs: int = 4,
    lr_max: float = 6e-4,
    seed: int = 42,
    resume_dir: Path = RESUME_DIR,
    resume_save_every: int = 1000,
    log_every: int = 200,
    max_steps_override: int | None = None,
) -> tuple[Mamba2LM, dict[str, Any]]:
    _check(batch_tokens % (micro_bs * seq_len) == 0, "Invalid micro_bs * seq_len")
    grad_accum = batch_tokens // (micro_bs * seq_len)
    total_steps = math.ceil(total_tokens / batch_tokens)
    actual_steps = total_steps if max_steps_override is None else min(total_steps, max_steps_override)

    seed_everything(seed)
    d_ff, _, _ = match_mamba2_dff(d_model, n_heads, n_layers, chunk_size=64)
    model = Mamba2LM(VOCAB_SIZE, d_model, n_heads, n_layers, d_ff, chunk_size=64, grad_checkpointing=False).to(device)
    total_params, non_emb_params = model.count_params()
    optimizer = make_optimizer(model, lr=lr_max, weight_decay=0.1)
    loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=seed)

    resume_key = "suite1_mamba2"
    ck = _load_resume(out_path, resume_key, mhash, total_steps, grad_accum, micro_bs)
    start_step = int(ck["step"]) if ck is not None else 0
    ckpt_compiled = bool(ck["compiled"]) if (ck is not None and "compiled" in ck) else None

    compiled_ok = False
    if start_step < actual_steps and use_compile and device.type == "cuda":
        try:
            with torch.random.fork_rng(devices=[device]):
                model.compile_blocks()
                model.train()
                optimizer.zero_grad(set_to_none=True)
                xw = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
                yw = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    lw = F.cross_entropy(model(xw).float().reshape(-1, VOCAB_SIZE), yw.reshape(-1))
                _check(bool(torch.isfinite(lw).item()), f"Non-finite compile warmup loss: {lw}")
                lw.backward()
                optimizer.zero_grad(set_to_none=True)
                del xw, yw, lw
                torch.cuda.synchronize(device)
            compiled_ok = True
        except Exception as e:
            print(f"[warn] Mamba-2 torch.compile failed, using eager: {e}", flush=True)
            model.clear_compiled_blocks()
            optimizer.zero_grad(set_to_none=True)
            compiled_ok = False
    elif start_step >= actual_steps and ckpt_compiled is not None:
        compiled_ok = ckpt_compiled

    elapsed_prev, steady_steps_prev, steady_s_prev, peak_prev = 0.0, 0, 0.0, 0.0
    final_train_loss = float("nan")
    if ck is not None:
        if start_step < actual_steps and ckpt_compiled is not None:
            _check(ckpt_compiled == compiled_ok, f"Compile mismatch on resume: {ckpt_compiled} vs {compiled_ok}")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        loader.cursor = int(ck["cursor"])
        elapsed_prev = float(ck.get("elapsed_s", 0.0))
        steady_steps_prev = int(ck.get("steady_steps", 0))
        steady_s_prev = float(ck.get("steady_s", 0.0))
        peak_prev = float(ck.get("peak_vram_mb", 0.0))
        final_train_loss = float(ck["final_train_loss"])
        _restore_rng(ck["rng"], device)
        del ck
        gc.collect()
        print(f"[Suite1 mamba2] Resumed from step {start_step}/{actual_steps}", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    print(
        f"[Suite1 mamba2] d={d_model} H_ssm={model.blocks[0].mixer.n_ssm_heads} L={n_layers} d_ff={d_ff} | "
        f"non_emb={non_emb_params/1e6:.3f}M total={total_params/1e6:.2f}M | steps={start_step}->{actual_steps} "
        f"({actual_steps*batch_tokens/1e6:.2f}M tok) compiled={compiled_ok}",
        flush=True,
    )

    t0 = time.perf_counter()
    warm_step = start_step + 5
    t_warm: float | None = None

    model.train()
    for step in range(start_step, actual_steps):
        lr = get_cosine_lr(step, total_steps, lr_max)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            inp, tgt = loader.next_batch(micro_bs)
            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(inp)
                loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1))
            lv = float(loss.item())
            _check(math.isfinite(lv), f"Non-finite loss at step {step + 1}: {lv}")
            (loss / grad_accum).backward()
            loss_acc += lv / grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
        _check(math.isfinite(gnorm), f"Non-finite grad norm at step {step + 1}")
        optimizer.step()
        final_train_loss = loss_acc

        done = step + 1
        if done == warm_step:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_warm = time.perf_counter()

        if done % log_every == 0 or done == actual_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = time.perf_counter()
            st_steps = steady_steps_prev + (max(0, done - warm_step) if t_warm is not None else 0)
            st_s = steady_s_prev + (max(0.0, now - t_warm) if t_warm is not None else 0.0)
            tok_s = (st_steps * batch_tokens) / st_s if (st_steps > 0 and st_s > 0.0) else ((done - start_step) * batch_tokens) / max(1e-6, now - t0)
            print(
                f"  [Suite1 mamba2] step {done:4d}/{actual_steps} ({done*batch_tokens/1e6:6.2f}M tok) | "
                f"loss={loss_acc:.4f} | lr={lr:.2e} | gnorm={gnorm:.2f} | {tok_s/1e3:5.1f}k tok/s",
                flush=True,
            )

        if done == actual_steps or (resume_save_every > 0 and done % resume_save_every == 0):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = time.perf_counter()
            cur_peak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
            _commit_resume(
                out_path,
                resume_dir,
                resume_key,
                done,
                mhash,
                {
                    "manifest_hash": mhash,
                    "compiled": compiled_ok,
                    "step": done,
                    "cursor": loader.cursor,
                    "elapsed_s": elapsed_prev + (now - t0),
                    "steady_steps": steady_steps_prev + (max(0, done - warm_step) if t_warm is not None else 0),
                    "steady_s": steady_s_prev + (max(0.0, now - t_warm) if t_warm is not None else 0.0),
                    "peak_vram_mb": max(peak_prev, cur_peak),
                    "final_train_loss": final_train_loss,
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "rng": _capture_rng(device),
                },
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_end = time.perf_counter()
    wall = elapsed_prev + (t_end - t0)
    exact_tok = actual_steps * batch_tokens
    st_steps = steady_steps_prev + (max(0, actual_steps - warm_step) if t_warm is not None else 0)
    st_s = steady_s_prev + (max(0.0, t_end - t_warm) if t_warm is not None else 0.0)
    steady_tok_s = (st_steps * batch_tokens) / st_s if (st_steps > 0 and st_s > 0.0) else exact_tok / max(1e-6, wall)
    cur_peak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0

    stats = {
        "mixer": "mamba2",
        "d_model": d_model,
        "n_heads": n_heads,
        "n_ssm_heads": model.blocks[0].mixer.n_ssm_heads,
        "d_state": model.blocks[0].mixer.d_state,
        "n_layers": n_layers,
        "d_ff": d_ff,
        "seq_len": seq_len,
        "total_params": total_params,
        "non_emb_params": non_emb_params,
        "batch_tokens": batch_tokens,
        "micro_bs": micro_bs,
        "grad_accum": grad_accum,
        "grad_checkpointing": False,
        "compiled": compiled_ok,
        "lr_max": lr_max,
        "seed": seed,
        "steps_run": actual_steps,
        "planned_steps": total_steps,
        "tokens_trained": exact_tok,
        "final_train_loss": round(final_train_loss, 5),
        "wall_time_s": round(wall, 2),
        "avg_tok_s": round(exact_tok / max(1e-6, wall), 1),
        "steady_tok_s": round(steady_tok_s, 1),
        "peak_vram_mb": max(peak_prev, cur_peak),
    }
    del optimizer
    model.clear_compiled_blocks()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, stats


def run_suite1_mamba2(device: torch.device, use_compile: bool) -> None:
    out_path = RESULTS_DIR / "mamba2_suite1.json"
    exec_lock = RESULTS_DIR / ".exec_mamba2_suite1.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        cache_hash = verify_cache_manifest(CACHE_DIR)
        cfg = {
            "suite": 1,
            "mixer": "mamba2",
            "d_model": 768,
            "n_heads": 12,
            "n_layers": 12,
            "seq_len": 1024,
            "total_tokens": 300_023_808,
            "batch_tokens": 65_536,
            "micro_bs": 4,
            "lr_max": 6e-4,
            "seed": 42,
            "compile": use_compile,
        }
        mhash, manifest = _manifest_for(cfg, cache_hash, device)
        doc = _read_json_or_empty(out_path)
        prev = doc.get("runs", {}).get("mamba2")
        if isinstance(prev, dict) and prev.get("status") == "done":
            if prev.get("manifest_hash") == mhash:
                ck_raw = prev.get("checkpoint")
                ck_p = Path(ck_raw) if isinstance(ck_raw, str) and ck_raw else None
                ck_sha = prev.get("checkpoint_sha256", "")
                if ck_p is not None and ck_p.is_file() and len(ck_sha) == 64 and _sha256_file_stream(ck_p) == ck_sha:
                    print("[Suite1 mamba2] Already completed (checkpoint SHA-256 verified); skipping.", flush=True)
                    return
                raise RuntimeError(f"Completed mamba2 checkpoint missing or corrupt: {ck_p}")
            raise RuntimeError(f"Incompatible completed mamba2 Suite 1: {prev.get('manifest_hash')} != {mhash}")

        train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
        model, train_stats = train_mamba2_suite1(train_mm, device, mhash, out_path, use_compile=use_compile)

        # Save & fsync final weights checkpoint before publishing done
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_file = CKPT_DIR / "suite1_mamba2.pt"
        tmp_ck = ckpt_file.with_name(f".{ckpt_file.name}.tmp.{os.getpid()}")
        torch.save(
            {
                "manifest_hash": mhash,
                "mixer": "mamba2",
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
        os.replace(tmp_ck, ckpt_file)
        _fsync_dir(CKPT_DIR)
        ckpt_sha = _sha256_file_stream(ckpt_file)

        eval_t0 = time.perf_counter()
        model.eval()
        val_res = eval_val_and_bigram(model, val_arr, seq_len=1024, batch_size=8, device=device)
        copy_res = eval_copy_probe(model, val_arr, lengths=(512, 1024, 2048), n_samples=16, device=device)
        extrap_res = eval_length_extrapolation(
            model, val_arr, lengths=(1024, 2048, 4096, 8192, 16384, 32768), device=device, max_tokens=262_144
        )
        wiki_res = eval_wikitext103(model, wiki_arr, seq_len=1024, batch_size=8, device=device)
        lambada_res = eval_lambada(model, lambada_items, max_seq_len=1024, batch_size=16, device=device)
        zs_res = eval_zeroshot_benchmarks(model, CACHE_DIR, max_seq_len=1024, batch_size=32, device=device)
        eval_time_s = round(time.perf_counter() - eval_t0, 2)

        doc = _read_json_or_empty(out_path)
        doc["meta"] = {"suite": 1, "env": _device_info(device), "cache_hash": cache_hash}
        doc.setdefault("runs", {})["mamba2"] = {
            "status": "done",
            "manifest_hash": mhash,
            "manifest": manifest,
            "checkpoint": str(ckpt_file),
            "checkpoint_sha256": ckpt_sha,
            "eval_time_s": eval_time_s,
            "train": train_stats,
            "val": val_res,
            "copy_probe": copy_res,
            "extrapolation": extrap_res,
            "wikitext103": wiki_res,
            "lambada": lambada_res,
            "zeroshot": zs_res,
        }
        stale = doc.get("resume_state", {}).pop("suite1_mamba2", None)
        _atomic_write_json(out_path, doc)
        if isinstance(stale, dict) and stale.get("path"):
            Path(stale["path"]).unlink(missing_ok=True)

        s32 = extrap_res.get("32768", {})
        print(
            f"[Suite1 mamba2 DONE] Val={val_res['val_ppl']:.2f} | BigramInd={_fmt_opt(val_res['bigram_ind_loss'])} | "
            f"Copy2K={copy_res['2048']['loss']:.3f} | 32K={_fmt_opt(s32.get('ppl'), '.2f')} "
            f"(||S||={_fmt_opt(s32.get('state_norm'), '.1f')}) | WT103={wiki_res['ppl']:.2f} | "
            f"LAMBADA={lambada_res['ppl']:.1f} ({lambada_res['acc']*100:.1f}%) | {train_stats['steady_tok_s']/1e3:.1f}k tok/s",
            flush=True,
        )


# =============================================================================
# Suite 6 Runner (Exact 10-Task x 3-Seed Associative Recall & Anti-Cheese)
# =============================================================================

SUITE6_TASKS = (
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
)


def _suite6_task_spec(task_name: str):
    """Exact Suite 6 task configuration matching run_suite.py lines 1415-1455."""
    if task_name.startswith("mqar_"):
        num_kv = int(task_name.split("_")[1])
        seq_len = {16: 128, 32: 256, 64: 512, 128: 512}[num_kv]
        vocab_size = 8192
        return seq_len, vocab_size, 128, 4, 2, 1000, 64, 2e-3, lambda rng, bs: _gen_mqar_batch(rng, bs, num_kv=num_kv, seq_len=seq_len, vocab_size=vocab_size)
    if task_name.startswith("lag_"):
        lag_k = int(task_name.split("_")[1])
        seq_len, vocab_size = 128, 256
        return seq_len, vocab_size, 128, 4, 2, 1000, 64, 2e-3, lambda rng, bs: _gen_lagk_batch(rng, bs, lag_k=lag_k, num_kv=16, seq_len=seq_len, vocab_size=vocab_size)
    if task_name == "ac_shared_vocab_mqar":
        seq_len, vocab_size = 256, 256
        return seq_len, vocab_size, 256, 4, 2, 3000, 64, 1e-3, lambda rng, bs: _gen_ac_shared_vocab_batch(rng, bs, seq_len=seq_len, vocab_size=vocab_size)
    if task_name == "ac_multitoken_4x4":
        seq_len, vocab_size = 256, 64
        return seq_len, vocab_size, 256, 4, 2, 3000, 64, 1e-3, lambda rng, bs: _gen_ac_multitoken_4x4_batch(rng, bs, seq_len=seq_len, vocab_size=vocab_size)
    if task_name == "ac_docswitch":
        seq_len, vocab_size = 256, 256
        return seq_len, vocab_size, 256, 4, 2, 3000, 64, 1e-3, lambda rng, bs: _gen_ac_docswitch_batch(rng, bs, seq_len=seq_len, vocab_size=vocab_size)
    raise ValueError(f"Unknown Suite 6 task: {task_name}")


def _run_suite6_single_mamba2(
    task_name: str,
    seed: int,
    device: torch.device,
    mhash: str,
    steps_override: int | None = None,
    eval_batches: int = 8,
) -> dict[str, Any]:
    """Exact Suite 6 single-run protocol matching run_suite.py lines 1411-1570."""
    seed_everything(seed)
    train_rng = np.random.default_rng(seed * 1000 + 17)
    eval_rng = np.random.default_rng(999_999 + seed)
    seq_len, vocab_size, d_m, n_h, n_l, steps_default, batch_size, lr_max, gen_fn = _suite6_task_spec(task_name)
    steps = steps_default if steps_override is None else steps_override

    d_ff, _, _ = match_mamba2_dff(d_m, n_h, n_l, chunk_size=min(64, seq_len))
    model = Mamba2LM(vocab_size, d_m, n_h, n_l, d_ff, chunk_size=min(64, seq_len), grad_checkpointing=False).to(device)
    tot_p, ne_p = model.count_params()
    opt = make_optimizer(model, lr=lr_max, weight_decay=0.05)

    t0 = time.perf_counter()
    model.train()
    last_loss = float("nan")
    for st in range(steps):
        lr = get_cosine_lr(st, steps, lr_max, warmup_frac=0.05, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        x_np, y_np = gen_fn(train_rng, batch_size)
        x = torch.from_numpy(x_np).to(device, non_blocking=True)
        y = torch.from_numpy(y_np).to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1), ignore_index=-100)
        last_loss = float(loss.item())
        _check(math.isfinite(last_loss), f"Non-finite Suite 6 loss on {task_name} s={seed} step={st + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    model.eval()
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
                x_np, y_np, ow_flags = _gen_ac_multitoken_4x4_batch(
                    eval_rng, batch_size, seq_len=seq_len, vocab_size=vocab_size, return_ow_flags=True
                )
            else:
                x_np, y_np = gen_fn(eval_rng, batch_size)
                ow_flags = None
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(x)
            if not bool(torch.isfinite(logits).all().item()):
                raise FloatingPointError(f"[Suite 6 {task_name} mamba2] Non-finite eval logits")
            mask = y != -100
            if mask.any():
                l_m = logits.float()[mask]
                y_m = y[mask]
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
                        hit4 = int((all_preds[b, grp] == y[b, grp]).all().item())
                        first_tok_correct += int((all_preds[b, grp[0]] == y[b, grp[0]]).item())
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
        "manifest_hash": mhash,
        "mixer": "mamba2",
        "task": task_name,
        "seed": seed,
        "non_emb_params": ne_p,
        "total_params": tot_p,
        "steps": steps,
        "train_loss": round(last_loss, 4),
        "eval_loss": round(total_nll / max(1, total_toks), 4),
        "eval_acc": round(total_correct / max(1, total_toks), 4),
        "wall_time_s": round(time.perf_counter() - t0, 2),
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


def run_suite6_mamba2(device: torch.device) -> None:
    out_path = RESULTS_DIR / "mamba2_suite6.json"
    exec_lock = RESULTS_DIR / ".exec_mamba2_suite6.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        for tname in SUITE6_TASKS:
            seq_len, vocab_size, d_m, n_h, n_l, steps, _, _, _ = _suite6_task_spec(tname)
            for seed in (42, 123, 456):
                key = f"{tname}__mamba2__seed{seed}"
                cfg = {
                    "suite": 6,
                    "task": tname,
                    "mixer": "mamba2",
                    "seed": seed,
                    "d_model": d_m,
                    "n_heads": n_h,
                    "n_layers": n_l,
                    "seq_len": seq_len,
                    "vocab_size": vocab_size,
                    "steps": steps,
                }
                mhash, _ = _manifest_for(cfg, "synthetic", device)
                doc = _read_json_or_empty(out_path)
                prev = doc.get("runs", {}).get(key)
                if isinstance(prev, dict) and prev.get("status") == "done":
                    if prev.get("manifest_hash") == mhash:
                        continue
                    raise RuntimeError(f"Incompatible Suite 6 mamba2 record for {key}")

                rec = _run_suite6_single_mamba2(tname, seed, device, mhash)
                doc = _read_json_or_empty(out_path)
                doc["meta"] = {"suite": 6, "env": _device_info(device)}
                doc.setdefault("runs", {})[key] = rec
                _atomic_write_json(out_path, doc)
                extra = f" exact4={rec['eval_exact4_acc']*100:.1f}%" if "eval_exact4_acc" in rec else ""
                print(f"  [Suite6 mamba2 {tname:20s} s={seed}] acc={rec['eval_acc']*100:5.1f}%{extra} ({rec['wall_time_s']:.1f}s)", flush=True)


# =============================================================================
# Verification Gate (--verify)
# =============================================================================

def verify_mamba2(device: torch.device) -> None:
    print(f"=== Mamba-2 (SSD) Verification Gate (device={device}) ===", flush=True)
    caller_rng = _capture_rng(device)
    prev_mm = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    prev_cu = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        torch.manual_seed(42)
        m = Mamba2SSD(d_model=64, n_heads=4, n_layers=2, chunk_size=16).to(device).eval()
        with torch.no_grad():
            m.conv_weight.copy_(torch.randn_like(m.conv_weight) * 0.25)

        B, N = 2, 37
        x = torch.randn(B, N, 64, device=device)
        st0 = m.init_state(B, device=device)
        st0 = Mamba2State(torch.randn_like(st0.S) * 0.1, torch.randn_like(st0.conv_hist) * 0.2)

        with torch.no_grad():
            y_par, s_par = m(x, state=st0, detach_state=True)
            st = st0
            ys = []
            for t in range(N):
                yt, st = m.step(x[:, t], state=st)
                ys.append(yt)
            y_seq = torch.stack(ys, dim=1)
            d_step = float((y_par - y_seq).abs().max().item())
            d_S = float((s_par.S - st.S).abs().max().item())
            d_c = float((s_par.conv_hist - st.conv_hist).abs().max().item())

            y1, s1 = m(x[:, :19], state=st0, detach_state=True)
            y2, s2 = m(x[:, 19:], state=s1, detach_state=True)
            d_mc = float((y_par - torch.cat([y1, y2], dim=1)).abs().max().item())
            d_mcS = float((s_par.S - s2.S).abs().max().item())

            x_p = x.clone()
            x_p[:, 20:] = torch.randn_like(x_p[:, 20:])
            y_p, _ = m(x_p, state=st0, detach_state=True)
            d_caus = float((y_par[:, :20] - y_p[:, :20]).abs().max().item())

            # Extreme finite future perturbation causality test (strict 0.0 prefix drift)
            x_ext = x.clone()
            x_ext[:, -1] = 1e6
            y_ext, _ = m(x_ext, state=st0, detach_state=True)
            _check(float((y_par[:, :-1] - y_ext[:, :-1]).abs().max().item()) == 0.0, "Extreme suffix altered causal prefix!")

        _check(d_step < 1e-5, f"Mamba2 step parity failed: {d_step}")
        _check(max(d_S, d_c) < 1e-5, f"Mamba2 state parity failed: S={d_S}, c={d_c}")
        _check(max(d_mc, d_mcS) < 1e-5, f"Mamba2 streaming failed: y={d_mc}, S={d_mcS}")
        _check(d_caus == 0.0, f"Mamba2 causality violated: {d_caus}")

        m.train()
        m.zero_grad(set_to_none=True)
        xg = torch.randn(2, 33, 64, device=device, requires_grad=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            yg, _ = m(xg)
            loss = yg.pow(2).mean()
        loss.backward()
        _check(bool(torch.isfinite(xg.grad).all().item()), "Non-finite x.grad")
        for pname, p in m.named_parameters():
            _check(p.grad is not None and bool(torch.isfinite(p.grad).all().item()), f"Bad grad on {pname}")
        print(f"  [Mamba2SSD] step={d_step:.2e} | state={max(d_S,d_c):.2e} | mc={max(d_mc,d_mcS):.2e} | causal={d_caus:.1e} | grads=OK", flush=True)

        for tag, d, h, l in (("Suite1", 768, 12, 12), ("Suite6-MQAR", 128, 4, 2), ("Suite6-AC", 256, 4, 2)):
            dff, actual, ref = match_mamba2_dff(d, h, l)
            print(f"  [ParamMatch {tag:11s}] d_ff={dff:4d} | non_emb={actual:,} ({(actual-ref)/ref*100:+.2f}%)", flush=True)

        # End-to-end production training + resume parity test
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            synth = np.random.default_rng(77).integers(0, VOCAB_SIZE, size=4096, dtype=np.uint16)
            m1, _ = train_mamba2_suite1(
                synth, device, "m2_test", tdp / "a.json", use_compile=False,
                d_model=64, n_heads=4, n_layers=1, seq_len=32, total_tokens=512,
                batch_tokens=128, micro_bs=2, resume_dir=tdp / "ra", resume_save_every=2, log_every=4,
            )
            m2a, _ = train_mamba2_suite1(
                synth, device, "m2_test", tdp / "b.json", use_compile=False,
                d_model=64, n_heads=4, n_layers=1, seq_len=32, total_tokens=512,
                batch_tokens=128, micro_bs=2, resume_dir=tdp / "rb", resume_save_every=2, log_every=4, max_steps_override=2,
            )
            del m2a
            m2b, _ = train_mamba2_suite1(
                synth, device, "m2_test", tdp / "b.json", use_compile=False,
                d_model=64, n_heads=4, n_layers=1, seq_len=32, total_tokens=512,
                batch_tokens=128, micro_bs=2, resume_dir=tdp / "rb", resume_save_every=2, log_every=4,
            )
            wdiff = max(float((a.detach().cpu() - b.detach().cpu()).abs().max().item()) for a, b in zip(m1.parameters(), m2b.parameters()))
            _check(wdiff == 0.0, f"Mamba-2 resume mismatch: {wdiff}")
            print(f"  [End-to-end Mamba-2 train + resume] diff={wdiff:.2e} PASS", flush=True)

        # Verify ALL 10 Suite 6 task generators + 1-step train/eval smoke (including exact4 keys!)
        for tname in SUITE6_TASKS:
            r6 = _run_suite6_single_mamba2(tname, 42, device, "smoke", steps_override=1, eval_batches=1)
            _check(math.isfinite(r6["eval_loss"]) and 0.0 <= r6["eval_acc"] <= 1.0, f"Bad Suite 6 smoke on {tname}")
            if tname == "ac_multitoken_4x4":
                _check("eval_exact4_acc" in r6 and "eval_first_tok_acc" in r6, f"Missing exact4 keys: {r6}")
        print(f"  [All {len(SUITE6_TASKS)} Suite 6 task generators + exact4 scoring smoke] PASS", flush=True)
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cu
        _restore_rng(caller_rng, device)

    print("=== Mamba-2 (SSD) Verification Gate PASSED ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mamba-2 (SSD) Baseline Runner (Suites 1 & 6)")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--suite1", action="store_true")
    parser.add_argument("--suite6", action="store_true")
    parser.add_argument("--gpu", type=str, default="gpu1", choices=("gpu1", "gpu0"))
    parser.add_argument("--allow-any-gpu", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    if args.verify and args.cpu and not (args.suite1 or args.suite6):
        verify_mamba2(torch.device("cpu"))
        return

    device = setup_and_verify_gpu(args.gpu, allow_any_gpu=args.allow_any_gpu)
    if args.verify:
        verify_mamba2(device)
    if args.suite1:
        run_suite1_mamba2(device, use_compile=args.compile)
    if args.suite6:
        run_suite6_mamba2(device)


if __name__ == "__main__":
    main()

"""2x2 -> 3x2 Factorial Ablation isolating Write Alignment (All Lag-0 vs. Dual-Lag vs. All Lag-1) x Readout (Query-only vs. Half-blended).

Supports all 6 cells of the 3x2 factorial matrix at Suite 3a geometry (d=512, H=8, L=8, d_ff=1472,
100.01M tok, seed=42, compiled=True on GPU 0 RTX 4070 Ti SUPER), holding EVERY other variable constant
via bit-exact paired initialization from canonical `grn_v3` (including all 8 per-head `decay_proj.bias`):

  Variant | Write Alignment               | Readout                           | Source
  --------|-------------------------------|-----------------------------------|-----------------------------------------
  A       | All Lag-0 (all 8: k_t)        | Query-only (all 8: q_t)           | results/v3_suite3.json (grn_v3_all_semantic)
  B       | Dual-Lag (4 Lag-1 + 4 Lag-0)  | Query-only (all 8: q_t)           | results/factorial_2x2.json (factorial_b_duallag_qonly)
  C       | All Lag-0 (all 8: k_t)        | Half blended (h<4) + Query (h>=4) | results/factorial_2x2.json (factorial_c_lag0_halfblend)
  D       | Dual-Lag (4 Lag-1 + 4 Lag-0)  | Half blended (h<4) + Query (h>=4) | results/v3_suite3.json (grn_v3)
  E       | All Lag-1 (all 8: k_{t-1})    | Query-only (all 8: q_t)           | results/exp2_factorial_3x2.json (factorial_e_lag1_qonly)
  F       | All Lag-1 (all 8: k_{t-1})    | Half blended (h<4) + Query (h>=4) | results/exp2_factorial_3x2.json (factorial_f_lag1_halfblend)

Also exposes `GatedRelayNetV3Factorial` and `RelayLMFactorial` for Experiment 1 (Readout-matched All-Relay
at 125M = `write_mode="all_lag1", read_mode="half_blended"` at d=768, H=12, L=12).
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
from gated_relaynet_v3 import (
    GRN3State,
    GatedRelayNetV3,
    _apply_depthwise_conv4,
)
from mixers import RMSNorm, SwiGLU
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
    compute_source_hash as v3_ablations_source_hash,
)

REPO_ROOT = Path(__file__).resolve().parent
RESUME_EXP2_DIR = RESULTS_DIR / "resume_exp2"
SOURCE_DEPS = (
    "gated_relaynet.py",
    "gated_relaynet_v3.py",
    "mixers.py",
    "evals.py",
    "run_suite.py",
    "data_prep.py",
    "v3_ablations.py",
    "run_factorial_2x2.py",
)

ALL_FACTORIAL_SPECS: dict[str, tuple[str, str]] = {
    "factorial_a_lag0_qonly": ("lag0", "query_only"),
    "factorial_b_duallag_qonly": ("dual_lag", "query_only"),
    "factorial_c_lag0_halfblend": ("lag0", "half_blended"),
    "factorial_d_duallag_halfblend": ("dual_lag", "half_blended"),
    "factorial_e_lag1_qonly": ("all_lag1", "query_only"),
    "factorial_f_lag1_halfblend": ("all_lag1", "half_blended"),
}
ALL_FACTORIAL_CODE_TO_VARIANT: tuple[tuple[str, str], ...] = (
    ("A", "factorial_a_lag0_qonly"),
    ("B", "factorial_b_duallag_qonly"),
    ("C", "factorial_c_lag0_halfblend"),
    ("D", "factorial_d_duallag_halfblend"),
    ("E", "factorial_e_lag1_qonly"),
    ("F", "factorial_f_lag1_halfblend"),
)
ALL_FACTORIAL_VARIANTS = tuple(ALL_FACTORIAL_SPECS.keys())
EXP2_NEW_VARIANTS = ("factorial_e_lag1_qonly", "factorial_f_lag1_halfblend")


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
    path.mkdir(parents=True, exist_ok=True)
    _fsync_dir(path.parent)


def _out_namespace(out_path: Path) -> str:
    _check(not out_path.is_symlink(), f"Refusing symlink --out path (breaks atomic lock namespace): {out_path}")
    canonical = out_path.parent.resolve() / out_path.name
    return hashlib.sha256(str(canonical).encode("utf-8")).hexdigest()


def _manifest_hash_dict(d: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]


class GatedRelayNetV3Factorial(GatedRelayNetV3):
    """Factorial variant of GatedRelayNetV3 completely decoupling write-key lag from readout assignment.

    write_mode:
      - "lag0":     all H heads write k_{w,t} = k_t      (n_semantic_heads = H, n_relay_heads = 0)
      - "dual_lag": h < H//2 write k_{t-1}, rest k_t     (n_semantic_heads = H//2, n_relay_heads = H//2)
      - "all_lag1": all H heads write k_{w,t} = k_{t-1}  (n_semantic_heads = 0, n_relay_heads = H)

    read_mode:
      - "query_only":   all H heads read q_t             (read_gate = None)
      - "half_blended": h < H//2 read normalize((1-rho)*k_t + rho*q_t), h >= H//2 read q_t
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        write_mode: str,
        read_mode: str,
        n_layers: int = 1,
        chunk_size: int = 64,
        use_conv: bool = True,
        decay_bias_range: tuple[float, float] = (-2.0, -7.5),
        erase_bias_init: float = -2.0,
        write_bias_init: float = -2.5,
        read_bias_init: float = -2.0,
        max_alpha: float | None = None,
        eps: float = 1e-6,
    ) -> None:
        if write_mode not in ("lag0", "dual_lag", "all_lag1"):
            raise ValueError(f"Unknown write_mode: {write_mode!r}")
        if read_mode not in ("query_only", "half_blended"):
            raise ValueError(f"Unknown read_mode: {read_mode!r}")
        if n_heads % 2 != 0:
            raise ValueError(f"n_heads must be even for factorial split, got {n_heads}")

        if write_mode == "lag0":
            n_sem = n_heads
        elif write_mode == "dual_lag":
            n_sem = n_heads // 2
        else:
            n_sem = 0

        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            chunk_size=chunk_size,
            n_semantic_heads=n_sem,
            use_conv=use_conv,
            decay_bias_range=decay_bias_range,
            erase_bias_init=erase_bias_init,
            write_bias_init=write_bias_init,
            read_bias_init=read_bias_init,
            max_alpha=max_alpha,
            eps=eps,
        )
        self.write_mode = write_mode
        self.read_mode = read_mode
        self.n_blend_heads = (n_heads // 2) if read_mode == "half_blended" else 0

        if read_mode == "query_only":
            self.read_gate = None
        else:
            self.read_gate = nn.Linear(d_model, self.n_blend_heads, bias=True)
            nn.init.zeros_(self.read_gate.weight)
            nn.init.constant_(self.read_gate.bias, float(read_bias_init))

    def _project_qkv_and_gates(
        self, x: Tensor, conv_hist: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        B, N, D = x.shape
        H, E = self.n_heads, self.head_dim

        qkv_raw = self.qkv_proj(x)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            qkv_act, new_conv_hist = _apply_depthwise_conv4(qkv_raw.float(), conv_hist, self.qkv_conv_weight)
            q, k, v = qkv_act.view(B, N, 3, H, E).unbind(dim=2)
            k_norm = F.normalize(k, dim=-1, eps=self.eps)
            q_norm = F.normalize(q, dim=-1, eps=self.eps)

            qv = torch.cat([q.reshape(B, N, D), v.reshape(B, N, D)], dim=-1)
            gl = F.linear(qv, self.erase_gate.weight.float(), self.erase_gate.bias.float())
            beta = torch.sigmoid(gl[..., :H]) * torch.sigmoid(gl[..., H:])
            wa = F.linear(qv, self.write_a.weight.float(), None)
            w_gate = torch.sigmoid(F.linear(wa, self.write_b.weight.float(), self.write_b.bias.float())).view(
                B, N, H, E
            )

            x_fp32 = x.float()
            d_logits = F.linear(x_fp32, self.decay_proj.weight.float(), self.decay_proj.bias.float())
            alpha = torch.exp(-F.softplus(d_logits))
            if self.max_alpha is not None:
                alpha = alpha.clamp(min=1e-4, max=self.max_alpha)
            else:
                alpha = alpha.clamp(min=1e-4)

            if self.n_blend_heads == 0:
                read_vec = q_norm
            else:
                assert self.read_gate is not None
                hb = self.n_blend_heads
                r_logits = F.linear(x_fp32, self.read_gate.weight.float(), self.read_gate.bias.float())
                rho = torch.sigmoid(r_logits)  # (B, N, hb)
                r_blend = F.normalize(
                    (1.0 - rho[..., None]) * k_norm[:, :, :hb, :] + rho[..., None] * q_norm[:, :, :hb, :],
                    dim=-1,
                    eps=self.eps,
                )
                read_vec = torch.cat([r_blend, q_norm[:, :, hb:, :]], dim=2)

        return k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist


class BlockFactorial(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        write_mode: str,
        read_mode: str,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = GatedRelayNetV3Factorial(
            d_model, n_heads, write_mode=write_mode, read_mode=read_mode, n_layers=n_layers, chunk_size=chunk_size
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff, n_layers=n_layers)

    def forward_train(self, x: Tensor) -> Tensor:
        y, _ = self.mixer(self.norm1(x), state=None, detach_state=True)
        x = x + y
        return x + self.mlp(self.norm2(x))

    def forward(self, x: Tensor, state: GRN3State | None = None, detach_state: bool = True) -> tuple[Tensor, GRN3State]:
        y, new_state = self.mixer(self.norm1(x), state=state, detach_state=detach_state)
        x = x + y
        return x + self.mlp(self.norm2(x)), new_state

    def step(self, x_t: Tensor, state: GRN3State | None = None) -> tuple[Tensor, GRN3State]:
        y_t, new_state = self.mixer.step(self.norm1(x_t), state=state)
        x_t = x_t + y_t
        return x_t + self.mlp(self.norm2(x_t)), new_state


class RelayLMFactorial(nn.Module):
    """API-compatible RelayLM backbone matching RelayLMV3Variant."""

    def __init__(
        self,
        variant_name: str,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        write_mode: str,
        read_mode: str,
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
            [
                BlockFactorial(d_model, n_heads, d_ff, n_layers, write_mode=write_mode, read_mode=read_mode, chunk_size=chunk_size)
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
        emb = self.tok_emb.weight.numel()
        return total, total - emb

    def init_states(self, batch_size: int, device: torch.device | None = None) -> list[GRN3State]:
        return [blk.mixer.init_state(batch_size, device=device) for blk in self.blocks]

    def init_static_states(
        self, batch_size: int, max_len: int, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
    ) -> list[GRN3State]:
        del max_len, dtype
        return self.init_states(batch_size, device=device)

    def forward_hidden(
        self,
        input_ids: Tensor,
        states: list[GRN3State] | None = None,
        detach_state: bool = True,
        return_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[GRN3State]]:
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

        new_states: list[GRN3State] = []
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
        states: list[GRN3State] | None = None,
        detach_state: bool = True,
        return_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[GRN3State]]:
        if return_states:
            h, new_states = self.forward_hidden(input_ids, states=states, detach_state=detach_state, return_states=True)
            return self.lm_head(h), new_states
        h = self.forward_hidden(input_ids, states=states, detach_state=detach_state, return_states=False)
        return self.lm_head(h)

    def step(self, token_ids: Tensor, states: list[GRN3State] | None = None) -> tuple[Tensor, list[GRN3State]]:
        if states is None:
            states = self.init_states(token_ids.shape[0], device=token_ids.device)
        if len(states) != len(self.blocks):
            raise ValueError(f"Expected {len(self.blocks)} layer states, got {len(states)}")
        x = self.tok_emb(token_ids)
        new_states: list[GRN3State] = []
        for blk, st in zip(self.blocks, states):
            x, nst = blk.step(x, st)
            new_states.append(nst)
        return self.lm_head(self.norm_f(x)), new_states


def build_factorial_lm(
    variant_name: str,
    d_model: int = 512,
    n_heads: int = 8,
    n_layers: int = 8,
    chunk_size: int = 64,
    pair_init_seed: int = 42,
) -> RelayLMFactorial:
    """Instantiate canonical 50/50 grn_v3 under `pair_init_seed`, then copy all shared weights bit-for-bit."""
    write_mode, read_mode = ALL_FACTORIAL_SPECS[variant_name]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(pair_init_seed)
        canon = build_v3_lm(
            "grn_v3", VOCAB_SIZE, d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size
        )
    model = RelayLMFactorial(
        variant_name=variant_name,
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=canon.d_ff,
        write_mode=write_mode,
        read_mode=read_mode,
        chunk_size=chunk_size,
        grad_checkpointing=False,
    )
    canon_sd = canon.state_dict()
    with torch.no_grad():
        for name, param in model.named_parameters():
            _check(name in canon_sd and canon_sd[name].shape == param.shape, f"Unexpected parameter mismatch: {name}")
            param.copy_(canon_sd[name].to(dtype=param.dtype, device=param.device))
            _check(torch.equal(param, canon_sd[name].to(dtype=param.dtype, device=param.device)), f"Copy verify failed: {name}")
    del canon, canon_sd
    return model


def verify_factorial_3x2(device: torch.device) -> None:
    print("=== Verification Gate: Full 3x2 Factorial Ablation (Cells A..F) ===", flush=True)
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(0)
        B, L, D, H = 2, 137, 128, 4
        x = torch.randn(B, L, D, device=device)
        x_mod = x.clone()
        x_mod[:, 65:, :] += 1.0

        # 1. Verify chunkwise vs step, multi-chunk streaming, causality == 0.0, and live finite grads on ALL 6 cells
        for vname, (w_mode, r_mode) in ALL_FACTORIAL_SPECS.items():
            layer = GatedRelayNetV3Factorial(D, H, write_mode=w_mode, read_mode=r_mode, n_layers=4, chunk_size=32).to(device)
            with torch.no_grad():
                if layer.qkv_conv_weight is not None:
                    layer.qkv_conv_weight.normal_(0.0, 0.25)
                for pn, p in layer.named_parameters():
                    if any(k in pn for k in ("erase_gate", "write_b", "decay_proj", "read_gate")) and p.ndim >= 2:
                        p.normal_(0.0, 0.05)

            n_rel = layer.n_relay_heads
            init_st = GRN3State(
                S=torch.randn(B, H, D // H, D // H, device=device) * 0.1,
                k_prev=F.normalize(torch.randn(B, n_rel, D // H, device=device), dim=-1)
                if n_rel > 0
                else torch.zeros(B, 0, D // H, device=device),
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
                k_diff = (st_full.k_prev - st.k_prev).abs().max().item() if n_rel > 0 else 0.0
                c_diff = (st_full.conv_hist - st.conv_hist).abs().max().item()

                y1, s1 = layer(x[:, :45], state=init_st)
                y2, s2 = layer(x[:, 45:103], state=s1)
                y3, s3 = layer(x[:, 103:], state=s2)
                mc_diff = (y_full - torch.cat([y1, y2, y3], dim=1)).abs().max().item()
                mc_s_diff = (st_full.S - s3.S).abs().max().item()
                mc_k_diff = (st_full.k_prev - s3.k_prev).abs().max().item() if n_rel > 0 else 0.0
                mc_c_diff = (st_full.conv_hist - s3.conv_hist).abs().max().item()

                y_mod, _ = layer(x_mod, state=init_st)
                causal_diff = (y_full[:, :65] - y_mod[:, :65]).abs().max().item()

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
                _check(math.isfinite(v) and v < 1e-5, f"{vname}: {nm}={v}")
            _check(causal_diff == 0.0, f"{vname}: causality violated ({causal_diff})")

            layer.train()
            layer.zero_grad(set_to_none=True)
            xb = x.detach().clone().requires_grad_(True)
            use_bf16 = device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                yb, _ = layer(xb, state=init_st)
                loss = yb.float().pow(2).mean()
            loss.backward()
            for pn, p in layer.named_parameters():
                _check(
                    p.grad is not None and torch.isfinite(p.grad).all().item() and p.grad.abs().max().item() > 0.0,
                    f"{vname}: bad grad {pn}",
                )
            grad_label = "bf16_grads=OK" if use_bf16 else "fp32_grads=OK"
            print(
                f"  [PASS {vname:29s}] step={step_diff:.2e} | S={s_diff:.2e} | k={k_diff:.2e} | "
                f"c={c_diff:.2e} | mc={mc_diff:.2e} | causal={causal_diff:.1e} | {grad_label}",
                flush=True,
            )

        # 2. Independently verify write-alignment routing on E & F (k_prev perturbation on BOTH halves changes output!)
        with torch.no_grad():
            for vname in EXP2_NEW_VARIANTS:
                w_m, r_m = ALL_FACTORIAL_SPECS[vname]
                lay = GatedRelayNetV3Factorial(D, H, write_mode=w_m, read_mode=r_m, n_layers=4, chunk_size=32).to(device)
                _check(lay.n_relay_heads == H and lay.n_semantic_heads == 0, f"{vname}: expected all H Lag-1 heads")
                st0 = lay.init_state(B, device=device)
                y0, _ = lay(x[:, :8], state=st0)
                # Perturb ONLY first half (h < H//2) of k_prev
                kp_lo = st0.k_prev.clone()
                kp_lo[:, : H // 2, :] = F.normalize(torch.randn_like(kp_lo[:, : H // 2, :]), dim=-1)
                ylo, _ = lay(x[:, :8], state=GRN3State(st0.S, kp_lo, st0.conv_hist))
                _check((y0 - ylo).abs().max().item() > 1e-6, f"{vname}: lower half did not use Lag-1 k_prev")
                # Perturb ONLY upper half (h >= H//2) of k_prev (proving upper half is Lag-1, NOT Lag-0!)
                kp_hi = st0.k_prev.clone()
                kp_hi[:, H // 2 :, :] = F.normalize(torch.randn_like(kp_hi[:, H // 2 :, :]), dim=-1)
                yhi, _ = lay(x[:, :8], state=GRN3State(st0.S, kp_hi, st0.conv_hist))
                _check((y0 - yhi).abs().max().item() > 1e-6, f"{vname}: upper half did not use Lag-1 k_prev!")
                if r_m == "query_only":
                    _check(lay.read_gate is None, f"{vname}: read_gate must be None")
                else:
                    _check(lay.read_gate is not None and lay.read_gate.out_features == H // 2, f"{vname}: bad read_gate")
                del lay
        print("  [PASS All-Lag-1 routing] Perturbing k_prev on BOTH lower & upper head banks affects E & F outputs", flush=True)

        # 3. Verify exact parameter equality within each readout column AND bit-exact reproducibility of A & D
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            canon_d = build_v3_lm("grn_v3", VOCAB_SIZE, d_model=512, n_heads=8, n_layers=8, chunk_size=64)
            canon_a = build_v3_lm("grn_v3_all_semantic", VOCAB_SIZE, d_model=512, n_heads=8, n_layers=8, chunk_size=64, pair_seed=42)
        _check(canon_d.d_ff == 1472 and canon_a.d_ff == 1472, "Suite 3a d_ff must be 1472")
        sd_d, sd_a = canon_d.state_dict(), canon_a.state_dict()

        ids_chk = torch.randint(0, VOCAB_SIZE, (2, 16), device=device)
        col_params: dict[str, set[int]] = {"query_only": set(), "half_blended": set()}
        for vname, (_, r_m) in ALL_FACTORIAL_SPECS.items():
            m = build_factorial_lm(vname, d_model=512, n_heads=8, n_layers=8, chunk_size=64, pair_init_seed=42)
            _check(m.d_ff == 1472, f"{vname}: d_ff={m.d_ff} != 1472")
            _, mne = m.count_params()
            col_params[r_m].add(mne)
            for pn, p in m.named_parameters():
                _check(torch.equal(p, sd_d[pn]), f"{vname}: {pn} not bit-exact paired with canonical D")
                if pn in sd_a:
                    _check(torch.equal(p, sd_a[pn]), f"{vname}: {pn} not bit-exact paired with canonical A")

            # Initial forward-pass exact reproducibility check for A and D against v3_ablations builders
            if vname in ("factorial_a_lag0_qonly", "factorial_d_duallag_halfblend"):
                ref_m = canon_a if vname == "factorial_a_lag0_qonly" else canon_d
                m_dev = m.to(device).eval()
                ref_dev = ref_m.to(device).eval()
                with torch.no_grad():
                    fwd_diff = (m_dev(ids_chk) - ref_dev(ids_chk)).abs().max().item()
                _check(fwd_diff == 0.0, f"{vname}: initial forward pass diverged from canonical v3_ablations ({fwd_diff})")
                ref_m.to("cpu")
                m.to("cpu")
                print(f"  [ReproCheck {vname:29s}] initial forward diff vs canonical = {fwd_diff:.1e} PASS", flush=True)
            del m

        _check(len(col_params["query_only"]) == 1, f"Query-only column non-emb mismatch: {col_params['query_only']}")
        _check(len(col_params["half_blended"]) == 1, f"Half-blended column non-emb mismatch: {col_params['half_blended']}")
        print(
            f"  [Column Param Parity] Query-only (A=B=E): {next(iter(col_params['query_only'])):,} | "
            f"Half-blended (C=D=F): {next(iter(col_params['half_blended'])):,} | ALL PASS",
            flush=True,
        )
        del canon_d, canon_a, sd_d, sd_a
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _commit_resume_exp2(out_path: Path, key: str, step: int, mhash: str, payload: dict[str, Any]) -> None:
    _mkdir_durable(RESUME_EXP2_DIR)
    ns = _out_namespace(out_path)
    doc = _read_json_or_empty(out_path)
    rmap = doc.setdefault("resume_state", {})
    prev = rmap.get(key)
    gen = (int(prev["gen"]) if isinstance(prev, dict) and _is_strict_int(prev.get("gen")) else 0) + 1

    ck_p = RESUME_EXP2_DIR / f".resume_{ns}_{key}_step{step:06d}_g{gen:04d}.pt"
    tmp_p = RESUME_EXP2_DIR / f".resume_{ns}_{key}_step{step:06d}_g{gen:04d}.pt.tmp.{os.getpid()}"
    try:
        torch.save(payload, tmp_p)
        with open(tmp_p, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_p, ck_p)
        _fsync_dir(RESUME_EXP2_DIR)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise

    sha = _sha256_file_stream(ck_p)
    rmap[key] = {"path": str(ck_p.resolve()), "sha256": sha, "step": int(step), "gen": gen, "manifest_hash": mhash}
    _atomic_write_json(out_path, doc)

    ck_res = ck_p.resolve()
    removed = False
    for cand in RESUME_EXP2_DIR.glob(f".resume_{ns}_{key}_*"):
        if cand.resolve() != ck_res and cand.is_file():
            cand.unlink(missing_ok=True)
            removed = True
    if removed:
        _fsync_dir(RESUME_EXP2_DIR)


def _load_resume_exp2(
    out_path: Path, key: str, mhash: str, total_steps: int, grad_accum: int, micro_bs: int
) -> dict[str, Any] | None:
    doc = _read_json_or_empty(out_path)
    rmap = doc.get("resume_state", {})
    _check(isinstance(rmap, dict), f"Malformed resume_state in {out_path}")
    if key not in rmap:
        return None
    entry = rmap[key]
    _check(isinstance(entry, dict), f"Malformed resume entry for {key}")
    if entry.get("manifest_hash") != mhash:
        raise RuntimeError(f"Incompatible Exp2 resume for {key}: {entry.get('manifest_hash')} != {mhash}")
    expected_sha = entry.get("sha256")
    _check(_is_hex_sha256(expected_sha), f"Invalid resume SHA for {key}")
    p = Path(entry["path"])
    ns = _out_namespace(out_path)
    _check(
        not p.is_symlink()
        and p.parent.resolve() == RESUME_EXP2_DIR.resolve()
        and p.name.startswith(f".resume_{ns}_{key}_"),
        f"Exp2 resume path outside owned namespace or symlink: {p}",
    )
    _check(p.is_file() and _sha256_file_stream(p) == expected_sha, f"Exp2 resume SHA mismatch: {p}")
    obj = torch.load(p, map_location="cpu", weights_only=True)
    _check(isinstance(obj, dict) and obj.get("manifest_hash") == mhash, f"Exp2 resume manifest mismatch in {p}")
    rs, res, rg, rc = obj.get("step"), entry.get("step"), entry.get("gen"), obj.get("cursor")
    _check(_is_strict_int(rs) and _is_strict_int(res) and _is_strict_int(rg) and _is_strict_int(rc), "Non-integer Exp2 resume fields")
    _check(rg >= 1 and 0 < rs <= total_steps and rs == res and rc == rs * grad_accum * micro_bs, "Exp2 resume step/cursor mismatch")
    _check(obj.get("compiled") is True, "Exp2 resume must have compiled=True")
    return obj


def _verify_existing_abcd_provenance(cache_hash: str, env: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Verify exact cache, shared source, GPU UUID, and compiled=True parity against existing A, B, C, D cells."""
    s3_p = RESULTS_DIR / "v3_suite3.json"
    f2_p = RESULTS_DIR / "factorial_2x2.json"
    _check(s3_p.is_file() and f2_p.is_file(), "Missing baseline v3_suite3.json (A, D) or factorial_2x2.json (B, C)")
    s3_b, f2_b = s3_p.read_bytes(), f2_p.read_bytes()
    s3, f2 = json.loads(s3_b.decode("utf-8")), json.loads(f2_b.decode("utf-8"))
    shared_src = v3_ablations_source_hash()

    cells: dict[str, dict[str, Any]] = {
        "A": s3["runs"]["grn_v3_all_semantic"],
        "D": s3["runs"]["grn_v3"],
        "B": f2["runs"]["factorial_b_duallag_qonly"],
        "C": f2["runs"]["factorial_c_lag0_halfblend"],
    }
    manifests: dict[str, str] = {}
    for code, expected_var in (("A", "grn_v3_all_semantic"), ("D", "grn_v3")):
        rec = cells[code]
        man = rec.get("manifest", {})
        mcfg = man.get("cfg", {})
        tr = rec.get("train", {})
        _check(isinstance(man, dict) and isinstance(mcfg, dict), f"Cell {code} missing manifest dict")
        recomp_mh = _manifest_hash_dict(man)
        _check(rec.get("status") == "done", f"Cell {code} not done")
        _check(rec.get("manifest_hash") == recomp_mh, f"Cell {code} manifest_hash tamper/mismatch")
        _check(man.get("cache_hash") == cache_hash, f"Cache hash mismatch vs Cell {code}")
        _check(man.get("source_hash") == shared_src, f"Shared source mismatch vs Cell {code}")
        _check(man.get("env", {}).get("gpu_uuid") == env.get("gpu_uuid"), f"GPU UUID mismatch vs Cell {code}")
        _check(man.get("env", {}).get("torch") == env.get("torch"), f"PyTorch version mismatch vs Cell {code}")
        _check(man.get("env", {}).get("cuda") == env.get("cuda"), f"CUDA version mismatch vs Cell {code}")
        _check(
            mcfg.get("suite") == "3a_v3"
            and mcfg.get("variant") == expected_var
            and mcfg.get("d_model") == 512
            and mcfg.get("n_heads") == 8
            and mcfg.get("n_layers") == 8
            and mcfg.get("seq_len") == 512
            and mcfg.get("total_tokens") == 100_000_000
            and mcfg.get("batch_tokens") == 65_536
            and mcfg.get("micro_bs") == 16
            and mcfg.get("grad_checkpointing") is False
            and mcfg.get("seed") == 42
            and mcfg.get("lr_max") == 6e-4
            and mcfg.get("pair_init") is True
            and mcfg.get("compile") is True
            and tr.get("d_ff") == 1472
            and tr.get("tokens_trained") == 100_007_936
            and tr.get("compiled") is True,
            f"Cell {code} failed full Suite 3a protocol verification",
        )
        manifests[code] = recomp_mh
    expected_ad_link = {"grn_v3_all_semantic": manifests["A"], "grn_v3": manifests["D"]}
    for code, exp_var, exp_w, exp_r in (
        ("B", "factorial_b_duallag_qonly", "dual_lag", "query_only"),
        ("C", "factorial_c_lag0_halfblend", "lag0", "half_blended"),
    ):
        rec = cells[code]
        cfg = rec.get("config", {})
        tr = rec.get("train", {})
        _check(isinstance(cfg, dict), f"Cell {code} missing config dict")
        recomp_mh = _manifest_hash_dict(cfg)
        _check(rec.get("status") == "done", f"Cell {code} not done")
        _check(rec.get("manifest_hash") == recomp_mh, f"Cell {code} manifest_hash tamper/mismatch")
        _check(cfg.get("cache_hash") == cache_hash, f"Cache hash mismatch vs Cell {code}")
        _check(cfg.get("uuid") == env.get("gpu_uuid"), f"GPU UUID mismatch vs Cell {code}")
        _check(cfg.get("torch") == env.get("torch"), f"PyTorch version mismatch vs Cell {code}")
        _check(cfg.get("cuda") == env.get("cuda"), f"CUDA version mismatch vs Cell {code}")
        _check(cfg.get("baseline_ad_manifests") == expected_ad_link, f"Cell {code} baseline_ad_manifests mismatch vs admitted A/D")
        _check(
            cfg.get("suite") == "factorial_2x2"
            and cfg.get("variant") == exp_var
            and cfg.get("write_mode") == exp_w
            and cfg.get("read_mode") == exp_r
            and cfg.get("d_model") == 512
            and cfg.get("n_heads") == 8
            and cfg.get("n_layers") == 8
            and cfg.get("seq_len") == 512
            and cfg.get("total_tokens") == 100_007_936
            and cfg.get("batch_tokens") == 65_536
            and cfg.get("micro_bs") == 16
            and cfg.get("seed") == 42
            and cfg.get("lr_max") == 6e-4
            and cfg.get("pair_init") is True
            and cfg.get("compile") is True
            and cfg.get("source_hash") == "9020f137c9db9efa"
            and tr.get("d_ff") == 1472
            and tr.get("tokens_trained") == 100_007_936
            and tr.get("compiled") is True,
            f"Cell {code} failed full factorial protocol verification",
        )
        manifests[code] = recomp_mh

    prov = {
        "v3_suite3_sha256": hashlib.sha256(s3_b).hexdigest(),
        "factorial_2x2_sha256": hashlib.sha256(f2_b).hexdigest(),
        "cell_manifests": manifests,
    }
    return cells, prov


def _compute_3x2_contrasts(cells: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute all unrounded CE and PPL contrasts for the 3x2 factorial matrix."""
    def _ce(code: str) -> float:
        return float(cells[code]["val"]["val_loss"])

    def _ppl(code: str) -> float:
        return float(cells[code]["val"]["val_ppl"])

    def _diff(lhs: str, rhs: str) -> dict[str, float]:
        return {
            "delta_val_ce": _ce(lhs) - _ce(rhs),
            "delta_val_ppl": _ppl(lhs) - _ppl(rhs),
            "delta_bigram_ce": float(cells[lhs]["val"]["bigram_ind_loss"]) - float(cells[rhs]["val"]["bigram_ind_loss"]),
            "delta_copy2k_ce": float(cells[lhs]["copy_probe"]["2048"]["loss"]) - float(cells[rhs]["copy_probe"]["2048"]["loss"]),
            "delta_16k_ce": float(cells[lhs]["extrapolation"]["16384"]["loss"]) - float(cells[rhs]["extrapolation"]["16384"]["loss"]),
            "delta_16k_ppl": float(cells[lhs]["extrapolation"]["16384"]["ppl"]) - float(cells[rhs]["extrapolation"]["16384"]["ppl"]),
            "delta_wt103_ce": float(cells[lhs]["wikitext103"]["loss"]) - float(cells[rhs]["wikitext103"]["loss"]),
            "delta_wt103_ppl": float(cells[lhs]["wikitext103"]["ppl"]) - float(cells[rhs]["wikitext103"]["ppl"]),
            "delta_lambada_nll": float(cells[lhs]["lambada"]["word_nll"]) - float(cells[rhs]["lambada"]["word_nll"]),
            "delta_lambada_ppl": float(cells[lhs]["lambada"]["ppl"]) - float(cells[rhs]["lambada"]["ppl"]),
        }

    denom_2x2 = _ppl("D") - _ppl("A") if ("A" in cells and "D" in cells) else 0.0
    share_2x2 = ((_ppl("B") - _ppl("A")) / denom_2x2 * 100.0) if (abs(denom_2x2) > 1e-12 and "B" in cells) else None
    share_str = f"{share_2x2:.1f}%" if share_2x2 is not None else "undefined (zero denominator)"
    out: dict[str, Any] = {
        "cells_summary": {
            code: {
                "val_ce": _ce(code),
                "val_ppl": _ppl(code),
                "bigram_ce": float(cells[code]["val"]["bigram_ind_loss"]),
                "copy2k_ce": float(cells[code]["copy_probe"]["2048"]["loss"]),
                "ppl_16k": float(cells[code]["extrapolation"]["16384"]["ppl"]),
                "state_norm_16k": float(cells[code]["extrapolation"]["16384"]["state_norm"]),
                "wt103_ppl": float(cells[code]["wikitext103"]["ppl"]),
                "lambada_ppl": float(cells[code]["lambada"]["ppl"]),
                "lambada_acc": float(cells[code]["lambada"]["acc"]),
            }
            for code in sorted(cells.keys())
        },
        "attribution_2x2_write_share_ppl_pct": share_2x2,
        "note_2x2_attribution": (
            f"Original 2x2 write-alignment share ((B-A)/(D-A) in PPL = {share_str}) applies specifically to the "
            "2x2 All-Lag-0 vs. Dual-Lag comparison; 3x2 contrasts below separately test Dual-Lag vs. All-Lag-1."
        ),
        "contrasts": {},
    }
    c = out["contrasts"]
    if "B" in cells and "A" in cells:
        c["shifted_writes_query_only_B_minus_A"] = _diff("B", "A")
    if "D" in cells and "C" in cells:
        c["shifted_writes_half_blended_D_minus_C"] = _diff("D", "C")
    if "C" in cells and "A" in cells:
        c["readout_effect_all_lag0_C_minus_A"] = _diff("C", "A")
    if "D" in cells and "B" in cells:
        c["readout_effect_dual_lag_D_minus_B"] = _diff("D", "B")
    if all(k in cells for k in ("A", "B", "C", "D")):
        c["interaction_2x2_duallag_vs_lag0"] = {
            "ce": (_ce("D") - _ce("C")) - (_ce("B") - _ce("A")),
            "ppl": (_ppl("D") - _ppl("C")) - (_ppl("B") - _ppl("A")),
        }
    if "B" in cells and "E" in cells:
        c["aligned_writes_query_only_B_minus_E"] = _diff("B", "E")
    if "D" in cells and "F" in cells:
        c["aligned_writes_half_blended_D_minus_F"] = _diff("D", "F")
    if "E" in cells and "A" in cells:
        c["homogeneous_query_only_E_minus_A"] = _diff("E", "A")
    if "F" in cells and "C" in cells:
        c["homogeneous_half_blended_F_minus_C"] = _diff("F", "C")
    if "F" in cells and "E" in cells:
        c["readout_effect_all_lag1_F_minus_E"] = _diff("F", "E")
    if all(k in cells for k in ("B", "D", "E", "F")):
        c["interaction_duallag_vs_lag1"] = {
            "ce": (_ce("D") - _ce("F")) - (_ce("B") - _ce("E")),
            "ppl": (_ppl("D") - _ppl("F")) - (_ppl("B") - _ppl("E")),
        }
    if all(k in cells for k in ("A", "C", "E", "F")):
        c["interaction_lag1_vs_lag0"] = {
            "ce": (_ce("F") - _ce("C")) - (_ce("E") - _ce("A")),
            "ppl": (_ppl("F") - _ppl("C")) - (_ppl("E") - _ppl("A")),
        }
    return out


def run_factorial_3x2(
    variants: tuple[str, ...],
    device: torch.device,
    out_path: Path,
    run_verify: bool,
    standalone: bool = False,
) -> None:
    out_canonical = out_path.parent.resolve() / out_path.name
    forbidden_paths = [RESULTS_DIR / "v3_suite3.json", RESULTS_DIR / "factorial_2x2.json"]
    if standalone:
        forbidden_paths.append(RESULTS_DIR / "exp2_factorial_3x2.json")
    for forbidden in forbidden_paths:
        _check(
            out_canonical != forbidden.resolve() and out_canonical != (forbidden.parent.resolve() / forbidden.name),
            f"Refusing to overwrite read-only baseline input file: {out_path}",
        )
    allowed_variants = ALL_FACTORIAL_VARIANTS if standalone else EXP2_NEW_VARIANTS
    for vname in variants:
        _check(
            vname in allowed_variants,
            f"{'Standalone 3x2' if standalone else 'Exp2'} only accepts {allowed_variants} (got {vname}); pass --standalone to train A-F from scratch.",
        )
    ns = _out_namespace(out_path)
    exec_lock = RESULTS_DIR / f".exec_exp2_{ns}.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        if run_verify:
            verify_factorial_3x2(device)
        cache_hash = verify_cache_manifest(CACHE_DIR)
        env0 = _device_info(device)
        if standalone:
            cells_base: dict[str, dict[str, Any]] = {}
            base_prov: dict[str, Any] | None = None
        else:
            cells_base, base_prov = _verify_existing_abcd_provenance(cache_hash, env0)
            existing_doc = _read_json_or_empty(out_path)
            prev_prov = existing_doc.get("meta", {}).get("baseline_abcd_provenance")
            if prev_prov is not None:
                _check(prev_prov == base_prov, "Baseline A/B/C/D provenance changed since previous Exp2 write")

        train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)

        d_model, n_heads, n_layers, seq_len = 512, 8, 8, 512
        total_tokens, batch_tokens, micro_bs = 100_000_000, 65_536, 16
        _check(batch_tokens % (micro_bs * seq_len) == 0, "batch_tokens divisibility failed")
        grad_accum = batch_tokens // (micro_bs * seq_len)
        total_steps = math.ceil(total_tokens / batch_tokens)  # 1,526 -> 100,007,936 tok

        for vname in variants:
            w_mode, r_mode = ALL_FACTORIAL_SPECS[vname]
            env = _device_info(device)
            cfg: dict[str, Any] = {
                "suite": "exp2_factorial_3x2_standalone" if standalone else "exp2_factorial_3x2",
                "variant": vname,
                "write_mode": w_mode,
                "read_mode": r_mode,
                "d_model": d_model,
                "n_heads": n_heads,
                "n_layers": n_layers,
                "seq_len": seq_len,
                "total_tokens": total_steps * batch_tokens,
                "batch_tokens": batch_tokens,
                "micro_bs": micro_bs,
                "lr_max": 6e-4,
                "seed": 42,
                "pair_init": True,
                "compile": True,
                "cache_hash": cache_hash,
                "source_hash": STARTUP_HASH,
                "gpu": env.get("device_name", "cpu"),
                "uuid": env.get("gpu_uuid", ""),
                "torch": env.get("torch", ""),
                "cuda": env.get("cuda", ""),
            }
            if base_prov is not None:
                cfg["baseline_abcd_manifests"] = base_prov["cell_manifests"]
                cfg["baseline_abcd_file_sha256s"] = {
                    "v3_suite3.json": base_prov["v3_suite3_sha256"],
                    "factorial_2x2.json": base_prov["factorial_2x2_sha256"],
                }
            mhash = _manifest_hash_dict(cfg)

            rkey = f"exp2_{vname}"
            doc = _read_json_or_empty(out_path)
            prev = doc.get("runs", {}).get(vname)
            if isinstance(prev, dict) and prev.get("status") == "done":
                prev_tr = prev.get("train", {})
                if (
                    prev.get("manifest_hash") == mhash
                    and prev.get("config") == cfg
                    and prev_tr.get("compiled") is True
                    and prev_tr.get("d_ff") == 1472
                    and prev_tr.get("tokens_trained") == total_steps * batch_tokens
                ):
                    print(f"[Exp2-3x2] Skipping already-completed {vname}", flush=True)
                    continue
                raise RuntimeError(f"Incompatible Exp2 record for {vname}: {prev.get('manifest_hash')} != {mhash}")

            seed_everything(42)
            model = build_factorial_lm(vname, d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=64, pair_init_seed=42).to(device)
            total_params, non_emb_params = model.count_params()
            optimizer = make_optimizer(model, lr=6e-4, weight_decay=0.1)
            loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=42)

            ck = _load_resume_exp2(out_path, rkey, mhash, total_steps, grad_accum, micro_bs)
            start_step = int(ck["step"]) if ck is not None else 0

            compiled_ok = True
            if start_step < total_steps:
                _check(device.type == "cuda", "CUDA required for compiled Exp2 training")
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
                _check(after_ok > before_ok and after_calls > before_calls, f"torch.compile captured 0 graphs for {vname}")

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
                print(f"[Exp2-3x2 {vname}] Resumed from step {start_step}/{total_steps}", flush=True)

            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            print(
                f"[Exp2-3x2] START {vname} (write={w_mode}, read={r_mode}) | d_ff={model.d_ff} | "
                f"non_emb={non_emb_params/1e6:.3f}M | steps={start_step}->{total_steps} ({total_steps*batch_tokens/1e6:.2f}M tok) "
                f"pair_init=True compiled={compiled_ok}",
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
                    _check(math.isfinite(lv), f"Non-finite loss {vname} step {step + 1}")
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

                if done % 200 == 0 or done == total_steps:
                    tps = (steady_steps * batch_tokens) / steady_s if (steady_steps > 0 and steady_s > 0) else (done * batch_tokens) / max(1e-6, train_wall_s)
                    print(
                        f"  [{vname}] step {done:4d}/{total_steps} ({done*batch_tokens/1e6:6.2f}M tok) | "
                        f"loss={la:.4f} | lr={lr:.2e} | gn={gn:.2f} | {tps/1e3:5.1f}k tok/s",
                        flush=True,
                    )
                if done == total_steps or done % 500 == 0:
                    cpeak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
                    peak_mb = max(peak_mb, cpeak)
                    _commit_resume_exp2(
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

            _check(verify_cache_manifest(CACHE_DIR) == cache_hash, "Eval cache manifest changed during Exp2 run")
            model.eval()
            t_ev0 = time.perf_counter()
            val_res = eval_val_and_bigram(model, val_arr, seq_len=512, batch_size=16, device=device)
            copy_res = eval_copy_probe(model, val_arr, lengths=(512, 2048), n_samples=16, device=device)
            extrap_res = eval_length_extrapolation(model, val_arr, lengths=(2048, 4096, 8192, 16384), device=device, max_tokens=262_144)
            wiki_res = eval_wikitext103(model, wiki_arr, seq_len=512, batch_size=16, device=device)
            lam_res = eval_lambada(model, lambada_items, max_seq_len=512, batch_size=16, device=device)
            eval_time_s = round(time.perf_counter() - t_ev0, 2)

            doc = _read_json_or_empty(out_path)
            doc["meta"] = {
                "suite": "exp2_factorial_3x2_standalone" if standalone else "exp2_factorial_3x2",
                "source_hash": STARTUP_HASH,
                "cache_hash": cache_hash,
                **({"baseline_abcd_provenance": base_prov} if base_prov is not None else {"mode": "standalone_3x2"}),
            }
            doc.setdefault("runs", {})[vname] = {
                "status": "done",
                "manifest_hash": mhash,
                "config": cfg,
                "env": env,
                "train": {
                    "variant": vname,
                    "write_mode": w_mode,
                    "read_mode": r_mode,
                    "d_ff": model.d_ff,
                    "total_params": total_params,
                    "non_emb_params": non_emb_params,
                    "steps_run": total_steps,
                    "tokens_trained": total_steps * batch_tokens,
                    "pair_init": True,
                    "compiled": compiled_ok,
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
            }
            all_cells = dict(cells_base)
            expected_suite = "exp2_factorial_3x2_standalone" if standalone else "exp2_factorial_3x2"
            sibling_specs = (
                tuple((c, vk, *ALL_FACTORIAL_SPECS[vk]) for c, vk in ALL_FACTORIAL_CODE_TO_VARIANT)
                if standalone
                else (
                    ("E", "factorial_e_lag1_qonly", "all_lag1", "query_only"),
                    ("F", "factorial_f_lag1_halfblend", "all_lag1", "half_blended"),
                )
            )
            for code_k, vk, exp_wm, exp_rm in sibling_specs:
                rec_ef = doc["runs"].get(vk)
                if isinstance(rec_ef, dict) and rec_ef.get("status") == "done":
                    rc = rec_ef.get("config", {})
                    rt = rec_ef.get("train", {})
                    _check(isinstance(rc, dict), f"Missing config dict on Exp2 sibling {vk}")
                    recomp_ef = _manifest_hash_dict(rc)
                    base_match = True
                    if base_prov is not None:
                        base_match = (
                            rc.get("baseline_abcd_manifests") == base_prov["cell_manifests"]
                            and rc.get("baseline_abcd_file_sha256s")
                            == {
                                "v3_suite3.json": base_prov["v3_suite3_sha256"],
                                "factorial_2x2.json": base_prov["factorial_2x2_sha256"],
                            }
                        )
                    _check(
                        rec_ef.get("manifest_hash") == recomp_ef
                        and rc.get("suite") == expected_suite
                        and rc.get("variant") == vk
                        and rc.get("write_mode") == exp_wm
                        and rc.get("read_mode") == exp_rm
                        and rc.get("d_model") == d_model
                        and rc.get("n_heads") == n_heads
                        and rc.get("n_layers") == n_layers
                        and rc.get("seq_len") == seq_len
                        and rc.get("total_tokens") == total_steps * batch_tokens
                        and rc.get("batch_tokens") == batch_tokens
                        and rc.get("micro_bs") == micro_bs
                        and rc.get("lr_max") == 6e-4
                        and rc.get("seed") == 42
                        and rc.get("pair_init") is True
                        and rc.get("compile") is True
                        and rc.get("cache_hash") == cache_hash
                        and rc.get("source_hash") == STARTUP_HASH
                        and base_match
                        and rc.get("gpu") == env.get("device_name", "cpu")
                        and rc.get("uuid") == env.get("gpu_uuid")
                        and rc.get("torch") == env.get("torch", "")
                        and rc.get("cuda") == env.get("cuda", "")
                        and rt.get("d_ff") == 1472
                        and rt.get("tokens_trained") == total_steps * batch_tokens
                        and rt.get("compiled") is True,
                        f"Incompatible Exp2 sibling record {vk} in {out_path}",
                    )
                    all_cells[code_k] = rec_ef
            doc["analysis_3x2"] = _compute_3x2_contrasts(all_cells)

            stale = doc.get("resume_state", {}).pop(rkey, None)
            _atomic_write_json(out_path, doc)
            if isinstance(stale, dict) and stale.get("path"):
                stale_p = Path(stale["path"])
                if stale_p.parent.resolve() == RESUME_EXP2_DIR.resolve() and stale_p.name.startswith(f".resume_{ns}_{rkey}_"):
                    stale_p.unlink(missing_ok=True)
                    _fsync_dir(RESUME_EXP2_DIR)

            e16 = extrap_res.get("16384", {})
            print(
                f"[Exp2-3x2 DONE {vname}] Val={val_res['val_ppl']:.2f} (CE={val_res['val_loss']:.4f}) | "
                f"Bigram={_fmt_opt(val_res['bigram_ind_loss'])} | Copy2K={copy_res['2048']['loss']:.3f} | "
                f"16K={_fmt_opt(e16.get('ppl'), '.2f')} (||S||={_fmt_opt(e16.get('state_norm'), '.1f')}) | "
                f"WT103={wiki_res['ppl']:.2f} | LAM={lam_res['ppl']:.1f} ({lam_res['acc']*100:.1f}%) | {steady_tps/1e3:.1f}k tok/s",
                flush=True,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="3x2 Factorial Ablation: Write Alignment x Readout (Conditions A-F)")
    parser.add_argument("--verify", action="store_true", help="Run full 3x2 verification gate before training")
    parser.add_argument("--verify-only", action="store_true", help="Run full 3x2 verification gate only")
    parser.add_argument("--cpu", action="store_true", help="Run --verify-only on CPU")
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Regenerate all 6 cells (A-F) independently without requiring archived A-D results or matching the original GPU UUID",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=ALL_FACTORIAL_VARIANTS,
        default=None,
        help="Factorial cells to train (default: E & F in paired mode, or all 6 cells A-F with --standalone)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON path (default: results/exp2_factorial_3x2.json, or results/factorial_3x2_standalone.json with --standalone)",
    )
    parser.add_argument("--gpu", type=str, default="gpu0", choices=("gpu0", "gpu1"))
    parser.add_argument("--allow-any-gpu", action="store_true", help="Allow running on any CUDA GPU (required outside the original workstation)")
    args = parser.parse_args()

    if args.verify_only:
        if args.cpu:
            verify_factorial_3x2(torch.device("cpu"))
        else:
            dev = setup_and_verify_gpu(args.gpu, allow_any_gpu=args.allow_any_gpu)
            with _suite_and_gpu_lock(RESULTS_DIR / ".exec_exp2_verify.lock", dev):
                verify_factorial_3x2(dev)
        return

    variants = tuple(args.variants) if args.variants is not None else (ALL_FACTORIAL_VARIANTS if args.standalone else EXP2_NEW_VARIANTS)
    out_path = Path(args.out) if args.out is not None else (
        RESULTS_DIR / ("factorial_3x2_standalone.json" if args.standalone else "exp2_factorial_3x2.json")
    )
    device = setup_and_verify_gpu(args.gpu, allow_any_gpu=args.allow_any_gpu)
    run_factorial_3x2(variants, device, out_path=out_path, run_verify=bool(args.verify), standalone=bool(args.standalone))


if __name__ == "__main__":
    main()

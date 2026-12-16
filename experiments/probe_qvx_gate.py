"""Standalone 40-min Suite 3a (and optional Suite 1) probe for bank-symmetric [q, v, x] gating on GRN-v3.

Tests whether conditioning GRN-v3's erase and write gates on `[q_t, v_t, x_t]` (adding the unblurred
pre-conv residual `x_t` symmetrically across ALL heads—both Lag-1 Relay and Lag-0 Semantic) improves
LAMBADA and overall LM quality without breaking bank symmetry or modifying the WY recurrence.

Does not modify any existing model file or result JSON; writes metrics to `results/probe_qvx_gate.json`
(and optional Suite 1 weights to `results/checkpoints/suite1_grn_v3_qvx.pt`).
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
    eval_zeroshot_benchmarks,
)
from gated_relaynet_v3 import (
    GRN3State,
    GatedRelayNetV3,
    _apply_depthwise_conv4,
)
from mixers import RMSNorm, SwiGLU
from run_suite import (
    CKPT_DIR,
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
    _check,
    _device_info,
    _fsync_dir,
    _read_json_or_empty,
    _sha256_file_stream,
    _suite_and_gpu_lock,
    build_v3_lm,
)

REPO_ROOT = Path(__file__).resolve().parent
SOURCE_DEPS = (
    "gated_relaynet.py",
    "gated_relaynet_v3.py",
    "mixers.py",
    "evals.py",
    "run_suite.py",
    "data_prep.py",
    "v3_ablations.py",
    "probe_qvx_gate.py",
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


class GatedRelayNetV3QVX(GatedRelayNetV3):
    """Bank-symmetric GRN-v3 with [q_t, v_t, x_t]-conditioned erase & value-write gates.

    Preserves 100% bank symmetry (Relay and Semantic banks still differ ONLY in write-key lag
    and readout vector) and inherits the exact scalar-key WY recurrence from GatedRelayNetV3.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        chunk_size: int = 64,
        n_semantic_heads: int | None = None,
        use_conv: bool = True,
        decay_bias_range: tuple[float, float] = (-2.0, -7.5),
        erase_bias_init: float = -2.0,
        write_bias_init: float = -2.5,
        read_bias_init: float = -2.0,
        max_alpha: float | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            chunk_size=chunk_size,
            n_semantic_heads=n_semantic_heads,
            use_conv=use_conv,
            decay_bias_range=decay_bias_range,
            erase_bias_init=erase_bias_init,
            write_bias_init=write_bias_init,
            read_bias_init=read_bias_init,
            max_alpha=max_alpha,
            eps=eps,
        )
        self.erase_gate = nn.Linear(3 * d_model, 2 * n_heads, bias=True)
        nn.init.zeros_(self.erase_gate.weight)
        eb = torch.zeros(2 * n_heads, dtype=torch.float32)
        eb[:n_heads] = float(erase_bias_init)
        self.erase_gate.bias = nn.Parameter(eb)

        gate_rank = max(16, self.head_dim)
        self.write_a = nn.Linear(3 * d_model, gate_rank, bias=False)
        nn.init.normal_(self.write_a.weight, std=0.02)

    def _project_qkv_and_gates(
        self, x: Tensor, conv_hist: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        B, N, D = x.shape
        H, E = self.n_heads, self.head_dim
        H_r = self.n_relay_heads

        qkv_raw = self.qkv_proj(x)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            qkv_act, new_conv_hist = _apply_depthwise_conv4(qkv_raw.float(), conv_hist, self.qkv_conv_weight)
            q, k, v = qkv_act.view(B, N, 3, H, E).unbind(dim=2)
            k_norm = F.normalize(k, dim=-1, eps=self.eps)
            q_norm = F.normalize(q, dim=-1, eps=self.eps)

            x_fp32 = x.float()
            qvx = torch.cat([q.reshape(B, N, D), v.reshape(B, N, D), x_fp32], dim=-1)
            gl = F.linear(qvx, self.erase_gate.weight.float(), self.erase_gate.bias.float())
            beta = torch.sigmoid(gl[..., :H]) * torch.sigmoid(gl[..., H:])
            wa = F.linear(qvx, self.write_a.weight.float(), None)
            w_gate = torch.sigmoid(F.linear(wa, self.write_b.weight.float(), self.write_b.bias.float())).view(
                B, N, H, E
            )

            d_logits = F.linear(x_fp32, self.decay_proj.weight.float(), self.decay_proj.bias.float())
            alpha = torch.exp(-F.softplus(d_logits))
            if self.max_alpha is not None:
                alpha = alpha.clamp(min=1e-4, max=self.max_alpha)
            else:
                alpha = alpha.clamp(min=1e-4)

            if H_r == 0:
                read_vec = q_norm
            else:
                assert self.read_gate is not None
                r_logits = F.linear(x_fp32, self.read_gate.weight.float(), self.read_gate.bias.float())
                rho = torch.sigmoid(r_logits)
                r_relay = F.normalize(
                    (1.0 - rho[..., None]) * k_norm[:, :, :H_r, :] + rho[..., None] * q_norm[:, :, :H_r, :],
                    dim=-1,
                    eps=self.eps,
                )
                if self.n_semantic_heads == 0:
                    read_vec = r_relay
                else:
                    read_vec = torch.cat([r_relay, q_norm[:, :, H_r:, :]], dim=2)

        return k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist


class BlockQVX(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int, chunk_size: int = 64) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = GatedRelayNetV3QVX(d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size, n_semantic_heads=n_heads // 2)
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


class RelayLMQVX(nn.Module):
    """API-compatible RelayLM backbone matching RelayLMV3Variant."""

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
        self.mixer_name = "grn_v3_qvx"
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.grad_checkpointing = grad_checkpointing

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [BlockQVX(d_model, n_heads, d_ff, n_layers, chunk_size=chunk_size) for _ in range(n_layers)]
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


def _match_qvx_dff(d_model: int, n_heads: int, n_layers: int) -> int:
    with torch.device("meta"):
        ref = build_v3_lm("grn_v3", VOCAB_SIZE, d_model=d_model, n_heads=n_heads, n_layers=n_layers)
        _, ref_non_emb = ref.count_params()
        probe_base = RelayLMQVX(VOCAB_SIZE, d_model, n_heads, n_layers, d_ff=16)
        _, base_non_emb = probe_base.count_params()
    per_dff = 3 * d_model * n_layers
    exact_dff = 16 + round((ref_non_emb - base_non_emb) / per_dff)
    best_dff = max(16, int(round(exact_dff / 16.0)) * 16)
    with torch.device("meta"):
        cand = RelayLMQVX(VOCAB_SIZE, d_model, n_heads, n_layers, d_ff=best_dff)
        _, cand_non_emb = cand.count_params()
    rel = abs(cand_non_emb - ref_non_emb) / ref_non_emb
    _check(rel <= 0.01, f"QVX non-emb mismatch {rel*100:.2f}% > 1% (d_ff={best_dff})")
    return best_dff


def build_qvx_lm(
    d_model: int,
    n_heads: int,
    n_layers: int,
    chunk_size: int = 64,
    grad_checkpointing: bool = False,
    pair_init_seed: int | None = 42,
) -> RelayLMQVX:
    """Build parameter-matched GRN-v3 [q, v, x] LM with paired shared-weight initialization vs canonical grn_v3."""
    d_ff = _match_qvx_dff(d_model, n_heads, n_layers)
    if pair_init_seed is not None:
        # Construct canonical reference first under the exact seed, then pair all shared weights bit-for-bit
        seed_everything(pair_init_seed)
        ref = build_v3_lm("grn_v3", VOCAB_SIZE, d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size)
        model = RelayLMQVX(
            vocab_size=VOCAB_SIZE,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            chunk_size=chunk_size,
            grad_checkpointing=grad_checkpointing,
        )
        with torch.no_grad():
            model.tok_emb.weight.copy_(ref.tok_emb.weight)
            model.norm_f.weight.copy_(ref.norm_f.weight)
            for b_dst, b_src in zip(model.blocks, ref.blocks):
                b_dst.norm1.weight.copy_(b_src.norm1.weight)
                b_dst.norm2.weight.copy_(b_src.norm2.weight)
                # Copy shared mixer tensors bit-for-bit
                md, ms = b_dst.mixer, b_src.mixer
                md.qkv_proj.weight.copy_(ms.qkv_proj.weight)
                if md.qkv_conv_weight is not None and ms.qkv_conv_weight is not None:
                    md.qkv_conv_weight.copy_(ms.qkv_conv_weight)
                md.erase_gate.weight.zero_()
                md.erase_gate.bias.copy_(ms.erase_gate.bias)
                md.write_a.weight[:, : 2 * d_model].copy_(ms.write_a.weight)
                md.write_b.weight.copy_(ms.write_b.weight)
                md.write_b.bias.copy_(ms.write_b.bias)
                md.decay_proj.weight.copy_(ms.decay_proj.weight)
                md.decay_proj.bias.copy_(ms.decay_proj.bias)
                if md.read_gate is not None and ms.read_gate is not None:
                    md.read_gate.weight.copy_(ms.read_gate.weight)
                    md.read_gate.bias.copy_(ms.read_gate.bias)
                md.out_norm.copy_(ms.out_norm)
                md.out_gate.weight.copy_(ms.out_gate.weight)
                md.out_proj.weight.copy_(ms.out_proj.weight)
                # Copy leading paired SwiGLU gate/up/down slices (w_gate_up is [gate(d_ff); up(d_ff)])
                k_ff = min(d_ff, ref.d_ff)
                b_dst.mlp.w_gate_up.weight[:k_ff].copy_(b_src.mlp.w_gate_up.weight[:k_ff])
                b_dst.mlp.w_gate_up.weight[d_ff : d_ff + k_ff].copy_(
                    b_src.mlp.w_gate_up.weight[ref.d_ff : ref.d_ff + k_ff]
                )
                b_dst.mlp.w_down.weight[:, :k_ff].copy_(b_src.mlp.w_down.weight[:, :k_ff])
        del ref
        return model

    return RelayLMQVX(
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        chunk_size=chunk_size,
        grad_checkpointing=grad_checkpointing,
    )


def verify_qvx(device: torch.device) -> None:
    print("=== Verification Gate: GRN-v3 [q, v, x] Gate ===", flush=True)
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

        for n_sem in (0, H // 2, H):
            layer = GatedRelayNetV3QVX(D, H, n_layers=4, chunk_size=32, n_semantic_heads=n_sem).to(device)
            with torch.no_grad():
                if layer.qkv_conv_weight is not None:
                    layer.qkv_conv_weight.normal_(0.0, 0.25)
                for pn, p in layer.named_parameters():
                    if any(k in pn for k in ("erase_gate", "write_b", "decay_proj", "read_gate")) and p.ndim >= 2:
                        p.normal_(0.0, 0.05)

            n_rel = H - n_sem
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
                _check(math.isfinite(v) and v < 1e-5, f"n_sem={n_sem}: {nm}={v}")
            _check(causal_diff == 0.0, f"n_sem={n_sem}: causality violated ({causal_diff})")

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
                    f"n_sem={n_sem}: bad grad {pn}",
                )
            grad_label = "bf16_grads=OK" if use_bf16 else "fp32_grads=OK"
            print(
                f"  [PASS n_sem={n_sem}/{H}] step={step_diff:.2e} | S={s_diff:.2e} | k={k_diff:.2e} | "
                f"c={c_diff:.2e} | mc={mc_diff:.2e} | causal={causal_diff:.1e} | {grad_label}",
                flush=True,
            )

        # Verify paired init bit-exactness across all layers on Suite 3a geometry (CPU)
        seed_everything(42)
        ref3 = build_v3_lm("grn_v3", VOCAB_SIZE, d_model=512, n_heads=8, n_layers=8)
        qvx3 = build_qvx_lm(d_model=512, n_heads=8, n_layers=8, pair_init_seed=42)
        _check(torch.equal(ref3.tok_emb.weight, qvx3.tok_emb.weight), "tok_emb not paired")
        for idx, (br, bq) in enumerate(zip(ref3.blocks, qvx3.blocks)):
            _check(torch.equal(br.mixer.qkv_proj.weight, bq.mixer.qkv_proj.weight), f"block {idx} qkv_proj not paired")
            _check(torch.equal(br.mixer.out_proj.weight, bq.mixer.out_proj.weight), f"block {idx} out_proj not paired")
            _check(torch.equal(br.mixer.write_a.weight, bq.mixer.write_a.weight[:, : 2 * 512]), f"block {idx} write_a Q/V not paired")
        del ref3, qvx3

        for label, d_m, n_h, n_l in (("Suite 3a", 512, 8, 8), ("Suite 1", 768, 12, 12)):
            with torch.device("meta"):
                ref = build_v3_lm("grn_v3", VOCAB_SIZE, d_model=d_m, n_heads=n_h, n_layers=n_l)
                qvx = build_qvx_lm(d_model=d_m, n_heads=n_h, n_layers=n_l, pair_init_seed=None)
                _, rne = ref.count_params()
                _, qne = qvx.count_params()
            diff_pct = (qne - rne) / rne * 100.0
            _check(abs(diff_pct) <= 1.0, f"{label} param mismatch {diff_pct:+.2f}%")
            print(
                f"  [{label}] ref={rne/1e6:.3f}M (d_ff={ref.d_ff}) | qvx={qne/1e6:.3f}M (d_ff={qvx.d_ff}) | diff={diff_pct:+.2f}%",
                flush=True,
            )
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _train_and_eval(
    *,
    suite_key: str,
    d_model: int,
    n_heads: int,
    n_layers: int,
    seq_len: int,
    total_tokens: int,
    micro_bs: int,
    device: torch.device,
    use_compile: bool,
    save_ckpt: bool,
    run_verify: bool,
) -> None:
    out_path = RESULTS_DIR / "probe_qvx_gate.json"
    exec_lock = RESULTS_DIR / ".exec_probe_qvx_gate.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        if run_verify:
            verify_qvx(device)
        cache_hash = verify_cache_manifest(CACHE_DIR)
        train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)

        batch_tokens = 65_536
        _check(
            batch_tokens % (micro_bs * seq_len) == 0,
            f"batch_tokens={batch_tokens} not divisible by micro_bs*seq_len={micro_bs * seq_len}",
        )
        grad_accum = batch_tokens // (micro_bs * seq_len)
        total_steps = math.ceil(total_tokens / batch_tokens)
        env = _device_info(device)
        cfg = {
            "suite": suite_key,
            "model": "grn_v3_qvx",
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
            "compile": bool(use_compile),
            "cache_hash": cache_hash,
            "source_hash": STARTUP_HASH,
            "gpu": env.get("device_name", "cpu"),
            "uuid": env.get("gpu_uuid", ""),
            "torch": env.get("torch", ""),
            "cuda": env.get("cuda", ""),
        }
        mhash = hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]

        doc = _read_json_or_empty(out_path)
        prev = doc.get("runs", {}).get(suite_key)
        if isinstance(prev, dict) and prev.get("status") == "done":
            if prev.get("manifest_hash") == mhash:
                if save_ckpt:
                    ckp = Path(str(prev.get("checkpoint", "")))
                    cks = str(prev.get("checkpoint_sha256", ""))
                    _check(ckp.is_file() and _sha256_file_stream(ckp) == cks, f"Missing/corrupt QVX checkpoint: {ckp}")
                print(f"[QVX {suite_key}] Skipping already-completed run.", flush=True)
                return
            raise RuntimeError(f"Incompatible completed QVX record for {suite_key}: {prev.get('manifest_hash')} != {mhash}")

        model = build_qvx_lm(d_model, n_heads, n_layers, chunk_size=64, grad_checkpointing=False, pair_init_seed=42).to(device)
        seed_everything(42)
        total_params, non_emb_params = model.count_params()
        optimizer = make_optimizer(model, lr=6e-4, weight_decay=0.1)
        loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=42)

        compiled_ok = False
        if use_compile and device.type == "cuda":
            try:
                with torch.random.fork_rng(devices=[device]):
                    model.compile_blocks()
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    xw = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
                    yw = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        lw = F.cross_entropy(model(xw).float().reshape(-1, VOCAB_SIZE), yw.reshape(-1))
                    _check(bool(torch.isfinite(lw).item()), "Non-finite compile warmup")
                    lw.backward()
                    optimizer.zero_grad(set_to_none=True)
                    del xw, yw, lw
                    torch.cuda.synchronize(device)
                compiled_ok = True
            except Exception as e:
                print(f"[warn] QVX compile failed: {e}", flush=True)
                model.clear_compiled_blocks()
                optimizer.zero_grad(set_to_none=True)

        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        print(
            f"[QVX {suite_key}] START | d={d_model} H={n_heads} L={n_layers} d_ff={model.d_ff} | "
            f"non_emb={non_emb_params/1e6:.3f}M | steps={total_steps} ({total_steps*batch_tokens/1e6:.2f}M tok) "
            f"pair_init=True compiled={compiled_ok}",
            flush=True,
        )

        t0 = time.perf_counter()
        t_warm: float | None = None
        last_loss = float("nan")
        model.train()
        for step in range(total_steps):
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
                _check(math.isfinite(lv), f"Non-finite loss at step {step + 1}")
                (loss / grad_accum).backward()
                la += lv / grad_accum
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
            optimizer.step()
            last_loss = la
            done = step + 1
            if done == 5:
                torch.cuda.synchronize(device)
                t_warm = time.perf_counter()
            if done % 200 == 0 or done == total_steps:
                torch.cuda.synchronize(device)
                now = time.perf_counter()
                if t_warm is not None and done > 5:
                    tps = ((done - 5) * batch_tokens) / max(1e-6, now - t_warm)
                else:
                    tps = (done * batch_tokens) / max(1e-6, now - t0)
                print(
                    f"  [QVX {suite_key}] step {done:4d}/{total_steps} ({done*batch_tokens/1e6:6.2f}M tok) | "
                    f"loss={la:.4f} | lr={lr:.2e} | gn={gn:.2f} | {tps/1e3:5.1f}k tok/s",
                    flush=True,
                )

        torch.cuda.synchronize(device)
        t_end = time.perf_counter()
        train_wall_s = t_end - t0
        steady_tps = (
            ((total_steps - 5) * batch_tokens) / max(1e-6, t_end - t_warm)
            if (t_warm is not None and total_steps > 5)
            else (total_steps * batch_tokens) / max(1e-6, train_wall_s)
        )
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        del optimizer
        model.clear_compiled_blocks()
        gc.collect()
        torch.cuda.empty_cache()

        ck_file_str: str | None = None
        ck_sha: str | None = None
        if save_ckpt:
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            ck_file = CKPT_DIR / f"{suite_key}_grn_v3_qvx.pt"
            tmp_ck = ck_file.with_name(f".{ck_file.name}.tmp.{os.getpid()}")
            try:
                torch.save(
                    {
                        "manifest_hash": mhash,
                        "mixer": "grn_v3_qvx",
                        "d_model": d_model,
                        "n_heads": n_heads,
                        "n_layers": n_layers,
                        "d_ff": model.d_ff,
                        "vocab_size": VOCAB_SIZE,
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    },
                    tmp_ck,
                )
                with open(tmp_ck, "rb") as f:
                    os.fsync(f.fileno())
                os.replace(tmp_ck, ck_file)
                _fsync_dir(CKPT_DIR)
            except BaseException:
                tmp_ck.unlink(missing_ok=True)
                raise
            ck_file_str = str(ck_file)
            ck_sha = _sha256_file_stream(ck_file)

        _check(verify_cache_manifest(CACHE_DIR) == cache_hash, "Eval cache manifest changed during QVX run")
        model.eval()
        t_ev0 = time.perf_counter()
        val_res = eval_val_and_bigram(model, val_arr, seq_len=seq_len, batch_size=8 if seq_len >= 1024 else 16, device=device)
        if suite_key == "suite1":
            copy_res = eval_copy_probe(model, val_arr, lengths=(512, 1024, 2048), n_samples=16, device=device)
            extrap_res = eval_length_extrapolation(model, val_arr, lengths=(1024, 2048, 4096, 8192, 16384, 32768), device=device, max_tokens=262_144)
            wiki_res = eval_wikitext103(model, wiki_arr, seq_len=1024, batch_size=8, device=device)
            lam_res = eval_lambada(model, lambada_items, max_seq_len=1024, batch_size=16, device=device)
            zs_res = eval_zeroshot_benchmarks(model, CACHE_DIR, max_seq_len=1024, batch_size=32, device=device)
        else:
            copy_res = eval_copy_probe(model, val_arr, lengths=(512, 2048), n_samples=16, device=device)
            extrap_res = eval_length_extrapolation(model, val_arr, lengths=(2048, 4096, 8192, 16384), device=device, max_tokens=262_144)
            wiki_res = eval_wikitext103(model, wiki_arr, seq_len=512, batch_size=16, device=device)
            lam_res = eval_lambada(model, lambada_items, max_seq_len=512, batch_size=16, device=device)
            zs_res = None
        eval_time_s = round(time.perf_counter() - t_ev0, 2)

        rec: dict[str, Any] = {
            "status": "done",
            "manifest_hash": mhash,
            "config": cfg,
            "env": env,
            "train": {
                "model": "grn_v3_qvx",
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
        if zs_res is not None:
            rec["zeroshot"] = zs_res
        if ck_file_str is not None:
            rec["checkpoint"] = ck_file_str
            rec["checkpoint_sha256"] = ck_sha

        doc = _read_json_or_empty(out_path)
        doc["meta"] = {"suite": "probe_qvx_gate", "source_hash": STARTUP_HASH}
        doc.setdefault("runs", {})[suite_key] = rec
        _atomic_write_json(out_path, doc)

        last_k = "32768" if suite_key == "suite1" else "16384"
        el = extrap_res.get(last_k, {})
        print(
            f"[QVX {suite_key} DONE] Val={val_res['val_ppl']:.2f} | Bigram={_fmt_opt(val_res['bigram_ind_loss'])} | "
            f"Copy2K={copy_res['2048']['loss']:.3f} | {last_k}={_fmt_opt(el.get('ppl'), '.2f')} (||S||={_fmt_opt(el.get('state_norm'), '.1f')}) | "
            f"WT103={wiki_res['ppl']:.2f} | LAM={lam_res['ppl']:.1f} ({lam_res['acc']*100:.1f}%) | {steady_tps/1e3:.1f}k tok/s",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Bank-symmetric [q, v, x] gate probe on GRN-v3")
    parser.add_argument("--verify", action="store_true", help="Run parity, causality, grad, paired-init, and param-match gate")
    parser.add_argument("--suite3", action="store_true", help="Run 40-min Suite 3a head-to-head (d=512, H=8, L=8, 100M tok)")
    parser.add_argument("--suite1", action="store_true", help="Run Suite 1 check (d=768, H=12, L=12, 300M tok)")
    parser.add_argument("--gpu", type=str, default="gpu1", choices=("gpu1", "gpu0"))
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    if args.verify and not (args.suite3 or args.suite1):
        verify_qvx(torch.device("cpu"))
        return

    device = setup_and_verify_gpu(args.gpu)
    verify_pending = bool(args.verify)
    if args.suite3:
        _train_and_eval(
            suite_key="suite3",
            d_model=512,
            n_heads=8,
            n_layers=8,
            seq_len=512,
            total_tokens=100_000_000,
            micro_bs=16,
            device=device,
            use_compile=args.compile,
            save_ckpt=False,
            run_verify=verify_pending,
        )
        verify_pending = False
    if args.suite1:
        _train_and_eval(
            suite_key="suite1",
            d_model=768,
            n_heads=12,
            n_layers=12,
            seq_len=1024,
            total_tokens=300_000_000,
            micro_bs=4,
            device=device,
            use_compile=args.compile,
            save_ckpt=True,
            run_verify=verify_pending,
        )


if __name__ == "__main__":
    main()

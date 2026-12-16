"""Gated RelayNet v3 (GRN-v3) Surgical Ablation Suite & Minimalism Check.

Standalone module that does NOT modify core files (`gated_relaynet.py`, `gated_relaynet_v3.py`,
`mixers.py`, `evals.py`, `run_suite.py`, `data_prep.py`).

Primary question addressed immediately by `--tasks readgate`:
  Once GRN-v3 dedicates half of its heads to true Lag-0 Semantic (`k_t -> v_t`, pure `q_t`
  readout), do the Lag-1 Relay heads still benefit from the input-gated `read_gate` (`rho_t`),
  or can `read_gate` be removed completely (`rho_t = 0`, pure `k_t` readout on Relay heads and
  pure `q_t` readout on Semantic heads) for maximum architectural minimalism?

All 7 leave-one-out (LOO) arms under exact Suite 3 protocol (d=512, H=8, L=8, 100M tokens):
  1. `grn_v3`              : Canonical 50/50 Dual-Lag (4 Relay + 4 Semantic, with read_gate on Relay)
  2. `grn_v3_no_read_gate` : Minimalist Dual-Lag (4R + 4S, NO read_gate: Relay=k_t, Semantic=q_t)
  3. `grn_v3_all_relay`    : Pure Lag-1 (8R + 0S, equivalent to GRN-v2a; isolates Dual-Lag)
  4. `grn_v3_all_semantic` : Pure Lag-0 (0R + 8S, pure q_t; isolates Lag-1 Relay)
  5. `grn_v3_coupled_ew`   : Coupled scalar erase/write (w_t = beta_t, param-matched d_ff)
  6. `grn_v3_uniform_decay`: Single geometric-mean uniform decay bias (isolates multi-timescale)
  7. `grn_v3_no_conv4`     : Post-QKV conv4 disabled (use_conv=False; isolates conv4)

Also supports exact Suite 4 (5x Chinchilla, 350.49M tok, 14x382 steps) and Suite 5 (3-seed,
50M tok x 3) matching `run_suite.py` 100% for any chosen variant.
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
from typing import Any, Callable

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
from gated_relaynet_v3 import (
    GRN3State,
    GatedRelayNetV3,
    _apply_depthwise_conv4,
)
from mixers import DEFAULT_GRN_DFF, RMSNorm, SwiGLU, build_mixer
from run_suite import (
    RESULTS_DIR,
    VOCAB_SIZE,
    TokenBatchIterator,
    _fmt_opt,
    get_cosine_lr,
    gpu_info_dict,
    load_cached_tokens,
    make_optimizer,
    seed_everything,
    setup_and_verify_gpu,
)

REPO_ROOT = Path(__file__).resolve().parent
RESUME_DIR = RESULTS_DIR / "resume_v3_abl"

SOURCE_DEPS = (
    "gated_relaynet.py",
    "gated_relaynet_v3.py",
    "mixers.py",
    "evals.py",
    "run_suite.py",
    "data_prep.py",
    "v3_ablations.py",
)

READGATE_ARMS = ("grn_v3", "grn_v3_no_read_gate")
V3_LOO_ARMS = (
    "grn_v3",
    "grn_v3_no_read_gate",
    "grn_v3_all_relay",
    "grn_v3_all_semantic",
    "grn_v3_coupled_ew",
    "grn_v3_uniform_decay",
    "grn_v3_no_conv4",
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


# Capture exact hash of source code at module load time so mid-run edits cannot drift manifests
STARTUP_SOURCE_HASH: str = compute_source_hash()


def _linspace_vals(n: int, lo: float, hi: float) -> list[float]:
    if n <= 0:
        return []
    if n == 1:
        return [0.5 * (lo + hi)]
    step = (hi - lo) / (n - 1)
    return [lo + i * step for i in range(n)]


def compute_matched_uniform_decay_bias(
    n_heads: int, decay_bias_range: tuple[float, float] = (-2.0, -7.5)
) -> float:
    """Uniform decay bias whose softplus equals the mean softplus of canonical dual-lag banks (meta-safe)."""
    lo, hi = float(decay_bias_range[0]), float(decay_bias_range[1])
    n_sem = n_heads // 2
    n_rel = n_heads - n_sem
    vals = _linspace_vals(n_rel, lo, hi) + _linspace_vals(n_sem, lo, hi)
    mean_sp = sum((x if x > 0.0 else 0.0) + math.log1p(math.exp(-abs(x))) for x in vals) / len(vals)
    return float(math.log(math.expm1(mean_sp)))


def _device_info(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"device": "cpu", "torch": torch.__version__, "cuda": torch.version.cuda}
    idx = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    info = gpu_info_dict(device)
    info.update(
        {
            "device_index": idx,
            "device_name": props.name,
            "gpu_uuid": str(getattr(props, "uuid", "")),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
    )
    return info


def _require_device_for_gpu_arg(gpu_arg: str, allow_any_gpu: bool) -> torch.device:
    if allow_any_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for GPU ablation runs.")
        return setup_and_verify_gpu(gpu_arg, allow_any_gpu=True)
    return setup_and_verify_gpu(gpu_arg, allow_any_gpu=False)


# =============================================================================
# GRN-v3 Ablation Mixer & Backbone
# =============================================================================

class GatedRelayNetV3Ablation(GatedRelayNetV3):
    """Confound-free LOO ablation subclass of GatedRelayNetV3 (zero edits to canonical module)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        chunk_size: int = 64,
        n_semantic_heads: int | None = None,
        use_conv: bool = True,
        use_read_gate: bool = True,
        coupled_ew: bool = False,
        decay_bias_range: tuple[float, float] = (-2.0, -7.5),
        erase_bias_init: float = -2.0,
        write_bias_init: float = -2.5,
        read_bias_init: float = -2.0,
        max_alpha: float | None = None,
        eps: float = 1e-6,
    ) -> None:
        if not isinstance(use_read_gate, bool):
            raise ValueError(f"use_read_gate must be bool, got {use_read_gate!r}.")
        if not isinstance(coupled_ew, bool):
            raise ValueError(f"coupled_ew must be bool, got {coupled_ew!r}.")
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
        self.use_read_gate = use_read_gate
        self.coupled_ew = coupled_ew
        if not use_read_gate:
            self.read_gate = None
        if coupled_ew:
            self.write_a = None  # type: ignore[assignment]
            self.write_b = None  # type: ignore[assignment]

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

            qv = torch.cat([q.reshape(B, N, D), v.reshape(B, N, D)], dim=-1)
            gl = F.linear(qv, self.erase_gate.weight.float(), self.erase_gate.bias.float())
            beta = torch.sigmoid(gl[..., :H]) * torch.sigmoid(gl[..., H:])  # (B, N, H)

            if self.coupled_ew:
                w_gate = beta[..., None].expand(B, N, H, E)
            else:
                assert self.write_a is not None and self.write_b is not None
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

            if H_r == 0:
                read_vec = q_norm
            elif not self.use_read_gate:
                if self.n_semantic_heads == 0:
                    read_vec = k_norm
                else:
                    read_vec = torch.cat([k_norm[:, :, :H_r, :], q_norm[:, :, H_r:, :]], dim=2)
            else:
                assert self.read_gate is not None
                r_logits = F.linear(x_fp32, self.read_gate.weight.float(), self.read_gate.bias.float())
                rho = torch.sigmoid(r_logits)  # (B, N, H_r)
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


def build_v3_variant_mixer(
    variant_name: str,
    d_model: int,
    n_heads: int,
    n_layers: int,
    chunk_size: int = 64,
) -> GatedRelayNetV3:
    if variant_name == "grn_v3":
        return GatedRelayNetV3(d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size, n_semantic_heads=n_heads // 2)
    if variant_name == "grn_v3_no_read_gate":
        return GatedRelayNetV3Ablation(
            d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size, n_semantic_heads=n_heads // 2, use_read_gate=False
        )
    if variant_name == "grn_v3_all_relay":
        return GatedRelayNetV3(d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size, n_semantic_heads=0)
    if variant_name == "grn_v3_all_semantic":
        return GatedRelayNetV3(d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size, n_semantic_heads=n_heads)
    if variant_name == "grn_v3_coupled_ew":
        return GatedRelayNetV3Ablation(
            d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size, n_semantic_heads=n_heads // 2, coupled_ew=True
        )
    if variant_name == "grn_v3_uniform_decay":
        ub = compute_matched_uniform_decay_bias(n_heads)
        return GatedRelayNetV3(
            d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size, n_semantic_heads=n_heads // 2, decay_bias_range=(ub, ub)
        )
    if variant_name == "grn_v3_no_conv4":
        return GatedRelayNetV3(
            d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size, n_semantic_heads=n_heads // 2, use_conv=False
        )
    raise ValueError(f"Unknown GRN-v3 variant: {variant_name!r}")


class BlockV3Variant(nn.Module):
    def __init__(self, variant_name: str, d_model: int, n_heads: int, d_ff: int, n_layers: int, chunk_size: int = 64) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = build_v3_variant_mixer(variant_name, d_model, n_heads, n_layers=n_layers, chunk_size=chunk_size)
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


class RelayLMV3Variant(nn.Module):
    """API-compatible RelayLM backbone matching mixers.RelayLM."""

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
            [BlockV3Variant(variant_name, d_model, n_heads, d_ff, n_layers, chunk_size=chunk_size) for _ in range(n_layers)]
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
        out = self.forward_hidden(input_ids, states=states, detach_state=detach_state, return_states=return_states)
        if return_states:
            h, new_states = out
            return self.lm_head(h), new_states
        return self.lm_head(out)

    def step(self, token_id: Tensor, states: list[GRN3State] | None = None) -> tuple[Tensor, list[GRN3State]]:
        x = self.tok_emb(token_id)
        if states is None:
            states = self.init_states(x.shape[0], device=x.device)
        new_states: list[GRN3State] = []
        for idx, blk in enumerate(self.blocks):
            x, nst = blk.step(x, state=states[idx])
            new_states.append(nst)
        return self.lm_head(self.norm_f(x)), new_states


def match_v3_variant_dff(
    variant_name: str,
    d_model: int,
    n_heads: int,
    n_layers: int,
    chunk_size: int = 64,
    base_grn_dff: int | None = None,
) -> tuple[int, int, int]:
    """Match non-embedding params to canonical GRN-v1 baseline identically to mixers.compute_matched_dff."""
    if base_grn_dff is None:
        base_grn_dff = DEFAULT_GRN_DFF.get(
            (d_model, n_heads, n_layers),
            max(64, int(round((8.0 * d_model / 3.0) / 32.0) * 32)),
        )
    with torch.device("meta"):
        ref_mixer = build_mixer("grn", d_model, n_heads, n_layers, chunk_size=chunk_size)
        v_mixer = build_v3_variant_mixer(variant_name, d_model, n_heads, n_layers, chunk_size=chunk_size)
    ref_m = sum(p.numel() for p in ref_mixer.parameters())
    cand_m = sum(p.numel() for p in v_mixer.parameters())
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
    _check(rel_err <= 0.01, f"{variant_name}: non-emb mismatch {rel_err*100:.2f}% > 1% ({actual_non_emb} vs {ref_non_emb})")
    return d_ff, actual_non_emb, ref_non_emb


def pair_init_from_v3_canonical(model: RelayLMV3Variant, seed: int) -> None:
    """Copy all shape-matching shared weights from canonical `grn_v3` under isolated CPU RNG `seed`.

    Only `grn_v3_uniform_decay` preserves its deliberate uniform `decay_proj.bias`. All other arms
    (including `grn_v3_all_relay` and `grn_v3_all_semantic`) inherit canonical `grn_v3`'s exact
    per-head decay biases so lag-allocation ablations have zero decay-initialization confound.
    """
    if model.mixer_name == "grn_v3":
        return
    chunk_size = model.blocks[0].mixer.chunk_size
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        dff_c, _, _ = match_v3_variant_dff("grn_v3", model.d_model, model.n_heads, model.n_layers, chunk_size=chunk_size)
        canon = RelayLMV3Variant(
            "grn_v3",
            vocab_size=model.vocab_size,
            d_model=model.d_model,
            n_heads=model.n_heads,
            n_layers=model.n_layers,
            d_ff=dff_c,
            chunk_size=chunk_size,
            grad_checkpointing=False,
        )
    canon_sd = canon.state_dict()
    preserve_suffixes: tuple[str, ...] = ("decay_proj.bias",) if model.mixer_name == "grn_v3_uniform_decay" else ()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if preserve_suffixes and name.endswith(preserve_suffixes):
                continue
            if name in canon_sd and canon_sd[name].shape == param.shape:
                param.copy_(canon_sd[name].to(dtype=param.dtype, device=param.device))
    del canon, canon_sd


def build_v3_lm(
    variant_name: str,
    vocab_size: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    chunk_size: int = 64,
    grad_checkpointing: bool = False,
    pair_seed: int | None = None,
) -> RelayLMV3Variant:
    d_ff, _, _ = match_v3_variant_dff(variant_name, d_model, n_heads, n_layers, chunk_size=chunk_size)
    if pair_seed is not None and variant_name == "grn_v3":
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(pair_seed)
            return RelayLMV3Variant(
                variant_name=variant_name,
                vocab_size=vocab_size,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff=d_ff,
                chunk_size=chunk_size,
                grad_checkpointing=grad_checkpointing,
            )
    model = RelayLMV3Variant(
        variant_name=variant_name,
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        chunk_size=chunk_size,
        grad_checkpointing=grad_checkpointing,
    )
    if pair_seed is not None:
        pair_init_from_v3_canonical(model, pair_seed)
    return model


# =============================================================================
# Exclusive Locking, Atomic JSON & Generational Crash-Consistent Resume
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
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def _suite_and_gpu_lock(suite_lock: Path, device: torch.device):
    """Acquire both per-suite lock and physical-GPU exclusive lock in deterministic order."""
    env = _device_info(device)
    gpu_tag = env.get("gpu_uuid") or env.get("device_name") or "cpu"
    safe_gpu = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(gpu_tag))
    gpu_lock = RESULTS_DIR / f".gpu_exec_{safe_gpu}.lock"
    with _file_lock(gpu_lock):
        with _file_lock(suite_lock):
            yield


def _commit_generational_resume(
    out_path: Path,
    resume_dir: Path,
    resume_key: str,
    step: int,
    manifest_hash: str,
    payload: dict[str, Any],
) -> None:
    """Write a unique generational checkpoint, fsync file+dir, atomically commit pointer in JSON, then GC older gen."""
    resume_dir.mkdir(parents=True, exist_ok=True)
    doc = _read_json_or_empty(out_path)
    rmap = doc.setdefault("resume_state", {})
    prev_entry = rmap.get(resume_key)
    prev_path = Path(prev_entry["path"]) if isinstance(prev_entry, dict) and prev_entry.get("path") else None
    gen = (int(prev_entry.get("gen", 0)) if isinstance(prev_entry, dict) else 0) + 1

    safe_key = resume_key.replace("/", "_")
    ckpt_path = resume_dir / f".resume_{safe_key}_step{step:06d}_g{gen:04d}.pt"
    tmp_path = resume_dir / f".resume_{safe_key}_step{step:06d}_g{gen:04d}.pt.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    with open(tmp_path, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp_path, ckpt_path)
    _fsync_dir(resume_dir)
    digest = _sha256_file_stream(ckpt_path)

    rmap[resume_key] = {
        "path": str(ckpt_path.resolve()),
        "sha256": digest,
        "step": int(step),
        "gen": gen,
        "manifest_hash": manifest_hash,
    }
    _atomic_write_json(out_path, doc)

    if prev_path is not None and prev_path.resolve() != ckpt_path.resolve() and prev_path.exists():
        prev_path.unlink(missing_ok=True)
        _fsync_dir(prev_path.parent)


def _publish_completed_and_clear_resume(
    out_path: Path,
    meta: dict[str, Any],
    run_key: str,
    run_record: dict[str, Any],
    resume_key: str,
) -> None:
    """Atomically publish completed run record AND remove its resume pointer in one JSON replace, then unlink file."""
    doc = _read_json_or_empty(out_path)
    doc["meta"] = meta
    doc.setdefault("runs", {})[run_key] = run_record
    rmap = doc.get("resume_state")
    stale_entry = rmap.pop(resume_key, None) if isinstance(rmap, dict) else None
    _atomic_write_json(out_path, doc)
    if isinstance(stale_entry, dict) and stale_entry.get("path"):
        p = Path(stale_entry["path"])
        if p.exists():
            p.unlink(missing_ok=True)
            _fsync_dir(p.parent)


def _cleanup_orphan_resume_on_skip(out_path: Path, resume_key: str) -> None:
    doc = _read_json_or_empty(out_path)
    rmap = doc.get("resume_state")
    entry = rmap.pop(resume_key, None) if isinstance(rmap, dict) else None
    if entry is not None:
        _atomic_write_json(out_path, doc)
        if isinstance(entry, dict) and entry.get("path"):
            p = Path(entry["path"])
            if p.exists():
                p.unlink(missing_ok=True)
                _fsync_dir(p.parent)


def _load_committed_resume(
    out_path: Path,
    resume_key: str,
    expected_mhash: str,
    total_steps: int,
    grad_accum: int,
    micro_bs: int,
    ckpt_every_steps: int | None,
) -> dict[str, Any] | None:
    doc = _read_json_or_empty(out_path)
    rmap = doc.get("resume_state", {})
    entry = rmap.get(resume_key) if isinstance(rmap, dict) else None
    if not isinstance(entry, dict):
        return None
    if entry.get("manifest_hash") != expected_mhash:
        raise RuntimeError(
            f"Incompatible resume checkpoint for {resume_key}: stored manifest={entry.get('manifest_hash')} "
            f"!= current manifest={expected_mhash}. Delete resume_state[{resume_key!r}] intentionally to restart."
        )
    ckpt_path = Path(entry["path"])
    expected_sha = str(entry.get("sha256", ""))
    _check(len(expected_sha) == 64 and all(c in "0123456789abcdef" for c in expected_sha), f"Invalid sha256 for {resume_key}")
    _check(ckpt_path.exists(), f"Committed resume checkpoint missing: {ckpt_path}")
    actual_sha = _sha256_file_stream(ckpt_path)
    _check(actual_sha == expected_sha, f"Resume checkpoint SHA-256 mismatch for {ckpt_path}")

    obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    _check(isinstance(obj, dict), f"Malformed resume object in {ckpt_path}")
    _check(obj.get("manifest_hash") == expected_mhash, f"Checkpoint manifest_hash mismatch in {ckpt_path}")

    step = int(obj["step"])
    _check(0 < step <= total_steps and step == int(entry["step"]), f"Invalid resume step {step} (expected in 1..{total_steps})")
    exp_cursor = step * grad_accum * micro_bs
    _check(int(obj["cursor"]) == exp_cursor, f"Resume cursor {obj['cursor']} != expected {exp_cursor}")

    opt_state = obj.get("optimizer", {}).get("state", {})
    _check(isinstance(opt_state, dict) and len(opt_state) > 0, "Resume optimizer state is empty")
    ftl = float(obj.get("final_train_loss", float("nan")))
    _check(math.isfinite(ftl), f"Resume final_train_loss is non-finite: {ftl}")

    traj = obj.get("trajectory", [])
    _check(isinstance(traj, list), "Resume trajectory must be a list")
    if ckpt_every_steps is not None and ckpt_every_steps > 0:
        exp_steps = list(range(ckpt_every_steps, step + 1, ckpt_every_steps))
        if step == total_steps and (not exp_steps or exp_steps[-1] != step):
            exp_steps.append(step)
        _check(len(traj) == len(exp_steps), f"Resume trajectory length {len(traj)} != expected {len(exp_steps)} for step {step}")
        for idx, (pt, exp_s) in enumerate(zip(traj, exp_steps)):
            _check(int(pt["step"]) == exp_s, f"Resume trajectory step mismatch at index {idx}: {pt['step']} != {exp_s}")
    return obj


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


def _run_manifest(cfg: dict[str, Any], cache_hash: str, device: torch.device) -> tuple[str, dict[str, Any]]:
    payload = {
        "cfg": cfg,
        "source_hash": STARTUP_SOURCE_HASH,
        "cache_hash": cache_hash,
        "env": _device_info(device),
    }
    mhash = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]
    return mhash, payload


def _check_completed_or_incompatible(out_path: Path, key: str, expected_mhash: str) -> bool:
    doc = _read_json_or_empty(out_path)
    prev = doc.get("runs", {}).get(key)
    if not isinstance(prev, dict) or prev.get("status") != "done":
        return False
    if prev.get("manifest_hash") == expected_mhash:
        return True
    raise RuntimeError(
        f"Incompatible completed result detected for {key} in {out_path}: "
        f"stored manifest={prev.get('manifest_hash')} != current manifest={expected_mhash}."
    )


# =============================================================================
# Core LM Training Loop (Matches run_suite.py 100%)
# =============================================================================

def train_v3_variant_run(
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
    out_path: Path,
    resume_key: str,
    resume_dir: Path = RESUME_DIR,
    grad_checkpointing: bool = False,
    use_compile: bool = True,
    pair_init: bool = True,
    resume_save_every: int = 500,
    log_every: int = 200,
    tag: str = "Suite3-V3",
    checkpoint_callback: Callable[[RelayLMV3Variant, int, int], dict[str, Any]] | None = None,
    checkpoint_every_steps: int | None = None,
    max_steps_override: int | None = None,
) -> tuple[RelayLMV3Variant, dict[str, Any]]:
    _check(batch_tokens % (micro_bs * seq_len) == 0, f"batch_tokens={batch_tokens} not divisible by micro_bs*seq_len")
    grad_accum = batch_tokens // (micro_bs * seq_len)
    total_steps = math.ceil(total_tokens / batch_tokens)
    actual_steps = total_steps if max_steps_override is None else min(total_steps, max_steps_override)

    seed_everything(seed)
    model = build_v3_lm(
        variant_name=variant_name,
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        chunk_size=64,
        grad_checkpointing=grad_checkpointing,
        pair_seed=seed if pair_init else None,
    ).to(device)
    total_params, non_emb_params = model.count_params()

    optimizer = make_optimizer(model, lr=lr_max, weight_decay=0.1)
    loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=seed)

    start_step = 0
    elapsed_prev = 0.0
    steady_steps_prev = 0
    steady_s_prev = 0.0
    peak_vram_prev_mb = 0.0
    final_train_loss = float("nan")
    trajectory: list[dict[str, Any]] = []
    ckpt_compiled: bool | None = None

    ck = _load_committed_resume(
        out_path=out_path,
        resume_key=resume_key,
        expected_mhash=manifest_hash,
        total_steps=total_steps,
        grad_accum=grad_accum,
        micro_bs=micro_bs,
        ckpt_every_steps=checkpoint_every_steps,
    )
    if ck is not None:
        start_step = int(ck["step"])
        ckpt_compiled = bool(ck["compiled"]) if "compiled" in ck else None

    # Only compile when training steps remain (post-training recovery only runs eager final eval!)
    compiled_ok = False
    if start_step < actual_steps and use_compile and device.type == "cuda":
        fork_devs = [device]
        try:
            with torch.random.fork_rng(devices=fork_devs):
                model.compile_blocks()
                model.train()
                optimizer.zero_grad(set_to_none=True)
                x_w = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
                y_w = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits_w = model(x_w)
                    loss_w = F.cross_entropy(logits_w.float().reshape(-1, VOCAB_SIZE), y_w.reshape(-1))
                _check(bool(torch.isfinite(loss_w).item()), f"Non-finite compile warmup loss: {loss_w}")
                loss_w.backward()
                optimizer.zero_grad(set_to_none=True)
                del x_w, y_w, logits_w, loss_w
                torch.cuda.synchronize(device)
            compiled_ok = True
        except Exception as e:
            print(f"[warn] torch.compile failed for {variant_name}, rolling back to eager: {e}", flush=True)
            model.clear_compiled_blocks()
            optimizer.zero_grad(set_to_none=True)
            compiled_ok = False
    elif start_step >= actual_steps and ckpt_compiled is not None:
        compiled_ok = ckpt_compiled

    if ck is not None:
        if start_step < actual_steps and ckpt_compiled is not None:
            _check(ckpt_compiled == compiled_ok, f"Resume compile mismatch: ckpt={ckpt_compiled} vs now={compiled_ok}")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        loader.cursor = int(ck["cursor"])
        elapsed_prev = float(ck.get("elapsed_s", 0.0))
        steady_steps_prev = int(ck.get("steady_steps", 0))
        steady_s_prev = float(ck.get("steady_s", 0.0))
        peak_vram_prev_mb = float(ck.get("peak_vram_mb", 0.0))
        final_train_loss = float(ck["final_train_loss"])
        trajectory = list(ck.get("trajectory", []))
        _restore_rng(ck["rng"], device)
        del ck
        gc.collect()
        print(f"[{tag} {variant_name}] Resumed from committed step {start_step}/{actual_steps}", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    print(
        f"[{tag}] START {variant_name} | d={d_model} H={n_heads} L={n_layers} d_ff={model.d_ff} | "
        f"non_emb={non_emb_params/1e6:.3f}M total={total_params/1e6:.2f}M | "
        f"steps={start_step}->{actual_steps} ({actual_steps*batch_tokens/1e6:.2f}M tok) "
        f"micro_bs={micro_bs} accum={grad_accum} ckpt={grad_checkpointing} compile={compiled_ok} seed={seed}",
        flush=True,
    )

    t_start = time.perf_counter()
    warm_step = start_step + 5
    t_warm: float | None = None

    def _current_peak_vram_mb() -> float:
        cur = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
        return max(peak_vram_prev_mb, cur)

    def _current_steady(now: float, done_steps: int) -> tuple[int, float]:
        seg_steps = max(0, done_steps - warm_step) if t_warm is not None else 0
        seg_s = max(0.0, now - t_warm) if t_warm is not None else 0.0
        return steady_steps_prev + seg_steps, steady_s_prev + seg_s

    def _persist_step(done_steps: int) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        now = time.perf_counter()
        st_steps, st_s = _current_steady(now, done_steps)
        _commit_generational_resume(
            out_path=out_path,
            resume_dir=resume_dir,
            resume_key=resume_key,
            step=done_steps,
            manifest_hash=manifest_hash,
            payload={
                "manifest_hash": manifest_hash,
                "compiled": compiled_ok,
                "step": done_steps,
                "cursor": loader.cursor,
                "elapsed_s": elapsed_prev + (now - t_start),
                "steady_steps": st_steps,
                "steady_s": st_s,
                "peak_vram_mb": _current_peak_vram_mb(),
                "final_train_loss": final_train_loss,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "rng": _capture_rng(device),
                "trajectory": trajectory,
            },
        )

    model.train()
    for step in range(start_step, actual_steps):
        lr = get_cosine_lr(step, total_steps, lr_max)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum):
            inp, tgt = loader.next_batch(micro_bs)
            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(inp)
                loss = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1))
            loss_val = float(loss.item())
            _check(math.isfinite(loss_val), f"Non-finite loss at step {step + 1}: {loss_val}")
            (loss / grad_accum).backward()
            loss_accum += loss_val / grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
        _check(math.isfinite(gnorm), f"Non-finite grad norm at step {step + 1}: {gnorm}")
        optimizer.step()
        final_train_loss = loss_accum

        done_steps = step + 1
        done_tok = done_steps * batch_tokens
        if done_steps == warm_step:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_warm = time.perf_counter()

        if done_steps % log_every == 0 or done_steps == actual_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = time.perf_counter()
            st_steps, st_s = _current_steady(now, done_steps)
            if st_steps > 0 and st_s > 0.0:
                tok_s = (st_steps * batch_tokens) / st_s
            else:
                tok_s = (max(1, done_steps - start_step) * batch_tokens) / max(1e-6, now - t_start)
            print(
                f"  [{tag} {variant_name}] step {done_steps:4d}/{actual_steps} ({done_tok/1e6:6.2f}M tok) | "
                f"loss={loss_accum:.4f} | lr={lr:.2e} | gnorm={gnorm:.2f} | {tok_s/1e3:5.1f}k tok/s",
                flush=True,
            )

        if (
            checkpoint_callback is not None
            and checkpoint_every_steps is not None
            and (done_steps % checkpoint_every_steps == 0 or done_steps == actual_steps)
        ):
            model.eval()
            pt = checkpoint_callback(model, done_steps, done_tok)
            trajectory.append(pt)
            model.train()

        should_save = (done_steps == actual_steps) or (resume_save_every > 0 and done_steps % resume_save_every == 0)
        if should_save:
            _persist_step(done_steps)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_end = time.perf_counter()
    wall_time = elapsed_prev + (t_end - t_start)
    exact_tokens = actual_steps * batch_tokens
    st_steps, st_s = _current_steady(t_end, actual_steps)
    if st_steps > 0 and st_s > 0.0:
        steady_tok_s = (st_steps * batch_tokens) / st_s
    else:
        steady_tok_s = exact_tokens / max(1e-6, wall_time)
    peak_vram_mb = _current_peak_vram_mb()
    _check(math.isfinite(final_train_loss), f"final_train_loss non-finite at completion: {final_train_loss}")

    stats: dict[str, Any] = {
        "mixer": variant_name,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "d_ff": model.d_ff,
        "seq_len": seq_len,
        "total_params": total_params,
        "non_emb_params": non_emb_params,
        "batch_tokens": batch_tokens,
        "micro_bs": micro_bs,
        "grad_accum": grad_accum,
        "grad_checkpointing": grad_checkpointing,
        "compiled": compiled_ok,
        "pair_init": pair_init,
        "lr_max": lr_max,
        "seed": seed,
        "steps_run": actual_steps,
        "planned_steps": total_steps,
        "tokens_trained": exact_tokens,
        "final_train_loss": round(final_train_loss, 5),
        "wall_time_s": round(wall_time, 2),
        "avg_tok_s": round(exact_tokens / max(1e-6, wall_time), 1),
        "steady_tok_s": round(steady_tok_s, 1),
        "peak_vram_mb": peak_vram_mb,
    }
    if trajectory:
        stats["trajectory"] = trajectory

    del optimizer
    model.clear_compiled_blocks()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, stats


# =============================================================================
# Summary Formatting Helpers (Exact evals.py Schema)
# =============================================================================

def _format_suite3_summary(
    variant: str,
    val_res: dict[str, Any],
    copy_res: dict[str, Any],
    extrap_res: dict[str, Any],
    wiki_res: dict[str, Any],
    lambada_res: dict[str, Any],
    train_stats: dict[str, Any],
) -> str:
    s16 = extrap_res.get("16384", {})
    return (
        f"[Suite 3a-V3 DONE {variant}] val_ppl={val_res['val_ppl']:.2f} | "
        f"bigram={_fmt_opt(val_res.get('bigram_ind_loss'))} | "
        f"copy2k={copy_res['2048']['loss']:.3f} | "
        f"ppl16k={_fmt_opt(s16.get('ppl'), fmt='.2f')} (||S||={_fmt_opt(s16.get('state_norm'), fmt='.1f')}) | "
        f"wt103={wiki_res['ppl']:.2f} | "
        f"lambada={lambada_res['ppl']:.1f} ({lambada_res['acc']*100:.1f}%) | "
        f"{train_stats['steady_tok_s']/1e3:.1f}k tok/s"
    )


# =============================================================================
# Suites: Read-Gate Minimalism / Suite 3 Full / Suite 4 / Suite 5
# =============================================================================

def run_suite3_v3(arms: tuple[str, ...], device: torch.device, cache_hash: str, use_compile: bool) -> None:
    out_path = RESULTS_DIR / "v3_suite3.json"
    exec_lock = RESULTS_DIR / ".exec_v3_suite3.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
        for variant in arms:
            cfg = {
                "suite": "3a_v3",
                "variant": variant,
                "d_model": 512,
                "n_heads": 8,
                "n_layers": 8,
                "seq_len": 512,
                "total_tokens": 100_000_000,
                "batch_tokens": 65_536,
                "micro_bs": 16,
                "grad_checkpointing": False,
                "lr_max": 6e-4,
                "seed": 42,
                "pair_init": True,
                "compile": use_compile,
            }
            resume_key = f"suite3_{variant}"
            mhash, manifest = _run_manifest(cfg, cache_hash, device)
            if _check_completed_or_incompatible(out_path, variant, mhash):
                _cleanup_orphan_resume_on_skip(out_path, resume_key)
                print(f"[Suite 3a-V3] Skipping already-completed {variant} (manifest={mhash})", flush=True)
                continue

            model, train_stats = train_v3_variant_run(
                variant_name=variant,
                d_model=512,
                n_heads=8,
                n_layers=8,
                seq_len=512,
                total_tokens=100_000_000,
                batch_tokens=65_536,
                micro_bs=16,
                lr_max=6e-4,
                seed=42,
                train_mm=train_mm,
                device=device,
                manifest_hash=mhash,
                out_path=out_path,
                resume_key=resume_key,
                grad_checkpointing=False,
                use_compile=use_compile,
                pair_init=True,
                resume_save_every=500,
                log_every=200,
                tag="Suite3-V3",
            )

            model.eval()
            val_res = eval_val_and_bigram(model, val_arr, seq_len=512, batch_size=16, device=device)
            copy_res = eval_copy_probe(model, val_arr, lengths=(512, 2048), n_samples=16, device=device)
            extrap_res = eval_length_extrapolation(model, val_arr, lengths=(2048, 4096, 8192, 16384), device=device, max_tokens=262_144)
            wiki_res = eval_wikitext103(model, wiki_arr, seq_len=512, batch_size=16, device=device)
            lambada_res = eval_lambada(model, lambada_items, max_seq_len=512, batch_size=16, device=device)

            _publish_completed_and_clear_resume(
                out_path=out_path,
                meta={"suite": "3a_v3", "env": _device_info(device), "cache_hash": cache_hash},
                run_key=variant,
                run_record={
                    "status": "done",
                    "manifest_hash": mhash,
                    "manifest": manifest,
                    "train": train_stats,
                    "val": val_res,
                    "copy_probe": copy_res,
                    "extrapolation": extrap_res,
                    "wikitext103": wiki_res,
                    "lambada": lambada_res,
                },
                resume_key=resume_key,
            )

            print(_format_suite3_summary(variant, val_res, copy_res, extrap_res, wiki_res, lambada_res, train_stats), flush=True)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


def run_suite4_v3(variant: str, device: torch.device, cache_hash: str, use_compile: bool) -> None:
    out_path = RESULTS_DIR / "v3_suite4.json"
    exec_lock = RESULTS_DIR / ".exec_v3_suite4.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
        batch_tokens = 65_536
        seq_len = 512
        steps_per_ckpt = 382  # Exact run_suite.py Suite 4: 382 * 14 = 5,348 steps = 350,486,528 tokens
        total_tokens = steps_per_ckpt * 14 * batch_tokens

        cfg = {
            "suite": "4_v3",
            "variant": variant,
            "d_model": 256,
            "n_heads": 4,
            "n_layers": 4,
            "seq_len": seq_len,
            "total_tokens": total_tokens,
            "steps_per_ckpt": steps_per_ckpt,
            "batch_tokens": batch_tokens,
            "micro_bs": 16,
            "grad_checkpointing": False,
            "lr_max": 8e-4,
            "seed": 42,
            "compile": use_compile,
        }
        resume_key = f"suite4_{variant}"
        mhash, manifest = _run_manifest(cfg, cache_hash, device)
        if _check_completed_or_incompatible(out_path, variant, mhash):
            _cleanup_orphan_resume_on_skip(out_path, resume_key)
            print(f"[Suite 4-V3] Skipping already-completed {variant}", flush=True)
            return

        def _ckpt_cb(raw_m: RelayLMV3Variant, step: int, tok_seen: int) -> dict[str, Any]:
            v = eval_val_and_bigram(raw_m, val_arr, seq_len=seq_len, batch_size=16, device=device)
            cp = eval_copy_probe(raw_m, val_arr, lengths=(512, 1024), n_samples=16, device=device)
            print(
                f"    [Suite 4-V3 {variant} @ {tok_seen/1e6:.1f}M] val_ppl={v['val_ppl']:.2f} "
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

        model, train_stats = train_v3_variant_run(
            variant_name=variant,
            d_model=256,
            n_heads=4,
            n_layers=4,
            seq_len=seq_len,
            total_tokens=total_tokens,
            batch_tokens=batch_tokens,
            micro_bs=16,
            lr_max=8e-4,
            seed=42,
            train_mm=train_mm,
            device=device,
            manifest_hash=mhash,
            out_path=out_path,
            resume_key=resume_key,
            grad_checkpointing=False,
            use_compile=use_compile,
            pair_init=False,
            resume_save_every=steps_per_ckpt,
            log_every=steps_per_ckpt,
            tag="Suite4-V3",
            checkpoint_callback=_ckpt_cb,
            checkpoint_every_steps=steps_per_ckpt,
        )

        model.eval()
        extrap_res = eval_length_extrapolation(model, val_arr, lengths=(512, 8192, 16384), device=device, max_tokens=262_144)
        wiki_res = eval_wikitext103(model, wiki_arr, seq_len=seq_len, batch_size=16, device=device)
        lambada_res = eval_lambada(model, lambada_items, max_seq_len=seq_len, batch_size=16, device=device)

        _publish_completed_and_clear_resume(
            out_path=out_path,
            meta={"suite": "4_v3", "env": _device_info(device), "cache_hash": cache_hash},
            run_key=variant,
            run_record={
                "status": "done",
                "manifest_hash": mhash,
                "manifest": manifest,
                "train": train_stats,
                "extrapolation": extrap_res,
                "wikitext103": wiki_res,
                "lambada": lambada_res,
            },
            resume_key=resume_key,
        )
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_suite5_v3(variant: str, device: torch.device, cache_hash: str, use_compile: bool) -> None:
    out_path = RESULTS_DIR / "v3_suite5.json"
    exec_lock = RESULTS_DIR / ".exec_v3_suite5.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)
        for seed in (42, 123, 456):
            key = f"{variant}_seed{seed}"
            cfg = {
                "suite": "5_v3",
                "variant": variant,
                "d_model": 384,
                "n_heads": 6,
                "n_layers": 6,
                "seq_len": 512,
                "total_tokens": 50_000_000,
                "batch_tokens": 65_536,
                "micro_bs": 16,
                "grad_checkpointing": False,
                "lr_max": 6e-4,
                "seed": seed,
                "compile": use_compile,
            }
            resume_key = f"suite5_{key}"
            mhash, manifest = _run_manifest(cfg, cache_hash, device)
            if _check_completed_or_incompatible(out_path, key, mhash):
                _cleanup_orphan_resume_on_skip(out_path, resume_key)
                print(f"[Suite 5-V3] Skipping already-completed {key}", flush=True)
                continue

            model, train_stats = train_v3_variant_run(
                variant_name=variant,
                d_model=384,
                n_heads=6,
                n_layers=6,
                seq_len=512,
                total_tokens=50_000_000,
                batch_tokens=65_536,
                micro_bs=16,
                lr_max=6e-4,
                seed=seed,
                train_mm=train_mm,
                device=device,
                manifest_hash=mhash,
                out_path=out_path,
                resume_key=resume_key,
                grad_checkpointing=False,
                use_compile=use_compile,
                pair_init=False,
                resume_save_every=400,
                log_every=200,
                tag=f"Suite5-V3-s{seed}",
            )

            model.eval()
            val_res = eval_val_and_bigram(model, val_arr, seq_len=512, batch_size=16, device=device)
            extrap_res = eval_length_extrapolation(model, val_arr, lengths=(512, 16384), device=device, max_tokens=262_144)
            wiki_res = eval_wikitext103(model, wiki_arr, seq_len=512, batch_size=16, device=device)
            lambada_res = eval_lambada(model, lambada_items, max_seq_len=512, batch_size=16, device=device)

            _publish_completed_and_clear_resume(
                out_path=out_path,
                meta={"suite": "5_v3", "env": _device_info(device), "cache_hash": cache_hash},
                run_key=key,
                run_record={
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
                },
                resume_key=resume_key,
            )
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


# =============================================================================
# Comprehensive Verification Gate + Production Integration Test (--verify)
# =============================================================================

def verify_v3_ablations(device: torch.device) -> None:
    print(f"=== GRN-v3 Ablations Verification Gate (device={device}) ===", flush=True)
    caller_rng = _capture_rng(device)
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    prev_tf32_cn = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    try:
        # 1. Mixer parity across all 7 LOO variants
        for v in V3_LOO_ARMS:
            torch.manual_seed(42)
            m = build_v3_variant_mixer(v, d_model=64, n_heads=4, n_layers=2, chunk_size=16).to(device).eval()
            with torch.no_grad():
                if m.qkv_conv_weight is not None:
                    m.qkv_conv_weight.copy_(torch.randn_like(m.qkv_conv_weight) * 0.25)
                if m.write_b is not None:
                    m.write_b.weight.copy_(torch.randn_like(m.write_b.weight) * 0.1)
                m.erase_gate.weight.copy_(torch.randn_like(m.erase_gate.weight) * 0.1)
                m.decay_proj.weight.copy_(torch.randn_like(m.decay_proj.weight) * 0.1)
                if m.read_gate is not None:
                    m.read_gate.weight.copy_(torch.randn_like(m.read_gate.weight) * 0.1)

            B, N = 2, 37
            x = torch.randn(B, N, 64, device=device)
            st0 = m.init_state(B, device=device)
            st0 = GRN3State(
                torch.randn_like(st0.S) * 0.1,
                F.normalize(torch.randn_like(st0.k_prev), dim=-1) if st0.k_prev.shape[1] > 0 else st0.k_prev,
                torch.randn_like(st0.conv_hist) * 0.2,
            )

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
                d_k = float((s_par.k_prev - st.k_prev).abs().max().item()) if st.k_prev.numel() > 0 else 0.0
                d_c = float((s_par.conv_hist - st.conv_hist).abs().max().item())

                y1, s1 = m(x[:, :19], state=st0, detach_state=True)
                y2, s2 = m(x[:, 19:], state=s1, detach_state=True)
                d_mc = float((y_par - torch.cat([y1, y2], dim=1)).abs().max().item())
                d_mcS = float((s_par.S - s2.S).abs().max().item())

                x_p = x.clone()
                x_p[:, 20:] = torch.randn_like(x_p[:, 20:])
                y_p, _ = m(x_p, state=st0, detach_state=True)
                d_caus = float((y_par[:, :20] - y_p[:, :20]).abs().max().item())

            _check(d_step < 1e-5, f"{v} step parity failed: {d_step}")
            _check(max(d_S, d_k, d_c) < 1e-5, f"{v} state parity failed: S={d_S}, k={d_k}, c={d_c}")
            _check(max(d_mc, d_mcS) < 1e-5, f"{v} multi-chunk failed: y={d_mc}, S={d_mcS}")
            _check(d_caus == 0.0, f"{v} causality violated: {d_caus}")

            m.train()
            m.zero_grad(set_to_none=True)
            x_g = torch.randn(2, 33, 64, device=device, requires_grad=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                yg, _ = m(x_g)
                loss = yg.pow(2).mean()
            loss.backward()
            _check(bool(torch.isfinite(x_g.grad).all().item()), f"{v} non-finite x.grad")
            for pname, p in m.named_parameters():
                _check(p.grad is not None and bool(torch.isfinite(p.grad).all().item()), f"{v} bad grad on {pname}")

            print(
                f"  [{v:22s}] step={d_step:.2e} | state={max(d_S,d_k,d_c):.2e} | mc={max(d_mc,d_mcS):.2e} | causal={d_caus:.1e} | grads=OK",
                flush=True,
            )

        # 2. Zero-rho equivalence check (for unit-scale keys)
        torch.manual_seed(7)
        m_full = build_v3_variant_mixer("grn_v3", 64, 4, 2, chunk_size=16).to(device).eval()
        m_norg = build_v3_variant_mixer("grn_v3_no_read_gate", 64, 4, 2, chunk_size=16).to(device).eval()
        sd = m_full.state_dict()
        with torch.no_grad():
            for k, p in m_norg.named_parameters():
                p.copy_(sd[k])
            assert m_full.read_gate is not None
            m_full.read_gate.weight.zero_()
            m_full.read_gate.bias.fill_(-1000.0)
            x_eq = torch.randn(2, 35, 64, device=device)
            y_f, s_f = m_full(x_eq)
            y_n, s_n = m_norg(x_eq)
            eq_diff = max(float((y_f - y_n).abs().max().item()), float((s_f.S - s_n.S).abs().max().item()))
        _check(eq_diff < 1e-6, f"grn_v3_no_read_gate != grn_v3(rho=0): diff={eq_diff}")
        print(f"  [Equivalence grn_v3_no_read_gate ~= grn_v3(rho=0)] diff={eq_diff:.2e} PASS", flush=True)

        # 3. Parameter matching across Suite 3/4/5 + odd head count uniform decay check
        for tag, d, h, l in (("Suite3", 512, 8, 8), ("Suite4", 256, 4, 4), ("Suite5", 384, 6, 6)):
            for v in V3_LOO_ARMS:
                dff, actual, ref = match_v3_variant_dff(v, d, h, l)
                if tag == "Suite3":
                    pct = (actual - ref) / ref * 100.0
                    print(f"  [ParamMatch {tag} {v:22s}] d_ff={dff:4d} | non_emb={actual:,} ({pct:+.2f}%)", flush=True)
        _ = compute_matched_uniform_decay_bias(3)

        # 4. Paired init bit-exactness (including decay_proj.bias on single-bank arms, zero confound!)
        lm_full = build_v3_lm("grn_v3", 128, 256, 4, 2, chunk_size=16, pair_seed=42)
        lm_norg = build_v3_lm("grn_v3_no_read_gate", 128, 256, 4, 2, chunk_size=16, pair_seed=42)
        lm_allr = build_v3_lm("grn_v3_all_relay", 128, 256, 4, 2, chunk_size=16, pair_seed=42)
        lm_alls = build_v3_lm("grn_v3_all_semantic", 128, 256, 4, 2, chunk_size=16, pair_seed=42)
        sd_f = lm_full.state_dict()
        for k, p in lm_norg.named_parameters():
            _check(k in sd_f and bool(torch.equal(p, sd_f[k])), f"Paired-init mismatch on {k}")
        for arm_name, arm_m in (("all_relay", lm_allr), ("all_semantic", lm_alls)):
            for b_i, blk in enumerate(arm_m.blocks):
                _check(
                    bool(torch.equal(blk.mixer.decay_proj.bias, lm_full.blocks[b_i].mixer.decay_proj.bias)),
                    f"Single-bank {arm_name} decay_proj.bias confound at block {b_i}",
                )
        print("  [Paired canonical init: grn_v3 vs no_read_gate / all_relay / all_semantic] 100% bit-exact PASS", flush=True)

        # 5. LR schedule & cache manifest contract checks
        lr0 = get_cosine_lr(0, 1526, 6e-4)
        lr_peak = get_cosine_lr(76, 1526, 6e-4)
        lr_end = get_cosine_lr(1525, 1526, 6e-4)
        _check(0.0 < lr0 < 2e-5 and abs(lr_peak - 6e-4) < 5e-5 and abs(lr_end - 6e-5) < 1e-5, f"Bad LR schedule: {lr0}, {lr_peak}, {lr_end}")
        if (CACHE_DIR / "cache_manifest.json").exists():
            ch = verify_cache_manifest(CACHE_DIR)
            _check(isinstance(ch, str) and len(ch) >= 16, f"Unexpected verify_cache_manifest return: {ch!r}")
        print(f"  [LR schedule (lr0={lr0:.2e}, peak={lr_peak:.2e}, end={lr_end:.2e}) + cache manifest str] PASS", flush=True)

        # 6. End-to-end production training + generational crash-consistent resume + post-train resume + formatter check
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            out_a = tdp / "unint.json"
            out_b = tdp / "resumed.json"
            rdir_a = tdp / "res_a"
            rdir_b = tdp / "res_b"
            synth_mm = np.random.default_rng(123).integers(0, VOCAB_SIZE, size=4096, dtype=np.uint16)

            # Uninterrupted 4 steps (small d=64, H=4, L=1, seq=32, batch_tok=128)
            m_unint, st_unint = train_v3_variant_run(
                variant_name="grn_v3_no_read_gate",
                d_model=64,
                n_heads=4,
                n_layers=1,
                seq_len=32,
                total_tokens=512,
                batch_tokens=128,
                micro_bs=2,
                lr_max=6e-4,
                seed=42,
                train_mm=synth_mm,
                device=device,
                manifest_hash="test_mhash_0001",
                out_path=out_a,
                resume_key="inttest_norg",
                resume_dir=rdir_a,
                grad_checkpointing=False,
                use_compile=False,
                pair_init=True,
                resume_save_every=2,
                log_every=4,
                tag="IntTest",
            )

            # Interrupted at step 2, then resumed to step 4, then resumed again at step 4 (post-training recovery)
            m_part, _ = train_v3_variant_run(
                variant_name="grn_v3_no_read_gate",
                d_model=64,
                n_heads=4,
                n_layers=1,
                seq_len=32,
                total_tokens=512,
                batch_tokens=128,
                micro_bs=2,
                lr_max=6e-4,
                seed=42,
                train_mm=synth_mm,
                device=device,
                manifest_hash="test_mhash_0001",
                out_path=out_b,
                resume_key="inttest_norg",
                resume_dir=rdir_b,
                grad_checkpointing=False,
                use_compile=False,
                pair_init=True,
                resume_save_every=2,
                log_every=4,
                tag="IntTest-Part1",
                max_steps_override=2,
            )
            del m_part
            m_res, st_res = train_v3_variant_run(
                variant_name="grn_v3_no_read_gate",
                d_model=64,
                n_heads=4,
                n_layers=1,
                seq_len=32,
                total_tokens=512,
                batch_tokens=128,
                micro_bs=2,
                lr_max=6e-4,
                seed=42,
                train_mm=synth_mm,
                device=device,
                manifest_hash="test_mhash_0001",
                out_path=out_b,
                resume_key="inttest_norg",
                resume_dir=rdir_b,
                grad_checkpointing=False,
                use_compile=False,
                pair_init=True,
                resume_save_every=2,
                log_every=4,
                tag="IntTest-Part2",
            )
            max_wdiff = max(
                float((p1.detach().cpu() - p2.detach().cpu()).abs().max().item())
                for p1, p2 in zip(m_unint.parameters(), m_res.parameters())
            )
            _check(max_wdiff == 0.0, f"Uninterrupted vs resumed weight mismatch: {max_wdiff}")

            # Recover at step 4 without replaying optimizer steps (simulates crash during final eval)
            m_post, st_post = train_v3_variant_run(
                variant_name="grn_v3_no_read_gate",
                d_model=64,
                n_heads=4,
                n_layers=1,
                seq_len=32,
                total_tokens=512,
                batch_tokens=128,
                micro_bs=2,
                lr_max=6e-4,
                seed=42,
                train_mm=synth_mm,
                device=device,
                manifest_hash="test_mhash_0001",
                out_path=out_b,
                resume_key="inttest_norg",
                resume_dir=rdir_b,
                grad_checkpointing=False,
                use_compile=False,
                pair_init=True,
                resume_save_every=2,
                log_every=4,
                tag="IntTest-PostTrain",
            )
            post_diff = max(
                float((p1.detach().cpu() - p2.detach().cpu()).abs().max().item())
                for p1, p2 in zip(m_res.parameters(), m_post.parameters())
            )
            _check(post_diff == 0.0 and math.isfinite(st_post["final_train_loss"]), f"Post-train recovery failed: diff={post_diff}")

            # Verify incompatible completed manifest raises instead of overwriting
            _atomic_write_json(out_b, {"runs": {"grn_v3": {"status": "done", "manifest_hash": "old_hash"}}})
            raised = False
            try:
                _check_completed_or_incompatible(out_b, "grn_v3", "new_hash")
            except RuntimeError:
                raised = True
            _check(raised, "Incompatible manifest failed to raise RuntimeError")

            # Verify Suite 3 summary formatter against real evals.py key schema (including None fields)
            fmt = _format_suite3_summary(
                "grn_v3_no_read_gate",
                {"val_ppl": 42.1, "bigram_ind_loss": None},
                {"2048": {"loss": 3.45, "acc": 0.42}},
                {"16384": {"ppl": 40.2, "state_norm": None}},
                {"ppl": 75.0},
                {"ppl": 1200.0, "acc": 0.11},
                st_res,
            )
            _check("val_ppl=42.10" in fmt and "wt103=75.00" in fmt and "lambada=1200.0" in fmt, f"Bad formatter output: {fmt}")
            print(f"  [End-to-end production train + resume (diff={max_wdiff:.2e}) + post-train recovery + manifest guard + formatter] PASS", flush=True)
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cn
        _restore_rng(caller_rng, device)

    print("=== GRN-v3 Ablations Verification Gate PASSED ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="GRN-v3 Surgical Ablations & Minimalism Suite")
    parser.add_argument("--verify", action="store_true", help="Run full verification + production integration gate")
    parser.add_argument("--cpu", action="store_true", help="Run --verify on CPU")
    parser.add_argument(
        "--tasks",
        nargs="*",
        choices=("readgate", "suite3_full", "suite4", "suite5"),
        default=[],
        help="Tasks to run",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="grn_v3",
        choices=V3_LOO_ARMS,
        help="Variant for suite4 / suite5 (default: grn_v3)",
    )
    parser.add_argument("--gpu", type=str, default="gpu0", choices=("gpu0", "gpu1"))
    parser.add_argument("--allow-any-gpu", action="store_true", help="Dev opt-out for strict GPU hardware checks")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (matches run_suite.py CLI)")
    args = parser.parse_args()

    if args.verify and args.cpu and not args.tasks:
        verify_v3_ablations(torch.device("cpu"))
        return

    device = _require_device_for_gpu_arg(args.gpu, allow_any_gpu=args.allow_any_gpu)
    if args.verify:
        verify_v3_ablations(device)
    if not args.tasks:
        return

    cache_hash = verify_cache_manifest(CACHE_DIR)
    _check(isinstance(cache_hash, str) and len(cache_hash) >= 16, f"Invalid cache_hash: {cache_hash!r}")

    for task in args.tasks:
        if task == "readgate":
            run_suite3_v3(READGATE_ARMS, device, cache_hash, use_compile=args.compile)
        elif task == "suite3_full":
            run_suite3_v3(V3_LOO_ARMS, device, cache_hash, use_compile=args.compile)
        elif task == "suite4":
            run_suite4_v3(args.variant, device, cache_hash, use_compile=args.compile)
        elif task == "suite5":
            run_suite5_v3(args.variant, device, cache_hash, use_compile=args.compile)


if __name__ == "__main__":
    main()

"""Standalone Go/No-Go probe runner for Gated RelayNet v3 (GRN-v3, Dual-Lag).

Does NOT modify any core files used by running GPU workers (`mixers.py`, `evals.py`, `run_suite.py`).

Stages (each selectable via CLI flags):
  --verify : Full Verification Gate (CPU or CUDA): chunkwise vs step(), multi-chunk streaming
             across all 3 state tensors, causality == 0.0 across boundary cuts, untouched-init
             step-0/step-1 gradient liveness, independent-input forward/step detach_state
             contracts, precision-mode matrix (FP32, TF32, BF16 autocast, explicit BF16),
             +/-1% param matching, AND end-to-end production integration tests exercising
             manifest hashing, compile warmup + failure rollback, crash-consistent generational
             resume, pending-eval checkpoint recovery, completed-run validation, and MQAR.
  --mqar   : Exact Suite 6 MQAR-64 & MQAR-128 protocol (3 seeds: 42, 123, 456; vocab=8192,
             seq_len=512, bs=64, chunk=64, lr=2e-3, wd=0.05, 1000 steps, 8 eval batches),
             saved incrementally per (task, seed) with manifest-validated resume.
  --suite1 : Exact Suite 1 Headline Scaling (d=768, H=12, L=12, 300,023,808 tok, ~2.4h on GPU 1)
             with guarded torch.compile warmup (default on, --no-compile to disable), warm_step=5,
             crash-consistent generational resume (ckpt_every=1000) & eval recovery, strict
             non-finite guards, full 32K extrapolation / WikiText-103 / LAMBADA / Copy Probe /
             Zero-Shot, and an automatic head-to-head scorecard vs GDN-2, Transformer, Falcon-1,
             GRN-v1, and GRN-v2a using baseline-matching inclusive throughput.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import errno
import fcntl
import gc
import hashlib
import io
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterator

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
from gated_relaynet_v3 import GRN3State, GatedRelayNetV3
from mixers import RMSNorm, SwiGLU, build_mixer, compute_matched_dff
from run_suite import (
    CKPT_DIR,
    RESULTS_DIR,
    VOCAB_SIZE,
    TokenBatchIterator,
    _fmt_opt,
    _gen_mqar_batch,
    get_cosine_lr,
    gpu_info_dict,
    load_cached_tokens,
    load_json,
    make_optimizer,
    seed_everything,
    setup_and_verify_gpu,
)

REPO_ROOT = Path(__file__).resolve().parent
SOURCE_DEPS = (
    "gated_relaynet.py",
    "gated_relaynet_v3.py",
    "run_v3_probe.py",
    "run_suite.py",
    "mixers.py",
    "evals.py",
    "data_prep.py",
)
_UNSUPPORTED_DIR_FSYNC_ERRNOS = frozenset(
    e for e in (errno.EINVAL, errno.EBADF, errno.EROFS, getattr(errno, "EOPNOTSUPP", errno.EINVAL))
)
_HEX_CHARS = frozenset("0123456789abcdef")

CANONICAL_SUITE1_CFG: dict[str, Any] = {
    "vocab_size": VOCAB_SIZE,
    "d_model": 768,
    "n_heads": 12,
    "n_layers": 12,
    "seq_len": 1024,
    "chunk_size": 64,
    "batch_tokens": 65_536,
    "micro_bs": 4,
    "lr_max": 6e-4,
    "seed": 42,
    "total_steps": math.ceil(300_000_000 / 65_536),  # 4578 steps = 300,023,808 tokens
    "log_every": 200,
    "warm_step": 5,
    "ckpt_every": 1000,
}

CANONICAL_MQAR_CFG: dict[str, Any] = {
    "d_model": 128,
    "n_heads": 4,
    "n_layers": 2,
    "seq_len": 512,
    "vocab_size": 8192,
    "chunk_size": 64,
    "batch_size": 64,
    "steps": 1000,
    "lr_max": 2e-3,
    "weight_decay": 0.05,
    "eval_batches": 8,
    "seeds": [42, 123, 456],
    "tasks_kv": [64, 128],
}


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _require_exact_int(name: str, val: Any) -> int:
    """Reject booleans, floats, and strings before returning exact Python int (L02)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise RuntimeError(f"Expected exact int for {name}, got {type(val).__name__} ({val!r}).")
    return val


def _require_exact_bool(name: str, val: Any) -> bool:
    """Reject non-bool values like strings or ints (L02)."""
    if not isinstance(val, bool):
        raise RuntimeError(f"Expected exact bool for {name}, got {type(val).__name__} ({val!r}).")
    return val


def _require_exact_sha256(name: str, val: Any) -> str:
    """Require a valid 64-character hexadecimal SHA-256 string (H02)."""
    if not isinstance(val, str) or len(val) != 64 or any(c not in _HEX_CHARS for c in val.lower()):
        raise RuntimeError(f"Invalid or missing 64-hex SHA-256 digest for {name}: {val!r}")
    return val.lower()


def _compute_v3_source_hash() -> str:
    """Hash all 7 experiment-defining source dependencies (including gated_relaynet.py) and PyTorch version (H03)."""
    h = hashlib.sha256()
    h.update(f"torch={torch.__version__}\x00".encode("utf-8"))
    for fname in SOURCE_DEPS:
        p = REPO_ROOT / fname
        h.update(fname.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def _fsync_dir(dir_path: Path) -> None:
    """Fsync directory; suppress only unsupported-filesystem errnos, propagate real I/O errors."""
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_DIR_FSYNC_ERRNOS:
            return
        raise
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_DIR_FSYNC_ERRNOS:
            return
        raise
    finally:
        os.close(fd)


@contextmanager
def _execution_lock(lock_path: Path) -> Iterator[None]:
    """Exclusive configuration-scoped lock protecting the full checkpoint + JSON lifecycle."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _locked_update_json(path: Path, update_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    """Concurrency-safe read-modify-write JSON with flock, unique temp file, and fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.parent / f".{path.name}.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            current: dict[str, Any] = {}
            if path.exists():
                with open(path, "r", encoding="utf-8") as rf:
                    current = json.load(rf)
            updated = update_fn(current)
            payload = json.dumps(updated, indent=2, allow_nan=False)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp", delete=False
                ) as tf:
                    tmp_path = Path(tf.name)
                    tf.write(payload)
                    tf.flush()
                    os.fsync(tf.fileno())
                os.replace(tmp_path, path)
                _fsync_dir(path.parent)
                tmp_path = None
            finally:
                if tmp_path is not None and tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
            return updated
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def _atomic_torch_save(obj: Any, path: Path) -> str:
    """Write a torch checkpoint atomically with unique temp file + fsync and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as tf:
            tmp_path = Path(tf.name)
            torch.save(obj, tf)
            tf.flush()
            os.fsync(tf.fileno())
        h = hashlib.sha256()
        with open(tmp_path, "rb") as rf:
            for chunk in iter(lambda: rf.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
        tmp_path = None
        return digest
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _load_verified_checkpoint(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    """Mandatory single-read SHA-256 verification + torch.load from identical bytes (H02)."""
    exp_sha = _require_exact_sha256(f"expected_sha256({path.name})", expected_sha256)
    if not path.exists():
        raise RuntimeError(f"Expected verified checkpoint does not exist: {path}")
    raw = path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != exp_sha:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch for {path}: actual={actual_sha} != expected={exp_sha}"
        )
    obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    del raw
    if not isinstance(obj, dict):
        raise RuntimeError(f"Expected dict checkpoint in {path}, got {type(obj).__name__}.")
    return obj, actual_sha


def _validate_all_finite_params(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        if not torch.isfinite(p).all().item():
            raise FloatingPointError(f"Non-finite parameter detected in {name}")


def _validate_optimizer_state_finite(opt: torch.optim.Optimizer) -> None:
    for p_idx, st in enumerate(opt.state.values()):
        if not isinstance(st, dict):
            continue
        for k, v in st.items():
            if isinstance(v, Tensor) and v.is_floating_point():
                if not torch.isfinite(v).all().item():
                    raise FloatingPointError(f"Non-finite optimizer tensor in param {p_idx} field {k}")


def _validate_finite_tree(obj: Any, prefix: str = "metric") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _validate_finite_tree(v, f"{prefix}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _validate_finite_tree(v, f"{prefix}[{i}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise FloatingPointError(f"Non-finite value at {prefix}: {obj}")


class BlockV3(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        chunk_size: int = 64,
        n_semantic_heads: int | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = GatedRelayNetV3(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            chunk_size=chunk_size,
            n_semantic_heads=n_semantic_heads,
        )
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

    def step(self, x_t: Tensor, state: Any = None, detach_state: bool = True) -> tuple[Tensor, Any]:
        h, new_state = self.mixer.step(self.norm1(x_t), state=state, detach_state=detach_state)
        x_t = x_t + h
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, new_state


class RelayLMV3(nn.Module):
    """Exact RelayLM backbone wrapping GatedRelayNetV3 (API-compatible with evals.py)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        chunk_size: int = 64,
        n_semantic_heads: int | None = None,
        grad_checkpointing: bool = False,
        mixer_name: str = "grn_v3",
    ) -> None:
        super().__init__()
        self.mixer_name = mixer_name
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_semantic_heads = (n_heads // 2) if n_semantic_heads is None else n_semantic_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.grad_checkpointing = grad_checkpointing

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [
                BlockV3(
                    d_model,
                    n_heads,
                    d_ff,
                    n_layers,
                    chunk_size=chunk_size,
                    n_semantic_heads=self.n_semantic_heads,
                )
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

    def init_states(self, batch_size: int, device: torch.device | None = None) -> list[Any]:
        return [blk.mixer.init_state(batch_size, device=device) for blk in self.blocks]

    def forward_hidden(
        self,
        input_ids: Tensor,
        states: list[Any] | None = None,
        detach_state: bool = True,
        return_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[Any]]:
        if states is not None and len(states) != len(self.blocks):
            raise ValueError(f"Expected {len(self.blocks)} states, got {len(states)}.")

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


def match_v3_dff(
    d_model: int,
    n_heads: int,
    n_layers: int,
    chunk_size: int = 64,
    n_semantic_heads: int | None = None,
) -> tuple[int, int, int]:
    """Match GRN-v3 non-embedding params to canonical GRN within +/-1%."""
    base_grn_dff, grn_non_emb, _ = compute_matched_dff("grn", d_model, n_heads, n_layers, chunk_size=chunk_size)
    with torch.device("meta"):
        grn_m = sum(
            p.numel() for p in build_mixer("grn", d_model, n_heads, n_layers, chunk_size=chunk_size).parameters()
        )
        v3_m = sum(
            p.numel()
            for p in GatedRelayNetV3(
                d_model, n_heads, n_layers, chunk_size=chunk_size, n_semantic_heads=n_semantic_heads
            ).parameters()
        )
    norm_params = n_layers * 2 * d_model + d_model
    raw_dff = base_grn_dff + (grn_m - v3_m) / (3.0 * d_model)
    gran = 8 if d_model <= 128 else 16
    cand_dff = max(gran, int(round(raw_dff / gran) * gran))
    cand_non_emb = n_layers * (v3_m + 3 * d_model * cand_dff) + norm_params
    rel_err = abs(cand_non_emb - grn_non_emb) / grn_non_emb
    if rel_err >= 0.01:
        cand_dff = max(4, int(round(raw_dff / 4) * 4))
        cand_non_emb = n_layers * (v3_m + 3 * d_model * cand_dff) + norm_params
        rel_err = abs(cand_non_emb - grn_non_emb) / grn_non_emb
    if rel_err >= 0.01:
        raise ValueError(f"Param match failed: {cand_non_emb} vs {grn_non_emb} ({rel_err:.4f})")
    return cand_dff, cand_non_emb, grn_non_emb


def _resolve_suite1_cfg(suite1_n_sem: int, override_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = dict(CANONICAL_SUITE1_CFG)
    if override_cfg:
        cfg.update(override_cfg)
    d_model = _require_exact_int("d_model", cfg["d_model"])
    n_heads = _require_exact_int("n_heads", cfg["n_heads"])
    n_layers = _require_exact_int("n_layers", cfg["n_layers"])
    chunk_size = _require_exact_int("chunk_size", cfg["chunk_size"])
    if "d_ff" in cfg:
        dff = _require_exact_int("d_ff", cfg["d_ff"])
        with torch.device("meta"):
            m_meta = RelayLMV3(
                vocab_size=int(cfg["vocab_size"]),
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff=dff,
                chunk_size=chunk_size,
                n_semantic_heads=suite1_n_sem,
            )
            _, non_emb = m_meta.count_params()
    else:
        dff, non_emb, _ = match_v3_dff(d_model, n_heads, n_layers, chunk_size=chunk_size, n_semantic_heads=suite1_n_sem)
    cfg["d_ff"] = dff
    cfg["non_emb_params"] = int(non_emb)
    cfg["n_semantic_heads"] = suite1_n_sem
    cfg["n_relay_heads"] = n_heads - suite1_n_sem
    return cfg


def _resolve_mqar_cfg(mqar_n_sem: int, override_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = dict(CANONICAL_MQAR_CFG)
    if override_cfg:
        cfg.update(override_cfg)
    d_model = _require_exact_int("d_model", cfg["d_model"])
    n_heads = _require_exact_int("n_heads", cfg["n_heads"])
    n_layers = _require_exact_int("n_layers", cfg["n_layers"])
    chunk_size = _require_exact_int("chunk_size", cfg["chunk_size"])
    dff, non_emb, _ = match_v3_dff(d_model, n_heads, n_layers, chunk_size=chunk_size, n_semantic_heads=mqar_n_sem)
    cfg["d_ff"] = dff
    cfg["non_emb_params"] = int(non_emb)
    cfg["n_semantic_heads"] = mqar_n_sem
    cfg["n_relay_heads"] = n_heads - mqar_n_sem
    cfg["seeds"] = [int(s) for s in cfg["seeds"]]
    cfg["tasks_kv"] = [int(k) for k in cfg["tasks_kv"]]
    return cfg


def _make_random_init_state(
    layer: GatedRelayNetV3, batch_size: int, device: torch.device, rng_seed: int = 1234
) -> GRN3State:
    g = torch.Generator(device="cpu").manual_seed(rng_seed)
    S = (torch.randn(batch_size, layer.n_heads, layer.head_dim, layer.head_dim, generator=g) * 0.1).to(device)
    if layer.n_relay_heads > 0:
        kp = F.normalize(
            torch.randn(batch_size, layer.n_relay_heads, layer.head_dim, generator=g), dim=-1, eps=layer.eps
        ).to(device)
    else:
        kp = torch.zeros(batch_size, 0, layer.head_dim, dtype=torch.float32, device=device)
    ch = (torch.randn(batch_size, 3, 3 * layer.d_model, generator=g) * 0.1).to(device)
    return GRN3State(S, kp, ch)


def _check_state_pair_finite_close(
    st_ref: GRN3State, st_cand: GRN3State, tol: float, label: str
) -> float:
    """Independently check finiteness and max-abs error on S, k_prev, and conv_hist."""
    worst = 0.0
    for fname, a, b in (
        ("S", st_ref.S, st_cand.S),
        ("k_prev", st_ref.k_prev, st_cand.k_prev),
        ("conv_hist", st_ref.conv_hist, st_cand.conv_hist),
    ):
        _check(torch.isfinite(a).all().item() and torch.isfinite(b).all().item(), f"[{label}] non-finite {fname}")
        diff = (a - b).abs().max().item() if a.numel() > 0 else 0.0
        _check(math.isfinite(diff) and diff < tol, f"[{label}] {fname} diff={diff:.2e} >= {tol}")
        if diff > worst:
            worst = diff
    return worst


def _check_parity_case(
    device: torch.device,
    B: int,
    L: int,
    D: int,
    H: int,
    C: int,
    n_sem: int,
    use_conv: bool,
    mode: str,
    tol_y: float,
    tol_s: float,
    cuts: tuple[int, ...] | None = None,
) -> tuple[float, float, float]:
    torch.manual_seed(17 + L + H * 3 + n_sem * 7 + (1 if use_conv else 0))
    layer = GatedRelayNetV3(D, H, n_layers=4, chunk_size=C, n_semantic_heads=n_sem, use_conv=use_conv).to(device)
    with torch.no_grad():
        if layer.qkv_conv_weight is not None:
            layer.qkv_conv_weight.normal_(0.0, 0.25)
        for pn, p in layer.named_parameters():
            if any(k in pn for k in ("erase_gate", "write_b", "decay_proj", "read_gate")) and p.ndim >= 2:
                p.normal_(0.0, 0.05)

    x_fp32 = torch.randn(B, L, D, device=device)
    init_st = _make_random_init_state(layer, B, device=device, rng_seed=91 + L + n_sem)

    if mode == "explicit_bf16":
        layer = layer.bfloat16()
        x = x_fp32.bfloat16()
        ac_enabled = False
    else:
        x = x_fp32
        ac_enabled = mode == "bf16_autocast"

    tag = f"{mode} L={L} H={H} n_sem={n_sem}"
    layer.eval()
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=ac_enabled):
        y_full, st_full = layer(x, state=init_st)
        _check(torch.isfinite(y_full).all().item(), f"[{tag}] non-finite y_full")

        st = init_st
        ys = []
        for t in range(L):
            yt, st = layer.step(x[:, t], st)
            ys.append(yt)
        y_step = torch.stack(ys, dim=1)
        _check(torch.isfinite(y_step).all().item(), f"[{tag}] non-finite y_step")
        step_diff = (y_full.float() - y_step.float()).abs().max().item()
        _check(math.isfinite(step_diff) and step_diff < tol_y, f"[{tag}] step_diff={step_diff:.2e} >= {tol_y}")
        st_diff = _check_state_pair_finite_close(st_full, st, tol_s, f"{tag} step")

        if L >= 3:
            c1 = max(1, min(L - 2, C // 2 + 3))
            c2 = max(c1 + 1, min(L - 1, L - max(1, C // 3)))
            y1, s1 = layer(x[:, :c1], state=init_st)
            y2, s2 = layer(x[:, c1:c2], state=s1)
            y3, s3 = layer(x[:, c2:], state=s2)
            y_mc = torch.cat([y1, y2, y3], dim=1)
            st_mc = s3
        else:
            y_mc, st_mc = layer(x, state=init_st)

        _check(torch.isfinite(y_mc).all().item(), f"[{tag}] non-finite y_mc")
        mc_diff = (y_full.float() - y_mc.float()).abs().max().item()
        _check(math.isfinite(mc_diff) and mc_diff < tol_y, f"[{tag}] mc_diff={mc_diff:.2e} >= {tol_y}")
        mc_st_diff = _check_state_pair_finite_close(st_full, st_mc, tol_s, f"{tag} mc")
        for field in st_mc:
            _check(field.untyped_storage().nbytes() == field.numel() * field.element_size(), "State storage bloat")

        cut_list = cuts if cuts is not None else tuple(sorted({p for p in (1, C - 1, C, C + 1, L - 1) if 1 <= p < L}))
        for cut in cut_list:
            x_mod = x.clone()
            x_mod[:, cut:, :] += 1.0
            y_mod, _ = layer(x_mod, state=init_st)
            c_err = (y_full[:, :cut].float() - y_mod[:, :cut].float()).abs().max().item()
            _check(math.isfinite(c_err) and c_err == 0.0, f"[{tag} cut={cut}] causality violated: {c_err}")

    return step_diff, max(st_diff, mc_st_diff), mc_diff


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    """Capture RNG states using pure weights_only=True-safe primitives/tensors (no numpy pickle)."""
    py_ver, py_state, py_gauss = random.getstate()
    np_alg, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    st: dict[str, Any] = {
        "python": [int(py_ver), [int(x) for x in py_state], None if py_gauss is None else float(py_gauss)],
        "numpy": [str(np_alg), [int(x) for x in np_keys.tolist()], int(np_pos), int(np_has_gauss), float(np_cached)],
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        st["torch_cuda"] = torch.cuda.get_rng_state(device)
    return st


def _restore_rng_state(st: dict[str, Any], device: torch.device) -> None:
    py_ver, py_state, py_gauss = st["python"]
    random.setstate((int(py_ver), tuple(int(x) for x in py_state), py_gauss))
    np_alg, np_keys, np_pos, np_has_gauss, np_cached = st["numpy"]
    np.random.set_state((str(np_alg), np.array(np_keys, dtype=np.uint32), int(np_pos), int(np_has_gauss), float(np_cached)))
    torch.set_rng_state(st["torch_cpu"])
    if device.type == "cuda" and "torch_cuda" in st:
        torch.cuda.set_rng_state(st["torch_cuda"], device)


def _run_compile_warmup_once(
    model: RelayLMV3, micro_bs: int, seq_len: int, vocab_size: int, device: torch.device
) -> None:
    """Isolated scope verifying loss + gradient finiteness before declaring compile success (L03)."""
    model.compile_blocks()
    model.train()
    dx = torch.zeros((micro_bs, seq_len), dtype=torch.long, device=device)
    dy = torch.zeros((micro_bs, seq_len), dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits = model(dx)
        loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), dy.reshape(-1))
    lv = float(loss.item())
    if not math.isfinite(lv):
        raise FloatingPointError(f"Non-finite compile warmup loss: {lv}")
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all().item():
            raise FloatingPointError(f"Non-finite compile warmup gradient in {name}")
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _try_compile_warmup(
    model: RelayLMV3, micro_bs: int, seq_len: int, device: torch.device, vocab_size: int = VOCAB_SIZE
) -> bool:
    """Safely trigger compilation; release exception traceback BEFORE cleanup and rollback."""
    saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng_before = _capture_rng_state(device)
    err_msg: str | None = None
    try:
        _run_compile_warmup_once(model, micro_bs=micro_bs, seq_len=seq_len, vocab_size=vocab_size, device=device)
    except Exception as e:
        err_msg = str(e)

    if err_msg is None:
        model.load_state_dict(saved)
        _restore_rng_state(rng_before, device)
        del saved
        return True

    # Outside `except` block so no live exception frame pins GPU tensors
    print(f"  [warn] torch.compile warmup failed, rolling back to eager: {err_msg}", flush=True)
    model.clear_compiled_blocks()
    model.zero_grad(set_to_none=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.load_state_dict(saved)
    _restore_rng_state(rng_before, device)
    del saved
    return False


def _resolve_artifact_paths(
    suite1_n_sem: int,
    mqar_n_sem: int,
    results_dir: Path = RESULTS_DIR,
    ckpt_dir: Path = CKPT_DIR,
) -> tuple[Path, Path, Path, Path]:
    """Namespace ALL artifacts (JSON, final ckpt, resume base, exec lock) by full config."""
    is_canonical = (suite1_n_sem == 6) and (mqar_n_sem == 2)
    if is_canonical:
        out_path = results_dir / "grn_v3_probe.json"
        ck_path = ckpt_dir / "suite1_grn_v3.pt"
        resume_base = ckpt_dir / ".resume_suite1_grn_v3.pt"
        lock_path = results_dir / ".exec_grn_v3_probe.lock"
    else:
        tag = f"s1h12s{suite1_n_sem:02d}_mqh4s{mqar_n_sem:02d}"
        out_path = results_dir / f"grn_v3_probe_{tag}.json"
        ck_path = ckpt_dir / f"suite1_grn_v3_{tag}.pt"
        resume_base = ckpt_dir / f".resume_suite1_grn_v3_{tag}.pt"
        lock_path = results_dir / f".exec_grn_v3_probe_{tag}.lock"
    return out_path, ck_path, resume_base, lock_path


def _resume_gen_path(resume_base: Path, step: int) -> Path:
    return resume_base.with_name(f"{resume_base.stem}_step{step:06d}.pt")


def _cleanup_resume_generations(resume_base: Path, keep_path: Path | None = None) -> None:
    """Remove obsolete or orphaned generational resume files safely after atomic JSON commit (H01)."""
    if not resume_base.parent.exists():
        return
    keep_resolved = keep_path.resolve() if keep_path is not None else None
    for cand in resume_base.parent.glob(f"{resume_base.stem}_step*.pt"):
        if keep_resolved is not None and cand.resolve() == keep_resolved:
            continue
        try:
            cand.unlink()
        except OSError:
            pass


_MANIFEST_CORE_KEYS = (
    "source_hash",
    "torch_version",
    "cache_hash",
    "suite1_n_sem",
    "mqar_n_sem",
    "compile_requested",
    "suite1_cfg",
    "mqar_cfg",
    "gpu_name",
    "total_vram_mb",
)


def _compute_manifest_core_hash(core: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _build_manifest(
    device: torch.device,
    cache_hash: str,
    suite1_n_sem: int,
    mqar_n_sem: int,
    use_compile: bool,
    suite1_cfg: dict[str, Any] | None = None,
    mqar_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build immutable manifest binding ALL source deps, GPU info, and resolved Suite 1 & MQAR configs (H03, M06)."""
    src_hash = _compute_v3_source_hash()
    gpu_meta = gpu_info_dict(device)
    gpu_name = str(gpu_meta.get("device_name", gpu_meta.get("device", "unknown")))
    torch_ver = str(gpu_meta.get("torch_version", torch.__version__))
    s1_res = _resolve_suite1_cfg(suite1_n_sem, suite1_cfg)
    mq_res = _resolve_mqar_cfg(mqar_n_sem, mqar_cfg)
    core = {
        "source_hash": src_hash,
        "torch_version": torch_ver,
        "cache_hash": cache_hash,
        "suite1_n_sem": suite1_n_sem,
        "mqar_n_sem": mqar_n_sem,
        "compile_requested": use_compile,
        "suite1_cfg": s1_res,
        "mqar_cfg": mq_res,
        "gpu_name": gpu_name,
        "total_vram_mb": gpu_meta.get("total_vram_mb"),
    }
    mhash = _compute_manifest_core_hash(core)
    return {**core, "gpu": gpu_meta, "manifest_hash": mhash}


def _validate_or_init_manifest(out_path: Path, manifest: dict[str, Any]) -> None:
    """Enforce exact immutable manifest contents AND recomputed core hash on existing results (P4-M02)."""
    def _init_meta(doc: dict[str, Any]) -> dict[str, Any]:
        if "meta" in doc:
            old = doc["meta"]
            if not isinstance(old, dict):
                raise RuntimeError(f"Malformed meta object in {out_path}: {type(old).__name__}")
            old_core = {k: old.get(k) for k in _MANIFEST_CORE_KEYS}
            recomputed_old = _compute_manifest_core_hash(old_core)
            if old.get("manifest_hash") != recomputed_old:
                raise RuntimeError(
                    f"Tampered or inconsistent persisted manifest in {out_path}: "
                    f"stored manifest_hash={old.get('manifest_hash')!r} != recomputed={recomputed_old!r}"
                )
            diffs = [k for k in _MANIFEST_CORE_KEYS if old.get(k) != manifest.get(k)]
            if diffs or old.get("manifest_hash") != manifest["manifest_hash"]:
                raise RuntimeError(
                    f"Immutable manifest mismatch in {out_path} on keys {diffs}. "
                    f"Archive the old file or use matching configuration."
                )
        else:
            doc["meta"] = manifest
        return doc

    _locked_update_json(out_path, _init_meta)


def _validate_final_checkpoint_obj(
    ck_obj: dict[str, Any],
    manifest: dict[str, Any],
    persisted_train: Any,
    ck_path: Path,
) -> None:
    """Independently verify EVERY architecture field, persisted train stats, and state_dict tensors (P4-M01)."""
    s1_cfg = manifest["suite1_cfg"]
    if not isinstance(persisted_train, dict):
        raise RuntimeError(f"Missing or malformed persisted train stats dict for {ck_path}")
    if ck_obj.get("mixer") != "grn_v3":
        raise RuntimeError(f"Checkpoint {ck_path} has unexpected mixer={ck_obj.get('mixer')!r}")
    if ck_obj.get("manifest_hash") != manifest["manifest_hash"]:
        raise RuntimeError(f"Checkpoint {ck_path} manifest_hash mismatch")
    for field in ("vocab_size", "d_model", "n_heads", "n_layers", "d_ff", "chunk_size", "n_semantic_heads"):
        got = _require_exact_int(f"checkpoint.{field}", ck_obj.get(field))
        exp = _require_exact_int(f"manifest.suite1_cfg.{field}", s1_cfg[field])
        if got != exp:
            raise RuntimeError(f"Checkpoint {ck_path} field {field}={got} != expected {exp}")
    for field in ("d_model", "n_heads", "n_layers", "d_ff", "n_semantic_heads"):
        if _require_exact_int(f"train.{field}", persisted_train.get(field)) != _require_exact_int(
            f"manifest.{field}", s1_cfg[field]
        ):
            raise RuntimeError(f"Persisted train stats field {field} disagrees with manifest")

    sd = ck_obj.get("state_dict")
    if not isinstance(sd, dict) or len(sd) == 0:
        raise RuntimeError(f"Checkpoint {ck_path} missing non-empty state_dict")
    with torch.device("meta"):
        ref_model = RelayLMV3(
            vocab_size=int(s1_cfg["vocab_size"]),
            d_model=int(s1_cfg["d_model"]),
            n_heads=int(s1_cfg["n_heads"]),
            n_layers=int(s1_cfg["n_layers"]),
            d_ff=int(s1_cfg["d_ff"]),
            chunk_size=int(s1_cfg["chunk_size"]),
            n_semantic_heads=int(s1_cfg["n_semantic_heads"]),
            grad_checkpointing=False,
        )
        ref_sd = ref_model.state_dict()
    if set(sd.keys()) != set(ref_sd.keys()):
        missing = sorted(set(ref_sd.keys()) - set(sd.keys()))
        extra = sorted(set(sd.keys()) - set(ref_sd.keys()))
        raise RuntimeError(f"Checkpoint {ck_path} state_dict keys mismatch (missing={missing[:3]}, extra={extra[:3]})")
    for k, ref_t in ref_sd.items():
        val_t = sd[k]
        if not isinstance(val_t, Tensor) or not val_t.is_floating_point():
            raise RuntimeError(f"Checkpoint {ck_path} state_dict[{k!r}] is not a floating-point Tensor")
        if tuple(val_t.shape) != tuple(ref_t.shape):
            raise RuntimeError(f"Checkpoint {ck_path} state_dict[{k!r}] shape {tuple(val_t.shape)} != {tuple(ref_t.shape)}")
        if not torch.isfinite(val_t).all().item():
            raise RuntimeError(f"Checkpoint {ck_path} state_dict[{k!r}] contains non-finite values")


def _verify_completed_suite1(
    existing_s1: dict[str, Any], ck_file: Path, manifest: dict[str, Any]
) -> None:
    """Verify completed Suite 1 record and final checkpoint SHA-256 + full architecture (H02, M03)."""
    exp_sha = _require_exact_sha256("suite1.checkpoint_sha256", existing_s1.get("checkpoint_sha256"))
    ck_chk, _ = _load_verified_checkpoint(ck_file, expected_sha256=exp_sha)
    try:
        _validate_final_checkpoint_obj(ck_chk, manifest, existing_s1.get("train"), ck_file)
    finally:
        del ck_chk
        gc.collect()


def _recover_pending_eval_model(
    existing_s1: dict[str, Any], ck_file: Path, manifest: dict[str, Any], device: torch.device
) -> tuple[RelayLMV3, dict[str, Any], str]:
    """Recover verified final checkpoint for pending evaluation using independently derived arch (H02, M03, M09)."""
    exp_sha = _require_exact_sha256("suite1.checkpoint_sha256", existing_s1.get("checkpoint_sha256"))
    ck_obj, actual_sha = _load_verified_checkpoint(ck_file, expected_sha256=exp_sha)
    s1_cfg = manifest["suite1_cfg"]
    try:
        _validate_final_checkpoint_obj(ck_obj, manifest, existing_s1.get("train"), ck_file)
        model = RelayLMV3(
            vocab_size=int(s1_cfg["vocab_size"]),
            d_model=int(s1_cfg["d_model"]),
            n_heads=int(s1_cfg["n_heads"]),
            n_layers=int(s1_cfg["n_layers"]),
            d_ff=int(s1_cfg["d_ff"]),
            chunk_size=int(s1_cfg["chunk_size"]),
            n_semantic_heads=int(s1_cfg["n_semantic_heads"]),
            grad_checkpointing=False,
        ).to(device)
        model.load_state_dict(ck_obj["state_dict"], strict=True)
    finally:
        del ck_obj
        gc.collect()
    _validate_all_finite_params(model)
    return model, existing_s1["train"], actual_sha


def _validate_mqar_record(
    rec: Any,
    expected_task: str,
    expected_seed: int,
    num_kv: int,
    manifest: dict[str, Any],
) -> None:
    """Centralized strict validator for MQAR completed records (P4-M03)."""
    if not isinstance(rec, dict):
        raise RuntimeError(f"Malformed MQAR record for {expected_task}_s{expected_seed}: {type(rec).__name__}")
    cfg = manifest["mqar_cfg"]
    mhash = manifest["manifest_hash"]
    if rec.get("status") != "done":
        raise RuntimeError(f"MQAR record {expected_task}_s{expected_seed} not done: {rec.get('status')!r}")
    if rec.get("manifest_hash") != mhash:
        raise RuntimeError(f"MQAR record {expected_task}_s{expected_seed} manifest mismatch")
    if rec.get("task") != expected_task:
        raise RuntimeError(f"MQAR record task={rec.get('task')!r} != {expected_task!r}")
    if _require_exact_int("mqar.seed", rec.get("seed")) != expected_seed:
        raise RuntimeError(f"MQAR record seed={rec.get('seed')!r} != {expected_seed}")
    if rec.get("mixer") != "grn_v3":
        raise RuntimeError(f"MQAR record mixer={rec.get('mixer')!r} != 'grn_v3'")
    for field in ("d_model", "n_heads", "n_layers", "d_ff", "n_semantic_heads", "vocab_size", "seq_len", "batch_size", "chunk_size", "steps"):
        if _require_exact_int(f"mqar.{field}", rec.get(field)) != _require_exact_int(f"cfg.{field}", cfg[field]):
            raise RuntimeError(f"MQAR record field {field} disagrees with manifest")
    expected_eval_toks = int(cfg["eval_batches"]) * int(cfg["batch_size"]) * num_kv
    if _require_exact_int("mqar.eval_tokens", rec.get("eval_tokens")) != expected_eval_toks:
        raise RuntimeError(f"MQAR record eval_tokens={rec.get('eval_tokens')!r} != expected {expected_eval_toks}")
    for fname in ("eval_acc_exact", "eval_acc"):
        v = rec.get(fname)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(float(v)) and 0.0 <= float(v) <= 1.0):
            raise RuntimeError(f"MQAR record invalid {fname}={v!r} (must be finite in [0, 1])")
    for fname in ("eval_loss_exact", "eval_loss", "final_train_loss_exact", "train_loss"):
        v = rec.get(fname)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(float(v)) and float(v) >= 0.0):
            raise RuntimeError(f"MQAR record invalid {fname}={v!r} (must be finite >= 0)")


def _rebuild_mqar_summaries(
    mq: dict[str, Any], manifest: dict[str, Any]
) -> None:
    """Always rebuild summaries strictly from validated records and prune stale tasks (P4-M03, L04)."""
    cfg = manifest["mqar_cfg"]
    mhash = manifest["manifest_hash"]
    tasks_kv = [int(k) for k in cfg["tasks_kv"]]
    seeds = [int(s) for s in cfg["seeds"]]
    new_summary: dict[str, Any] = {}
    runs = mq.get("runs", {})
    if not isinstance(runs, dict):
        raise RuntimeError("Malformed mqar.runs dictionary")
    for kv in tasks_kv:
        tn = f"mqar_{kv}"
        done_recs = []
        for s in seeds:
            rk = f"{tn}_s{s}"
            if rk in runs:
                _validate_mqar_record(runs[rk], tn, s, kv, manifest)
                done_recs.append(runs[rk])
        if done_recs:
            accs = [float(r["eval_acc_exact"]) for r in done_recs]
            losses = [float(r["eval_loss_exact"]) for r in done_recs]
            new_summary[tn] = {
                "manifest_hash": mhash,
                "n_seeds": len(done_recs),
                "complete": len(done_recs) == len(seeds),
                "mean_acc": float(np.mean(accs)),
                "std_acc": float(np.std(accs)),
                "mean_loss": float(np.mean(losses)),
                "std_loss": float(np.std(losses)),
            }
    mq["summary"] = new_summary


def run_mqar_probe(
    device: torch.device,
    out_path: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Exact Suite 6 MQAR-64 & MQAR-128 protocol driven strictly by manifest['mqar_cfg'] (M06, L04)."""
    cfg = manifest["mqar_cfg"]
    d_model = int(cfg["d_model"])
    n_heads = int(cfg["n_heads"])
    n_layers = int(cfg["n_layers"])
    seq_len = int(cfg["seq_len"])
    vocab_size = int(cfg["vocab_size"])
    chunk_size = int(cfg["chunk_size"])
    batch_size = int(cfg["batch_size"])
    steps = int(cfg["steps"])
    lr_max = float(cfg["lr_max"])
    weight_decay = float(cfg["weight_decay"])
    eval_batches = int(cfg["eval_batches"])
    seeds = [int(s) for s in cfg["seeds"]]
    tasks_kv = [int(k) for k in cfg["tasks_kv"]]
    mqar_n_sem = int(cfg["n_semantic_heads"])
    dff = int(cfg["d_ff"])
    non_emb_params = int(cfg["non_emb_params"])
    mhash = manifest["manifest_hash"]

    existing = load_json(out_path)
    runs_map: dict[str, Any] = dict(existing.get("mqar", {}).get("runs", {}))

    for num_kv in tasks_kv:
        task_name = f"mqar_{num_kv}"
        for seed in seeds:
            run_key = f"{task_name}_s{seed}"
            if run_key in runs_map:
                prev = runs_map[run_key]
                _validate_mqar_record(prev, task_name, seed, num_kv, manifest)
                print(
                    f"  [SKIP {run_key}] already done: acc={prev['eval_acc_exact']*100:.2f}% | loss={prev['eval_loss_exact']:.4f}",
                    flush=True,
                )
                continue

            seed_everything(seed)
            train_rng = np.random.default_rng(seed * 1000 + 17)
            eval_rng = np.random.default_rng(999_999 + seed)
            model = RelayLMV3(
                vocab_size=vocab_size,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                d_ff=dff,
                chunk_size=chunk_size,
                n_semantic_heads=mqar_n_sem,
            ).to(device)
            total_params, actual_non_emb = model.count_params()
            opt = make_optimizer(model, lr=lr_max, weight_decay=weight_decay)

            t0 = time.time()
            model.train()
            final_loss = float("nan")
            for step in range(steps):
                lr = get_cosine_lr(step, steps, lr_max, warmup_frac=0.05, min_ratio=0.1)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                xb_np, yb_np = _gen_mqar_batch(train_rng, batch_size, num_kv=num_kv, seq_len=seq_len, vocab_size=vocab_size)
                xb = torch.from_numpy(xb_np).to(device, non_blocking=(device.type == "cuda"))
                yb = torch.from_numpy(yb_np).to(device, non_blocking=(device.type == "cuda"))

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(xb)
                    loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), yb.reshape(-1), ignore_index=-100)
                lv = float(loss.item())
                if not math.isfinite(lv):
                    raise FloatingPointError(f"[MQAR {run_key}] Non-finite loss {lv} at step {step + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                final_loss = lv

            _validate_all_finite_params(model)
            model.eval()
            tot_c, tot_n, tot_loss = 0, 0, 0.0
            with torch.no_grad():
                for _ in range(eval_batches):
                    xb_np, yb_np = _gen_mqar_batch(eval_rng, batch_size, num_kv=num_kv, seq_len=seq_len, vocab_size=vocab_size)
                    xb = torch.from_numpy(xb_np).to(device)
                    yb = torch.from_numpy(yb_np).to(device)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        logits = model(xb)
                    if not torch.isfinite(logits).all().item():
                        raise FloatingPointError(f"[MQAR {run_key}] Non-finite eval logits")
                    mask = yb != -100
                    if mask.any():
                        l_m = logits.float()[mask]
                        y_m = yb[mask]
                        tot_loss += float(F.cross_entropy(l_m, y_m, reduction="sum").item())
                        tot_c += int((l_m.argmax(dim=-1) == y_m).sum().item())
                        tot_n += int(y_m.numel())

            eval_acc = tot_c / max(1, tot_n)
            eval_loss = tot_loss / max(1, tot_n)
            wall_s = round(time.time() - t0, 2)
            rec = {
                "status": "done",
                "task": task_name,
                "seed": seed,
                "mixer": "grn_v3",
                "n_relay_heads": n_heads - mqar_n_sem,
                "n_semantic_heads": mqar_n_sem,
                "d_model": d_model,
                "n_heads": n_heads,
                "n_layers": n_layers,
                "d_ff": dff,
                "vocab_size": vocab_size,
                "seq_len": seq_len,
                "batch_size": batch_size,
                "chunk_size": chunk_size,
                "steps": steps,
                "lr_max": lr_max,
                "weight_decay": weight_decay,
                "total_params": total_params,
                "non_emb_params": actual_non_emb,
                "train_loss": round(final_loss, 4),
                "eval_loss": round(eval_loss, 4),
                "eval_acc": round(eval_acc, 4),
                "final_train_loss_exact": final_loss,
                "eval_loss_exact": eval_loss,
                "eval_acc_exact": eval_acc,
                "eval_tokens": tot_n,
                "wall_time_s": wall_s,
                "manifest_hash": mhash,
            }
            _validate_finite_tree(rec, run_key)
            runs_map[run_key] = rec
            print(
                f"  [MQAR-{num_kv} s={seed}] acc={eval_acc*100:.2f}% | loss={eval_loss:.4f} | {wall_s:.1f}s",
                flush=True,
            )

            def _upd_mqar(doc: dict[str, Any]) -> dict[str, Any]:
                doc.setdefault("meta", manifest)
                mq = doc.setdefault(
                    "mqar",
                    {
                        "protocol": "suite6_exact",
                        "manifest_hash": mhash,
                        "n_relay_heads": n_heads - mqar_n_sem,
                        "n_semantic_heads": mqar_n_sem,
                        "d_ff": dff,
                        "non_emb_params": non_emb_params,
                        "runs": {},
                        "summary": {},
                    },
                )
                mq["runs"][run_key] = rec
                _rebuild_mqar_summaries(mq, manifest)
                return doc

            _locked_update_json(out_path, _upd_mqar)
            del model, opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        done_task = [runs_map[f"{task_name}_s{s}"] for s in seeds]
        accs = [r["eval_acc_exact"] for r in done_task]
        print(
            f"  [MQAR-{num_kv} SUMMARY ({len(accs)} seeds)] mean_acc={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}%",
            flush=True,
        )

    # Always synchronize summaries even when all runs were skipped (L04)
    def _sync_summary(doc: dict[str, Any]) -> dict[str, Any]:
        doc.setdefault("meta", manifest)
        mq = doc.setdefault(
            "mqar",
            {
                "protocol": "suite6_exact",
                "manifest_hash": mhash,
                "n_relay_heads": n_heads - mqar_n_sem,
                "n_semantic_heads": mqar_n_sem,
                "d_ff": dff,
                "non_emb_params": non_emb_params,
                "runs": {},
                "summary": {},
            },
        )
        _rebuild_mqar_summaries(mq, manifest)
        return doc

    final_doc = _locked_update_json(out_path, _sync_summary)
    return final_doc.get("mqar", {})


def train_v3_suite1(
    train_mm: np.memmap | np.ndarray,
    device: torch.device,
    manifest: dict[str, Any],
    out_path: Path,
    resume_base: Path,
) -> tuple[RelayLMV3, dict[str, Any]]:
    """Exact Suite 1 training loop driven strictly by manifest (including compile_requested, P4-L02)."""
    use_compile = _require_exact_bool("manifest.compile_requested", manifest.get("compile_requested"))
    cfg = manifest["suite1_cfg"]
    vocab_size = int(cfg["vocab_size"])
    d_model = int(cfg["d_model"])
    n_heads = int(cfg["n_heads"])
    n_layers = int(cfg["n_layers"])
    dff = int(cfg["d_ff"])
    suite1_n_sem = int(cfg["n_semantic_heads"])
    seq_len = int(cfg["seq_len"])
    chunk_size = int(cfg["chunk_size"])
    batch_tokens = int(cfg["batch_tokens"])
    micro_bs = int(cfg["micro_bs"])
    lr_max = float(cfg["lr_max"])
    seed = int(cfg["seed"])
    total_steps = int(cfg["total_steps"])
    log_every = int(cfg["log_every"])
    warm_step = int(cfg["warm_step"])
    ckpt_every = int(cfg["ckpt_every"])
    mhash = manifest["manifest_hash"]

    grad_accum = batch_tokens // (micro_bs * seq_len)
    if grad_accum <= 0 or grad_accum * micro_bs * seq_len != batch_tokens:
        raise ValueError("batch_tokens must be a positive multiple of micro_bs * seq_len")

    seed_everything(seed)
    model = RelayLMV3(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=dff,
        chunk_size=chunk_size,
        n_semantic_heads=suite1_n_sem,
        grad_checkpointing=False,
    ).to(device)
    total_params, non_emb_params = model.count_params()
    opt = make_optimizer(model, lr=lr_max, weight_decay=0.1)
    loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=seed)

    start_step = 0
    prior_wall_incl_s = 0.0
    prior_wall_excl_s = 0.0
    prior_warm_incl_s = 0.0
    prior_warm_excl_s = 0.0
    prior_warm_tokens = 0
    prior_peak_mb = 0.0
    prior_compiled_all = True
    final_loss = float("nan")

    # Crash-consistent generational resume: distinguish absent key from malformed value BEFORE any GC (P4-H01)
    persisted_doc = load_json(out_path)
    if "suite1_resume" in persisted_doc:
        resume_meta = persisted_doc["suite1_resume"]
        if not isinstance(resume_meta, dict):
            raise RuntimeError(
                f"Malformed 'suite1_resume' metadata in {out_path} ({resume_meta!r}); "
                f"refusing to delete resume generations or restart from step 0."
            )
        if resume_meta.get("manifest_hash") != mhash:
            raise RuntimeError(
                f"Committed resume metadata manifest mismatch: {resume_meta.get('manifest_hash')!r} != {mhash!r}"
            )
        r_path = Path(str(resume_meta["path"]))
        r_sha = _require_exact_sha256("suite1_resume.sha256", resume_meta.get("sha256"))
        json_next_step = _require_exact_int("suite1_resume.next_step", resume_meta.get("next_step"))
        save_io_s = float(resume_meta.get("save_io_s", 0.0))
        if not (math.isfinite(save_io_s) and save_io_s >= 0.0):
            raise RuntimeError(f"Invalid save_io_s in committed resume metadata: {save_io_s!r}")
        print(f"  [Suite1 grn_v3] Verifying committed resume generation: {r_path}", flush=True)
        ck, _ = _load_verified_checkpoint(r_path, expected_sha256=r_sha)
        try:
            if ck.get("manifest_hash") != mhash:
                raise RuntimeError(f"Resume checkpoint manifest mismatch ({ck.get('manifest_hash')} != {mhash}).")
            next_step = _require_exact_int("ck.next_step", ck.get("next_step"))
            if next_step != json_next_step:
                raise RuntimeError(f"Resume next_step disagreement: ck={next_step} != json={json_next_step}")
            cursor = _require_exact_int("ck.cursor", ck.get("cursor"))
            expected_cursor = next_step * grad_accum * micro_bs
            if not (0 < next_step < total_steps):
                raise RuntimeError(f"Invalid resume next_step={next_step} for total_steps={total_steps}.")
            if cursor != expected_cursor:
                raise RuntimeError(f"Resume cursor mismatch: {cursor} != expected {expected_cursor} for step {next_step}.")

            p_wall_incl = float(ck["elapsed_wall_s"]) + save_io_s
            p_wall_excl = float(ck["elapsed_wall_excl_io_s"])
            p_ws_incl = float(ck["warm_elapsed_s"]) + (save_io_s if float(ck["warm_elapsed_s"]) > 0.0 else 0.0)
            p_ws_excl = float(ck["warm_elapsed_excl_io_s"])
            p_wt = _require_exact_int("ck.warm_tokens", ck.get("warm_tokens"))
            p_peak = float(ck["peak_vram_mb"])
            p_loss = float(ck["final_loss"])
            p_comp = _require_exact_bool("ck.compiled_all_sessions", ck.get("compiled_all_sessions"))
            if not (
                math.isfinite(p_wall_incl) and p_wall_incl >= 0.0
                and math.isfinite(p_wall_excl) and p_wall_excl >= 0.0
                and math.isfinite(p_ws_incl) and p_ws_incl >= 0.0
                and math.isfinite(p_ws_excl) and p_ws_excl >= 0.0
                and p_wt >= 0
                and math.isfinite(p_peak) and p_peak >= 0.0
                and math.isfinite(p_loss)
            ):
                raise RuntimeError("Corrupted non-finite or negative timing/loss counters in resume checkpoint.")

            model.load_state_dict(ck["model_state_dict"], strict=True)
            opt.load_state_dict(ck["opt_state_dict"])
            _validate_all_finite_params(model)
            _validate_optimizer_state_finite(opt)
            loader.cursor = cursor
            _restore_rng_state(ck["rng_state"], device)
            start_step = next_step
            prior_wall_incl_s = p_wall_incl
            prior_wall_excl_s = p_wall_excl
            prior_warm_incl_s = p_ws_incl
            prior_warm_excl_s = p_ws_excl
            prior_warm_tokens = p_wt
            prior_peak_mb = p_peak
            prior_compiled_all = p_comp
            final_loss = p_loss
        finally:
            del ck
            gc.collect()
        _cleanup_resume_generations(resume_base, keep_path=r_path)
        print(f"  [Suite1 grn_v3] Resuming from step {start_step}/{total_steps} ({prior_wall_incl_s/60:.1f}m elapsed)", flush=True)
    else:
        _cleanup_resume_generations(resume_base, keep_path=None)

    compiled = False
    if use_compile:
        compiled = _try_compile_warmup(model, micro_bs=micro_bs, seq_len=seq_len, device=device, vocab_size=vocab_size)
    compiled_all_sessions = (prior_compiled_all and compiled) if start_step > 0 else compiled

    print(
        f"  [Suite1 grn_v3 ({n_heads - suite1_n_sem}R+{suite1_n_sem}S)] d={d_model} H={n_heads} L={n_layers} d_ff={dff} "
        f"| total={total_params/1e6:.2f}M non_emb={non_emb_params/1e6:.2f}M | compiled={compiled} "
        f"| steps={start_step}->{total_steps} ({total_steps*batch_tokens/1e6:.2f}M tok)",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t_seg_incl = time.time()
    t_seg_excl = t_seg_incl
    session_warm_step = min(start_step + warm_step, total_steps)
    t_warm_incl: float | None = None
    t_warm_excl: float | None = None
    run_loss, run_cnt = 0.0, 0
    model.train()

    for step in range(start_step, total_steps):
        if step == session_warm_step and t_warm_incl is None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_warm_incl = time.time()
            t_warm_excl = t_warm_incl

        lr = get_cosine_lr(step, total_steps, lr_max)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x, y = loader.next_batch(micro_bs)
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1))
            lv = float(loss.item())
            if not math.isfinite(lv):
                raise FloatingPointError(f"[Suite1 grn_v3] Non-finite loss {lv} at step {step + 1}")
            (loss / grad_accum).backward()
            step_loss += lv / grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

        run_loss += step_loss
        run_cnt += 1
        final_loss = step_loss

        if (step + 1) % log_every == 0 or (step + 1) == total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = time.time()
            total_wall_now = prior_wall_incl_s + (now - t_seg_incl)
            tok_done = (step + 1) * batch_tokens
            if t_warm_incl is not None and (step + 1) > session_warm_step:
                w_tok = prior_warm_tokens + ((step + 1) - session_warm_step) * batch_tokens
                w_sec = prior_warm_incl_s + (now - t_warm_incl)
                tok_s = w_tok / max(1e-6, w_sec)
            else:
                tok_s = tok_done / max(1e-6, total_wall_now)
            print(
                f"    step {step+1:5d}/{total_steps} | tok={tok_done/1e6:6.1f}M | loss={run_loss/run_cnt:.4f} "
                f"| lr={lr:.2e} | {tok_s/1e3:5.1f}k tok/s | elapsed={total_wall_now/60:.1f}m",
                flush=True,
            )
            run_loss, run_cnt = 0.0, 0

        if ckpt_every > 0 and (step + 1) % ckpt_every == 0 and (step + 1) < total_steps:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now_ck = time.time()
            cur_peak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
            max_peak_now = max(prior_peak_mb, cur_peak)
            _validate_all_finite_params(model)
            _validate_optimizer_state_finite(opt)

            # Generational save -> atomic JSON pointer commit -> prune previous generation (H01)
            gen_path = _resume_gen_path(resume_base, step + 1)
            seg_warm_tok = max(0, (step + 1) - session_warm_step) * batch_tokens if t_warm_incl is not None else 0
            r_sha = _atomic_torch_save(
                {
                    "manifest_hash": mhash,
                    "next_step": step + 1,
                    "cursor": int(loader.cursor),
                    "elapsed_wall_s": prior_wall_incl_s + (now_ck - t_seg_incl),
                    "elapsed_wall_excl_io_s": prior_wall_excl_s + (now_ck - t_seg_excl),
                    "warm_elapsed_s": prior_warm_incl_s + ((now_ck - t_warm_incl) if t_warm_incl is not None else 0.0),
                    "warm_elapsed_excl_io_s": prior_warm_excl_s + ((now_ck - t_warm_excl) if t_warm_excl is not None else 0.0),
                    "warm_tokens": prior_warm_tokens + seg_warm_tok,
                    "peak_vram_mb": max_peak_now,
                    "compiled_all_sessions": compiled_all_sessions,
                    "final_loss": final_loss,
                    "model_state_dict": model.state_dict(),
                    "opt_state_dict": opt.state_dict(),
                    "rng_state": _capture_rng_state(device),
                },
                gen_path,
            )
            ckpt_write_s = max(0.0, time.time() - now_ck)
            _locked_update_json(
                out_path,
                lambda doc: {
                    **doc,
                    "suite1_resume": {
                        "path": str(gen_path),
                        "sha256": r_sha,
                        "next_step": step + 1,
                        "manifest_hash": mhash,
                        "save_io_s": round(ckpt_write_s, 4),
                    },
                },
            )
            _cleanup_resume_generations(resume_base, keep_path=gen_path)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            io_dt = time.time() - now_ck
            # Exclude checkpoint I/O ONLY from *_excl timers; *_incl matches run_suite.py (M05)
            t_seg_excl += io_dt
            if t_warm_excl is not None:
                t_warm_excl += io_dt

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    end_now = time.time()
    tot_t_incl = prior_wall_incl_s + (end_now - t_seg_incl)
    tot_t_excl = prior_wall_excl_s + (end_now - t_seg_excl)
    total_warm_incl_s = prior_warm_incl_s + ((end_now - t_warm_incl) if t_warm_incl is not None else 0.0)
    total_warm_excl_s = prior_warm_excl_s + ((end_now - t_warm_excl) if t_warm_excl is not None else 0.0)
    total_warm_tok = prior_warm_tokens + (max(0, total_steps - session_warm_step) * batch_tokens if t_warm_incl is not None else 0)
    session_peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
    peak_mb = max(prior_peak_mb, session_peak_mb)
    steady_incl = (
        (total_warm_tok / max(1e-6, total_warm_incl_s))
        if total_warm_tok > 0
        else (total_steps * batch_tokens) / max(1e-6, tot_t_incl)
    )
    steady_excl = (
        (total_warm_tok / max(1e-6, total_warm_excl_s))
        if total_warm_tok > 0
        else (total_steps * batch_tokens) / max(1e-6, tot_t_excl)
    )
    _validate_all_finite_params(model)

    stats = {
        "mixer": "grn_v3",
        "n_relay_heads": n_heads - suite1_n_sem,
        "n_semantic_heads": suite1_n_sem,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "d_ff": dff,
        "seq_len": seq_len,
        "compiled": compiled_all_sessions,
        "compiled_last_session": compiled,
        "timing_protocol": "suite1_inclusive_steady",
        "warm_step": warm_step,
        "ckpt_every": ckpt_every,
        "total_params": total_params,
        "non_emb_params": non_emb_params,
        "tokens_trained": total_steps * batch_tokens,
        "final_train_loss": final_loss,
        "wall_time_s": round(tot_t_incl, 2),
        "wall_time_excl_io_s": round(tot_t_excl, 2),
        "steady_tok_s": round(steady_incl, 1),
        "steady_tok_s_excl_io": round(steady_excl, 1),
        "peak_vram_mb": peak_mb,
    }
    _validate_finite_tree(stats, "suite1.train")
    del opt
    model.clear_compiled_blocks()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, stats


def _integration_test_production_paths(device: torch.device, suite1_n_sem: int, mqar_n_sem: int) -> None:
    """Exercise manifest, compile warmup/rollback, crash-consistent resume, eval recovery, skip validation, and MQAR (M04)."""
    with tempfile.TemporaryDirectory(prefix="grn_v3_inttest_") as tmpd:
        td = Path(tmpd)
        out_p, ck_p, res_base, lock_p = _resolve_artifact_paths(
            suite1_n_sem, mqar_n_sem, results_dir=td, ckpt_dir=td / "ckpts"
        )
        s1_override = {
            "vocab_size": 256,
            "d_model": 96,
            "n_heads": 12,
            "n_layers": 2,
            "d_ff": 192,
            "seq_len": 32,
            "chunk_size": 16,
            "batch_tokens": 128,
            "micro_bs": 2,
            "total_steps": 4,
            "log_every": 2,
            "warm_step": 1,
            "ckpt_every": 2,
        }
        mq_override = {
            "steps": 2,
            "batch_size": 4,
            "eval_batches": 1,
            "seeds": [42],
            "tasks_kv": [128],
        }
        manifest = _build_manifest(
            device,
            cache_hash="inttest_cache",
            suite1_n_sem=suite1_n_sem,
            mqar_n_sem=mqar_n_sem,
            use_compile=False,
            suite1_cfg=s1_override,
            mqar_cfg=mq_override,
        )
        _validate_or_init_manifest(out_p, manifest)
        _validate_or_init_manifest(out_p, manifest)
        # M06: overriding steps changes manifest_hash and MUST be rejected against existing file
        alt_manifest = _build_manifest(
            device,
            cache_hash="inttest_cache",
            suite1_n_sem=suite1_n_sem,
            mqar_n_sem=mqar_n_sem,
            use_compile=False,
            suite1_cfg=s1_override,
            mqar_cfg={**mq_override, "steps": 3},
        )
        _check(alt_manifest["manifest_hash"] != manifest["manifest_hash"], "Override did not alter manifest_hash")
        try:
            _validate_or_init_manifest(out_p, alt_manifest)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Mismatched manifest failed to raise!")

        # 1. Test _try_compile_warmup failure rollback & numerical-NaN rollback (M04, L03)
        m_cmp = RelayLMV3(256, 96, 12, 2, 192, chunk_size=16, n_semantic_heads=suite1_n_sem).to(device)
        orig_w = {k: v.detach().clone() for k, v in m_cmp.state_dict().items()}
        orig_compile = m_cmp.compile_blocks

        def _boom_compile() -> None:
            with torch.no_grad():
                m_cmp.tok_emb.weight.add_(1.0)  # mutate weights before failure to verify rollback
            raise RuntimeError("simulated compile failure")

        m_cmp.compile_blocks = _boom_compile  # type: ignore[method-assign]
        _check(_try_compile_warmup(m_cmp, 2, 16, device, vocab_size=256) is False, "Expected rollback on compile failure")
        for k, v in orig_w.items():
            _check(torch.equal(m_cmp.state_dict()[k], v), f"Compile rollback failed to restore {k}")
        m_cmp.compile_blocks = orig_compile  # type: ignore[method-assign]
        # Numerical-NaN warmup rollback check (L03)
        def _nan_compile() -> None:
            m_cmp._compiled_blocks = [lambda x: x * float("nan") for _ in m_cmp.blocks]

        m_cmp.compile_blocks = _nan_compile  # type: ignore[method-assign]
        _check(_try_compile_warmup(m_cmp, 2, 16, device, vocab_size=256) is False, "Expected rollback on NaN warmup")
        for k, v in orig_w.items():
            _check(torch.equal(m_cmp.state_dict()[k], v), f"NaN warmup rollback failed to restore {k}")
        del m_cmp, orig_w

        # 2. Production Suite 1 path + crash-consistent generational resume + malformed pointer refusal (P4-H01)
        tiny_tokens = np.random.default_rng(0).integers(0, 256, size=4096, dtype=np.uint16)
        with _execution_lock(lock_p):
            m_first, st_first = train_v3_suite1(
                tiny_tokens, device=device, manifest=manifest, out_path=out_p, resume_base=res_base
            )
            gen2 = _resume_gen_path(res_base, 2)
            _check(gen2.exists(), "Committed generation step-2 checkpoint missing")
            # P4-H01: malformed suite1_resume (e.g. null) MUST raise and MUST NOT delete gen2!
            saved_resume = load_json(out_p)["suite1_resume"]
            _locked_update_json(out_p, lambda doc: {**doc, "suite1_resume": None})
            try:
                train_v3_suite1(tiny_tokens, device=device, manifest=manifest, out_path=out_p, resume_base=res_base)
            except RuntimeError:
                pass
            else:
                raise RuntimeError("Malformed null suite1_resume was not rejected!")
            _check(gen2.exists(), "Malformed suite1_resume caused deletion of recoverable checkpoint!")
            _locked_update_json(out_p, lambda doc: {**doc, "suite1_resume": saved_resume})

            # Simulate crash AFTER writing step-3 file BEFORE committing JSON pointer -> orphan ignored & GC'd
            orphan_gen = _resume_gen_path(res_base, 3)
            orphan_gen.write_bytes(b"corrupt_uncommitted_generation")
            m_resumed, st_resumed = train_v3_suite1(
                tiny_tokens, device=device, manifest=manifest, out_path=out_p, resume_base=res_base
            )
            _check(not orphan_gen.exists(), "Uncommitted orphan resume generation was not garbage-collected")
            max_w_diff = max(
                (p1.detach().float() - p2.detach().float()).abs().max().item()
                for p1, p2 in zip(m_first.parameters(), m_resumed.parameters())
            )
            _check(math.isfinite(max_w_diff) and max_w_diff < 1e-4, f"Resumed weights diverged: {max_w_diff:.2e}")

            # 3. Test actual _recover_pending_eval_model & _verify_completed_suite1 + H02/M03 rejection (M04)
            ck_sha = _atomic_torch_save(
                {
                    "mixer": "grn_v3",
                    "vocab_size": 256,
                    "d_model": 96,
                    "n_heads": 12,
                    "n_semantic_heads": suite1_n_sem,
                    "n_layers": 2,
                    "d_ff": 192,
                    "chunk_size": 16,
                    "manifest_hash": manifest["manifest_hash"],
                    "state_dict": m_resumed.state_dict(),
                },
                ck_p,
            )
            valid_rec = {
                "status": "trained_pending_eval",
                "manifest_hash": manifest["manifest_hash"],
                "train": st_resumed,
                "checkpoint": str(ck_p),
                "checkpoint_sha256": ck_sha,
            }
            # Missing or null SHA-256 MUST fail both helpers (H02)
            for bad_rec in ({**valid_rec, "checkpoint_sha256": None}, {k: v for k, v in valid_rec.items() if k != "checkpoint_sha256"}):
                for fn in (
                    lambda r=bad_rec: _verify_completed_suite1(r, ck_p, manifest),
                    lambda r=bad_rec: _recover_pending_eval_model(r, ck_p, manifest, device),
                ):
                    try:
                        fn()
                    except RuntimeError:
                        pass
                    else:
                        raise RuntimeError("Missing/null checkpoint_sha256 was silently accepted!")

            # Valid recovery reconstructs model and passes forward pass
            m_rec, _, rec_sha = _recover_pending_eval_model(valid_rec, ck_p, manifest, device)
            _check(rec_sha == ck_sha, "Recovered SHA mismatch")
            with torch.no_grad():
                x_ev = torch.randint(0, 256, (2, 16), device=device)
                diff_ev = (m_resumed(x_ev).float() - m_rec(x_ev).float()).abs().max().item()
                _check(diff_ev == 0.0, f"Recovered eval model output mismatch: {diff_ev}")
            _verify_completed_suite1({**valid_rec, "status": "done"}, ck_p, manifest)
            del m_first, m_resumed, m_rec

            # 4. Production MQAR path + stale summary rebuild on all-skipped re-run (L04)
            mq_res = run_mqar_probe(device, out_path=out_p, manifest=manifest)
            _check("mqar_128_s42" in mq_res.get("runs", {}), "MQAR integration failed to persist run")
            _check("train_loss" in mq_res["runs"]["mqar_128_s42"], "Canonical train_loss missing")
            # Inject stale summary key and verify all-skipped run prunes it (L04)
            _locked_update_json(
                out_p,
                lambda doc: {**doc, "mqar": {**doc["mqar"], "summary": {**doc["mqar"]["summary"], "mqar_999": {"stale": True}}}},
            )
            mq_res2 = run_mqar_probe(device, out_path=out_p, manifest=manifest)
            _check("mqar_999" not in mq_res2.get("summary", {}), "Stale MQAR summary was not pruned on all-skipped run")

    print(
        f"  [End-to-end production integration: manifest + compile rollback + crash-consistent resume "
        f"(diff={max_w_diff:.2e}) + pending-eval/completed validation + MQAR save/skip] PASS",
        flush=True,
    )


def verify_v3(
    device: torch.device,
    suite1_n_sem: int = 6,
    mqar_n_sem: int = 2,
    require_compile: bool = True,
) -> None:
    """Comprehensive Verification Gate for GatedRelayNetV3 (CPU or CUDA)."""
    print(
        f"=== GRN-v3 Verification Gate (device={device}, suite1_n_sem={suite1_n_sem}, "
        f"mqar_n_sem={mqar_n_sem}, require_compile={require_compile}) ===",
        flush=True,
    )
    is_cuda = device.type == "cuda"
    prev_mm = torch.backends.cuda.matmul.allow_tf32 if is_cuda else False
    prev_cu = torch.backends.cudnn.allow_tf32 if is_cuda else False
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        # 1. Strict FP32 matrix (ALWAYS includes dedicated H=12 case with suite1_n_sem)
        fp32_cases = [
            (2, 1, 64, 4, 16, 2, True),
            (2, 19, 80, 5, 32, 1, True),
            (2, 19, 80, 5, 32, 4, True),
            (2, 32, 64, 4, 32, 2, True),
            (2, 64, 64, 4, 32, 2, True),
            (2, 140, 128, 4, 32, 0, True),
            (2, 140, 128, 4, 32, 2, True),
            (2, 140, 128, 4, 32, 4, True),
            (2, 67, 64, 4, 16, 2, False),
            (1, 37, 32, 1, 16, 0, True),
            (1, 37, 32, 1, 16, 1, True),
            (1, 71, 192, 12, 32, suite1_n_sem, True),
        ]
        if mqar_n_sem not in (0, 2, 4):
            fp32_cases.append((2, 71, 128, 4, 32, mqar_n_sem, True))

        worst_y, worst_s = 0.0, 0.0
        for B, L, D, H, C, n_sem, uc in fp32_cases:
            sd, st_d, mc_d = _check_parity_case(device, B, L, D, H, C, n_sem, uc, "fp32", tol_y=1e-5, tol_s=1e-5)
            worst_y = max(worst_y, sd, mc_d)
            worst_s = max(worst_s, st_d)
        hs_str = "/".join(str(h) for h in sorted({c[3] for c in fp32_cases}))
        ns_str = "/".join(str(n) for n in sorted({c[1] for c in fp32_cases}))
        print(
            f"  [Strict FP32 matrix ({len(fp32_cases)} cases: N={ns_str}, H={hs_str}, conv T/F)] "
            f"max_y={worst_y:.2e} | max_state={worst_s:.2e} | causal=0.0e+00",
            flush=True,
        )

        # 2. Untouched-init Step-0/Step-1 grads + forward(detach_state T/F) + step(detach_state T/F) (L01)
        torch.manual_seed(0)
        layer = GatedRelayNetV3(128, 4, n_layers=4, chunk_size=16, n_semantic_heads=2).to(device)
        opt_g = torch.optim.AdamW(layer.parameters(), lr=1e-2)
        x0 = torch.randn(2, 20, 128, device=device, requires_grad=True)
        x1 = torch.randn(2, 20, 128, device=device, requires_grad=True)
        _, s0 = layer(x0, detach_state=False)
        _check(s0.S.requires_grad and s0.k_prev.requires_grad and s0.conv_hist.requires_grad, "forward(detach_state=False) dropped grad on state")
        y1, s1_det = layer(x1, state=s0, detach_state=True)
        _check(not s1_det.S.requires_grad and not s1_det.k_prev.requires_grad and not s1_det.conv_hist.requires_grad, "forward(detach_state=True) retained graph")
        y1.pow(2).mean().backward()
        _check(x0.grad is not None and torch.isfinite(x0.grad).all().item() and x0.grad.abs().max().item() > 0.0, "No cross-segment grad reached x0")
        for pn, p in layer.named_parameters():
            _check(p.grad is not None and torch.isfinite(p.grad).all().item(), f"Step-0 non-finite grad in {pn}")
            if pn == "write_a.weight":
                _check(p.grad.abs().max().item() == 0.0, "Expected exact-zero step-0 grad on write_a.weight under zero-init write_b")
            else:
                _check(p.grad.abs().max().item() > 0.0, f"Step-0 zero grad in {pn}")
        # Verify forward(detach_state=True) actually blocks gradient flow to originating input (L01)
        layer.zero_grad(set_to_none=True)
        xd0 = torch.randn(2, 16, 128, device=device, requires_grad=True)
        xd1 = torch.randn(2, 16, 128, device=device, requires_grad=True)
        _, sd0 = layer(xd0, detach_state=True)
        _check(not sd0.S.requires_grad and not sd0.k_prev.requires_grad and not sd0.conv_hist.requires_grad, "forward(detach_state=True) state requires_grad")
        yd1, _ = layer(xd1, state=sd0, detach_state=True)
        yd1.pow(2).mean().backward()
        _check(xd0.grad is None, "Grad leaked across forward(detach_state=True) boundary!")

        opt_g.step()
        opt_g.zero_grad(set_to_none=True)
        y2, _ = layer(torch.randn(2, 40, 128, device=device))
        y2.pow(2).mean().backward()
        for pn, p in layer.named_parameters():
            _check(
                p.grad is not None and torch.isfinite(p.grad).all().item() and p.grad.abs().max().item() > 0.0,
                f"Step-1 grad liveness failed for {pn}",
            )

        xt0 = torch.randn(2, 128, device=device, requires_grad=True)
        xt1 = torch.randn(2, 128, device=device, requires_grad=True)
        _, st_det = layer.step(xt0, detach_state=True)
        _check(not st_det.S.requires_grad and not st_det.k_prev.requires_grad and not st_det.conv_hist.requires_grad, "step(detach_state=True) retained graph")
        _, st_live = layer.step(xt0, detach_state=False)
        _check(st_live.S.requires_grad and st_live.k_prev.requires_grad and st_live.conv_hist.requires_grad, "step(detach_state=False) dropped grad on state")
        y_next, _ = layer.step(xt1, state=st_live, detach_state=False)
        y_next.pow(2).mean().backward()
        _check(xt0.grad is not None and torch.isfinite(xt0.grad).all().item() and xt0.grad.abs().max().item() > 0.0, "step(detach_state=False) failed to propagate grad to xt0")
        print("  [Untouched-init Step-0/Step-1 grads + forward/step detach_state T/F contracts] PASS", flush=True)

        # 3. CUDA mixed-precision parity + Suite-1 stress + real CUDA compile warmup check
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            for mode, tol_y, tol_s in (
                ("fp32_tf32", 2e-3, 1e-3),
                ("bf16_autocast", 5e-3, 2e-3),
                ("explicit_bf16", 5e-3, 2e-3),
            ):
                sd, st_d, mc_d = _check_parity_case(device, 2, 71, 80, 5, 16, 2, True, mode, tol_y=tol_y, tol_s=tol_s)
                print(f"  [CUDA {mode:14s}] step={sd:.2e} | state={st_d:.2e} | mc={mc_d:.2e} | causal=0.0e+00", flush=True)

            layer_bf = GatedRelayNetV3(768, 12, n_layers=12, chunk_size=64, n_semantic_heads=suite1_n_sem).to(device)
            xs = torch.randn(2, 1024, 768, device=device, requires_grad=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ys, st_s = layer_bf(xs)
                ys.float().pow(2).mean().backward()
            ok_bf = (
                torch.isfinite(ys).all().item()
                and torch.isfinite(st_s.S).all().item()
                and torch.isfinite(st_s.k_prev).all().item()
                and torch.isfinite(st_s.conv_hist).all().item()
                and all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in layer_bf.parameters())
            )
            _check(ok_bf, "BF16+TF32 Suite-1 stress check failed!")
            print(f"  [CUDA BF16+TF32 Suite-1 stress (d=768, H=12, n_sem={suite1_n_sem}, L=1024)] PASS", flush=True)

            # Real CUDA compile warmup check (binding when require_compile=True, P4-M04)
            if require_compile:
                m_cw = RelayLMV3(256, 96, 12, 2, 192, chunk_size=16, n_semantic_heads=suite1_n_sem).to(device)
                cw_ok = _try_compile_warmup(m_cw, micro_bs=2, seq_len=32, device=device, vocab_size=256)
                _check(cw_ok, "CUDA torch.compile warmup failed (pass --no-compile for eager-only verification)")
                print(f"  [CUDA torch.compile warmup check] PASS (compiled=True)", flush=True)
                del m_cw
                torch.cuda.empty_cache()
            else:
                print("  [CUDA torch.compile warmup check] SKIPPED (--no-compile eager-only verification)", flush=True)

        # 4. Parameter matching across all suite shapes
        for tag, (d, h, n_l, cs, n_s) in [
            ("Suite1", (768, 12, 12, 64, suite1_n_sem)),
            ("Suite3", (512, 8, 8, 64, 4)),
            ("Suite4", (256, 4, 4, 64, 2)),
            ("Suite5", (384, 6, 6, 64, 3)),
            ("Suite6", (128, 4, 2, 64, mqar_n_sem)),
        ]:
            dff, ne, base_ne = match_v3_dff(d, h, n_l, chunk_size=cs, n_semantic_heads=n_s)
            pct = 100.0 * (ne - base_ne) / base_ne
            print(f"  [{tag:6s} d={d},H={h}({h-n_s}R+{n_s}S),L={n_l}] d_ff={dff} | non_emb={ne:,} vs GRN={base_ne:,} ({pct:+.2f}%)", flush=True)

        # 5. Real end-to-end production integration test
        _integration_test_production_paths(device, suite1_n_sem=suite1_n_sem, mqar_n_sem=mqar_n_sem)
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cu
    print("=== GRN-v3 Verification Gate PASSED ===\n", flush=True)


def _fmt_num(v: Any, fmt: str) -> str:
    if v is None:
        return "   n/a"
    try:
        fv = float(v)
        if not math.isfinite(fv):
            return "   n/a"
        return format(fv, fmt)
    except (TypeError, ValueError):
        return "   n/a"


def print_scorecard(v3_s1: dict[str, Any], v3_label: str = "grn_v3") -> None:
    """Print head-to-head Go/No-Go scorecard vs Suite 1 baselines and GRN-v2a (baseline-matching inclusive tok/s)."""
    s1 = load_json(RESULTS_DIR / "suite1.json")
    v2 = load_json(RESULTS_DIR / "grn_v2a_validation.json")
    rows: list[tuple[str, dict[str, Any]]] = []
    for k in ("transformer", "gdn2", "falcon1", "grn"):
        rec = s1.get("runs", {}).get(k)
        if isinstance(rec, dict) and rec.get("status") == "done":
            rows.append((k, rec))
    v2_s1 = v2.get("suite1")
    if isinstance(v2_s1, dict) and v2_s1.get("status") == "done":
        rows.append(("grn_v2a", v2_s1))
    if isinstance(v3_s1, dict) and v3_s1.get("status") == "done":
        rows.append((v3_label, v3_s1))

    print("\n================ SUITE 1 GO/NO-GO SCORECARD ================", flush=True)
    print(
        f"{'Model':12s} | {'ValPPL':6s} | {'32K':6s} | {'Bigram':6s} | {'Copy2K':6s} | "
        f"{'WT103':6s} | {'LAM_PPL':7s} | {'LAM%':5s} | {'PIQA':5s} | {'HS':5s} | {'WG':5s} | {'ARC-E':5s} | {'tok/s':6s}",
        flush=True,
    )
    print("-" * 124, flush=True)
    for name, d in rows:
        val_d = d.get("val", {}) or {}
        ex_d = (d.get("extrapolation", {}) or {}).get("32768", {}) or {}
        cp_d = (d.get("copy_probe", {}) or {}).get("2048", {}) or {}
        wt_d = d.get("wikitext103", {}) or {}
        lam_d = d.get("lambada", {}) or {}
        zs = d.get("zeroshot", {}) or {}
        tr = d.get("train", {}) or {}

        val_ppl = _fmt_num(val_d.get("val_ppl"), "6.2f")
        p32k = _fmt_num(ex_d.get("ppl"), "6.2f")
        big = f"{_fmt_opt(val_d.get('bigram_ind_loss')):>6s}"
        cp2k = _fmt_num(cp_d.get("loss"), "6.3f")
        wt = _fmt_num(wt_d.get("ppl"), "6.2f")
        lp = _fmt_num(lam_d.get("ppl"), "7.1f")
        la_raw = lam_d.get("acc")
        la = _fmt_num(None if la_raw is None else float(la_raw) * 100.0, "5.1f")
        piqa_raw = (zs.get("piqa") or {}).get("acc_norm")
        hs_raw = (zs.get("hellaswag") or {}).get("acc_norm")
        wg_raw = (zs.get("winogrande") or {}).get("acc_norm")
        arc_raw = (zs.get("arc_easy") or {}).get("acc_norm")
        piqa = _fmt_num(None if piqa_raw is None else float(piqa_raw) * 100.0, "5.1f")
        hs = _fmt_num(None if hs_raw is None else float(hs_raw) * 100.0, "5.1f")
        wg = _fmt_num(None if wg_raw is None else float(wg_raw) * 100.0, "5.1f")
        arc = _fmt_num(None if arc_raw is None else float(arc_raw) * 100.0, "5.1f")
        ts_raw = tr.get("steady_tok_s", tr.get("tok_s"))
        ts = (_fmt_num(float(ts_raw) / 1e3, "5.1f") + "k") if ts_raw is not None else "   n/a"
        print(
            f"{name:12s} | {val_ppl} | {p32k} | {big} | {cp2k} | "
            f"{wt} | {lp} | {la} | {piqa} | {hs} | {wg} | {arc} | {ts}",
            flush=True,
        )
    print("============================================================\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="GRN-v3 Dual-Lag Go/No-Go Probe")
    parser.add_argument("--verify", action="store_true", help="Run comprehensive Verification Gate")
    parser.add_argument("--cpu", action="store_true", help="Run standalone --verify on CPU")
    parser.add_argument("--mqar", action="store_true", help="Run exact Suite 6 MQAR-64 & MQAR-128 (3 seeds) on GPU 1")
    parser.add_argument("--suite1", action="store_true", help="Run exact Suite 1 300.02M-token probe on GPU 1")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile (enabled by default for Suite 1)")
    parser.add_argument("--suite1-n-sem", type=int, default=6, help="Lag-0 semantic heads for Suite 1 H=12 (default: 6)")
    parser.add_argument("--mqar-n-sem", type=int, default=2, help="Lag-0 semantic heads for MQAR H=4 (default: 2)")
    args = parser.parse_args()

    if not (args.verify or args.mqar or args.suite1):
        parser.error("Specify at least one of --verify, --mqar, --suite1.")
    if args.cpu and (not args.verify or args.mqar or args.suite1):
        parser.error("--cpu is supported only with standalone --verify.")
    if not (0 <= args.suite1_n_sem <= 12):
        parser.error(f"--suite1-n-sem must be in [0, 12], got {args.suite1_n_sem}.")
    if not (0 <= args.mqar_n_sem <= 4):
        parser.error(f"--mqar-n-sem must be in [0, 4], got {args.mqar_n_sem}.")

    use_compile = not args.no_compile
    if args.cpu or (args.verify and not args.mqar and not args.suite1 and not torch.cuda.is_available()):
        verify_v3(torch.device("cpu"), suite1_n_sem=args.suite1_n_sem, mqar_n_sem=args.mqar_n_sem, require_compile=False)
        return

    device = setup_and_verify_gpu("gpu1")
    cache_hash = verify_cache_manifest(CACHE_DIR)

    if args.verify:
        verify_v3(device, suite1_n_sem=args.suite1_n_sem, mqar_n_sem=args.mqar_n_sem, require_compile=use_compile)

    if not (args.mqar or args.suite1):
        return

    out_path, ck_file, resume_base, lock_path = _resolve_artifact_paths(args.suite1_n_sem, args.mqar_n_sem)
    manifest = _build_manifest(device, cache_hash, args.suite1_n_sem, args.mqar_n_sem, use_compile)
    v3_label = "grn_v3" if args.suite1_n_sem == 6 else f"grn_v3_s{args.suite1_n_sem}"

    with _execution_lock(lock_path):
        _validate_or_init_manifest(out_path, manifest)

        if args.mqar:
            print("================ GRN-v3 MQAR-64 & MQAR-128 (EXACT SUITE 6, 3 SEEDS) ================", flush=True)
            run_mqar_probe(device, out_path=out_path, manifest=manifest)

        if args.suite1:
            doc_now = load_json(out_path)
            if "suite1" in doc_now:
                existing_s1 = doc_now["suite1"]
                if not isinstance(existing_s1, dict):
                    raise RuntimeError(f"Malformed existing 'suite1' record in {out_path}: {type(existing_s1).__name__}")
                if existing_s1.get("manifest_hash") != manifest["manifest_hash"]:
                    raise RuntimeError(
                        f"Existing Suite 1 record manifest_hash={existing_s1.get('manifest_hash')!r} "
                        f"!= expected {manifest['manifest_hash']!r}; refusing to overwrite or retrain."
                    )
                if existing_s1.get("status") not in ("done", "trained_pending_eval"):
                    raise RuntimeError(f"Unexpected existing Suite 1 status={existing_s1.get('status')!r} in {out_path}")
            else:
                existing_s1 = None

            if existing_s1 is not None and existing_s1["status"] == "done":
                _verify_completed_suite1(existing_s1, ck_file, manifest)
                print(f"[SKIP Suite1 {v3_label}] verified complete in {out_path}", flush=True)
                print_scorecard(existing_s1, v3_label=v3_label)
                return

            print("\n================ GRN-v3 SUITE 1 PROBE (125M/87M, 300.02M TOK) ================", flush=True)
            train_mm, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)

            m1: RelayLMV3
            st1: dict[str, Any]
            ckpt_sha256: str
            if existing_s1 is not None and existing_s1["status"] == "trained_pending_eval":
                print(f"  [Suite1 {v3_label}] Recovering verified checkpoint for eval: {ck_file}", flush=True)
                m1, st1, ckpt_sha256 = _recover_pending_eval_model(existing_s1, ck_file, manifest, device)
            else:
                m1, st1 = train_v3_suite1(
                    train_mm,
                    device=device,
                    manifest=manifest,
                    out_path=out_path,
                    resume_base=resume_base,
                )
                s1_cfg = manifest["suite1_cfg"]
                ckpt_sha256 = _atomic_torch_save(
                    {
                        "mixer": "grn_v3",
                        "vocab_size": int(s1_cfg["vocab_size"]),
                        "d_model": int(s1_cfg["d_model"]),
                        "n_heads": int(s1_cfg["n_heads"]),
                        "n_semantic_heads": m1.n_semantic_heads,
                        "n_layers": int(s1_cfg["n_layers"]),
                        "d_ff": m1.d_ff,
                        "chunk_size": int(s1_cfg["chunk_size"]),
                        "manifest_hash": manifest["manifest_hash"],
                        "state_dict": m1.state_dict(),
                    },
                    ck_file,
                )
                pending_rec = {
                    "status": "trained_pending_eval",
                    "manifest_hash": manifest["manifest_hash"],
                    "train": st1,
                    "checkpoint": str(ck_file),
                    "checkpoint_sha256": ckpt_sha256,
                }
                _locked_update_json(out_path, lambda doc: {**doc, "suite1": pending_rec})

            val1 = eval_val_and_bigram(m1, val_arr, seq_len=1024, batch_size=8, device=device)
            cp1 = eval_copy_probe(m1, val_arr, lengths=(512, 1024, 2048), n_samples=16, device=device)
            ex1 = eval_length_extrapolation(m1, val_arr, lengths=(1024, 2048, 4096, 8192, 16384, 32768), device=device)
            wt1 = eval_wikitext103(m1, wiki_arr, seq_len=1024, batch_size=8, device=device)
            lam1 = eval_lambada(m1, lambada_items, max_seq_len=1024, batch_size=16, device=device)
            zs1 = eval_zeroshot_benchmarks(m1, CACHE_DIR, max_seq_len=1024, batch_size=32, device=device)

            done_rec = {
                "status": "done",
                "manifest_hash": manifest["manifest_hash"],
                "train": st1,
                "checkpoint": str(ck_file),
                "checkpoint_sha256": ckpt_sha256,
                "val": val1,
                "copy_probe": cp1,
                "extrapolation": ex1,
                "wikitext103": wt1,
                "lambada": lam1,
                "zeroshot": zs1,
            }
            _validate_finite_tree(done_rec, "suite1")
            _locked_update_json(out_path, lambda doc: {k: v for k, v in {**doc, "suite1": done_rec}.items() if k != "suite1_resume"})
            _cleanup_resume_generations(resume_base, keep_path=None)

            print_scorecard(done_rec, v3_label=v3_label)
            del m1
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

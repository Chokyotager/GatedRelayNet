"""Official NVIDIA GatedDeltaNet-2 (NVlabs/GatedDeltaNet-2) Wrapper & Verification Gate.

Directly imports and runs NVIDIA's unmodified `lit_gpt/gdn2.py` (`GatedDeltaNet2`) and
`lit_gpt/gdn2_ops/` (`chunk_gdn2`, `fused_recurrent_gdn2`) from the pinned upstream checkout
at `third_party/NVlabs_GatedDeltaNet2` (commit `de8476de0fecae08fc16f0bf3154900244c61c73`),
wrapped inside the exact shared `RelayLM` backbone (tied token embeddings, pre-norm RMSNorm,
SwiGLU FFN with `d_ff` adjusted to match GRN-v3's non-embedding parameter count within <=0.35%).

Preserves every official NVlabs GDN-2 mixer detail verbatim:
  - Dense independent erase (`b_proj: D -> D`) and write (`w_proj: D -> D`) projections
  - Learned per-head log-decay scale (`A_log`, `_no_weight_decay=True`)
  - Per-channel decay biases (`dt_bias`, `_no_weight_decay=True`)
  - Factorized decay projection (`f_proj: D -> E -> D`)
  - Factorized output gate projection (`g_proj: D -> E -> D`, second layer biased)
  - Depthwise `ShortConvolution` (`conv_size=4, bias=False, activation="silu"`) on q, k, v
  - `FusedRMSNormSwishGate(head_dim, eps=1e-5)` output normalization & gating
  - Official `GatedDeltaNet2._initialize_weights` (`xavier_uniform_(gain=2**-2.5)`, zero bias)
  - Official `chunk_gdn2` / `fused_recurrent_gdn2` Triton kernels (including default `beta_guard=True`,
    `use_qk_l2norm_in_kernel=True`, `scale = head_dim**-0.5`, `allow_neg_eigval=False`)
  - Zero extra stabilization constraints or hyperparameter tuning beyond upstream NVlabs code.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import importlib.machinery
import inspect
import math
from pathlib import Path
import subprocess
import sys
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from mixers import RMSNorm, SwiGLU
from v3_ablations import build_v3_lm

REPO_ROOT = Path(__file__).resolve().parent
NVLABS_GDN2_DIR = REPO_ROOT / "third_party" / "NVlabs_GatedDeltaNet2"
PINNED_NVLABS_COMMIT = "de8476de0fecae08fc16f0bf3154900244c61c73"
_DEDICATED_PKG_NAME = "_nvlabs_gdn2_pinned"

# Upstream beta-guard constants (chunk_gdn2.py lines 90-91)
_GUARD_MARGIN = 1.0 / 32.0
_GUARD_QUANT_TOL_MULT = 4.0

# Cached imported symbols from upstream NVlabs/GatedDeltaNet-2
_NVLABS_CACHE: dict[str, Any] = {}


def verify_triton_block_ptr_runtime() -> dict[str, str]:
    """Validate that the active Python/Triton/FLA runtime supports `tl.make_block_ptr` needed by NVlabs GDN-2."""
    import fla
    import triton
    import triton.language as tl

    triton_ver = getattr(triton, "__version__", "0.0.0")
    parts = []
    for tok in triton_ver.split(".")[:2]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    ver_tuple = tuple(parts) if len(parts) == 2 else (0, 0)

    # Triton >= 3.9 removed `tl.make_block_ptr` in favor of tensor descriptors; NVlabs pinned chunk_gdn2 uses it.
    if ver_tuple >= (3, 9) or not hasattr(tl, "make_block_ptr"):
        raise RuntimeError(
            f"Incompatible Triton version {triton_ver}: official NVlabs chunk_gdn2.py requires `tl.make_block_ptr` "
            f"(removed in Triton 3.9). Run using the dedicated `grn-gdn2` environment "
            f"(`/home/hilbert/miniconda3/envs/grn-gdn2/bin/python`, torch==2.9.0+cu128, triton==3.5.0)."
        )
    src = inspect.getsource(tl.make_block_ptr)
    if "Block pointers have been removed" in src:
        raise RuntimeError(
            f"Active Triton ({triton_ver}) stubbed out `tl.make_block_ptr`. Use the `grn-gdn2` environment."
        )
    return {
        "torch_version": torch.__version__,
        "triton_version": triton_ver,
        "cuda_version": str(torch.version.cuda),
        "fla_version": getattr(fla, "__version__", "unknown"),
    }


def verify_nvlabs_checkout(require_clean: bool = True) -> dict[str, str]:
    """Verify upstream NVlabs/GatedDeltaNet-2 repo is present, at pinned commit, and unmodified."""
    if not NVLABS_GDN2_DIR.is_dir():
        raise FileNotFoundError(
            f"Missing official NVlabs/GatedDeltaNet-2 checkout at {NVLABS_GDN2_DIR}. "
            f"Clone https://github.com/NVlabs/GatedDeltaNet-2 and checkout {PINNED_NVLABS_COMMIT}."
        )
    commit = subprocess.check_output(
        ["git", "-C", str(NVLABS_GDN2_DIR), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != PINNED_NVLABS_COMMIT:
        raise RuntimeError(
            f"NVlabs/GatedDeltaNet-2 commit mismatch: got {commit}, expected {PINNED_NVLABS_COMMIT}"
        )
    if require_clean:
        status = subprocess.check_output(
            ["git", "-C", str(NVLABS_GDN2_DIR), "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()
        if status:
            raise RuntimeError(f"NVlabs/GatedDeltaNet-2 checkout has local modifications:\n{status}")

    gdn2_sha = hashlib.sha256((NVLABS_GDN2_DIR / "lit_gpt" / "gdn2.py").read_bytes()).hexdigest()
    chunk_sha = hashlib.sha256(
        (NVLABS_GDN2_DIR / "lit_gpt" / "gdn2_ops" / "chunk_gdn2.py").read_bytes()
    ).hexdigest()
    rec_sha = hashlib.sha256(
        (NVLABS_GDN2_DIR / "lit_gpt" / "gdn2_ops" / "fused_recurrent_gdn2.py").read_bytes()
    ).hexdigest()
    return {
        "repo_url": "https://github.com/NVlabs/GatedDeltaNet-2",
        "commit": commit,
        "gdn2_py_sha256": gdn2_sha,
        "chunk_gdn2_py_sha256": chunk_sha,
        "fused_recurrent_gdn2_py_sha256": rec_sha,
    }


def _install_fla_compat_aliases() -> None:
    """Install minimal module-path aliases for flash-linear-attention >=0.6.1 without modifying NVlabs source.

    In `flash-linear-attention==0.6.1`, three upstream symbols were relocated:
      1. `fla.modules.l2norm` -> `fla.modules.norm.l2norm`
      2. `fla.ops.kda.chunk_bwd.chunk_kda_bwd_dAv` -> `fla.ops.kda.chunk_bwd_o.chunk_kda_bwd_dAv`
      3. `fla.ops.kda.gate.kda_gate_chunk_cumsum` -> `chunk_local_cumsum(kda_gate_fwd(...))`
         (note: `lit_gpt/gdn2.py` passes `use_gate_in_kernel=False`, so this symbol is imported but unused)
    """
    try:
        importlib.import_module("fla.modules.l2norm")
    except ModuleNotFoundError as exc:
        if exc.name != "fla.modules.l2norm":
            raise
        import fla.modules.norm.l2norm as _fla_l2norm
        sys.modules["fla.modules.l2norm"] = _fla_l2norm

    import fla.ops.kda.chunk_bwd as _fla_kda_bwd
    if not hasattr(_fla_kda_bwd, "chunk_kda_bwd_dAv"):
        import fla.ops.kda.chunk_bwd_o as _fla_kda_bwd_o
        _fla_kda_bwd.chunk_kda_bwd_dAv = _fla_kda_bwd_o.chunk_kda_bwd_dAv

    import fla.ops.kda.gate as _fla_kda_gate
    if not hasattr(_fla_kda_gate, "kda_gate_chunk_cumsum"):
        from fla.ops.utils import chunk_local_cumsum

        def _kda_gate_chunk_cumsum(
            g: Tensor,
            A_log: Tensor,
            dt_bias: Tensor | None = None,
            scale: float | None = None,
            chunk_size: int = 64,
            cu_seqlens: Tensor | None = None,
            chunk_indices: Tensor | None = None,
            lower_bound: float | None = None,
        ) -> Tensor:
            yg = _fla_kda_gate.kda_gate_fwd(
                g=g, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound
            )
            return chunk_local_cumsum(
                g=yg,
                scale=scale,
                chunk_size=chunk_size,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )

        _fla_kda_gate.kda_gate_chunk_cumsum = _kda_gate_chunk_cumsum


def load_official_gdn2() -> dict[str, Any]:
    """Load unmodified upstream `GatedDeltaNet2`, `chunk_gdn2`, and `fused_recurrent_gdn2` in an isolated namespace."""
    if _NVLABS_CACHE:
        return _NVLABS_CACHE

    rt = verify_triton_block_ptr_runtime()
    prov = verify_nvlabs_checkout(require_clean=True)
    _install_fla_compat_aliases()

    # Load under a dedicated namespace package with a proper ModuleSpec so we never collide
    # with any caller-side `lit_gpt` package and never execute `lit_gpt/__init__.py` (which imports `flash_attn`).
    lit_gpt_path = (NVLABS_GDN2_DIR / "lit_gpt").resolve()
    spec = importlib.machinery.ModuleSpec(_DEDICATED_PKG_NAME, loader=None, is_package=True)
    spec.submodule_search_locations = [str(lit_gpt_path)]
    pkg = types.ModuleType(_DEDICATED_PKG_NAME)
    pkg.__spec__ = spec
    pkg.__path__ = [str(lit_gpt_path)]
    pkg.__package__ = _DEDICATED_PKG_NAME
    sys.modules[_DEDICATED_PKG_NAME] = pkg

    gdn2_mod = importlib.import_module(f"{_DEDICATED_PKG_NAME}.gdn2")
    chunk_mod = importlib.import_module(f"{_DEDICATED_PKG_NAME}.gdn2_ops.chunk_gdn2")
    rec_mod = importlib.import_module(f"{_DEDICATED_PKG_NAME}.gdn2_ops.fused_recurrent_gdn2")

    # Verify every resolved module path lives strictly inside our pinned NVlabs checkout
    expected_files = {
        gdn2_mod: (lit_gpt_path / "gdn2.py").resolve(),
        chunk_mod: (lit_gpt_path / "gdn2_ops" / "chunk_gdn2.py").resolve(),
        rec_mod: (lit_gpt_path / "gdn2_ops" / "fused_recurrent_gdn2.py").resolve(),
    }
    for mod, exp_file in expected_files.items():
        actual = Path(getattr(mod, "__file__", "")).resolve()
        if actual != exp_file:
            raise RuntimeError(f"Resolved official module path mismatch: {actual} != {exp_file}")

    from fla.models.utils import Cache

    _NVLABS_CACHE.update(
        {
            "provenance": prov,
            "runtime": rt,
            "GatedDeltaNet2": gdn2_mod.GatedDeltaNet2,
            "chunk_gdn2": chunk_mod.chunk_gdn2,
            "fused_recurrent_gdn2": rec_mod.fused_recurrent_gdn2,
            "Cache": Cache,
        }
    )
    return _NVLABS_CACHE


@dataclass
class OfficialGDN2State:
    """Streaming state for `OfficialGDN2Mixer`, compatible with `evals.mean_state_frobenius_norm`."""

    S: Tensor  # (B, num_v_heads, head_k_dim, head_v_dim), float32
    conv_state: tuple[Tensor | None, Tensor | None, Tensor | None]
    offset: int = 0
    has_state: bool = False


class OfficialGDN2Mixer(nn.Module):
    """Thin adapter around unmodified NVlabs `GatedDeltaNet2` matching the `RelayLM` mixer interface."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        layer_idx: int,
        expand_v: float = 1.0,
        use_short_conv: bool = True,
        allow_neg_eigval: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        loaded = load_official_gdn2()
        GatedDeltaNet2 = loaded["GatedDeltaNet2"]
        self._Cache = loaded["Cache"]

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.layer_idx = int(layer_idx)

        # Use local slot 0 on the inner mixer so each mixer owns a clean one-slot Cache adapter
        # (works with any FLA Cache version AND prevents torch.compile recompiles per layer_idx).
        self.gdn2 = GatedDeltaNet2(
            hidden_size=d_model,
            expand_v=expand_v,
            head_dim=self.head_dim,
            num_heads=n_heads,
            num_v_heads=None,
            mode="chunk",
            use_short_conv=use_short_conv,
            allow_neg_eigval=allow_neg_eigval,
            conv_size=conv_size,
            conv_bias=conv_bias,
            layer_idx=0,
            norm_eps=norm_eps,
        )

    def init_state(self, batch_size: int, device: torch.device | None = None) -> OfficialGDN2State:
        dev = device if device is not None else self.gdn2.o_proj.weight.device
        return OfficialGDN2State(
            S=torch.zeros(
                batch_size,
                self.gdn2.num_v_heads,
                self.gdn2.head_k_dim,
                self.gdn2.head_v_dim,
                dtype=torch.float32,
                device=dev,
            ),
            conv_state=(None, None, None),
            offset=0,
            has_state=False,
        )

    def _build_cache(self, state: OfficialGDN2State | None) -> Any:
        cache = self._Cache()
        if state is not None and state.has_state:
            # Always clone incoming conv_state tensors so FLA's in-place 1-token decode path
            # never mutates a caller's saved prefix state (supports branching from shared prefixes).
            cloned_cs = tuple(c.clone() if c is not None else None for c in state.conv_state)
            cache.update(
                recurrent_state=state.S.clone(),
                conv_state=cloned_cs,
                layer_idx=0,
                offset=state.offset,
            )
        return cache

    def _extract_state(self, cache: Any, detach_state: bool) -> OfficialGDN2State:
        entry = cache[0]
        rec = entry["recurrent_state"]
        cs = entry["conv_state"]
        if detach_state:
            rec = rec.detach()
            if cs is not None:
                cs = tuple(c.detach() if c is not None else None for c in cs)
        if cs is None:
            cs = (None, None, None)
        return OfficialGDN2State(
            S=rec,
            conv_state=cs,
            offset=int(cache.get_seq_length(0)),
            has_state=True,
        )

    def _check_grad_dispatch_contract(self, x: Tensor) -> None:
        """Prevent silent gradient drop when eval mode + grad enabled + q_len <= 64 hits inference-only fused_recurrent."""
        if torch.is_grad_enabled() and (not self.gdn2.training) and x.shape[1] <= 64:
            raise RuntimeError(
                f"Official NVlabs GatedDeltaNet2 dispatches eval inputs with q_len={x.shape[1]} <= 64 to "
                f"inference-only `fused_recurrent_gdn2` (which drops gradients). "
                f"Call `.train()` for differentiation or wrap inference in `torch.no_grad()`."
            )

    def forward_train(self, x: Tensor) -> Tensor:
        """Fast stateless forward matching training mode (no cache allocation)."""
        self._check_grad_dispatch_contract(x)
        y, _, _ = self.gdn2(x, attention_mask=None, past_key_values=None, use_cache=False)
        return y

    def forward(
        self,
        x: Tensor,
        state: OfficialGDN2State | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, OfficialGDN2State]:
        self._check_grad_dispatch_contract(x)
        cache = self._build_cache(state)
        y, _, cache = self.gdn2(x, attention_mask=None, past_key_values=cache, use_cache=True)
        new_state = self._extract_state(cache, detach_state=detach_state)
        return y, new_state

    def step(
        self,
        x_t: Tensor,
        state: OfficialGDN2State | None = None,
    ) -> tuple[Tensor, OfficialGDN2State]:
        squeeze_seq = x_t.ndim == 2
        x_in = x_t.unsqueeze(1) if squeeze_seq else x_t
        y, new_state = self.forward(x_in, state=state, detach_state=True)
        out = y[:, 0] if squeeze_seq else y
        return out, new_state


class OfficialGDN2Block(nn.Module):
    """Shared RelayLM Pre-Norm Block with Official NVlabs GDN-2 mixer + SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = OfficialGDN2Mixer(d_model=d_model, n_heads=n_heads, layer_idx=layer_idx)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff, n_layers=n_layers)

    def forward_train(self, x: Tensor) -> Tensor:
        x = x + self.mixer.forward_train(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

    def forward(
        self,
        x: Tensor,
        state: OfficialGDN2State | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, OfficialGDN2State]:
        h, new_state = self.mixer(self.norm1(x), state=state, detach_state=detach_state)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, new_state

    def step(self, x_t: Tensor, state: OfficialGDN2State | None = None) -> tuple[Tensor, OfficialGDN2State]:
        h, new_state = self.mixer.step(self.norm1(x_t), state=state)
        x_t = x_t + h
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, new_state


class OfficialGDN2LM(nn.Module):
    """Shared-backbone autoregressive LM using unmodified official NVlabs `GatedDeltaNet2`."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.mixer_name = "gdn2_official"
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
                OfficialGDN2Block(d_model, n_heads, d_ff, n_layers, layer_idx=li)
                for li in range(n_layers)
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

    def init_states(self, batch_size: int, device: torch.device | None = None) -> list[OfficialGDN2State]:
        return [blk.mixer.init_state(batch_size, device=device) for blk in self.blocks]

    def forward_hidden(
        self,
        input_ids: Tensor,
        states: list[OfficialGDN2State] | None = None,
        detach_state: bool = True,
        return_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[OfficialGDN2State]]:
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

        new_states: list[OfficialGDN2State] = []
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
        states: list[OfficialGDN2State] | None = None,
        detach_state: bool = True,
        return_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[OfficialGDN2State]]:
        out = self.forward_hidden(
            input_ids, states=states, detach_state=detach_state, return_states=return_states
        )
        if return_states:
            h, new_states = out
            return self.lm_head(h), new_states
        return self.lm_head(out)

    def step(
        self, token_id: Tensor, states: list[OfficialGDN2State] | None = None
    ) -> tuple[Tensor, list[OfficialGDN2State]]:
        x = self.tok_emb(token_id)
        if states is None:
            states = self.init_states(x.shape[0], device=x.device)
        new_states: list[OfficialGDN2State] = []
        for idx, blk in enumerate(self.blocks):
            x, nst = blk.step(x, state=states[idx])
            new_states.append(nst)
        logits = self.lm_head(self.norm_f(x))
        return logits, new_states


def compute_official_gdn2_dff(
    vocab_size: int = 50_304,
    d_model: int = 768,
    n_heads: int = 12,
    n_layers: int = 12,
    max_rel_err: float = 0.0035,
) -> tuple[int, int, int, float]:
    """Match GRN-v3's non-embedding parameter count within `max_rel_err` (default 0.35%), without disturbing RNG."""
    with torch.random.fork_rng(devices=[]):
        with torch.device("meta"):
            grn_v3 = build_v3_lm("grn_v3", vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers)
        _, grn_non_emb = grn_v3.count_params()

        probe_mixer = OfficialGDN2Mixer(d_model=d_model, n_heads=n_heads, layer_idx=0)
        mixer_params = sum(p.numel() for p in probe_mixer.parameters())
        del probe_mixer

    norm_params = n_layers * 2 * d_model + d_model
    raw_dff = (grn_non_emb - norm_params - n_layers * mixer_params) / (3.0 * n_layers * d_model)

    best_dff = None
    best_non_emb = 0
    best_err = float("inf")
    for gran in (16, 8, 4):
        cand_dff = max(gran, int(round(raw_dff / gran) * gran))
        cand_non_emb = n_layers * (mixer_params + 3 * d_model * cand_dff) + norm_params
        err = abs(cand_non_emb - grn_non_emb) / grn_non_emb
        if err < best_err:
            best_dff, best_non_emb, best_err = cand_dff, cand_non_emb, err
        if err <= max_rel_err:
            break

    assert best_dff is not None
    if best_err > max_rel_err:
        raise RuntimeError(
            f"Failed to match official GDN-2 non-emb params within {max_rel_err*100:.2f}% of GRN-v3: "
            f"{best_non_emb:,} vs {grn_non_emb:,} (rel_err={best_err*100:.4f}%)"
        )
    return best_dff, best_non_emb, grn_non_emb, best_err


def build_official_gdn2_lm(
    vocab_size: int = 50_304,
    d_model: int = 768,
    n_heads: int = 12,
    n_layers: int = 12,
    grad_checkpointing: bool = False,
    d_ff: int | None = None,
) -> OfficialGDN2LM:
    if d_ff is None:
        d_ff, _, _, _ = compute_official_gdn2_dff(
            vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers
        )
    return OfficialGDN2LM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        grad_checkpointing=grad_checkpointing,
    )


def make_official_gdn2_optimizer(
    model: OfficialGDN2LM, lr: float, weight_decay: float = 0.1
) -> torch.optim.AdamW:
    """Shared AdamW optimizer respecting `_no_weight_decay` on `A_log` & `dt_bias` plus 1D/norm/bias rules."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            getattr(p, "_no_weight_decay", False)
            or p.ndim < 2
            or "norm" in name
            or "bias" in name
            or "conv_weight" in name
        ):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available())


def _ref_beta_guard_exact(
    k_norm: Tensor, b: Tensor, g: Tensor, storage_dtype: torch.dtype
) -> tuple[Tensor, int, int]:
    """Exact reference of NVlabs `_gdn2_beta_guard_fwd_kernel` (chunk_gdn2.py lines 183-235),
    including actual squared norm `n`, `1 - 1/32` margin, storage-dtype quantization retest, and scalar fallback.

    Returns `(b_safe_fp64, n_projected_rows, n_scalar_fallback_rows)`.
    """
    k64 = k_norm.double()
    b64 = b.to(storage_dtype).double()
    g64 = g.double()

    k2 = k64 * k64
    n = k2.sum(dim=-1, keepdim=True)
    a = (b64 * k2).sum(dim=-1, keepdim=True)
    nu = (b64 * b64 * k2).sum(dim=-1, keepdim=True)
    r2 = (n * nu - a * a).clamp(min=0.0)

    g_max = g64.max(dim=-1, keepdim=True).values
    c2 = torch.exp((-2.0 * g_max).clamp(max=160.0))
    r2_crit = ((c2 - 1.0) * (1.0 - ((1.0 - a) ** 2) / c2)).clamp(min=0.0)

    has_key = n > 1.0e-20
    unsafe = has_key & (r2 > r2_crit)

    mu = a / n.clamp(min=1.0e-20)
    eta = torch.sqrt(((1.0 - _GUARD_MARGIN) * r2_crit / r2.clamp(min=1.0e-30)).clamp(min=0.0)).clamp(0.0, 1.0)
    projected = mu + eta * (b64 - mu)
    candidate = torch.where(unsafe, projected, b64)

    # Storage-dtype quantization retest & scalar fallback (chunk_gdn2.py lines 210-228)
    candidate_q = candidate.to(storage_dtype).double()
    a_q = (candidate_q * k2).sum(dim=-1, keepdim=True)
    nu_q = (candidate_q * candidate_q * k2).sum(dim=-1, keepdim=True)
    r2_q = (n * nu_q - a_q * a_q).clamp(min=0.0)
    r2_crit_q = ((c2 - 1.0) * (1.0 - ((1.0 - a_q) ** 2) / c2)).clamp(min=0.0)

    quant_eps = _GUARD_QUANT_TOL_MULT * float(torch.finfo(storage_dtype).eps)
    quant_tol = quant_eps * (n * nu_q + a_q * a_q)
    needs_scalar_fallback = unsafe & (r2_q > r2_crit_q + quant_tol)
    mu_q = a_q / n.clamp(min=1.0e-20)
    final_b = torch.where(needs_scalar_fallback, mu_q, candidate_q).to(storage_dtype).double()
    return final_b, int(unsafe.sum().item()), int(needs_scalar_fallback.sum().item())


def _ref_gdn2_recurrence_fp64(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    b: Tensor,
    w: Tensor,
    scale: float,
    beta_guard: bool = True,
    storage_dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, int, int]:
    """Pure-PyTorch float64 reference of NVlabs GDN-2 recurrence with L2-normalized q, k and exact beta_guard."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    q64 = q.double() / torch.sqrt((q.double() * q.double()).sum(dim=-1, keepdim=True) + 1e-6)
    k64 = k.double() / torch.sqrt((k.double() * k.double()).sum(dim=-1, keepdim=True) + 1e-6)
    v64 = v.double()
    g64 = g.double()
    if beta_guard:
        b64, n_proj, n_fb = _ref_beta_guard_exact(k64, b, g, storage_dtype=storage_dtype)
    else:
        b64, n_proj, n_fb = b.double(), 0, 0
    w64 = w.double()

    S = torch.zeros(B, H, K, V, dtype=torch.float64, device=q.device)
    outs = []
    for t in range(T):
        kt = k64[:, t]
        qt = q64[:, t] * scale
        vt = v64[:, t]
        gt = torch.exp(g64[:, t])
        bt = b64[:, t]
        wt = w64[:, t]

        S_dec = gt.unsqueeze(-1) * S
        bk = bt * kt
        bk_S = torch.einsum("bhk,bhkv->bhv", bk, S_dec)
        S = S_dec - torch.einsum("bhk,bhv->bhkv", kt, bk_S) + torch.einsum("bhk,bhv->bhkv", kt, wt * vt)
        ot = torch.einsum("bhk,bhkv->bhv", qt, S)
        outs.append(ot)
    return torch.stack(outs, dim=1), S, n_proj, n_fb


def verify_official_gdn2(device: torch.device | None = None) -> dict[str, Any]:
    """Comprehensive verification gate against unmodified NVlabs GatedDeltaNet-2.

    Checks:
      1. Upstream commit, clean-tree provenance, isolated namespace resolution, and Triton runtime
      2. Exact wrapper vs. bare NVlabs `GatedDeltaNet2` forward AND backward gradient parity
      3. `chunk_gdn2` vs. `fused_recurrent_gdn2` vs. exact float64 reference (including active beta_guard!)
      4. Layer chunkwise vs. `step()`, unaligned streaming, prefix-branching immutability, & short-eval grad guard
      5. Exact causality `== 0.0` (both mixer and full 12-layer LM) & 12-layer LM FP32 + aligned BF16 streaming
      6. Full 12-layer LM bf16 autocast forward/backward gradient finiteness + `_no_weight_decay` audit
      7. Exact non-embedding parameter match within <=0.35% of GRN-v3 (87,461,112) + RNG isolation check
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Official NVlabs GDN-2 Triton kernels require a CUDA device.")

    loaded = load_official_gdn2()
    prov = loaded["provenance"]
    rt = loaded["runtime"]
    GatedDeltaNet2 = loaded["GatedDeltaNet2"]
    chunk_gdn2 = loaded["chunk_gdn2"]
    fused_recurrent_gdn2 = loaded["fused_recurrent_gdn2"]

    print(f"=== Official NVlabs GDN-2 Verification Gate (device={device}) ===", flush=True)
    print(
        f"  Upstream commit: {prov['commit']} (clean) | torch={rt['torch_version']} triton={rt['triton_version']} fla={rt['fla_version']}",
        flush=True,
    )
    report: dict[str, Any] = {"provenance": prov, "runtime": rt}

    # --- 1. Parameter matching vs GRN-v3 + RNG isolation check ---
    torch.manual_seed(999)
    rng_before = torch.get_rng_state().clone()
    d_ff, gdn_non_emb, grn_non_emb, rel_err = compute_official_gdn2_dff(50_304, 768, 12, 12)
    assert torch.equal(rng_before, torch.get_rng_state()), "compute_official_gdn2_dff mutated CPU RNG state!"
    print(
        f"  [1/7] Param match: d_ff={d_ff} | non_emb={gdn_non_emb:,} vs GRN-v3={grn_non_emb:,} "
        f"(rel_err={rel_err*100:.4f}% <= 0.35%, RNG isolated) OK",
        flush=True,
    )
    report["param_match"] = {
        "d_ff": d_ff,
        "gdn2_official_non_emb": gdn_non_emb,
        "grn_v3_non_emb": grn_non_emb,
        "rel_err_pct": round(rel_err * 100.0, 5),
    }

    # --- 2. Direct wrapper vs. bare official NVlabs GatedDeltaNet2 forward + backward parity ---
    B, L, D, H = 2, 192, 768, 12
    torch.manual_seed(1234)
    bare = GatedDeltaNet2(
        hidden_size=D,
        expand_v=1.0,
        head_dim=D // H,
        num_heads=H,
        mode="chunk",
        use_short_conv=True,
        allow_neg_eigval=False,
        conv_size=4,
        conv_bias=False,
        layer_idx=0,
        norm_eps=1e-5,
    ).to(device)
    wrapped = OfficialGDN2Mixer(d_model=D, n_heads=H, layer_idx=5).to(device)
    wrapped.gdn2.load_state_dict(bare.state_dict(), strict=True)

    x0 = torch.randn(B, L, D, device=device, dtype=torch.bfloat16)
    x_bare = x0.clone().detach().requires_grad_(True)
    x_wrap = x0.clone().detach().requires_grad_(True)

    bare.train()
    wrapped.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_bare, _, _ = bare(x_bare)
        y_wrap = wrapped.forward_train(x_wrap)
    y_bare.float().pow(2).mean().backward()
    y_wrap.float().pow(2).mean().backward()

    fwd_diff = float((y_bare.float() - y_wrap.float()).abs().max().item())
    xgrad_diff = float((x_bare.grad.float() - x_wrap.grad.float()).abs().max().item())
    max_pgrad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(bare.named_parameters(), wrapped.gdn2.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n1}"
        assert torch.isfinite(p1.grad).all() and torch.isfinite(p2.grad).all(), f"Non-finite grad on {n1}"
        d = float((p1.grad.float() - p2.grad.float()).abs().max().item())
        max_pgrad_diff = max(max_pgrad_diff, d)
    assert fwd_diff == 0.0 and xgrad_diff == 0.0 and max_pgrad_diff == 0.0, (
        f"Wrapper vs bare NVlabs mismatch: fwd={fwd_diff}, xgrad={xgrad_diff}, pgrad={max_pgrad_diff}"
    )
    print(
        f"  [2/7] Wrapper vs bare NVlabs fwd/bwd parity: fwd={fwd_diff:.2e}, xgrad={xgrad_diff:.2e}, pgrad={max_pgrad_diff:.2e} OK",
        flush=True,
    )
    report["wrapper_vs_bare"] = {"fwd_diff": fwd_diff, "xgrad_diff": xgrad_diff, "max_pgrad_diff": max_pgrad_diff}

    # --- 3. Kernel-level chunk_gdn2 vs fused_recurrent_gdn2 vs exact float64 reference (actively triggering beta_guard!) ---
    torch.manual_seed(5678)
    Bk, Tk, Hk, Kk = 2, 140, 4, 64
    qk = torch.randn(Bk, Tk, Hk, Kk, device=device, dtype=torch.float32)
    kk = torch.randn(Bk, Tk, Hk, Kk, device=device, dtype=torch.float32)
    vk = torch.randn(Bk, Tk, Hk, Kk, device=device, dtype=torch.float32)
    # Use small decay |g| so high-contrast b_k actively triggers _gdn2_beta_guard_fwd_kernel!
    gk = -0.05 * F.softplus(torch.randn(Bk, Tk, Hk, Kk, device=device, dtype=torch.float32) - 2.0)
    bk = torch.sigmoid(torch.randn(Bk, Tk, Hk, Kk, device=device, dtype=torch.float32) * 5.0)
    wk = torch.sigmoid(torch.randn(Bk, Tk, Hk, Kk, device=device, dtype=torch.float32))

    with torch.no_grad():
        o_ref, s_ref, n_proj, n_fb = _ref_gdn2_recurrence_fp64(
            qk, kk, vk, gk, bk, wk, scale=Kk ** -0.5, beta_guard=True, storage_dtype=torch.float32
        )
        assert n_proj > 0, "Verification fixture must actively exercise _gdn2_beta_guard_fwd_kernel!"
        o_chunk_f32, s_chunk_f32 = chunk_gdn2(
            q=qk, k=kk, v=vk, g=gk, b=bk, w=wk,
            output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, beta_guard=True,
        )
        o_rec_f32, s_rec_f32 = fused_recurrent_gdn2(
            q=qk, k=kk, v=vk, g=gk, b=bk, w=wk,
            output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, beta_guard=True,
        )
        o_ref_bf, s_ref_bf, n_proj_bf, n_fb_bf = _ref_gdn2_recurrence_fp64(
            qk.bfloat16().float(), kk.bfloat16().float(), vk.bfloat16().float(), gk, bk.bfloat16().float(), wk.bfloat16().float(),
            scale=Kk ** -0.5, beta_guard=True, storage_dtype=torch.bfloat16
        )
        o_chunk, s_chunk = chunk_gdn2(
            q=qk.bfloat16(), k=kk.bfloat16(), v=vk.bfloat16(), g=gk, b=bk.bfloat16(), w=wk.bfloat16(),
            output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, beta_guard=True,
        )
        o_rec, s_rec = fused_recurrent_gdn2(
            q=qk.bfloat16(), k=kk.bfloat16(), v=vk.bfloat16(), g=gk, b=bk.bfloat16(), w=wk.bfloat16(),
            output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, beta_guard=True,
        )

    c_vs_r_f32 = float((o_chunk_f32.float() - o_rec_f32.float()).abs().max().item())
    s_vs_r_f32 = float((s_chunk_f32.float() - s_rec_f32.float()).abs().max().item())
    c_vs_ref_f32 = float((o_chunk_f32.double() - o_ref).abs().max().item())
    r_vs_ref_f32 = float((o_rec_f32.double() - o_ref).abs().max().item())
    s_vs_ref_f32 = float((s_chunk_f32.double() - s_ref).abs().max().item())
    rs_vs_ref_f32 = float((s_rec_f32.double() - s_ref).abs().max().item())
    c_vs_r_bf16 = float((o_chunk.float() - o_rec.float()).abs().max().item())
    s_vs_r_bf16 = float((s_chunk.float() - s_rec.float()).abs().max().item())
    c_vs_ref_bf16 = float((o_chunk.double() - o_ref_bf).abs().max().item())
    r_vs_ref_bf16 = float((o_rec.double() - o_ref_bf).abs().max().item())

    print(
        f"  [3/7] Kernel parity (beta_guard active fp32={n_proj}/{Bk*Tk*Hk}, bf16={n_proj_bf} fb={n_fb_bf}): "
        f"fp32 rec-vs-ref={r_vs_ref_f32:.2e} (S={rs_vs_ref_f32:.2e}), chunk-vs-ref={c_vs_ref_f32:.2e} (S={s_vs_ref_f32:.2e}), "
        f"bf16 rec-vs-ref={r_vs_ref_bf16:.2e}, chunk-vs-ref={c_vs_ref_bf16:.2e}, chunk-vs-rec={c_vs_r_bf16:.2e} OK",
        flush=True,
    )
    assert r_vs_ref_f32 < 2e-4 and rs_vs_ref_f32 < 5e-4, f"fp32 rec vs fp64 ref too large: o={r_vs_ref_f32}, s={rs_vs_ref_f32}"
    assert c_vs_ref_f32 < 5e-3 and s_vs_ref_f32 < 5e-3, f"fp32 chunk vs fp64 ref too large: o={c_vs_ref_f32}, s={s_vs_ref_f32}"
    assert r_vs_ref_bf16 < 5e-2 and c_vs_ref_bf16 < 5e-2, f"bf16 vs fp64 ref too large: rec={r_vs_ref_bf16}, chunk={c_vs_ref_bf16}"
    assert c_vs_r_bf16 < 3e-2 and s_vs_r_bf16 < 8e-2, f"bf16 chunk vs rec too large: o={c_vs_r_bf16}, s={s_vs_r_bf16}"
    report["kernel_parity"] = {
        "beta_guard_projected_rows": n_proj,
        "beta_guard_fallback_rows": n_fb,
        "fp32_rec_vs_fp64_ref": r_vs_ref_f32,
        "fp32_rec_state_vs_fp64_ref": rs_vs_ref_f32,
        "fp32_chunk_vs_fp64_ref": c_vs_ref_f32,
        "fp32_chunk_state_vs_fp64_ref": s_vs_ref_f32,
        "bf16_chunk_vs_rec_out": c_vs_r_bf16,
        "bf16_chunk_vs_rec_state": s_vs_r_bf16,
    }

    # --- 4. Layer step(), unaligned streaming, prefix-branching immutability, & short-eval grad guard ---
    wrapped.eval()
    x_eval = torch.randn(2, 192, D, device=device, dtype=torch.bfloat16)

    # Verify short eval call with grad enabled explicitly raises instead of silently dropping grads
    short_raised = False
    try:
        x_short = x_eval[:, :45].detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            wrapped(x_short)
    except RuntimeError as e:
        short_raised = "fused_recurrent_gdn2" in str(e)
    assert short_raised, "Short eval forward with grad enabled must explicitly raise!"

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_full, s_full = wrapped(x_eval, state=wrapped.init_state(2, device), detach_state=True)

        # Token-by-token step() over first 72 tokens (crosses chunk boundary 64!)
        st_step = wrapped.init_state(2, device)
        ys_step = []
        for t in range(72):
            yt, st_step = wrapped.step(x_eval[:, t], state=st_step)
            ys_step.append(yt)
        y_step = torch.stack(ys_step, dim=1)
        step_diff = float((y_full[:, :72].float() - y_step.float()).abs().max().item())

        # Unaligned multi-chunk streaming: [0:45] (short -> fused_recurrent), [45:111], [111:192]
        st_str = wrapped.init_state(2, device)
        segs = []
        for s_i, e_i in ((0, 45), (45, 111), (111, 192)):
            y_seg, st_str = wrapped(x_eval[:, s_i:e_i], state=st_str, detach_state=True)
            segs.append(y_seg)
        y_str = torch.cat(segs, dim=1)
        str_out_diff = float((y_full.float() - y_str.float()).abs().max().item())
        str_state_diff = float((s_full.S.float() - st_str.S.float()).abs().max().item())

        # Branching-prefix immutability test (guards against FLA in-place 1-token conv_state mutation!)
        _, prefix_st = wrapped(x_eval[:, :70], state=wrapped.init_state(2, device), detach_state=True)
        cs_snap = tuple(c.clone() for c in prefix_st.conv_state if c is not None)
        s_snap = prefix_st.S.clone()
        y_br1, _ = wrapped.step(x_eval[:, 70], state=prefix_st)
        for c_orig, c_now in zip(cs_snap, prefix_st.conv_state):
            assert torch.equal(c_orig, c_now), "Single-token step mutated caller's saved conv_state!"
        assert torch.equal(s_snap, prefix_st.S), "Single-token step mutated caller's saved S!"
        y_br2, _ = wrapped.step(x_eval[:, 70], state=prefix_st)
        assert torch.equal(y_br1, y_br2), "Branching twice from identical prefix produced different outputs!"

    assert step_diff < 5e-4, f"Layer chunk vs step diff too large: {step_diff}"
    assert str_out_diff < 5e-4 and str_state_diff < 2e-3, (
        f"Streaming mismatch: out={str_out_diff}, state={str_state_diff}"
    )
    print(
        f"  [4/7] Layer step(72)={step_diff:.2e} | stream out={str_out_diff:.2e}, S={str_state_diff:.2e} | "
        f"prefix-branch immutable + short-eval grad guard OK",
        flush=True,
    )
    report["streaming_and_step"] = {
        "layer_chunk_vs_step_72tok": step_diff,
        "unaligned_stream_out_diff": str_out_diff,
        "unaligned_stream_state_diff": str_state_diff,
        "prefix_branch_immutable": True,
        "short_eval_grad_guard": True,
    }

    # --- 5. Exact causality == 0.0 (mixer + full 12L LM) & 12L LM FP32 + aligned BF16 streaming ---
    x_mod = x_eval.clone()
    x_mod[:, 70:, :] += 1.0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_a, _ = wrapped(x_eval, state=None)
        y_b, _ = wrapped(x_mod, state=None)
    caus_mixer = float((y_a[:, :70].float() - y_b[:, :70].float()).abs().max().item())
    assert caus_mixer == 0.0, f"Mixer causality violation: {caus_mixer}"

    del bare, wrapped, x0, x_bare, x_wrap, x_eval, x_mod
    torch.cuda.empty_cache()

    torch.manual_seed(42)
    lm = build_official_gdn2_lm(vocab_size=50_304, d_model=768, n_heads=12, n_layers=12).to(device)
    tot_p, ne_p = lm.count_params()
    assert ne_p == gdn_non_emb, f"Instantiated non-emb mismatch: {ne_p} != {gdn_non_emb}"

    opt = make_official_gdn2_optimizer(lm, lr=6e-4, weight_decay=0.1)
    decay_ids = {id(p) for p in opt.param_groups[0]["params"]}
    nodecay_ids = {id(p) for p in opt.param_groups[1]["params"]}
    for pname, p in lm.named_parameters():
        if pname.endswith(".A_log") or pname.endswith(".dt_bias") or pname.endswith(".o_norm.weight"):
            assert id(p) in nodecay_ids and id(p) not in decay_ids, f"{pname} must be in no_decay group!"
    assert len(decay_ids) + len(nodecay_ids) == sum(1 for _ in lm.parameters())

    lm.eval()
    ids = torch.randint(0, 50_304, (2, 192), device=device)
    ids_mod = ids.clone()
    ids_mod[:, 80:] = (ids_mod[:, 80:] + 137) % 50_304
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h1 = lm.forward_hidden(ids)
        h2 = lm.forward_hidden(ids_mod)
    caus_lm = float((h1[:, :80].float() - h2[:, :80].float()).abs().max().item())
    assert caus_lm == 0.0, f"Full LM causality violation: {caus_lm}"

    # Full 12L LM FP32 unaligned streaming (disable TF32 during strict FP32 parity check, matching mixers.py)
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cu = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            h_full_f32, st_full_f32 = lm.forward_hidden(ids, states=lm.init_states(2, device), return_states=True)
            st_cur = lm.init_states(2, device)
            hs_f32 = []
            for s_i, e_i in ((0, 80), (80, 192)):
                h_seg, st_cur = lm.forward_hidden(ids[:, s_i:e_i], states=st_cur, detach_state=True, return_states=True)
                hs_f32.append(h_seg)
            h_str_f32 = torch.cat(hs_f32, dim=1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cu
    lm_f32_h_diff = float((h_full_f32 - h_str_f32).abs().max().item())
    lm_f32_s_diff = max(float((a.S - b.S).abs().max().item()) for a, b in zip(st_full_f32, st_cur))
    assert lm_f32_h_diff < 1e-3 and lm_f32_s_diff < 1e-3, f"12L FP32 stream diff: h={lm_f32_h_diff}, S={lm_f32_s_diff}"

    # Full 12L LM BF16 production chunk-kernel streaming (128-token segments > 64 -> chunk_gdn2 across boundaries)
    ids_256 = torch.randint(0, 50_304, (2, 256), device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_full_bf, st_full_bf = lm.forward_hidden(ids_256, states=lm.init_states(2, device), return_states=True)
        st_bf = lm.init_states(2, device)
        hs_bf = []
        for s_i, e_i in ((0, 128), (128, 256)):
            h_seg, st_bf = lm.forward_hidden(ids_256[:, s_i:e_i], states=st_bf, detach_state=True, return_states=True)
            hs_bf.append(h_seg)
        h_str_bf = torch.cat(hs_bf, dim=1)
    assert torch.isfinite(h_str_bf).all() and all(torch.isfinite(s.S).all() for s in st_bf), "Non-finite BF16 stream output!"
    lm_bf_h_diff = float((h_full_bf.float() - h_str_bf.float()).abs().max().item())
    lm_bf_s_diff = max(float((a.S.float() - b.S.float()).abs().max().item()) for a, b in zip(st_full_bf, st_bf))
    assert lm_bf_h_diff < 1e-1 and lm_bf_s_diff < 1e-2, f"12L BF16 chunk stream diff too large: h={lm_bf_h_diff}, S={lm_bf_s_diff}"
    print(
        f"  [5/7] Causality: mixer={caus_mixer:.1e}, 12L-LM={caus_lm:.1e} | "
        f"12L stream FP32 h={lm_f32_h_diff:.2e} (S={lm_f32_s_diff:.2e}), BF16 aligned h={lm_bf_h_diff:.2e} (S={lm_bf_s_diff:.2e}) OK",
        flush=True,
    )

    # --- 6 & 7. Full 12L LM bf16 train fwd+bwd+step, finite params/grads, VRAM, & optimizer audit ---
    lm.train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    inp = torch.randint(0, 50_304, (4, 1024), device=device)
    tgt = torch.randint(0, 50_304, (4, 1024), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = lm(inp)
        loss = F.cross_entropy(logits.float().reshape(-1, 50_304), tgt.reshape(-1))
    assert math.isfinite(float(loss.item())), f"Non-finite LM loss: {loss.item()}"
    loss.backward()
    bad_grads = [
        n for n, p in lm.named_parameters() if p.grad is None or not bool(torch.isfinite(p.grad).all().item())
    ]
    assert not bad_grads, f"Missing or non-finite grads on full 12L LM: {bad_grads[:10]}"
    gn = float(torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0, error_if_nonfinite=True).item())
    opt.step()
    bad_params = [n for n, p in lm.named_parameters() if not bool(torch.isfinite(p).all().item())]
    assert not bad_params, f"Non-finite params after optimizer step: {bad_params[:10]}"
    torch.cuda.synchronize(device)
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
    print(
        f"  [6/7] 12L-LM bf16 fwd+bwd+step: loss={loss.item():.4f}, gn={gn:.3f}, all {sum(1 for _ in lm.parameters())} grads+params finite, "
        f"peak VRAM (bs=4, L=1024, no grad_ckpt)={peak_mb:.1f} MiB OK",
        flush=True,
    )
    print(
        f"  [7/7] Optimizer _no_weight_decay audit: {len(decay_ids)} decay / {len(nodecay_ids)} no_decay params (all A_log/dt_bias=0.0) OK",
        flush=True,
    )
    report["lm_check"] = {
        "total_params": tot_p,
        "non_emb_params": ne_p,
        "d_ff": lm.d_ff,
        "causality_mixer": caus_mixer,
        "causality_lm": caus_lm,
        "lm_f32_stream_h_diff": lm_f32_h_diff,
        "lm_f32_stream_s_diff": lm_f32_s_diff,
        "lm_bf16_aligned_stream_h_diff": lm_bf_h_diff,
        "lm_bf16_aligned_stream_s_diff": lm_bf_s_diff,
        "loss": float(loss.item()),
        "grad_norm": gn,
        "peak_vram_mb_bs4_L1024": peak_mb,
        "n_decay_tensors": len(decay_ids),
        "n_nodecay_tensors": len(nodecay_ids),
    }

    del lm, opt, inp, tgt, logits, loss
    torch.cuda.empty_cache()
    print("=== Official NVlabs GDN-2 Verification Gate PASSED ===", flush=True)
    return report


if __name__ == "__main__":
    verify_official_gdn2()

"""Gated RelayNet (GRN) — Standalone Pure-PyTorch Sequence Mixer.

Unifies Lag-1 Associative Relay and Lag-0 Content-Addressed Semantic Memory inside a
single vectorized scalar-key WY chunkwise recurrence with exact O(1) recurrent decode:

  1. Post-QKV separate causal depthwise conv4 + SiLU on Q, K, and V, followed by
     head-wise L2 normalization on Q and K.
  2. Symmetric 50/50 Dual-Lag Head Partition (H = H_relay + H_sem, default H_sem = H // 2):
       - Relay heads (h < H_relay, Lag-1):
           write key  k_{w,t} = k_{t-1}
           read vec   r_t     = normalize((1 - rho_t) * k_t + rho_t * q_t), rho_0 ~= 0.12
       - Semantic heads (h >= H_relay, Lag-0):
           write key  k_{w,t} = k_t
           read vec   r_t     = q_t
     Both banks share identical gate initializations, decay parameterization, and execute
     inside one batched scalar-key WY triangular solve.
  3. Per-bank log-spaced multi-timescale decay:
       alpha_t = exp(-softplus(W_d x_t + b_d)).clamp(min=1e-4)
  4. Decoupled [q, v]-conditioned scalar key-side erase beta_t in (0, 1)^H and low-rank
     channel-wise value write gate w_t in (0, 1)^{H x E}:
       S_t = alpha_t * S_{t-1} (I - beta_t * k_{w,t} k_{w,t}^T) + (w_t * v_t) k_{w,t}^T
       o_t = HeadRMSNorm(S_t r_t),   y_t = W_o (o_t * SiLU(W_g x_t))
     Keeping the key-side erase gate scalar per head makes the transition operator
     (I - beta_t k_{w,t} k_{w,t}^T) symmetric and non-expansive (spectral norm <= 1),
     guaranteeing uniform Frobenius-norm stability without any runtime projection guard.

Standalone: depends only on Python stdlib and PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "GRNConfig",
    "GRNState",
    "GatedRelayNet",
]

_MIN_SAFE_FP32_EPS = struct.unpack("<f", struct.pack("<f", 1e-12))[0]
_MAX_SAFE_FP32_EPS = 1.0


@dataclass(frozen=True)
class GRNConfig:
    """Configuration for GatedRelayNet.

    Attributes:
        d_model: Model hidden dimension (must be positive and divisible by n_heads).
        n_heads: Total number of fast-weight heads H (head_dim E = d_model // n_heads).
        n_layers: Total number of backbone layers (scales output projection init by 1/sqrt(2*n_layers)).
        chunk_size: Chunk length C for parallel vectorized WY forward pass.
        n_semantic_heads: Number of Lag-0 semantic heads (default: n_heads // 2).
            Remaining n_relay_heads = n_heads - n_semantic_heads use Lag-1 relay addressing.
        use_conv: Whether to apply post-QKV causal depthwise 4-tap convolution + SiLU.
        decay_bias_range: Log-spaced decay bias endpoints (fast_head, slow_head), applied
            independently to both Relay and Semantic banks.
        erase_bias_init: Shared initial erase gate bias for all heads (-2.0 -> beta_0 ~= 0.060).
        write_bias_init: Shared initial value-write bias for all heads (-2.5 -> w_0 ~= 0.076).
        read_bias_init: Initial readout blend bias for Lag-1 relay heads (-2.0 -> rho_0 ~= 0.119).
        max_alpha: Optional upper clamp on alpha satisfying 1e-4 < float32(max_alpha) < 1.0.
        eps: Numerical epsilon for RMSNorm and L2 normalization in [1e-12, 1.0].
    """

    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 1
    chunk_size: int = 64
    n_semantic_heads: int | None = None
    use_conv: bool = True
    decay_bias_range: tuple[float, float] = (-2.0, -7.5)
    erase_bias_init: float = -2.0
    write_bias_init: float = -2.5
    read_bias_init: float = -2.0
    max_alpha: float | None = None
    eps: float = 1e-6


class GRNState(NamedTuple):
    """Recurrent state for GatedRelayNet.

    Attributes:
        S: Fast-weight state matrix of shape (B, H, E, E), float32 (value x key).
        k_prev: Previous unit-normalized keys for Lag-1 relay heads of shape (B, H_relay, E), float32.
        conv_hist: Last 3 post-projection QKV tensors of shape (B, 3, 3 * D), float32.
    """

    S: Tensor
    k_prev: Tensor
    conv_hist: Tensor

    def detach(self) -> GRNState:
        return GRNState(
            self.S.detach().clone(memory_format=torch.contiguous_format),
            self.k_prev.detach().clone(memory_format=torch.contiguous_format),
            self.conv_hist.detach().clone(memory_format=torch.contiguous_format),
        )


def _pack_state_tensor(t: Tensor, detach_state: bool) -> Tensor:
    src = t.detach() if detach_state else t
    return src.clone(memory_format=torch.contiguous_format)


def _head_rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _apply_depthwise_conv4(
    x_fp32: Tensor, conv_hist: Tensor, conv_weight: Tensor | None
) -> tuple[Tensor, Tensor]:
    """Causal depthwise 4-tap convolution followed by SiLU (returns activated output, FP32 3-step history)."""
    hist_fp32 = conv_hist.float()
    if conv_weight is None:
        return F.silu(x_fp32), hist_fp32
    N = x_fp32.shape[1]
    xp = torch.cat([hist_fp32, x_fp32], dim=1)  # (B, N + 3, 3 * D)
    w = conv_weight.float()
    c = (
        xp[:, 0:N] * w[:, 0]
        + xp[:, 1 : N + 1] * w[:, 1]
        + xp[:, 2 : N + 2] * w[:, 2]
        + xp[:, 3 : N + 3] * w[:, 3]
    )
    return F.silu(c), xp[:, -3:]


def _linspace_bank(n: int, lo: float, hi: float) -> Tensor:
    """Compute log-spaced decay biases in FP64 before casting to FP32."""
    if n <= 0:
        return torch.empty(0, dtype=torch.float32)
    if n == 1:
        mid = 0.5 * float(lo) + 0.5 * float(hi)
        return torch.tensor([mid], dtype=torch.float64).to(dtype=torch.float32)
    return torch.linspace(float(lo), float(hi), n, dtype=torch.float64).to(dtype=torch.float32)


def _require_pos_int(name: str, val: int) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}.")


def _to_fp32_scalar(name: str, val: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {val!r}.")
    try:
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{name} must be a finite float, got {val!r}.")
        packed = struct.pack("<f", fv)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows FP32 representation, got {val!r}.") from exc
    f32 = struct.unpack("<f", packed)[0]
    if not math.isfinite(f32):
        raise ValueError(f"{name} overflows FP32 representation, got {val!r}.")
    return f32


class GatedRelayNet(nn.Module):
    """Canonical Dual-Lag Gated RelayNet sequence mixer.

    Supports both `GatedRelayNet(GRNConfig(d_model=256, n_heads=4))` and direct
    keyword/positional construction `GatedRelayNet(d_model=256, n_heads=4, ...)`.
    """

    def __init__(
        self,
        config_or_d_model: GRNConfig | int = 256,
        n_heads: int = 4,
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
        *,
        d_model: int | None = None,
    ) -> None:
        super().__init__()
        if isinstance(config_or_d_model, GRNConfig):
            cfg = config_or_d_model
            d_model_val = cfg.d_model
            n_heads = cfg.n_heads
            n_layers = cfg.n_layers
            chunk_size = cfg.chunk_size
            n_semantic_heads = cfg.n_semantic_heads
            use_conv = cfg.use_conv
            decay_bias_range = cfg.decay_bias_range
            erase_bias_init = cfg.erase_bias_init
            write_bias_init = cfg.write_bias_init
            read_bias_init = cfg.read_bias_init
            max_alpha = cfg.max_alpha
            eps = cfg.eps
        else:
            d_model_val = d_model if d_model is not None else config_or_d_model

        _require_pos_int("d_model", d_model_val)
        _require_pos_int("n_heads", n_heads)
        _require_pos_int("n_layers", n_layers)
        _require_pos_int("chunk_size", chunk_size)
        if d_model_val % n_heads != 0:
            raise ValueError(f"d_model ({d_model_val}) must be divisible by n_heads ({n_heads}).")

        if n_semantic_heads is None:
            n_semantic_heads = n_heads // 2
        elif isinstance(n_semantic_heads, bool) or not isinstance(n_semantic_heads, int):
            raise ValueError(f"n_semantic_heads must be an integer or None, got {n_semantic_heads!r}.")
        if not (0 <= n_semantic_heads <= n_heads):
            raise ValueError(f"n_semantic_heads ({n_semantic_heads}) must be in [0, n_heads={n_heads}].")

        if not isinstance(use_conv, bool):
            raise ValueError(f"use_conv must be a bool, got {use_conv!r}.")
        if not (isinstance(decay_bias_range, (tuple, list)) and len(decay_bias_range) == 2):
            raise ValueError(f"decay_bias_range must be a 2-tuple of finite floats, got {decay_bias_range!r}.")

        d_lo = _to_fp32_scalar("decay_bias_range[0]", decay_bias_range[0])
        d_hi = _to_fp32_scalar("decay_bias_range[1]", decay_bias_range[1])
        erase_bias_init = _to_fp32_scalar("erase_bias_init", erase_bias_init)
        write_bias_init = _to_fp32_scalar("write_bias_init", write_bias_init)
        read_bias_init = _to_fp32_scalar("read_bias_init", read_bias_init)
        eps_f32 = _to_fp32_scalar("eps", eps)
        if not (_MIN_SAFE_FP32_EPS <= eps_f32 <= _MAX_SAFE_FP32_EPS):
            raise ValueError(
                f"eps must be in [{_MIN_SAFE_FP32_EPS:g}, {_MAX_SAFE_FP32_EPS:g}] for safe FP32 backward, got {eps!r}."
            )
        if max_alpha is not None:
            ma_f32 = _to_fp32_scalar("max_alpha", max_alpha)
            min_a = _to_fp32_scalar("min_alpha", 1e-4)
            if not (min_a < ma_f32 < 1.0):
                raise ValueError(
                    f"max_alpha must satisfy 1e-4 < float32(max_alpha) < 1.0, got {max_alpha!r} (fp32={ma_f32!r})."
                )
            self.max_alpha: float | None = ma_f32
        else:
            self.max_alpha = None

        self.d_model = d_model_val
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.n_semantic_heads = n_semantic_heads
        self.n_relay_heads = n_heads - n_semantic_heads
        self.head_dim = d_model_val // n_heads
        self.chunk_size = chunk_size
        self.use_conv = use_conv
        self.eps = eps_f32
        self.config = GRNConfig(
            d_model=d_model_val,
            n_heads=n_heads,
            n_layers=n_layers,
            chunk_size=chunk_size,
            n_semantic_heads=n_semantic_heads,
            use_conv=use_conv,
            decay_bias_range=(d_lo, d_hi),
            erase_bias_init=erase_bias_init,
            write_bias_init=write_bias_init,
            read_bias_init=read_bias_init,
            max_alpha=self.max_alpha,
            eps=eps_f32,
        )

        # 1. Linear QKV projection + optional causal 4-tap depthwise conv
        self.qkv_proj = nn.Linear(d_model_val, 3 * d_model_val, bias=False)
        nn.init.normal_(self.qkv_proj.weight, std=0.02)

        if use_conv:
            cw = torch.zeros(3 * d_model_val, 4)
            cw[:, 3] = 1.0
            self.qkv_conv_weight: nn.Parameter | None = nn.Parameter(cw)
        else:
            self.qkv_conv_weight = None

        # 2. Factorized [q, v]-conditioned scalar key-side erase gate: beta = sigmoid(g1) * sigmoid(g2)
        self.erase_gate = nn.Linear(2 * d_model_val, 2 * n_heads, bias=True)
        nn.init.zeros_(self.erase_gate.weight)
        eb = torch.zeros(2 * n_heads, dtype=torch.float32)
        eb[:n_heads] = erase_bias_init
        self.erase_gate.bias = nn.Parameter(eb)

        # 3. Decoupled low-rank [q, v]-conditioned channel-wise value write gate
        gate_rank = max(16, self.head_dim)
        self.write_a = nn.Linear(2 * d_model_val, gate_rank, bias=False)
        self.write_b = nn.Linear(gate_rank, d_model_val, bias=True)
        nn.init.normal_(self.write_a.weight, std=0.02)
        nn.init.zeros_(self.write_b.weight)
        nn.init.constant_(self.write_b.bias, write_bias_init)

        # 4. Per-bank log-spaced multi-timescale decay
        self.decay_proj = nn.Linear(d_model_val, n_heads, bias=True)
        nn.init.zeros_(self.decay_proj.weight)
        decay_parts: list[Tensor] = []
        if self.n_relay_heads > 0:
            decay_parts.append(_linspace_bank(self.n_relay_heads, d_lo, d_hi))
        if self.n_semantic_heads > 0:
            decay_parts.append(_linspace_bank(self.n_semantic_heads, d_lo, d_hi))
        self.decay_proj.bias = nn.Parameter(torch.cat(decay_parts, dim=0))

        # 5. Query-key readout blend for Lag-1 relay heads only (Lag-0 heads read pure q_t)
        if self.n_relay_heads > 0:
            self.read_gate: nn.Linear | None = nn.Linear(d_model_val, self.n_relay_heads, bias=True)
            nn.init.zeros_(self.read_gate.weight)
            nn.init.constant_(self.read_gate.bias, read_bias_init)
        else:
            self.read_gate = None

        # 6. Head-RMSNorm, SiLU output gate, and output projection
        self.out_norm = nn.Parameter(torch.ones(n_heads, self.head_dim))
        self.out_gate = nn.Linear(d_model_val, d_model_val, bias=False)
        self.out_proj = nn.Linear(d_model_val, d_model_val, bias=False)
        nn.init.normal_(self.out_gate.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2 * max(1, n_layers)))

    def init_state(self, batch_size: int, device: torch.device | None = None) -> GRNState:
        """Create a zero-initialized FP32 recurrent state."""
        _require_pos_int("batch_size", batch_size)
        dev = device if device is not None else self.out_proj.weight.device
        return GRNState(
            S=torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=dev),
            k_prev=torch.zeros(batch_size, self.n_relay_heads, self.head_dim, dtype=torch.float32, device=dev),
            conv_hist=torch.zeros(batch_size, 3, 3 * self.d_model, dtype=torch.float32, device=dev),
        )

    def _validate_state(self, state: GRNState, batch_size: int, device: torch.device) -> None:
        if not (isinstance(state, tuple) and len(state) == 3):
            raise TypeError(f"Expected GRNState (3-tuple of tensors), got {type(state).__name__}.")
        S, k_prev, conv_hist = state
        for name, t in (("state.S", S), ("state.k_prev", k_prev), ("state.conv_hist", conv_hist)):
            if not isinstance(t, Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}.")
            if not t.is_floating_point():
                raise TypeError(f"{name} must be floating-point, got dtype={t.dtype}.")
            if t.device != device:
                raise ValueError(f"{name} device ({t.device}) does not match input device ({device}).")

        exp_S = (batch_size, self.n_heads, self.head_dim, self.head_dim)
        exp_k = (batch_size, self.n_relay_heads, self.head_dim)
        exp_c = (batch_size, 3, 3 * self.d_model)
        if tuple(S.shape) != exp_S:
            raise ValueError(f"Expected state.S shape {exp_S}, got {tuple(S.shape)}.")
        if tuple(k_prev.shape) != exp_k:
            raise ValueError(f"Expected state.k_prev shape {exp_k}, got {tuple(k_prev.shape)}.")
        if tuple(conv_hist.shape) != exp_c:
            raise ValueError(f"Expected state.conv_hist shape {exp_c}, got {tuple(conv_hist.shape)}.")

    def _project_qkv_and_gates(
        self, x: Tensor, conv_hist: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute (k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist) in FP32."""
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
                alpha = alpha.clamp(min=1e-4)  # (B, N, H)

            if H_r == 0:
                read_vec = q_norm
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

    def forward(
        self,
        x: Tensor,
        state: GRNState | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, GRNState]:
        """Exact parallel vectorized-WY forward pass."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, N, D), got shape {tuple(x.shape)}.")
        B, N, D = x.shape
        if B <= 0 or N <= 0:
            raise ValueError(f"Batch size B={B} and sequence length N={N} must be positive.")
        if D != self.d_model:
            raise ValueError(f"Expected input dim D={self.d_model}, got D={D}.")
        H, E, C = self.n_heads, self.head_dim, self.chunk_size
        H_r = self.n_relay_heads

        if state is None:
            state = self.init_state(B, x.device)
        else:
            self._validate_state(state, B, x.device)
        S, k_prev, conv_hist = state

        k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist = self._project_qkv_and_gates(x, conv_hist)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            last_k_relay = k_norm[:, N - 1, :H_r, :]  # (B, H_r, E)
            if H_r == 0:
                k_write = k_norm
            else:
                k_relay_shift = torch.cat([k_prev.float()[:, None, :, :], k_norm[:, :-1, :H_r, :]], dim=1)
                if self.n_semantic_heads == 0:
                    k_write = k_relay_shift
                else:
                    k_write = torch.cat([k_relay_shift, k_norm[:, :, H_r:, :]], dim=2)

            pad = (-N) % C
            T = N + pad
            n_chunks = T // C
            if pad > 0:
                k_write = F.pad(k_write, (0, 0, 0, 0, 0, pad))
                read_vec = F.pad(read_vec, (0, 0, 0, 0, 0, pad))
                v = F.pad(v, (0, 0, 0, 0, 0, pad))
                w_gate = F.pad(w_gate, (0, 0, 0, 0, 0, pad))
                beta = F.pad(beta, (0, 0, 0, pad))
                alpha = F.pad(alpha, (0, 0, 0, pad), value=1.0)

            Kw = k_write.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)     # (B, H, M, C, E)
            R = read_vec.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)     # (B, H, M, C, E)
            V = v.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)            # (B, H, M, C, E)
            W_c = w_gate.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)     # (B, H, M, C, E)
            B_c = beta.view(B, n_chunks, C, H).permute(0, 3, 1, 2)             # (B, H, M, C)
            A_c = alpha.view(B, n_chunks, C, H).permute(0, 3, 1, 2)            # (B, H, M, C)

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

            S_cur = S.float()
            S_list = []
            W_list = []
            for i in range(n_chunks):
                S_list.append(S_cur)
                W_i = U_all[:, :, i] - P_all[:, :, i] @ S_cur.transpose(-1, -2)
                W_list.append(W_i)
                S_cur = g_end[:, :, i, None, None] * S_cur + W_i.transpose(-1, -2) @ Kw_dec[:, :, i]

            S_hist = torch.stack(S_list, dim=2)
            W_all = torch.stack(W_list, dim=2)

            RKw = R @ Kw.transpose(-1, -2)
            out_all = gexp[..., None] * (R @ S_hist.transpose(-1, -2)) + (Dm * RKw).tril(diagonal=0) @ W_all
            O = out_all.reshape(B, H, T, E)[:, :, :N]
            O = _head_rms_norm(O, self.out_norm.float()[None, :, None, :], eps=self.eps)
            O_flat = O.permute(0, 2, 1, 3).reshape(B, N, D)

        gate_act = F.silu(self.out_gate(x))
        y = self.out_proj(O_flat.to(gate_act.dtype) * gate_act)

        new_state = GRNState(
            _pack_state_tensor(S_cur, detach_state),
            _pack_state_tensor(last_k_relay, detach_state),
            _pack_state_tensor(new_conv_hist, detach_state),
        )
        return y.to(x.dtype), new_state

    def step(
        self,
        x_t: Tensor,
        state: GRNState | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, GRNState]:
        """Exact O(1) single-token recurrent step."""
        if x_t.ndim == 2:
            squeeze_seq = True
            x_in = x_t.unsqueeze(1)
        elif x_t.ndim == 3 and x_t.shape[1] == 1:
            squeeze_seq = False
            x_in = x_t
        else:
            raise ValueError(f"Expected 2D (B, D) or 3D (B, 1, D) input, got shape {tuple(x_t.shape)}.")

        B, _, D = x_in.shape
        if B <= 0:
            raise ValueError(f"Batch size B={B} must be positive.")
        if D != self.d_model:
            raise ValueError(f"Expected input dim D={self.d_model}, got D={D}.")
        H_r = self.n_relay_heads

        if state is None:
            state = self.init_state(B, x_in.device)
        else:
            self._validate_state(state, B, x_in.device)
        S, k_prev, conv_hist = state

        k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist = self._project_qkv_and_gates(x_in, conv_hist)

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            kt = k_norm[:, 0]       # (B, H, E)
            rt = read_vec[:, 0]     # (B, H, E)
            vt = v[:, 0]            # (B, H, E)
            wt = w_gate[:, 0]       # (B, H, E)
            bt = beta[:, 0]         # (B, H)
            at = alpha[:, 0]        # (B, H)

            if H_r == 0:
                k_write_t = kt
            elif self.n_semantic_heads == 0:
                k_write_t = k_prev.float()
            else:
                k_write_t = torch.cat([k_prev.float(), kt[:, H_r:, :]], dim=1)

            S_cur = at[..., None, None] * S.float()
            pred = torch.einsum("bhef,bhf->bhe", S_cur, k_write_t)
            S_cur = S_cur + torch.einsum("bhe,bhf->bhef", wt * vt - bt[..., None] * pred, k_write_t)

            o_t = torch.einsum("bhef,bhf->bhe", S_cur, rt)
            o_t = _head_rms_norm(o_t, self.out_norm.float()[None, :, :], eps=self.eps)
            o_flat = o_t.reshape(B, 1, D)

        gate_act = F.silu(self.out_gate(x_in))
        y = self.out_proj(o_flat.to(gate_act.dtype) * gate_act)

        new_state = GRNState(
            _pack_state_tensor(S_cur, detach_state),
            _pack_state_tensor(kt[:, :H_r, :], detach_state),
            _pack_state_tensor(new_conv_hist, detach_state),
        )
        out = y[:, 0] if squeeze_seq else y
        return out.to(x_t.dtype), new_state

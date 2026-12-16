"""Sequence mixers, LM backbone, parameter matching, and Verification Gate for GRN experiments.

Imports canonical `GatedRelayNet` and `GRNState` directly from `gated_relaynet.py` and provides:
  - FastGatedRelayNet    : Exact vectorized-WY subclass of GatedRelayNet (identical state_dict, <1e-6 parity)
  - GRN ablation variants:
      * `grn`                : Canonical GatedRelayNet (os-only, [q,v] factorized gate, decay, conv4)
      * `grn_no_decay`       : alpha_t = 1
      * `grn_dual_readout`   : adds back op = S_t k_{t-1} + per-head mix matrix
      * `grn_c_gate`         : c-only sigmoid write gate (with decay)
      * `grn_unfact_qv_gate` : single sigmoid(W [q, v] + b) write gate (with decay)
      * `grn_no_conv`        : canonical GRN with use_conv=False
  - Paper-faithful baselines:
      * `falcon1`            : Falcon-1 (arXiv:2608.27763) lag-1 scalar NLMS with RMS-norm features,
                               ridge forgetting alpha_t = 1 - eta_t * lambda_t, and query readout S_t q_t
      * `falcon1_no_conv`    : Falcon-1 with use_conv=False
      * `falcon1_key_read`   : Falcon-1 with key-basis readout S_t phi(k_t)
      * `gdn2`               : Gated DeltaNet-2 (arXiv:2605.22791) QKV-first -> per-branch conv4+SiLU ->
                               L2-norm q/k + separate input-conditioned channel-wise decay/erase/write
      * `transformer`        : Causal RoPE Multi-Head Attention (Flash/SDPA + preallocated static KV cache)
"""

from __future__ import annotations

import argparse
import math
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from gated_relaynet import GRNState, GatedRelayNet, _head_rms_norm


# =============================================================================
# Shared helpers & states
# =============================================================================

class GDN2State(NamedTuple):
    """Recurrent state for Gated DeltaNet-2 (lag-0, per-branch conv history for Q, K, V)."""

    S: Tensor          # (B, H, E, E) float32 (value x key)
    conv_hist: Tensor  # (B, 3, 3 * D) float32

    def detach(self) -> GDN2State:
        return GDN2State(self.S.detach().contiguous().clone(), self.conv_hist.detach().contiguous().clone())


class AttnState(NamedTuple):
    """Dynamic KV-cache state for RoPE Transformer streaming/training."""

    k_cache: Tensor  # (B, H, T_past, E)
    v_cache: Tensor  # (B, H, T_past, E)
    pos: int

    def detach(self) -> AttnState:
        # Compact-clone only when view retains excess backing storage (e.g., initial step() QKV slice, L3-04)
        k = self.k_cache.detach()
        v = self.v_cache.detach()
        if k.untyped_storage().nbytes() != k.numel() * k.element_size():
            k = k.contiguous().clone()
        if v.untyped_storage().nbytes() != v.numel() * v.element_size():
            v = v.contiguous().clone()
        return AttnState(k, v, self.pos)


class StaticAttnState(NamedTuple):
    """Preallocated static KV-cache state for zero-copy O(T) autoregressive decoding."""

    k_buf: Tensor  # (B, H, max_len, E)
    v_buf: Tensor  # (B, H, max_len, E)
    pos: int

    def detach(self) -> StaticAttnState:
        return StaticAttnState(self.k_buf.detach(), self.v_buf.detach(), self.pos)


def _detach_grn_state(S: Tensor, k_prev: Tensor, conv_hist: Tensor, detach_state: bool) -> GRNState:
    if detach_state:
        # Clone tiny retained slices so backing sequence-length storage is released immediately (M03)
        return GRNState(
            S.detach().contiguous().clone(),
            k_prev.detach().contiguous().clone(),
            conv_hist.detach().contiguous().clone(),
        )
    return GRNState(S, k_prev, conv_hist)


def _apply_depthwise_conv4(
    x_fp32: Tensor, conv_hist: Tensor, conv_weight: Tensor | None
) -> tuple[Tensor, Tensor]:
    if conv_weight is None:
        return F.silu(x_fp32), conv_hist
    N = x_fp32.shape[1]
    xp = torch.cat([conv_hist.float(), x_fp32], dim=1)  # (B, N + 3, C_dim)
    w = conv_weight.float()
    c = (
        xp[:, 0:N] * w[:, 0]
        + xp[:, 1 : N + 1] * w[:, 1]
        + xp[:, 2 : N + 2] * w[:, 2]
        + xp[:, 3 : N + 3] * w[:, 3]
    )
    return F.silu(c), xp[:, -3:]


def _rms_feature_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Per-head RMS feature map phi(u) = u / sqrt(mean(u^2) + eps) used by Falcon-1."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


# =============================================================================
# Exact Vectorized-WY Subclass of Canonical GatedRelayNet
# =============================================================================

class FastGatedRelayNet(GatedRelayNet):
    """Exact vectorized-WY subclass of canonical `GatedRelayNet` from `gated_relaynet.py`.

    Inherits all parameters, initialization, `state_dict` keys, and `init_state()` directly from
    `GatedRelayNet`, while factoring chunk-independent WY solves out of the inter-chunk loop
    and matching autocast boundaries identically between `forward()` and `step()` (M08).
    """

    def forward(
        self,
        x: Tensor,
        state: GRNState | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, GRNState]:
        B, N, D = x.shape
        H, E, C = self.n_heads, self.head_dim, self.chunk_size
        if state is None:
            state = self.init_state(B, x.device)
        S, k_prev, conv_hist = state

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            c, new_conv_hist = self._apply_conv(x.float(), conv_hist)
        c_act = c.to(x.dtype)

        pad = (-N) % C
        c_pad = F.pad(c_act, (0, 0, 0, pad)) if pad > 0 else c_act
        T = N + pad
        n_chunks = T // C

        qkv = self.qkv_proj(c_pad).float().view(B, T, 3, H, E)
        q, k, v = qkv.unbind(dim=2)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            k_norm = F.normalize(k, dim=-1, eps=self.eps)
            qv = torch.cat([q.reshape(B, T, D), v.reshape(B, T, D)], dim=-1)
            gl = self.write_gate(qv).float()
            beta = torch.sigmoid(gl[..., :H]) * torch.sigmoid(gl[..., H:])
            alpha = torch.exp(-F.softplus(self.decay_proj(c_pad.float()).float())).clamp(min=1e-4)

            last_k = k_norm[:, N - 1]
            if pad > 0:
                mask = (torch.arange(T, device=x.device) < N).float().view(1, T, 1)
                beta = beta * mask
                alpha = alpha * mask + (1.0 - mask)

            k_shift = torch.cat([k_prev[:, None, :, :], k_norm[:, :-1, :, :]], dim=1)
            K = k_norm.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            Kw = k_shift.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            V = v.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            B_c = beta.view(B, n_chunks, C, H).permute(0, 3, 1, 2)
            A_c = alpha.view(B, n_chunks, C, H).permute(0, 3, 1, 2)

            G = torch.log(A_c).cumsum(dim=-1)
            gexp = G.exp()
            Dm = (G[..., :, None] - G[..., None, :]).clamp(max=0.0).exp()
            KwKw = Kw @ Kw.transpose(-1, -2)

            eye = torch.eye(C, dtype=torch.float32, device=x.device)
            L_mat = (B_c[..., None] * Dm * KwKw).tril(diagonal=-1) + eye
            rhs_both = torch.cat([B_c[..., None] * V, (B_c * gexp)[..., None] * Kw], dim=-1)
            sol_both = torch.linalg.solve_triangular(L_mat, rhs_both, upper=False)
            U_all, P_all = sol_both.split(E, dim=-1)

            d_end = Dm[..., -1, :]
            g_end = gexp[..., -1]
            Kw_dec = Kw * d_end[..., None]

            S_list = []
            W_list = []
            for i in range(n_chunks):
                S_list.append(S)
                W_i = U_all[:, :, i] - P_all[:, :, i] @ S.transpose(-1, -2)
                W_list.append(W_i)
                S = g_end[:, :, i, None, None] * S + W_i.transpose(-1, -2) @ Kw_dec[:, :, i]

            S_hist = torch.stack(S_list, dim=2)
            W_all = torch.stack(W_list, dim=2)

            KKw = K @ Kw.transpose(-1, -2)
            out_all = gexp[..., None] * (K @ S_hist.transpose(-1, -2)) + (Dm * KKw).tril(diagonal=0) @ W_all
            O = out_all.reshape(B, H, T, E)[:, :, :N]
            O = _head_rms_norm(O, self.out_norm.float()[None, :, None, :], eps=self.eps)
            O_flat = O.permute(0, 2, 1, 3).reshape(B, N, D)

        gate_act = F.silu(self.out_gate(x))
        y = self.out_proj(O_flat.to(gate_act.dtype) * gate_act)

        return y.to(x.dtype), _detach_grn_state(S, last_k, new_conv_hist, detach_state)

    def step(self, x_t: Tensor, state: GRNState | None = None) -> tuple[Tensor, GRNState]:
        """Single-token step with exact same autocast projection policy as forward() (M08)."""
        squeeze_seq = x_t.ndim == 2
        x_in = x_t.unsqueeze(1) if squeeze_seq else x_t
        B, _, D = x_in.shape
        H, E = self.n_heads, self.head_dim
        if state is None:
            state = self.init_state(B, x_in.device)
        S, k_prev, conv_hist = state

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            c, new_conv_hist = self._apply_conv(x_in.float(), conv_hist)
        c_act = c.to(x_in.dtype)

        qkv = self.qkv_proj(c_act).float().view(B, 1, 3, H, E)
        q, k, v = qkv.unbind(dim=2)

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            k_norm = F.normalize(k, dim=-1, eps=self.eps)
            qv = torch.cat([q.reshape(B, 1, D), v.reshape(B, 1, D)], dim=-1)
            gl = self.write_gate(qv).float()
            beta = torch.sigmoid(gl[..., :H]) * torch.sigmoid(gl[..., H:])
            alpha = torch.exp(-F.softplus(self.decay_proj(c_act.float()).float())).clamp(min=1e-4)

            kt = k_norm[:, 0]
            vt = v[:, 0]
            bt = beta[:, 0]
            at = alpha[:, 0]

            S = at[..., None, None] * S
            pred = torch.einsum("bhef,bhf->bhe", S, k_prev)
            S = S + bt[..., None, None] * torch.einsum("bhe,bhf->bhef", vt - pred, k_prev)

            o_t = torch.einsum("bhef,bhf->bhe", S, kt)
            o_t = _head_rms_norm(o_t, self.out_norm.float()[None, :, :], eps=self.eps)
            o_flat = o_t.reshape(B, 1, D)

        gate_act = F.silu(self.out_gate(x_in))
        y = self.out_proj(o_flat.to(gate_act.dtype) * gate_act)

        new_state = GRNState(S, kt, new_conv_hist.contiguous())
        out = y[:, 0] if squeeze_seq else y
        return out.to(x_t.dtype), new_state


# =============================================================================
# GRN Ablation Mixer (unified lag-1 delta-rule recurrence)
# =============================================================================

class GRNAblationMixer(nn.Module):
    """Unified lag-1 delta-rule mixer for Suite 3 surgical GRN ablations.

    Recurrence:
        S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} k_{t-1}) k_{t-1}^T
    """

    _MATCHED_SINGLE_BIAS = -2.7586  # logit(sigmoid(-2.0) * sigmoid(0.0))

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        chunk_size: int = 64,
        use_conv: bool = True,
        write_gate_mode: str = "qv_factorized",
        use_decay: bool = True,
        readout_mode: str = "key",
        decay_bias_init: float = -5.3,
        write_bias_init: float = -2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        if write_gate_mode not in ("qv_factorized", "qv_unfactorized", "c_only"):
            raise ValueError(f"Unknown write_gate_mode: {write_gate_mode}")
        if readout_mode not in ("key", "dual", "query"):
            raise ValueError(f"Unknown readout_mode: {readout_mode}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.use_conv = use_conv
        self.write_gate_mode = write_gate_mode
        self.use_decay = use_decay
        self.readout_mode = readout_mode
        self.eps = eps

        if use_conv:
            cw = torch.zeros(d_model, 4)
            cw[:, 3] = 1.0
            self.conv_weight = nn.Parameter(cw)
        else:
            self.conv_weight = None

        self.needs_q = (write_gate_mode != "c_only") or (readout_mode == "query")
        proj_mult = 3 if self.needs_q else 2
        self.qkv_proj = nn.Linear(d_model, proj_mult * d_model, bias=False)
        nn.init.normal_(self.qkv_proj.weight, std=0.02)

        if write_gate_mode == "qv_factorized":
            self.write_gate = nn.Linear(2 * d_model, 2 * n_heads, bias=True)
            nn.init.zeros_(self.write_gate.weight)
            wb = torch.zeros(2 * n_heads)
            wb[:n_heads] = write_bias_init
            self.write_gate.bias = nn.Parameter(wb)
        elif write_gate_mode == "qv_unfactorized":
            self.write_gate = nn.Linear(2 * d_model, n_heads, bias=True)
            nn.init.zeros_(self.write_gate.weight)
            nn.init.constant_(self.write_gate.bias, self._MATCHED_SINGLE_BIAS)
        else:
            self.write_gate = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.write_gate.weight)
            nn.init.constant_(self.write_gate.bias, self._MATCHED_SINGLE_BIAS)

        if use_decay:
            self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.decay_proj.weight)
            nn.init.constant_(self.decay_proj.bias, decay_bias_init)
        else:
            self.decay_proj = None

        self.out_norm = nn.Parameter(torch.ones(n_heads, self.head_dim))
        if readout_mode == "dual":
            self.out_norm_p = nn.Parameter(torch.ones(n_heads, self.head_dim))
            mix_w = torch.zeros(n_heads, 2 * self.head_dim, self.head_dim)
            mix_w[:, : self.head_dim, :] = torch.eye(self.head_dim)
            nn.init.normal_(mix_w[:, self.head_dim :, :], std=0.02)
            self.mix_weight = nn.Parameter(mix_w)
        else:
            self.out_norm_p = None
            self.mix_weight = None

        self.out_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_gate.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2 * max(1, n_layers)))

    def init_state(self, batch_size: int, device: torch.device | None = None) -> GRNState:
        dev = device if device is not None else self.out_proj.weight.device
        return GRNState(
            S=torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=dev),
            k_prev=torch.zeros(batch_size, self.n_heads, self.head_dim, dtype=torch.float32, device=dev),
            conv_hist=torch.zeros(batch_size, 3, self.d_model, dtype=torch.float32, device=dev),
        )

    def _project_qkv_and_gates(self, c_act: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        B, T, D = c_act.shape
        H, E = self.n_heads, self.head_dim
        if self.needs_q:
            qkv = self.qkv_proj(c_act).float().view(B, T, 3, H, E)
            q, k, v = qkv.unbind(dim=2)
        else:
            kv = self.qkv_proj(c_act).float().view(B, T, 2, H, E)
            k, v = kv.unbind(dim=2)
            q = None

        with torch.amp.autocast(device_type=c_act.device.type, enabled=False):
            c_fp32 = c_act.float()
            k_norm = F.normalize(k, dim=-1, eps=self.eps)
            q_norm = F.normalize(q, dim=-1, eps=self.eps) if (self.readout_mode == "query" and q is not None) else None

            if self.write_gate_mode == "qv_factorized":
                assert q is not None
                qv = torch.cat([q.reshape(B, T, D), v.reshape(B, T, D)], dim=-1)
                gl = self.write_gate(qv).float()
                beta = torch.sigmoid(gl[..., :H]) * torch.sigmoid(gl[..., H:])
            elif self.write_gate_mode == "qv_unfactorized":
                assert q is not None
                qv = torch.cat([q.reshape(B, T, D), v.reshape(B, T, D)], dim=-1)
                beta = torch.sigmoid(self.write_gate(qv).float())
            else:
                beta = torch.sigmoid(self.write_gate(c_fp32).float())

            if self.use_decay:
                assert self.decay_proj is not None
                alpha = torch.exp(-F.softplus(self.decay_proj(c_fp32).float())).clamp(min=1e-4)
            else:
                alpha = torch.ones(B, T, H, dtype=torch.float32, device=c_act.device)

        return k_norm, v, beta, alpha, q_norm

    def forward(
        self,
        x: Tensor,
        state: GRNState | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, GRNState]:
        B, N, D = x.shape
        H, E, C = self.n_heads, self.head_dim, self.chunk_size
        if state is None:
            state = self.init_state(B, x.device)
        S, k_prev, conv_hist = state

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            c, new_conv_hist = _apply_depthwise_conv4(x.float(), conv_hist, self.conv_weight)
        c_act = c.to(x.dtype)

        pad = (-N) % C
        c_pad = F.pad(c_act, (0, 0, 0, pad)) if pad > 0 else c_act
        T = N + pad
        n_chunks = T // C

        k_norm, v, beta, alpha, q_norm = self._project_qkv_and_gates(c_pad)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            last_k = k_norm[:, N - 1]
            if pad > 0:
                mask = (torch.arange(T, device=x.device) < N).float().view(1, T, 1)
                beta = beta * mask
                alpha = alpha * mask + (1.0 - mask)

            k_shift = torch.cat([k_prev[:, None, :, :], k_norm[:, :-1, :, :]], dim=1)
            K = k_norm.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            Kw = k_shift.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            V = v.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            B_c = beta.view(B, n_chunks, C, H).permute(0, 3, 1, 2)
            A_c = alpha.view(B, n_chunks, C, H).permute(0, 3, 1, 2)
            Q_c = q_norm.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4) if q_norm is not None else None

            KwKw = Kw @ Kw.transpose(-1, -2)
            eye = torch.eye(C, dtype=torch.float32, device=x.device)

            if self.use_decay:
                G = torch.log(A_c).cumsum(dim=-1)
                gexp = G.exp()
                Dm = (G[..., :, None] - G[..., None, :]).clamp(max=0.0).exp()
                L_mat = (B_c[..., None] * Dm * KwKw).tril(diagonal=-1) + eye
                rhs_both = torch.cat([B_c[..., None] * V, (B_c * gexp)[..., None] * Kw], dim=-1)
            else:
                gexp = None
                Dm = None
                L_mat = (B_c[..., None] * KwKw).tril(diagonal=-1) + eye
                rhs_both = torch.cat([B_c[..., None] * V, B_c[..., None] * Kw], dim=-1)

            sol_both = torch.linalg.solve_triangular(L_mat, rhs_both, upper=False)
            U_all, P_all = sol_both.split(E, dim=-1)

            S_list = []
            W_list = []
            if self.use_decay:
                assert Dm is not None and gexp is not None
                Kw_dec = Kw * Dm[..., -1, :, None]
                g_end = gexp[..., -1]
                for i in range(n_chunks):
                    S_list.append(S)
                    W_i = U_all[:, :, i] - P_all[:, :, i] @ S.transpose(-1, -2)
                    W_list.append(W_i)
                    S = g_end[:, :, i, None, None] * S + W_i.transpose(-1, -2) @ Kw_dec[:, :, i]
            else:
                for i in range(n_chunks):
                    S_list.append(S)
                    W_i = U_all[:, :, i] - P_all[:, :, i] @ S.transpose(-1, -2)
                    W_list.append(W_i)
                    S = S + W_i.transpose(-1, -2) @ Kw[:, :, i]

            S_hist = torch.stack(S_list, dim=2)
            W_all = torch.stack(W_list, dim=2)

            read_vec = Q_c if self.readout_mode == "query" else K
            assert read_vec is not None
            RKw = read_vec @ Kw.transpose(-1, -2)
            if self.use_decay:
                assert Dm is not None and gexp is not None
                out_s = gexp[..., None] * (read_vec @ S_hist.transpose(-1, -2)) + (Dm * RKw).tril(diagonal=0) @ W_all
            else:
                out_s = (read_vec @ S_hist.transpose(-1, -2)) + RKw.tril(diagonal=0) @ W_all

            O = out_s.reshape(B, H, T, E)[:, :, :N]
            O = _head_rms_norm(O, self.out_norm.float()[None, :, None, :], eps=self.eps)

            if self.readout_mode == "dual":
                assert self.out_norm_p is not None and self.mix_weight is not None
                if self.use_decay:
                    assert Dm is not None and gexp is not None
                    out_p = gexp[..., None] * (Kw @ S_hist.transpose(-1, -2)) + (Dm * KwKw).tril(diagonal=0) @ W_all
                else:
                    out_p = (Kw @ S_hist.transpose(-1, -2)) + KwKw.tril(diagonal=0) @ W_all
                Op = out_p.reshape(B, H, T, E)[:, :, :N]
                Op = _head_rms_norm(Op, self.out_norm_p.float()[None, :, None, :], eps=self.eps)
                O_cat = torch.cat([O, Op], dim=-1)
                O = torch.einsum("bhnf,hfe->bhne", O_cat, self.mix_weight.float())

            O_flat = O.permute(0, 2, 1, 3).reshape(B, N, D)

        gate_act = F.silu(self.out_gate(x))
        y = self.out_proj(O_flat.to(gate_act.dtype) * gate_act)

        return y.to(x.dtype), _detach_grn_state(S, last_k, new_conv_hist, detach_state)

    def step(self, x_t: Tensor, state: GRNState | None = None) -> tuple[Tensor, GRNState]:
        squeeze_seq = x_t.ndim == 2
        x_in = x_t.unsqueeze(1) if squeeze_seq else x_t
        B, _, D = x_in.shape
        if state is None:
            state = self.init_state(B, x_in.device)
        S, k_prev, conv_hist = state

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            c, new_conv_hist = _apply_depthwise_conv4(x_in.float(), conv_hist, self.conv_weight)
        k_norm, v, beta, alpha, q_norm = self._project_qkv_and_gates(c.to(x_in.dtype))

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            kt = k_norm[:, 0]
            vt = v[:, 0]
            bt = beta[:, 0]
            at = alpha[:, 0]

            if self.use_decay:
                S = at[..., None, None] * S
            pred = torch.einsum("bhef,bhf->bhe", S, k_prev)
            S = S + bt[..., None, None] * torch.einsum("bhe,bhf->bhef", vt - pred, k_prev)

            read_vec = q_norm[:, 0] if (self.readout_mode == "query" and q_norm is not None) else kt
            o_t = torch.einsum("bhef,bhf->bhe", S, read_vec)
            o_t = _head_rms_norm(o_t, self.out_norm.float()[None, :, :], eps=self.eps)

            if self.readout_mode == "dual":
                assert self.out_norm_p is not None and self.mix_weight is not None
                o_p = torch.einsum("bhef,bhf->bhe", S, k_prev)
                o_p = _head_rms_norm(o_p, self.out_norm_p.float()[None, :, :], eps=self.eps)
                o_cat = torch.cat([o_t, o_p], dim=-1)
                o_t = torch.einsum("bhf,hfe->bhe", o_cat, self.mix_weight.float())

            o_flat = o_t.reshape(B, 1, D)

        gate_act = F.silu(self.out_gate(x_in))
        y = self.out_proj(o_flat.to(gate_act.dtype) * gate_act)

        new_state = GRNState(S, kt, new_conv_hist.contiguous())
        out = y[:, 0] if squeeze_seq else y
        return out.to(x_t.dtype), new_state


# =============================================================================
# Paper-Faithful Falcon-1 (arXiv:2608.27763) — Scalar NLMS + Ridge Forgetting
# =============================================================================

class Falcon1Mixer(nn.Module):
    """Paper-faithful Falcon-1 (arXiv:2608.27763): lag-1 scalar NLMS with ridge forgetting.

    Features:
        phi(u) = RMSNorm(u) per head (paper default, §§4.1-4.2)
        x_t    = phi(k_{t-1})  (prefix-aligned lag-1 write feature; x_0 = 0 from zero state)
        beta_t = sigmoid(W_b c_t + b_b) in (0, 1)
        lambda_t = softplus(W_l c_t + b_l) >= 0  (ridge regularization / forgetting)
        eta_t  = beta_t / (||x_t||_2^2 + lambda_t + eps)
        alpha_t = (1 - eta_t * lambda_t).clamp(min=1e-4)

    Exact Recurrence (value x key state convention S_t in R^{E x E}):
        S_t = alpha_t * S_{t-1} + eta_t * (v_t - S_{t-1} x_t) x_t^T
        o_t = HeadRMSNorm(S_t read_t), where read_t = phi(q_t) (Falcon-1) or phi(k_t) (Key-Read)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        chunk_size: int = 64,
        use_conv: bool = True,
        readout_mode: str = "query",
        ridge_bias_init: float = -5.3,
        beta_bias_init: float = -2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        if readout_mode not in ("query", "key"):
            raise ValueError(f"Falcon1 readout_mode must be 'query' or 'key', got {readout_mode}")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.use_conv = use_conv
        self.readout_mode = readout_mode
        self.eps = eps

        if use_conv:
            cw = torch.zeros(d_model, 4)
            cw[:, 3] = 1.0
            self.conv_weight = nn.Parameter(cw)
        else:
            self.conv_weight = None

        proj_mult = 3 if readout_mode == "query" else 2
        self.qkv_proj = nn.Linear(d_model, proj_mult * d_model, bias=False)
        nn.init.normal_(self.qkv_proj.weight, std=0.02)

        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.beta_proj.weight)
        nn.init.constant_(self.beta_proj.bias, beta_bias_init)

        self.ridge_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.ridge_proj.weight)
        nn.init.constant_(self.ridge_proj.bias, ridge_bias_init)

        self.out_norm = nn.Parameter(torch.ones(n_heads, self.head_dim))
        self.out_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_gate.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2 * max(1, n_layers)))

    def init_state(self, batch_size: int, device: torch.device | None = None) -> GRNState:
        dev = device if device is not None else self.out_proj.weight.device
        return GRNState(
            S=torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=dev),
            k_prev=torch.zeros(batch_size, self.n_heads, self.head_dim, dtype=torch.float32, device=dev),
            conv_hist=torch.zeros(batch_size, 3, self.d_model, dtype=torch.float32, device=dev),
        )

    def _project_feats(self, c_act: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        B, T, _ = c_act.shape
        H, E = self.n_heads, self.head_dim
        if self.readout_mode == "query":
            qkv = self.qkv_proj(c_act).float().view(B, T, 3, H, E)
            q, k, v = qkv.unbind(dim=2)
        else:
            kv = self.qkv_proj(c_act).float().view(B, T, 2, H, E)
            k, v = kv.unbind(dim=2)
            q = None

        with torch.amp.autocast(device_type=c_act.device.type, enabled=False):
            c_fp32 = c_act.float()
            k_feat = _rms_feature_norm(k, eps=self.eps)
            q_feat = _rms_feature_norm(q, eps=self.eps) if q is not None else None
            beta = torch.sigmoid(self.beta_proj(c_fp32).float())
            lam = F.softplus(self.ridge_proj(c_fp32).float())
        return k_feat, v, beta, lam, q_feat

    def forward(
        self,
        x: Tensor,
        state: GRNState | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, GRNState]:
        B, N, D = x.shape
        H, E, C = self.n_heads, self.head_dim, self.chunk_size
        if state is None:
            state = self.init_state(B, x.device)
        S, k_prev, conv_hist = state

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            c, new_conv_hist = _apply_depthwise_conv4(x.float(), conv_hist, self.conv_weight)
        c_act = c.to(x.dtype)

        pad = (-N) % C
        c_pad = F.pad(c_act, (0, 0, 0, pad)) if pad > 0 else c_act
        T = N + pad
        n_chunks = T // C

        k_feat, v, beta, lam, q_feat = self._project_feats(c_pad)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            last_k = k_feat[:, N - 1]
            x_shift = torch.cat([k_prev[:, None, :, :], k_feat[:, :-1, :, :]], dim=1)  # (B, T, H, E)

            x_norm_sq = x_shift.pow(2).sum(dim=-1)  # (B, T, H)
            eta = beta / (x_norm_sq + lam + self.eps)
            alpha = (1.0 - eta * lam).clamp(min=1e-4)

            if pad > 0:
                mask = (torch.arange(T, device=x.device) < N).float().view(1, T, 1)
                eta = eta * mask
                alpha = alpha * mask + (1.0 - mask)

            K = k_feat.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            Xw = x_shift.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            V = v.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            Eta_c = eta.view(B, n_chunks, C, H).permute(0, 3, 1, 2)
            A_c = alpha.view(B, n_chunks, C, H).permute(0, 3, 1, 2)
            Q_c = q_feat.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4) if q_feat is not None else None

            # Exact WY for S_t = alpha_t * S_{t-1} + eta_t * (v_t - S_{t-1} x_t) x_t^T:
            # Note residual uses S_{t-1}, so G_prev[t] = G[t-1] = G[t] - log(alpha_t).
            log_a = torch.log(A_c)
            G = log_a.cumsum(dim=-1)
            G_prev = G - log_a
            gexp = G.exp()
            g_prev = G_prev.exp()
            Dm = (G[..., :, None] - G[..., None, :]).clamp(max=0.0).exp()
            Dm_prev = (G_prev[..., :, None] - G[..., None, :]).clamp(max=0.0).exp()

            XX = Xw @ Xw.transpose(-1, -2)
            eye = torch.eye(C, dtype=torch.float32, device=x.device)
            L_mat = (Eta_c[..., None] * Dm_prev * XX).tril(diagonal=-1) + eye
            rhs_both = torch.cat([Eta_c[..., None] * V, (Eta_c * g_prev)[..., None] * Xw], dim=-1)
            sol_both = torch.linalg.solve_triangular(L_mat, rhs_both, upper=False)
            U_all, P_all = sol_both.split(E, dim=-1)

            Xw_dec = Xw * Dm[..., -1, :, None]
            g_end = gexp[..., -1]

            S_list = []
            Z_list = []
            for i in range(n_chunks):
                S_list.append(S)
                Z_i = U_all[:, :, i] - P_all[:, :, i] @ S.transpose(-1, -2)
                Z_list.append(Z_i)
                S = g_end[:, :, i, None, None] * S + Z_i.transpose(-1, -2) @ Xw_dec[:, :, i]

            S_hist = torch.stack(S_list, dim=2)
            Z_all = torch.stack(Z_list, dim=2)

            read_vec = Q_c if self.readout_mode == "query" else K
            assert read_vec is not None
            RX = read_vec @ Xw.transpose(-1, -2)
            out_all = gexp[..., None] * (read_vec @ S_hist.transpose(-1, -2)) + (Dm * RX).tril(diagonal=0) @ Z_all
            O = out_all.reshape(B, H, T, E)[:, :, :N]
            O = _head_rms_norm(O, self.out_norm.float()[None, :, None, :], eps=self.eps)
            O_flat = O.permute(0, 2, 1, 3).reshape(B, N, D)

        gate_act = F.silu(self.out_gate(x))
        y = self.out_proj(O_flat.to(gate_act.dtype) * gate_act)

        return y.to(x.dtype), _detach_grn_state(S, last_k, new_conv_hist, detach_state)

    def step(self, x_t: Tensor, state: GRNState | None = None) -> tuple[Tensor, GRNState]:
        squeeze_seq = x_t.ndim == 2
        x_in = x_t.unsqueeze(1) if squeeze_seq else x_t
        B, _, D = x_in.shape
        if state is None:
            state = self.init_state(B, x_in.device)
        S, k_prev, conv_hist = state

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            c, new_conv_hist = _apply_depthwise_conv4(x_in.float(), conv_hist, self.conv_weight)
        k_feat, v, beta, lam, q_feat = self._project_feats(c.to(x_in.dtype))

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            kt = k_feat[:, 0]
            vt = v[:, 0]
            bt = beta[:, 0]
            lt = lam[:, 0]

            x_norm_sq = k_prev.pow(2).sum(dim=-1)
            eta_t = bt / (x_norm_sq + lt + self.eps)
            alpha_t = (1.0 - eta_t * lt).clamp(min=1e-4)

            pred = torch.einsum("bhef,bhf->bhe", S, k_prev)
            S = alpha_t[..., None, None] * S + eta_t[..., None, None] * torch.einsum(
                "bhe,bhf->bhef", vt - pred, k_prev
            )

            read_vec = q_feat[:, 0] if (self.readout_mode == "query" and q_feat is not None) else kt
            o_t = torch.einsum("bhef,bhf->bhe", S, read_vec)
            o_t = _head_rms_norm(o_t, self.out_norm.float()[None, :, :], eps=self.eps)
            o_flat = o_t.reshape(B, 1, D)

        gate_act = F.silu(self.out_gate(x_in))
        y = self.out_proj(o_flat.to(gate_act.dtype) * gate_act)

        new_state = GRNState(S, kt, new_conv_hist.contiguous())
        out = y[:, 0] if squeeze_seq else y
        return out.to(x_t.dtype), new_state


# =============================================================================
# Paper-Faithful Gated DeltaNet-2 (arXiv:2605.22791)
# =============================================================================

class GatedDeltaNet2(nn.Module):
    """Paper-faithful Gated DeltaNet-2 (arXiv:2605.22791, Section 4 & Fig. 1).

    Architecture ordering matching paper:
      1. Linear Q, K, V projections from input x
      2. Short causal depthwise conv4 + SiLU applied independently to Q, K, V streams
      3. L2 normalization on Q and K
      4. Separate input-conditioned channel-wise gate branches from x:
           - alpha_t = exp(-softplus(W_d x_t + b_d)) in [1e-4, 1]^{H x E}  (KDA channel-wise decay)
           - b_t     = sigmoid(W_b x_t + b_b)        in (0, 1)^{H x E}     (channel-wise erase gate)
           - w_t     = sigmoid(W_w x_t + b_w)        in (0, 1)^{H x E}     (channel-wise write gate)
      5. Exact recurrence (value x key state convention S_t in R^{E x E}):
           S_t = S_{t-1} Diag(alpha_t) (I - (b_t * k_t) k_t^T) + (w_t * v_t) k_t^T
           o_t = HeadRMSNorm(S_t q_t), gated by SiLU(W_g x_t)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        chunk_size: int = 32,
        use_conv: bool = True,
        checkpoint_grams: bool = False,
        decay_bias_init: float = -5.3,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.use_conv = use_conv
        self.checkpoint_grams = checkpoint_grams
        self.eps = eps

        # 1. Linear QKV projections directly on x
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        nn.init.normal_(self.qkv_proj.weight, std=0.02)

        # 2. Separate short causal depthwise conv4 on Q, K, V (packed as 3 * d_model channels)
        if use_conv:
            cw = torch.zeros(3 * d_model, 4)
            cw[:, 3] = 1.0
            self.qkv_conv_weight = nn.Parameter(cw)
        else:
            self.qkv_conv_weight = None

        # 3. Separate input-conditioned channel-wise gate branches from x
        gate_rank = max(16, self.head_dim)
        self.decay_a = nn.Linear(d_model, gate_rank, bias=False)
        self.decay_b = nn.Linear(gate_rank, d_model, bias=True)
        nn.init.normal_(self.decay_a.weight, std=0.02)
        nn.init.zeros_(self.decay_b.weight)
        nn.init.constant_(self.decay_b.bias, decay_bias_init)

        self.erase_a = nn.Linear(d_model, gate_rank, bias=False)
        self.erase_b = nn.Linear(gate_rank, d_model, bias=True)
        nn.init.normal_(self.erase_a.weight, std=0.02)
        nn.init.zeros_(self.erase_b.weight)
        nn.init.constant_(self.erase_b.bias, -1.0)

        self.write_a = nn.Linear(d_model, gate_rank, bias=False)
        self.write_b = nn.Linear(gate_rank, d_model, bias=True)
        nn.init.normal_(self.write_a.weight, std=0.02)
        nn.init.zeros_(self.write_b.weight)
        nn.init.constant_(self.write_b.bias, -1.0)

        self.out_norm = nn.Parameter(torch.ones(n_heads, self.head_dim))
        self.out_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_gate.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2 * max(1, n_layers)))

    def init_state(self, batch_size: int, device: torch.device | None = None) -> GDN2State:
        dev = device if device is not None else self.out_proj.weight.device
        return GDN2State(
            S=torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=dev),
            conv_hist=torch.zeros(batch_size, 3, 3 * self.d_model, dtype=torch.float32, device=dev),
        )

    def _project_qkv_and_gates(
        self, x: Tensor, conv_hist: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        B, N, D = x.shape
        H, E = self.n_heads, self.head_dim

        # Step 1: linear QKV from x (native autocast dtype)
        qkv_raw = self.qkv_proj(x)

        # Step 2: per-branch causal depthwise conv4 + SiLU in fp32
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            qkv_act, new_conv_hist = _apply_depthwise_conv4(qkv_raw.float(), conv_hist, self.qkv_conv_weight)
            q, k, v = qkv_act.view(B, N, 3, H, E).unbind(dim=2)
            q_norm = F.normalize(q, dim=-1, eps=self.eps)
            k_norm = F.normalize(k, dim=-1, eps=self.eps)

            # Step 3: separate input-conditioned channel-wise gate branches from x
            x_fp32 = x.float()
            alpha = torch.exp(-F.softplus(self.decay_b(self.decay_a(x_fp32)).float())).clamp(min=1e-4).view(B, N, H, E)
            b_gate = torch.sigmoid(self.erase_b(self.erase_a(x_fp32)).float()).view(B, N, H, E)
            w_gate = torch.sigmoid(self.write_b(self.write_a(x_fp32)).float()).view(B, N, H, E)

        return q_norm, k_norm, v, alpha, b_gate, w_gate, new_conv_hist

    @staticmethod
    def _compute_decayed_grams(
        U: Tensor, Q: Tensor, K: Tensor, G: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute A[t,j] = sum_e U[t,e] exp(G[t,e]-G[j,e]) K[j,e] and M[t,j] similarly for Q."""
        E = G.shape[-1]
        A_acc = None
        M_acc = None
        step = 16
        for e0 in range(0, E, step):
            e1 = min(e0 + step, E)
            gs = G[..., e0:e1]
            dm = (gs[..., :, None, :] - gs[..., None, :, :]).clamp(max=0.0).exp()
            ks = K[..., e0:e1]
            us = U[..., e0:e1]
            qs = Q[..., e0:e1]
            a_part = torch.einsum("bhmte,bhmtje,bhmje->bhmtj", us, dm, ks)
            m_part = torch.einsum("bhmte,bhmtje,bhmje->bhmtj", qs, dm, ks)
            A_acc = a_part if A_acc is None else (A_acc + a_part)
            M_acc = m_part if M_acc is None else (M_acc + m_part)
        assert A_acc is not None and M_acc is not None
        return A_acc, M_acc

    def forward(
        self,
        x: Tensor,
        state: GDN2State | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, GDN2State]:
        B, N, D = x.shape
        H, E, C = self.n_heads, self.head_dim, self.chunk_size
        if state is None:
            state = self.init_state(B, x.device)
        S, conv_hist = state

        q_norm, k_norm, v, alpha, b_gate, w_gate, new_conv_hist = self._project_qkv_and_gates(x, conv_hist)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            pad = (-N) % C
            T = N + pad
            n_chunks = T // C
            if pad > 0:
                z_pad = (0, 0, 0, 0, 0, pad)
                q_norm = F.pad(q_norm, z_pad)
                k_norm = F.pad(k_norm, z_pad)
                v = F.pad(v, z_pad)
                b_gate = F.pad(b_gate, z_pad)
                w_gate = F.pad(w_gate, z_pad)
                alpha = F.pad(alpha, z_pad, value=1.0)

            Q = q_norm.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            K = k_norm.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            V = v.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            A_c = alpha.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            B_c = b_gate.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            W_c = w_gate.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)

            U = B_c * K
            Vt = W_c * V
            G = torch.log(A_c).cumsum(dim=3)
            gexp = G.exp()

            # Explicit checkpoint_grams policy only — never silently checkpoints in eager mode (H2-03)
            if self.checkpoint_grams and self.training and torch.is_grad_enabled():
                A_gram, M_gram = grad_checkpoint(self._compute_decayed_grams, U, Q, K, G, use_reentrant=False)
            else:
                A_gram, M_gram = self._compute_decayed_grams(U, Q, K, G)

            eye = torch.eye(C, dtype=torch.float32, device=x.device)
            L_mat = A_gram.tril(diagonal=-1) + eye
            rhs_both = torch.cat([Vt, gexp * U], dim=-1)
            sol_both = torch.linalg.solve_triangular(L_mat, rhs_both, upper=False)
            V_hat, U_hat = sol_both.split(E, dim=-1)

            g_end = gexp[:, :, :, -1, :]
            d_end = (G[:, :, :, -1:, :] - G).clamp(max=0.0).exp()
            K_dec = K * d_end

            S_list = []
            Z_list = []
            for i in range(n_chunks):
                S_list.append(S)
                Z_i = V_hat[:, :, i] - U_hat[:, :, i] @ S.transpose(-1, -2)
                Z_list.append(Z_i)
                S = S * g_end[:, :, i, None, :] + Z_i.transpose(-1, -2) @ K_dec[:, :, i]

            S_hist = torch.stack(S_list, dim=2)
            Z_all = torch.stack(Z_list, dim=2)

            out_all = ((gexp * Q) @ S_hist.transpose(-1, -2)) + M_gram.tril(diagonal=0) @ Z_all
            O = out_all.reshape(B, H, T, E)[:, :, :N]
            O = _head_rms_norm(O, self.out_norm.float()[None, :, None, :], eps=self.eps)
            O_flat = O.permute(0, 2, 1, 3).reshape(B, N, D)

        gate_act = F.silu(self.out_gate(x))
        y = self.out_proj(O_flat.to(gate_act.dtype) * gate_act)

        new_state = GDN2State(S, new_conv_hist)
        return y.to(x.dtype), (new_state.detach() if detach_state else new_state)

    def step(self, x_t: Tensor, state: GDN2State | None = None) -> tuple[Tensor, GDN2State]:
        squeeze_seq = x_t.ndim == 2
        x_in = x_t.unsqueeze(1) if squeeze_seq else x_t
        B, _, D = x_in.shape
        if state is None:
            state = self.init_state(B, x_in.device)
        S, conv_hist = state

        q_norm, k_norm, v, alpha, b_gate, w_gate, new_conv_hist = self._project_qkv_and_gates(x_in, conv_hist)

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            qt = q_norm[:, 0]
            kt = k_norm[:, 0]
            vt = v[:, 0]
            at = alpha[:, 0]
            bt = b_gate[:, 0]
            wt = w_gate[:, 0]

            S_dec = S * at[:, :, None, :]
            ut = bt * kt
            pred = torch.einsum("bhef,bhf->bhe", S_dec, ut)
            zt = wt * vt - pred
            S = S_dec + torch.einsum("bhe,bhf->bhef", zt, kt)

            o_t = torch.einsum("bhef,bhf->bhe", S, qt)
            o_t = _head_rms_norm(o_t, self.out_norm.float()[None, :, :], eps=self.eps)
            o_flat = o_t.reshape(B, 1, D)

        gate_act = F.silu(self.out_gate(x_in))
        y = self.out_proj(o_flat.to(gate_act.dtype) * gate_act)

        new_state = GDN2State(S, new_conv_hist.contiguous())
        out = y[:, 0] if squeeze_seq else y
        return out.to(x_t.dtype), new_state


# =============================================================================
# Causal RoPE Multi-Head Attention (Flash/SDPA + Preallocated Static KV Cache)
# =============================================================================

def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat([y1, y2], dim=-1)


class RoPEAttention(nn.Module):
    """Standard Causal Multi-Head Attention with RoPE, SDPA FlashAttention, and static/dynamic KV cache."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE.")
        self.rope_base = rope_base

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.qkv_proj.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2 * max(1, n_layers)))

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _get_cos_sin(self, start_pos: int, length: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        positions = torch.arange(start_pos, start_pos + length, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device))
        cos = freqs.cos()[None, None, :, :].to(dtype)
        sin = freqs.sin()[None, None, :, :].to(dtype)
        return cos, sin

    def init_state(self, batch_size: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> AttnState:
        dev = device if device is not None else self.out_proj.weight.device
        empty = torch.empty(batch_size, self.n_heads, 0, self.head_dim, dtype=dtype, device=dev)
        return AttnState(empty, empty, 0)

    def init_static_state(
        self, batch_size: int, max_len: int, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16
    ) -> StaticAttnState:
        """Allocate fixed-size KV cache for zero-copy single-token autoregressive decoding (H05)."""
        dev = device if device is not None else self.out_proj.weight.device
        k_buf = torch.empty(batch_size, self.n_heads, max_len, self.head_dim, dtype=dtype, device=dev)
        v_buf = torch.empty(batch_size, self.n_heads, max_len, self.head_dim, dtype=dtype, device=dev)
        return StaticAttnState(k_buf, v_buf, 0)

    def forward_stateless(self, x: Tensor) -> Tensor:
        """Fast stateless causal forward for training (never retains KV cache)."""
        B, N, D = x.shape
        H, E = self.n_heads, self.head_dim
        qkv = self.qkv_proj(x).view(B, N, 3, H, E)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = self._get_cos_sin(0, N, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(o.transpose(1, 2).reshape(B, N, D))

    def forward(
        self,
        x: Tensor,
        state: AttnState | StaticAttnState | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, AttnState | StaticAttnState]:
        """Stateful causal forward. Always returns populated state even in training mode (M02)."""
        B, N, D = x.shape
        H, E = self.n_heads, self.head_dim
        start_pos = 0 if state is None else state.pos

        qkv = self.qkv_proj(x).view(B, N, 3, H, E)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self._get_cos_sin(start_pos, N, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if isinstance(state, StaticAttnState):
            end_pos = start_pos + N
            if end_pos > state.k_buf.shape[2]:
                raise ValueError(f"Static KV cache overflow: {end_pos} > {state.k_buf.shape[2]}")
            if state.k_buf.dtype != q.dtype or state.v_buf.dtype != q.dtype:
                raise TypeError(
                    f"Static KV cache dtype ({state.k_buf.dtype}) must match active projection dtype ({q.dtype}) for zero-copy decode (L2-01)."
                )
            state.k_buf[:, :, start_pos:end_pos, :] = k
            state.v_buf[:, :, start_pos:end_pos, :] = v
            k_all = state.k_buf[:, :, :end_pos, :]
            v_all = state.v_buf[:, :, :end_pos, :]
            if start_pos == 0:
                o = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
            elif N == 1:
                o = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
            else:
                q_pos = torch.arange(start_pos, end_pos, device=x.device)[:, None]
                k_pos = torch.arange(end_pos, device=x.device)[None, :]
                o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=(k_pos <= q_pos))
            y = self.out_proj(o.transpose(1, 2).reshape(B, N, D))
            new_st = StaticAttnState(state.k_buf, state.v_buf, end_pos)
            return y, (new_st.detach() if detach_state else new_st)

        if state is not None and state.k_cache.shape[2] > 0:
            k_all = torch.cat([state.k_cache.to(k.dtype), k], dim=2)
            v_all = torch.cat([state.v_cache.to(v.dtype), v], dim=2)
            T_past = state.k_cache.shape[2]
            if N == 1:
                o = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
            else:
                q_pos = torch.arange(T_past, T_past + N, device=x.device)[:, None]
                k_pos = torch.arange(T_past + N, device=x.device)[None, :]
                o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=(k_pos <= q_pos))
            y = self.out_proj(o.transpose(1, 2).reshape(B, N, D))
            new_state = AttnState(k_all, v_all, start_pos + N)
            return y, (new_state.detach() if detach_state else new_state)

        k_all, v_all = k, v
        o = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        y = self.out_proj(o.transpose(1, 2).reshape(B, N, D))
        if detach_state:
            # Clone initial k/v slices so v does not pin the 3x packed QKV allocation (M2-02)
            new_state = AttnState(
                k_all.detach().contiguous().clone(),
                v_all.detach().contiguous().clone(),
                start_pos + N,
            )
            return y, new_state
        return y, AttnState(k_all, v_all, start_pos + N)

    def step(
        self, x_t: Tensor, state: AttnState | StaticAttnState | None = None
    ) -> tuple[Tensor, AttnState | StaticAttnState]:
        squeeze_seq = x_t.ndim == 2
        x_in = x_t.unsqueeze(1) if squeeze_seq else x_t
        if state is None:
            state = self.init_state(x_in.shape[0], x_in.device, dtype=x_in.dtype)
        y, new_state = self.forward(x_in, state=state, detach_state=False)
        out = y[:, 0] if squeeze_seq else y
        return out, new_state


# =============================================================================
# Mixer Registry & Language Model Backbone
# =============================================================================

ALL_MIXERS = (
    "grn",
    "grn_no_decay",
    "grn_dual_readout",
    "grn_c_gate",
    "grn_unfact_qv_gate",
    "grn_no_conv",
    "falcon1",
    "falcon1_no_conv",
    "falcon1_key_read",
    "gdn2",
    "transformer",
)


def build_mixer(
    mixer_name: str,
    d_model: int,
    n_heads: int,
    n_layers: int = 1,
    chunk_size: int = 64,
) -> nn.Module:
    if mixer_name == "grn":
        return FastGatedRelayNet(d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size, use_conv=True)
    if mixer_name == "grn_no_conv":
        return FastGatedRelayNet(d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=chunk_size, use_conv=False)
    if mixer_name == "grn_no_decay":
        return GRNAblationMixer(
            d_model, n_heads, n_layers, chunk_size=chunk_size,
            use_conv=True, write_gate_mode="qv_factorized", use_decay=False, readout_mode="key",
        )
    if mixer_name == "grn_dual_readout":
        return GRNAblationMixer(
            d_model, n_heads, n_layers, chunk_size=chunk_size,
            use_conv=True, write_gate_mode="qv_factorized", use_decay=True, readout_mode="dual",
        )
    if mixer_name == "grn_c_gate":
        return GRNAblationMixer(
            d_model, n_heads, n_layers, chunk_size=chunk_size,
            use_conv=True, write_gate_mode="c_only", use_decay=True, readout_mode="key",
        )
    if mixer_name == "grn_unfact_qv_gate":
        return GRNAblationMixer(
            d_model, n_heads, n_layers, chunk_size=chunk_size,
            use_conv=True, write_gate_mode="qv_unfactorized", use_decay=True, readout_mode="key",
        )
    if mixer_name == "falcon1":
        return Falcon1Mixer(
            d_model, n_heads, n_layers, chunk_size=chunk_size, use_conv=True, readout_mode="query",
        )
    if mixer_name == "falcon1_no_conv":
        return Falcon1Mixer(
            d_model, n_heads, n_layers, chunk_size=chunk_size, use_conv=False, readout_mode="query",
        )
    if mixer_name == "falcon1_key_read":
        return Falcon1Mixer(
            d_model, n_heads, n_layers, chunk_size=chunk_size, use_conv=True, readout_mode="key",
        )
    if mixer_name == "gdn2":
        return GatedDeltaNet2(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers,
            chunk_size=min(chunk_size, 32), use_conv=True,
        )
    if mixer_name == "transformer":
        return RoPEAttention(d_model=d_model, n_heads=n_heads, n_layers=n_layers)
    raise ValueError(f"Unknown mixer_name: {mixer_name}. Expected one of {ALL_MIXERS}.")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        y = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_layers: int = 1) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        nn.init.normal_(self.w_gate_up.weight, std=0.02)
        nn.init.normal_(self.w_down.weight, std=0.02 / math.sqrt(2 * max(1, n_layers)))

    def forward(self, x: Tensor) -> Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(
        self,
        mixer_name: str,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.mixer = build_mixer(mixer_name, d_model, n_heads, n_layers, chunk_size=chunk_size)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff, n_layers=n_layers)

    def forward_train(self, x: Tensor) -> Tensor:
        """Stateless training forward (compilable per-block cleanly with torch.compile)."""
        if isinstance(self.mixer, RoPEAttention):
            h = self.mixer.forward_stateless(self.norm1(x))
        else:
            h, _ = self.mixer(self.norm1(x), state=None, detach_state=True)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x

    def forward(
        self,
        x: Tensor,
        state: Any = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, Any]:
        h, new_state = self.mixer(self.norm1(x), state=state, detach_state=detach_state)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, new_state

    def step(self, x_t: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        h, new_state = self.mixer.step(self.norm1(x_t), state=state)
        x_t = x_t + h
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, new_state


class RelayLM(nn.Module):
    """Parameter-matched autoregressive LM supporting any mixer in ALL_MIXERS."""

    def __init__(
        self,
        mixer_name: str,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        chunk_size: int = 64,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.mixer_name = mixer_name
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.grad_checkpointing = grad_checkpointing

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [Block(mixer_name, d_model, n_heads, d_ff, n_layers, chunk_size=chunk_size) for _ in range(n_layers)]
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
        out = []
        for blk in self.blocks:
            if isinstance(blk.mixer, RoPEAttention):
                out.append(blk.mixer.init_static_state(batch_size, max_len, device=device, dtype=dtype))
            else:
                out.append(blk.mixer.init_state(batch_size, device=device))
        return out

    def forward_hidden(
        self,
        input_ids: Tensor,
        states: list[Any] | None = None,
        detach_state: bool = True,
        return_states: bool = False,
    ) -> Tensor | tuple[Tensor, list[Any]]:
        """Return post-norm_f hidden states (B, N, D) without materializing vocab logits (C01)."""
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


DEFAULT_GRN_DFF: dict[tuple[int, int, int], int] = {
    (768, 12, 12): 1856,
    (512, 8, 8): 1536,
    (384, 6, 6): 1088,
    (256, 4, 4): 704,
    (256, 4, 2): 704,
    (128, 4, 2): 352,
}


def compute_matched_dff(
    mixer_name: str,
    d_model: int,
    n_heads: int,
    n_layers: int,
    chunk_size: int = 64,
    base_grn_dff: int | None = None,
) -> tuple[int, int, int]:
    if base_grn_dff is None:
        base_grn_dff = DEFAULT_GRN_DFF.get(
            (d_model, n_heads, n_layers),
            max(64, int(round((8 * d_model / 3) / 32) * 32)),
        )

    with torch.device("meta"):
        grn_mixer = build_mixer("grn", d_model, n_heads, n_layers, chunk_size=chunk_size)
        cand_mixer = build_mixer(mixer_name, d_model, n_heads, n_layers, chunk_size=chunk_size)
    grn_m = sum(p.numel() for p in grn_mixer.parameters())
    cand_m = sum(p.numel() for p in cand_mixer.parameters())

    norm_params = n_layers * 2 * d_model + d_model
    grn_non_emb = n_layers * (grn_m + 3 * d_model * base_grn_dff) + norm_params

    if mixer_name == "grn":
        return base_grn_dff, grn_non_emb, grn_non_emb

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
        raise RuntimeError(
            f"Failed to match non-emb params within 1% for {mixer_name}: "
            f"{cand_non_emb} vs {grn_non_emb} (rel_err={rel_err:.4f})"
        )
    return cand_dff, cand_non_emb, grn_non_emb


def build_lm(
    mixer_name: str,
    vocab_size: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    chunk_size: int = 64,
    grad_checkpointing: bool = False,
    base_grn_dff: int | None = None,
) -> RelayLM:
    d_ff, _, _ = compute_matched_dff(
        mixer_name, d_model, n_heads, n_layers, chunk_size=chunk_size, base_grn_dff=base_grn_dff
    )
    return RelayLM(
        mixer_name=mixer_name,
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        chunk_size=chunk_size,
        grad_checkpointing=grad_checkpointing,
    )


def mean_state_frobenius_norm(states: list[Any]) -> float | None:
    """Mean per-layer Frobenius norm ||S_layer||_F = sqrt(sum_{h,i,j} S_{h,i,j}^2) averaged over samples & layers (L02)."""
    norms = []
    for st in states:
        if hasattr(st, "S"):
            # Full layer state Frobenius norm over (H, E, E) for each batch element, then batch mean
            norms.append(torch.linalg.vector_norm(st.S.float(), dim=(-3, -2, -1)).mean().item())
    if not norms:
        return None
    return float(sum(norms) / len(norms))


# =============================================================================
# Verification Gate (Strict FP32 + Production CUDA BF16/TF32 + Adversarial Tests)
# =============================================================================

def run_verification_gate(device_str: str | None = None) -> None:
    """Verify every mixer on strict FP32 parity, production BF16+TF32 parity, causality, grads, and param matching."""
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"=== GRN Verification Gate (device={device}) ===")

    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cu = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    try:
        B, L, D, H = 2, 140, 256, 4
        torch.manual_seed(0)
        x = torch.randn(B, L, D, device=device, dtype=torch.float32)
        x_mod = x.clone()
        x_mod[:, 70:, :] += 1.0

        # 0. Verify FastGatedRelayNet matches canonical GatedRelayNet (fwd + state + grads)
        for uc in (True, False):
            torch.manual_seed(7)
            ref = GatedRelayNet(d_model=D, n_heads=H, n_layers=6, chunk_size=32, use_conv=uc).to(device)
            fast = FastGatedRelayNet(d_model=D, n_heads=H, n_layers=6, chunk_size=32, use_conv=uc).to(device)
            with torch.no_grad():
                for pname, p in ref.named_parameters():
                    if any(k in pname for k in ("write_gate", "decay")) and p.ndim >= 2:
                        p.normal_(0.0, 0.05)
            fast.load_state_dict(ref.state_dict(), strict=True)
            xr1 = x.detach().clone().requires_grad_(True)
            xr2 = x.detach().clone().requires_grad_(True)
            y_r, s_r = ref(xr1)
            y_f, s_f = fast(xr2)
            y_r.pow(2).mean().backward()
            y_f.pow(2).mean().backward()
            fd = (y_r - y_f).abs().max().item()
            sd = (s_r.S - s_f.S).abs().max().item()
            gd = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(ref.parameters(), fast.parameters()))
            print(f"  [FastGRN vs Canonical use_conv={str(uc):5s}] fwd={fd:.2e} | state={sd:.2e} | grad={gd:.2e}")
            assert fd < 1e-5 and sd < 1e-5 and gd < 1e-5
            # Canonical GRN detached state storage hygiene check (M2-01)
            for f in s_r:
                if torch.is_tensor(f):
                    assert f.untyped_storage().nbytes() == f.numel() * f.element_size(), (
                        f"Canonical GRN detached state retains excess storage: {f.untyped_storage().nbytes()} != {f.numel()*f.element_size()}"
                    )

        # 1. Strict FP32 parity, streaming, causality, static KV cache, and autocast gradients
        for name in ALL_MIXERS:
            torch.manual_seed(42)
            layer = build_mixer(name, d_model=D, n_heads=H, n_layers=6, chunk_size=32).to(device)
            with torch.no_grad():
                for pname, p in layer.named_parameters():
                    if any(k in pname for k in ("write_gate", "beta_proj", "ridge_proj", "decay", "erase", "write_b")) and p.ndim >= 2:
                        p.normal_(0.0, 0.05)

            layer.eval()
            with torch.no_grad():
                y_full, st_full = layer(x)

                # Step parity
                st = layer.init_state(B, device=device)
                ys = []
                for t in range(L):
                    yt, st = layer.step(x[:, t], st)
                    ys.append(yt)
                y_step = torch.stack(ys, dim=1)
                step_diff = (y_full - y_step).abs().max().item()
                if hasattr(st_full, "S"):
                    state_diff = (st_full.S - st.S).abs().max().item()
                else:
                    state_diff = max(
                        (st_full.k_cache - st.k_cache).abs().max().item(),
                        (st_full.v_cache - st.v_cache).abs().max().item(),
                    )

                # Static KV cache parity for Transformer (H05)
                if isinstance(layer, RoPEAttention):
                    st_static = layer.init_static_state(B, L + 16, device=device, dtype=torch.float32)
                    ys_st = []
                    for t in range(L):
                        yt, st_static = layer.step(x[:, t], st_static)
                        ys_st.append(yt)
                    static_diff = (y_full - torch.stack(ys_st, dim=1)).abs().max().item()
                    assert static_diff < 1e-5, f"Static KV cache parity failed: {static_diff}"

                # Multi-chunk streaming continuity
                y1, s1 = layer(x[:, :53])
                y2, s2 = layer(x[:, 53:109], s1)
                y3, s3 = layer(x[:, 109:], s2)
                mc_diff = (y_full - torch.cat([y1, y2, y3], dim=1)).abs().max().item()
                if hasattr(st_full, "S"):
                    mc_state_diff = (st_full.S - s3.S).abs().max().item()
                else:
                    mc_state_diff = (st_full.k_cache - s3.k_cache).abs().max().item()

                # Detached storage hygiene check for ALL mixers including dynamic AttnState (M03, M2-02)
                for st_chk in (s1, s3):
                    for f in st_chk:
                        if torch.is_tensor(f):
                            assert f.untyped_storage().nbytes() == f.numel() * f.element_size(), (
                                f"{name}: detached state retains excess storage ({f.untyped_storage().nbytes()} != {f.numel()*f.element_size()})"
                            )

                # Exact causality check
                y_mod, _ = layer(x_mod)
                causal_diff = (y_full[:, :70] - y_mod[:, :70]).abs().max().item()

            # Training stateful return check (M02) & finite gradients under BF16 autocast
            layer.train()
            layer.zero_grad(set_to_none=True)
            x_bf = x.detach().clone().requires_grad_(True)
            bf16_enabled = device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16_enabled):
                y_tr, st_tr = layer(x_bf)
                assert st_tr is not None, f"{name}: forward() returned None state in train mode"
                loss = y_tr.float().pow(2).mean()
            loss.backward()
            missing_grads = [n for n, p in layer.named_parameters() if p.grad is None]
            nonfinite_grads = [n for n, p in layer.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item()]
            grad_ok = (len(missing_grads) == 0) and (len(nonfinite_grads) == 0) and torch.isfinite(x_bf.grad).all().item()

            grad_label = "bf16_grad_ok" if bf16_enabled else "fp32_grad_ok"
            print(
                f"  {name:18s} | step={step_diff:.2e} | st={state_diff:.2e} "
                f"| mc={mc_diff:.2e} | mc_st={mc_state_diff:.2e} | causal={causal_diff:.1e} | {grad_label}={grad_ok}"
            )
            assert step_diff < 1e-5, f"{name}: step_diff={step_diff}"
            assert state_diff < 1e-5, f"{name}: state_diff={state_diff}"
            assert mc_diff < 1e-5, f"{name}: mc_diff={mc_diff}"
            assert mc_state_diff < 1e-5, f"{name}: mc_state_diff={mc_state_diff}"
            assert causal_diff == 0.0, f"{name}: causal_diff={causal_diff}"
            assert grad_ok, f"{name}: missing={missing_grads}, nonfinite={nonfinite_grads}"

        # 2. Production CUDA BF16 + TF32 matched-policy parity & adversarial collinear/saturated stress (M07, M08)
        if device.type == "cuda":
            print("\n--- Production CUDA (BF16 autocast + TF32) Parity & Adversarial Stress ---")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            # Nearly collinear input + high magnitude to stress WY solve conditioning
            base_vec = torch.randn(1, 1, D, device=device)
            x_adv = base_vec + 0.05 * torch.randn(1, 192, D, device=device)
            for name in ("grn", "falcon1", "gdn2", "transformer"):
                torch.manual_seed(99)
                layer = build_mixer(name, d_model=D, n_heads=H, n_layers=6, chunk_size=32).to(device).eval()
                with torch.no_grad():
                    for pname, p in layer.named_parameters():
                        if any(k in pname for k in ("write_gate", "beta_proj", "erase", "write_b")) and p.ndim == 1:
                            p.fill_(2.0)  # Saturated high write/erase gates
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        y_f, st_f = layer(x_adv)
                        st = layer.init_state(1, device=device)
                        ys = []
                        for t in range(x_adv.shape[1]):
                            yt, st = layer.step(x_adv[:, t], st)
                            ys.append(yt)
                        y_s = torch.stack(ys, dim=1)
                    assert torch.isfinite(y_f).all() and torch.isfinite(y_s).all(), f"{name}: non-finite in adv BF16"
                    diff_bf16 = (y_f.float() - y_s.float()).abs().max().item()
                    print(f"  [CUDA BF16+TF32 adv] {name:12s} | max_diff={diff_bf16:.2e} | finite=True")
                    assert diff_bf16 < 5e-2, f"{name}: excessive BF16+TF32 drift {diff_bf16}"

        print("\n--- Parameter Matching Check (non-emb within +/-1%) ---")
        scales = [
            ("Suite1 (768x12)", 768, 12, 12, ("grn", "gdn2", "falcon1", "transformer")),
            ("Suite3 (512x8)", 512, 8, 8, (
                "grn", "grn_no_decay", "grn_dual_readout", "grn_c_gate",
                "grn_unfact_qv_gate", "grn_no_conv", "falcon1_no_conv", "falcon1_key_read", "falcon1",
            )),
            ("Suite4 (256x4)", 256, 4, 4, ("grn", "gdn2", "falcon1_key_read", "falcon1")),
            ("Suite5 (384x6)", 384, 6, 6, ("grn", "gdn2", "falcon1")),
            ("Suite6-S (128x2)", 128, 4, 2, ("grn", "grn_no_decay", "falcon1", "falcon1_key_read", "gdn2", "transformer")),
            ("Suite6-L (256x2)", 256, 4, 2, ("grn", "grn_no_decay", "falcon1", "falcon1_key_read", "gdn2", "transformer")),
        ]
        for label, dm, nh, nl, models in scales:
            print(f"  [{label}]")
            for m in models:
                dff, non_emb, target = compute_matched_dff(m, dm, nh, nl)
                with torch.device("meta"):
                    lm = build_lm(m, vocab_size=50257, d_model=dm, n_heads=nh, n_layers=nl)
                tot, actual_non_emb = lm.count_params()
                assert actual_non_emb == non_emb, f"Mismatch {actual_non_emb} != {non_emb}"
                pct = 100.0 * (non_emb - target) / target
                assert abs(pct) < 1.0, f"{label} {m}: rel_err={pct:.3f}%"
                print(f"    {m:18s} | d_ff={dff:4d} | non_emb={non_emb/1e6:6.3f}M ({pct:+.3f}%) | total={tot/1e6:6.2f}M")

        print("\n=== ALL VERIFICATION GATE CHECKS PASSED ===")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cu


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Run full verification gate")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run_verification_gate(device_str=args.device)

"""Gated RelayNet (GRN) — Canonical single-state sequence mixer.

Four-component recurrence:
  1. Lag-1 delta update (k_{t-1} -> v_t) with unit-normalized keys k_t
  2. Factorized [q_t, v_t]-conditioned write gate: beta_t = sigmoid(g1) * sigmoid(g2)
  3. Input-dependent learned decay: alpha_t = exp(-softplus(W_d c_t + b_d))
  4. Single key-basis readout: o_t = RMSNorm(S_t k_t), gated by SiLU(W_g x_t)

Recurrence:
  S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} k_{t-1}) k_{t-1}^T
  o_t = S_t k_t

Pure PyTorch, zero external dependencies, chunkwise parallel training via
triangular WY solve + O(1)-per-token recurrent inference via `step()`.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class GRNState(NamedTuple):
    """Recurrent state for GatedRelayNet.

    Attributes:
        S: Fast-weight state matrix of shape (B, H, E, E), float32.
        k_prev: Previous unit-normalized key of shape (B, H, E), float32.
        conv_hist: Last 3 pre-conv inputs of shape (B, 3, D), float32 (unused if use_conv=False).
    """

    S: Tensor
    k_prev: Tensor
    conv_hist: Tensor

    def detach(self) -> GRNState:
        return GRNState(
            self.S.detach().contiguous().clone(),
            self.k_prev.detach().contiguous().clone(),
            self.conv_hist.detach().contiguous().clone(),
        )


def _head_rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


class GatedRelayNet(nn.Module):
    """Canonical Gated RelayNet sequence mixer (os-only + Decay).

    Args:
        d_model: Model hidden dimension (must be divisible by n_heads).
        n_heads: Number of fast-weight heads H (head dim E = d_model // n_heads).
        n_layers: Total number of layers in the backbone (scales output projection init).
        chunk_size: Chunk length C for parallel triangular WY training.
        use_conv: Whether to apply a causal depthwise conv4 before QKV projection.
        decay_bias_init: Initial bias for decay projection (-5.3 -> alpha_0 ~= 0.995).
        write_bias_init: Initial bias for first half of factorized [q, v] write gate (-2.0 -> beta_0 ~= 0.06).
        eps: Numerical epsilon for RMSNorm and key normalization.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        chunk_size: int = 64,
        use_conv: bool = True,
        decay_bias_init: float = -5.3,
        write_bias_init: float = -2.0,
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
        self.eps = eps

        if use_conv:
            cw = torch.zeros(d_model, 4)
            cw[:, 3] = 1.0  # Identity initialization at current timestep
            self.conv_weight = nn.Parameter(cw)

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)

        # Factorized [q, v]-conditioned write gate: beta = sigmoid(g1) * sigmoid(g2)
        self.write_gate = nn.Linear(2 * d_model, 2 * n_heads, bias=True)
        nn.init.zeros_(self.write_gate.weight)
        write_bias = torch.zeros(2 * n_heads)
        write_bias[:n_heads] = write_bias_init
        self.write_gate.bias = nn.Parameter(write_bias)

        # Input-dependent decay gate: alpha = exp(-softplus(W_d c + b_d))
        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.decay_proj.weight)
        nn.init.constant_(self.decay_proj.bias, decay_bias_init)

        # Output head-RMSNorm, SiLU output gate, and output projection
        self.out_norm = nn.Parameter(torch.ones(n_heads, self.head_dim))
        self.out_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        nn.init.normal_(self.qkv_proj.weight, std=0.02)
        nn.init.normal_(self.out_gate.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2 * max(1, n_layers)))

    def init_state(self, batch_size: int, device: torch.device | None = None) -> GRNState:
        """Create a zero-initialized recurrent state."""
        dev = device if device is not None else self.out_proj.weight.device
        return GRNState(
            S=torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=dev),
            k_prev=torch.zeros(batch_size, self.n_heads, self.head_dim, dtype=torch.float32, device=dev),
            conv_hist=torch.zeros(batch_size, 3, self.d_model, dtype=torch.float32, device=dev),
        )

    def _apply_conv(self, x_fp32: Tensor, conv_hist: Tensor) -> tuple[Tensor, Tensor]:
        if not self.use_conv:
            return F.silu(x_fp32), conv_hist
        N = x_fp32.shape[1]
        xp = torch.cat([conv_hist.float(), x_fp32], dim=1)  # (B, N + 3, D)
        w = self.conv_weight.float()
        c = (
            xp[:, 0:N] * w[:, 0]
            + xp[:, 1 : N + 1] * w[:, 1]
            + xp[:, 2 : N + 2] * w[:, 2]
            + xp[:, 3 : N + 3] * w[:, 3]
        )
        return F.silu(c), xp[:, -3:]

    def _project_feats(self, c: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        B, T, D = c.shape
        H, E = self.n_heads, self.head_dim
        qkv = self.qkv_proj(c).float().view(B, T, 3, H, E)
        q, k, v = qkv.unbind(dim=2)
        k_norm = F.normalize(k, dim=-1, eps=self.eps)

        qv = torch.cat([q.reshape(B, T, D), v.reshape(B, T, D)], dim=-1)
        gl = self.write_gate(qv).float()
        beta = torch.sigmoid(gl[..., :H]) * torch.sigmoid(gl[..., H:])

        alpha = torch.exp(-F.softplus(self.decay_proj(c).float())).clamp(min=1e-4)
        return k_norm, v, beta, alpha

    @staticmethod
    def _chunk_scan(
        S: Tensor,
        k_prev: Tensor,
        K: Tensor,
        V: Tensor,
        beta: Tensor,
        alpha: Tensor,
        eye: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Exact parallel chunkwise update + key-basis readout via triangular WY solve.

        Shapes:
            S: (B, H, E, E), k_prev: (B, H, E)
            K, V: (B, H, C, E), beta, alpha: (B, H, C)
        """
        Kw = torch.cat([k_prev[:, :, None, :], K[:, :, :-1]], dim=2)  # Lag-1 write keys
        KwKw = Kw @ Kw.transpose(-1, -2)

        G = torch.log(alpha).cumsum(dim=-1)  # (B, H, C)
        gexp = G.exp()
        Dm = (G[..., :, None] - G[..., None, :]).clamp(max=0.0).exp()  # Lower-triangular decay

        # Solve (I + tril(beta * Dm * KwKw, -1)) W = beta * (V - gexp * (S @ Kw))
        off = (beta[..., None] * Dm * KwKw).tril(diagonal=-1)
        rhs = beta[..., None] * (V - gexp[..., None] * torch.einsum("bhev,bhcv->bhce", S, Kw))
        W = torch.linalg.solve_triangular(off + eye, rhs, upper=False)

        # End-of-chunk state update
        S_next = gexp[..., -1, None, None] * S + torch.einsum("bhc,bhce,bhcf->bhef", Dm[..., -1, :], W, Kw)

        # Single key-basis readout: o_t = S_t k_t
        KKw = K @ Kw.transpose(-1, -2)
        out = gexp[..., None] * torch.einsum("bhev,bhcv->bhce", S, K) + (Dm * KKw).tril(diagonal=0) @ W
        return out, S_next, K[:, :, -1]

    def forward(
        self,
        x: Tensor,
        state: GRNState | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, GRNState]:
        """Parallel chunkwise forward pass.

        Args:
            x: Input tensor of shape (B, N, D).
            state: Optional prior GRNState for streaming / TBPTT.
            detach_state: If True, detaches returned state from the autograd graph.

        Returns:
            Tuple of (output of shape (B, N, D), updated GRNState).
        """
        B, N, D = x.shape
        H, E, C = self.n_heads, self.head_dim, self.chunk_size
        if state is None:
            state = self.init_state(B, x.device)
        S, k_prev, conv_hist = state

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            c, new_conv_hist = self._apply_conv(x_fp32, conv_hist)

            pad = (-N) % C
            c_pad = F.pad(c, (0, 0, 0, pad)) if pad > 0 else c
            T = N + pad
            n_chunks = T // C

            k_norm, v, beta, alpha = self._project_feats(c_pad)
            last_k = k_norm[:, N - 1]

            if pad > 0:
                mask = (torch.arange(T, device=x.device) < N).float().view(1, T, 1)
                beta = beta * mask
                alpha = alpha * mask + (1.0 - mask)

            K = k_norm.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            V = v.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)
            B_c = beta.view(B, n_chunks, C, H).permute(0, 3, 1, 2)
            A_c = alpha.view(B, n_chunks, C, H).permute(0, 3, 1, 2)

            eye = torch.eye(C, dtype=torch.float32, device=x.device)
            outs = []
            for i in range(n_chunks):
                out_c, S, k_prev = self._chunk_scan(S, k_prev, K[:, :, i], V[:, :, i], B_c[:, :, i], A_c[:, :, i], eye)
                outs.append(out_c)

            O = torch.cat(outs, dim=2)[:, :, :N]  # (B, H, N, E)
            O = _head_rms_norm(O, self.out_norm.float()[None, :, None, :], eps=self.eps)
            O_flat = O.permute(0, 2, 1, 3).reshape(B, N, D)

            gate_act = F.silu(self.out_gate(x_fp32.to(self.out_gate.weight.dtype)))
            y = self.out_proj(O_flat.to(self.out_proj.weight.dtype) * gate_act)

        new_state = GRNState(S, last_k, new_conv_hist)
        return y.to(x.dtype), (new_state.detach() if detach_state else new_state)

    def step(self, x_t: Tensor, state: GRNState | None = None) -> tuple[Tensor, GRNState]:
        """O(1)-per-token recurrent step for autoregressive decoding.

        Args:
            x_t: Single-token input of shape (B, D) or (B, 1, D).
            state: Prior GRNState (zero-initialized if None).

        Returns:
            Tuple of (output matching x_t's shape, updated GRNState).
        """
        squeeze_seq = x_t.ndim == 2
        x_in = x_t.unsqueeze(1) if squeeze_seq else x_t
        B, _, D = x_in.shape
        if state is None:
            state = self.init_state(B, x_in.device)
        S, k_prev, conv_hist = state

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            x_fp32 = x_in.float()
            c, new_conv_hist = self._apply_conv(x_fp32, conv_hist)
            k_norm, v, beta, alpha = self._project_feats(c)

            kt = k_norm[:, 0]  # (B, H, E)
            vt = v[:, 0]       # (B, H, E)
            bt = beta[:, 0]    # (B, H)
            at = alpha[:, 0]   # (B, H)

            S = at[..., None, None] * S
            pred = torch.einsum("bhef,bhf->bhe", S, k_prev)
            S = S + bt[..., None, None] * torch.einsum("bhe,bhf->bhef", vt - pred, k_prev)

            o_t = torch.einsum("bhef,bhf->bhe", S, kt)  # (B, H, E)
            o_t = _head_rms_norm(o_t, self.out_norm.float()[None, :, :], eps=self.eps)
            o_flat = o_t.reshape(B, 1, D)

            gate_act = F.silu(self.out_gate(x_fp32.to(self.out_gate.weight.dtype)))
            y = self.out_proj(o_flat.to(self.out_proj.weight.dtype) * gate_act)

        new_state = GRNState(S, kt, new_conv_hist)
        out = y[:, 0] if squeeze_seq else y
        return out.to(x_t.dtype), new_state


if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, D, H = 2, 140, 256, 4
    x = torch.randn(B, L, D)
    x_mod = x.clone()
    x_mod[:, 70:, :] += 1.0

    for use_conv in (True, False):
        layer = GatedRelayNet(d_model=D, n_heads=H, n_layers=6, chunk_size=64, use_conv=use_conv).eval()
        with torch.no_grad():
            y_full, st_full = layer(x)

            # 1. Single-token step() decoding parity
            st = layer.init_state(B, x.device)
            ys = []
            for t in range(L):
                yt, st = layer.step(x[:, t], st)
                ys.append(yt)
            y_step = torch.stack(ys, dim=1)
            step_diff = (y_full - y_step).abs().max().item()
            state_diff = (st_full.S - st.S).abs().max().item()

            # 2. Multi-chunk streaming parity
            y1, s1 = layer(x[:, :53])
            y2, s2 = layer(x[:, 53:109], s1)
            y3, _ = layer(x[:, 109:], s2)
            mc_diff = (y_full - torch.cat([y1, y2, y3], dim=1)).abs().max().item()

            # 3. Exact causality check
            y_mod, _ = layer(x_mod)
            causal_diff = (y_full[:, :70] - y_mod[:, :70]).abs().max().item()

        # 4. Backward pass & finite gradients
        layer.train()
        y_tr, _ = layer(x)
        y_tr.pow(2).mean().backward()
        grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in layer.parameters())

        assert step_diff < 1e-5 and state_diff < 1e-5 and mc_diff < 1e-5 and causal_diff == 0.0 and grad_ok
        print(
            f"use_conv={str(use_conv):5s} | step_diff={step_diff:.2e} | state_diff={state_diff:.2e} "
            f"| mc_diff={mc_diff:.2e} | causal={causal_diff:.2e} | grad_ok={grad_ok}"
        )
    print("GatedRelayNet self-test PASSED.")

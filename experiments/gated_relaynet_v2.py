"""Gated RelayNet v2a (GRN-v2a) — Enhanced single-state lag-1 sequence mixer.

Four targeted upgrades over canonical GatedRelayNet (preserving the fast O(B*H*M*C^2)
scalar-key WY triangular solve and O(1)-per-token recurrent inference):
  1. Post-QKV separate causal depthwise conv4 + SiLU on Q, K, and V streams
  2. Input-conditioned query-key readout blend:
       r_t = normalize((1 - rho_t) * k_t + rho_t * q_t),  o_t = HeadRMSNorm(S_t r_t)
     (starts key-dominant via rho_0 ~= 0.12 for instant MQAR/induction lock-in while allowing
      per-token semantic query retrieval for LAMBADA and high-Chinchilla LM scaling)
  3. Log-spaced multi-timescale per-head decay initialization (bias linearly spaced [-2.0, -7.5])
  4. Decoupled scalar key-side erase beta_t in (0, 1)^H (factorized [q, v] gate) and
     channel-wise value write gate w_t in (0, 1)^{H x E} (low-rank [q, v] gate):
       S_t = alpha_t * S_{t-1} (I - beta_t * k_{t-1} k_{t-1}^T) + (w_t * v_t) k_{t-1}^T
       o_t = S_t r_t

Pure PyTorch, zero external dependencies, exact vectorized chunkwise WY forward + O(1) step().
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class GRN2State(NamedTuple):
    """Recurrent state for GatedRelayNetV2.

    Attributes:
        S: Fast-weight state matrix of shape (B, H, E, E), float32 (value x key).
        k_prev: Previous unit-normalized key of shape (B, H, E), float32.
        conv_hist: Last 3 post-projection QKV tensors of shape (B, 3, 3 * D), float32.
    """

    S: Tensor
    k_prev: Tensor
    conv_hist: Tensor

    def detach(self) -> GRN2State:
        return GRN2State(
            self.S.detach().contiguous().clone(),
            self.k_prev.detach().contiguous().clone(),
            self.conv_hist.detach().contiguous().clone(),
        )


def _head_rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def _apply_depthwise_conv4_linear(
    x_fp32: Tensor, conv_hist: Tensor, conv_weight: Tensor | None
) -> tuple[Tensor, Tensor]:
    """Causal depthwise 4-tap convolution without nonlinearity (returns linear output, new 3-step history)."""
    if conv_weight is None:
        return x_fp32, conv_hist
    N = x_fp32.shape[1]
    xp = torch.cat([conv_hist.float(), x_fp32], dim=1)  # (B, N + 3, C_dim)
    w = conv_weight.float()
    c = (
        xp[:, 0:N] * w[:, 0]
        + xp[:, 1 : N + 1] * w[:, 1]
        + xp[:, 2 : N + 2] * w[:, 2]
        + xp[:, 3 : N + 3] * w[:, 3]
    )
    return c, xp[:, -3:]


def _apply_depthwise_conv4(
    x_fp32: Tensor, conv_hist: Tensor, conv_weight: Tensor | None
) -> tuple[Tensor, Tensor]:
    c, new_hist = _apply_depthwise_conv4_linear(x_fp32, conv_hist, conv_weight)
    return F.silu(c), new_hist


class GatedRelayNetV2(nn.Module):
    """Gated RelayNet v2a (GRN-v2a) sequence mixer.

    Args:
        d_model: Model hidden dimension (must be divisible by n_heads).
        n_heads: Number of fast-weight heads H (head dim E = d_model // n_heads).
        n_layers: Total number of layers in the backbone (scales output projection init).
        chunk_size: Chunk length C for parallel vectorized WY training.
        use_conv: Whether to apply post-QKV separate causal depthwise conv4 + SiLU.
        decay_bias_range: Log-spaced per-head decay bias endpoints (fast_head, slow_head).
        erase_bias_init: Initial bias for first half of factorized [q, v] erase gate (-2.0 -> beta_0 ~= 0.06).
        write_bias_init: Initial bias for channel-wise value write gate (-2.5 -> w_0 ~= 0.076).
        read_bias_init: Initial bias for input-conditioned query/key readout blend (-2.0 -> rho_0 ~= 0.12).
        eps: Numerical epsilon for RMSNorm and L2 normalization.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int = 1,
        chunk_size: int = 64,
        use_conv: bool = True,
        decay_bias_range: tuple[float, float] = (-2.0, -7.5),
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

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.chunk_size = chunk_size
        self.use_conv = use_conv
        self.eps = eps

        # 1. Linear QKV projection directly on x, followed by separate per-branch causal conv4 + SiLU
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        nn.init.normal_(self.qkv_proj.weight, std=0.02)

        if use_conv:
            cw = torch.zeros(3 * d_model, 4)
            cw[:, 3] = 1.0  # Identity initialization at current timestep
            self.qkv_conv_weight = nn.Parameter(cw)
        else:
            self.qkv_conv_weight = None

        # 2. Factorized [q, v]-conditioned scalar key-side erase gate: beta = sigmoid(g1) * sigmoid(g2)
        self.erase_gate = nn.Linear(2 * d_model, 2 * n_heads, bias=True)
        nn.init.zeros_(self.erase_gate.weight)
        eb = torch.zeros(2 * n_heads)
        eb[:n_heads] = erase_bias_init
        self.erase_gate.bias = nn.Parameter(eb)

        # 3. Decoupled low-rank [q, v]-conditioned channel-wise value write gate: w in (0, 1)^{H x E}
        gate_rank = max(16, self.head_dim)
        self.write_a = nn.Linear(2 * d_model, gate_rank, bias=False)
        self.write_b = nn.Linear(gate_rank, d_model, bias=True)
        nn.init.normal_(self.write_a.weight, std=0.02)
        nn.init.zeros_(self.write_b.weight)
        nn.init.constant_(self.write_b.bias, write_bias_init)

        # 4. Log-spaced multi-timescale per-head decay: alpha = exp(-softplus(W_d x + b_d))
        self.decay_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.decay_proj.weight)
        if n_heads == 1:
            decay_bias = torch.tensor([0.5 * (decay_bias_range[0] + decay_bias_range[1])], dtype=torch.float32)
        else:
            decay_bias = torch.linspace(decay_bias_range[0], decay_bias_range[1], n_heads, dtype=torch.float32)
        self.decay_proj.bias = nn.Parameter(decay_bias)

        # 5. Input-conditioned per-head query-key readout blend: r_t = normalize((1 - rho) k_t + rho q_t)
        self.read_gate = nn.Linear(d_model, n_heads, bias=True)
        nn.init.zeros_(self.read_gate.weight)
        nn.init.constant_(self.read_gate.bias, read_bias_init)

        # 6. Output head-RMSNorm, SiLU output gate, and output projection
        self.out_norm = nn.Parameter(torch.ones(n_heads, self.head_dim))
        self.out_gate = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.out_gate.weight, std=0.02)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(2 * max(1, n_layers)))

    def init_state(self, batch_size: int, device: torch.device | None = None) -> GRN2State:
        """Create a zero-initialized recurrent state."""
        dev = device if device is not None else self.out_proj.weight.device
        return GRN2State(
            S=torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=dev),
            k_prev=torch.zeros(batch_size, self.n_heads, self.head_dim, dtype=torch.float32, device=dev),
            conv_hist=torch.zeros(batch_size, 3, 3 * self.d_model, dtype=torch.float32, device=dev),
        )

    def _project_qkv_and_gates(
        self, x: Tensor, conv_hist: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute (k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist) in FP32 with autocast QKV."""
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
            beta = torch.sigmoid(gl[..., :H]) * torch.sigmoid(gl[..., H:])  # (B, N, H)
            wa = F.linear(qv, self.write_a.weight.float(), None)
            w_gate = torch.sigmoid(F.linear(wa, self.write_b.weight.float(), self.write_b.bias.float())).view(B, N, H, E)

            x_fp32 = x.float()
            d_logits = F.linear(x_fp32, self.decay_proj.weight.float(), self.decay_proj.bias.float())
            alpha = torch.exp(-F.softplus(d_logits)).clamp(min=1e-4)  # (B, N, H)
            r_logits = F.linear(x_fp32, self.read_gate.weight.float(), self.read_gate.bias.float())
            rho = torch.sigmoid(r_logits)  # (B, N, H)
            read_vec = F.normalize((1.0 - rho[..., None]) * k_norm + rho[..., None] * q_norm, dim=-1, eps=self.eps)

        return k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist

    def forward(
        self,
        x: Tensor,
        state: GRN2State | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, GRN2State]:
        """Exact parallel vectorized-WY forward pass."""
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
            Kw = k_shift.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)     # (B, H, M, C, E)
            R = read_vec.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)     # (B, H, M, C, E)
            V = v.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)            # (B, H, M, C, E)
            W_c = w_gate.view(B, n_chunks, C, H, E).permute(0, 3, 1, 2, 4)     # (B, H, M, C, E)
            B_c = beta.view(B, n_chunks, C, H).permute(0, 3, 1, 2)             # (B, H, M, C)
            A_c = alpha.view(B, n_chunks, C, H).permute(0, 3, 1, 2)            # (B, H, M, C)

            # Fast scalar-key WY precompute: (B, H, M, C, C) — identical speed class to canonical GRN!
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
        """O(1)-per-token recurrent step with exact same autocast policy as forward()."""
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
            kt = k_norm[:, 0]    # (B, H, E)
            rt = read_vec[:, 0]  # (B, H, E)
            vt = v[:, 0]         # (B, H, E)
            bt = beta[:, 0]      # (B, H)
            wt = w_gate[:, 0]    # (B, H, E)
            at = alpha[:, 0]     # (B, H)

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


if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, D, H = 2, 140, 256, 4
    x = torch.randn(B, L, D)
    x_mod = x.clone()
    x_mod[:, 70:, :] += 1.0

    for use_conv in (True, False):
        layer = GatedRelayNetV2(d_model=D, n_heads=H, n_layers=6, chunk_size=32, use_conv=use_conv)
        with torch.no_grad():
            for pname, p in layer.named_parameters():
                if any(k in pname for k in ("erase_gate", "write_b", "decay_proj", "read_gate")) and p.ndim >= 2:
                    p.normal_(0.0, 0.05)
        layer.eval()
        with torch.no_grad():
            y_full, st_full = layer(x)

            # 1. Single-token step() parity
            st = layer.init_state(B, x.device)
            ys = []
            for t in range(L):
                yt, st = layer.step(x[:, t], st)
                ys.append(yt)
            y_step = torch.stack(ys, dim=1)
            step_diff = (y_full - y_step).abs().max().item()
            state_diff = (st_full.S - st.S).abs().max().item()

            # 2. Multi-chunk streaming continuity
            y1, s1 = layer(x[:, :53])
            y2, s2 = layer(x[:, 53:109], s1)
            y3, s3 = layer(x[:, 109:], s2)
            mc_diff = (y_full - torch.cat([y1, y2, y3], dim=1)).abs().max().item()
            mc_st_diff = (st_full.S - s3.S).abs().max().item()

            # 3. Detached storage hygiene
            for f in s3:
                assert f.untyped_storage().nbytes() == f.numel() * f.element_size()

            # 4. Exact causality check
            y_mod, _ = layer(x_mod)
            causal_diff = (y_full[:, :70] - y_mod[:, :70]).abs().max().item()

        # 5. Backward pass & finite gradients on ALL parameters
        layer.train()
        y_tr, _ = layer(x)
        y_tr.pow(2).mean().backward()
        grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in layer.parameters())

        assert step_diff < 1e-5 and state_diff < 1e-5 and mc_diff < 1e-5 and mc_st_diff < 1e-5 and causal_diff == 0.0 and grad_ok
        print(
            f"GRN-v2a use_conv={str(use_conv):5s} | step={step_diff:.2e} | st={state_diff:.2e} "
            f"| mc={mc_diff:.2e} | mc_st={mc_st_diff:.2e} | causal={causal_diff:.1e} | grad_ok={grad_ok}"
        )
    print("GatedRelayNetV2 (GRN-v2a) self-test PASSED.")

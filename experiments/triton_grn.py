"""Fused Triton chunkwise WY recurrence (forward + exact analytic backward) and O(1) decode
for Gated RelayNet (accelerates BOTH GRN-v2a and Dual-Lag GRN-v3 identically).

Recurrence per head h (value x key state convention S_t in R^{E x E}; internal H_t = S_t^T):
    S_t = alpha_t * S_{t-1} (I - beta_t * k_{w,t} k_{w,t}^T) + v_{w,t} k_{w,t}^T
    o_t = S_t r_t
where:
    k_write : (B, H, N, E)  Lag-1 k_{t-1} on relay heads, Lag-0 k_t on semantic heads
    read_vec: (B, H, N, E)  blended r_t on relay heads, pure q_t on semantic heads
    v_write : (B, H, N, E)  channel-gated write value w_t * v_t
    beta    : (B, H, N)     scalar key-side erase gate in (0, 1)
    alpha   : (B, H, N)     scalar per-head decay in [1e-4, 1]
    S0      : (B, H, E, E)  initial FP32 recurrent state

Kernel pipeline (ZERO Python chunk loop, ZERO A_inv HBM allocation, 64-bit pointer offsets):
  Forward:
    1. _grn_chunk_wy_prep_fwd_kernel  [grid=(B*H*M,)]: parallel across chunks; exact 16x16
       block forward substitution targeting SRAM registers for L_m [U_m, P_m] = [Vw_m, Yp_m].
    2. _grn_inter_chunk_fwd_kernel    [grid=(B*H,)]: persistent program per (b, h) streaming
       H_m = S_m^T across all M chunks.
    3. _grn_chunk_output_fwd_kernel   [grid=(B*H*M,)]: parallel inter + causal intra output.
  Backward (exact reverse-mode analytic gradients for all 6 inputs: k_write, read_vec,
            v_write, beta, alpha, S0):
    1. _grn_bwd_chunk_o_kernel        [grid=(B*H*M,)]: parallel output adjoints (direct
       cancellation-free triangular accumulation into dlogA_o).
    2. _grn_bwd_inter_chunk_kernel    [grid=(B*H,)]: persistent reverse state scan (direct
       cancellation-free exclusive prefix sum into dlogA_s using real final-chunk length).
    3. _grn_bwd_wy_solve_t_kernel     [grid=(B*H*M,)]: parallel block backward substitution
       L_m^T [dY_U, dY_P] = [dU, dP].
    4. _grn_bwd_wy_finalize_kernel    [grid=(B*H*M,)]: parallel L-matrix adjoint (direct
       cancellation-free triangular accumulation into dlogA_L + dlogA_yp) / alpha.
  Decode (O(1) single-token autoregressive step):
    5. _grn_step_decode_kernel        [grid=(B*H,)]: single fused launch updating S_t and
       computing HeadRMSNorm(S_t r_t).

Precision contract:
  `triton_dot_allow_tf32` controls `input_precision="tf32"` vs `"ieee"` for `tl.dot` inside
  Triton kernels. Surrounding PyTorch projections and CPU/unsupported-shape fallbacks follow
  ambient PyTorch autocast and `allow_tf32` settings.

CLI usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python triton_grn.py --verify
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python triton_grn.py --bench
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


# =============================================================================
# Triton Kernels (64-bit pointer offsets across all kernels)
# =============================================================================

if TRITON_AVAILABLE:

    @triton.jit
    def _invert_unit_tril_16(A_blk):
        """Exact FP32 inverse of a 16x16 unit lower-triangular matrix (I + A_blk), where A_blk is strictly lower."""
        offs = tl.arange(0, 16)
        rows = offs[:, None]
        cols = offs[None, :]
        M = tl.where(rows == cols, 1.0, 0.0).to(tl.float32)
        for r in tl.static_range(1, 16):
            a_r = tl.sum(tl.where(rows == r, A_blk, 0.0), axis=0)  # (16,)
            m_r = -tl.sum(a_r[:, None] * M, axis=0)                # (16,)
            row_val = m_r + tl.where(offs == r, 1.0, 0.0)
            M = tl.where(rows == r, row_val[None, :], M)
        return M

    @triton.jit
    def _grn_dot(a, b, DOT_PREC: tl.constexpr):
        if DOT_PREC == "bf16":
            return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            return tl.dot(a, b, input_precision=DOT_PREC)

    @triton.jit
    def _grn_chunk_wy_prep_fwd_kernel(
        Kw_ptr,
        Vw_ptr,
        B_ptr,
        A_ptr,
        U_ptr,
        P_ptr,
        G_ptr,
        stride_k_bh,
        stride_k_m,
        stride_k_c,
        stride_k_e,
        stride_s_bh,
        stride_s_m,
        stride_s_c,
        M,
        C: tl.constexpr,
        E: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        """Parallel per-chunk WY prep: solves L_m [U_m, P_m] = [Vw_m, (B*gexp)*Kw_m] with zero HBM RAW."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        bh = pid // M64
        m = pid % M64

        offs_e = tl.arange(0, E).to(tl.int64)
        base_k = bh * stride_k_bh + m * stride_k_m
        base_s = bh * stride_s_bh + m * stride_s_m

        offs16_i32 = tl.arange(0, 16)
        offs16 = offs16_i32.to(tl.int64)
        strict_lower_16 = offs16_i32[:, None] > offs16_i32[None, :]
        is_last16 = offs16_i32 == 15

        # Block 0: rows [0:16]
        o0 = offs16
        k0 = tl.load(Kw_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        v0 = tl.load(Vw_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        a0 = tl.load(A_ptr + base_s + o0 * stride_s_c).to(tl.float32)
        b0 = tl.load(B_ptr + base_s + o0 * stride_s_c).to(tl.float32)
        g0 = tl.cumsum(tl.log(a0), axis=0)
        tl.store(G_ptr + base_s + o0 * stride_s_c, g0)
        g0_end = tl.sum(tl.where(is_last16, g0, 0.0), axis=0)
        yp0 = (b0 * tl.exp(g0))[:, None] * k0

        dm00 = tl.exp(tl.minimum(g0[:, None] - g0[None, :], 0.0))
        A00 = tl.where(strict_lower_16, b0[:, None] * dm00 * _grn_dot(k0, tl.trans(k0), DOT_PREC), 0.0)
        M00 = _invert_unit_tril_16(A00)
        U0 = _grn_dot(M00, v0, DOT_PREC)
        P0 = _grn_dot(M00, yp0, DOT_PREC)
        tl.store(U_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, U0)
        tl.store(P_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, P0)

        # Block 1: rows [16:32]
        o1 = 16 + offs16
        k1 = tl.load(Kw_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        v1 = tl.load(Vw_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        a1 = tl.load(A_ptr + base_s + o1 * stride_s_c).to(tl.float32)
        b1 = tl.load(B_ptr + base_s + o1 * stride_s_c).to(tl.float32)
        g1 = g0_end + tl.cumsum(tl.log(a1), axis=0)
        tl.store(G_ptr + base_s + o1 * stride_s_c, g1)
        g1_end = tl.sum(tl.where(is_last16, g1, 0.0), axis=0)
        yp1 = (b1 * tl.exp(g1))[:, None] * k1

        dm10 = tl.exp(tl.minimum(g1[:, None] - g0[None, :], 0.0))
        A10 = b1[:, None] * dm10 * _grn_dot(k1, tl.trans(k0), DOT_PREC)
        dm11 = tl.exp(tl.minimum(g1[:, None] - g1[None, :], 0.0))
        A11 = tl.where(strict_lower_16, b1[:, None] * dm11 * _grn_dot(k1, tl.trans(k1), DOT_PREC), 0.0)
        M11 = _invert_unit_tril_16(A11)
        U1 = _grn_dot(M11, v1 - _grn_dot(A10, U0, DOT_PREC), DOT_PREC)
        P1 = _grn_dot(M11, yp1 - _grn_dot(A10, P0, DOT_PREC), DOT_PREC)
        tl.store(U_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, U1)
        tl.store(P_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, P1)

        if C == 64:
            # Block 2: rows [32:48]
            o2 = 32 + offs16
            k2 = tl.load(Kw_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            v2 = tl.load(Vw_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            a2 = tl.load(A_ptr + base_s + o2 * stride_s_c).to(tl.float32)
            b2 = tl.load(B_ptr + base_s + o2 * stride_s_c).to(tl.float32)
            g2 = g1_end + tl.cumsum(tl.log(a2), axis=0)
            tl.store(G_ptr + base_s + o2 * stride_s_c, g2)
            g2_end = tl.sum(tl.where(is_last16, g2, 0.0), axis=0)
            yp2 = (b2 * tl.exp(g2))[:, None] * k2

            A20 = b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g0[None, :], 0.0)) * _grn_dot(k2, tl.trans(k0), DOT_PREC)
            A21 = b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g1[None, :], 0.0)) * _grn_dot(k2, tl.trans(k1), DOT_PREC)
            dm22 = tl.exp(tl.minimum(g2[:, None] - g2[None, :], 0.0))
            A22 = tl.where(strict_lower_16, b2[:, None] * dm22 * _grn_dot(k2, tl.trans(k2), DOT_PREC), 0.0)
            M22 = _invert_unit_tril_16(A22)
            rhs_u2 = v2 - _grn_dot(A20, U0, DOT_PREC) - _grn_dot(A21, U1, DOT_PREC)
            rhs_p2 = yp2 - _grn_dot(A20, P0, DOT_PREC) - _grn_dot(A21, P1, DOT_PREC)
            U2 = _grn_dot(M22, rhs_u2, DOT_PREC)
            P2 = _grn_dot(M22, rhs_p2, DOT_PREC)
            tl.store(U_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, U2)
            tl.store(P_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, P2)

            # Block 3: rows [48:64]
            o3 = 48 + offs16
            k3 = tl.load(Kw_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            v3 = tl.load(Vw_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            a3 = tl.load(A_ptr + base_s + o3 * stride_s_c).to(tl.float32)
            b3 = tl.load(B_ptr + base_s + o3 * stride_s_c).to(tl.float32)
            g3 = g2_end + tl.cumsum(tl.log(a3), axis=0)
            tl.store(G_ptr + base_s + o3 * stride_s_c, g3)
            yp3 = (b3 * tl.exp(g3))[:, None] * k3

            A30 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g0[None, :], 0.0)) * _grn_dot(k3, tl.trans(k0), DOT_PREC)
            A31 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g1[None, :], 0.0)) * _grn_dot(k3, tl.trans(k1), DOT_PREC)
            A32 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g2[None, :], 0.0)) * _grn_dot(k3, tl.trans(k2), DOT_PREC)
            dm33 = tl.exp(tl.minimum(g3[:, None] - g3[None, :], 0.0))
            A33 = tl.where(strict_lower_16, b3[:, None] * dm33 * _grn_dot(k3, tl.trans(k3), DOT_PREC), 0.0)
            M33 = _invert_unit_tril_16(A33)
            rhs_u3 = (
                v3
                - _grn_dot(A30, U0, DOT_PREC)
                - _grn_dot(A31, U1, DOT_PREC)
                - _grn_dot(A32, U2, DOT_PREC)
            )
            rhs_p3 = (
                yp3
                - _grn_dot(A30, P0, DOT_PREC)
                - _grn_dot(A31, P1, DOT_PREC)
                - _grn_dot(A32, P2, DOT_PREC)
            )
            U3 = _grn_dot(M33, rhs_u3, DOT_PREC)
            P3 = _grn_dot(M33, rhs_p3, DOT_PREC)
            tl.store(U_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, U3)
            tl.store(P_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, P3)

    @triton.jit
    def _grn_inter_chunk_fwd_kernel(
        S0_ptr,
        Kw_ptr,
        U_ptr,
        P_ptr,
        G_ptr,
        H_hist_ptr,
        W_ptr,
        S_out_ptr,
        stride_s0_bh,
        stride_s0_v,
        stride_s0_k,
        stride_k_bh,
        stride_k_m,
        stride_k_c,
        stride_k_e,
        stride_g_bh,
        stride_g_m,
        stride_g_c,
        stride_hh_bh,
        stride_hh_m,
        stride_hh_k,
        stride_hh_v,
        M,
        C: tl.constexpr,
        E: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        """Persistent per-(b, h) state scan across all M chunks (replaces Python chunk loop)."""
        bh = tl.program_id(0).to(tl.int64)
        offs_e = tl.arange(0, E).to(tl.int64)
        offs_c = tl.arange(0, C).to(tl.int64)

        H = tl.load(
            S0_ptr + bh * stride_s0_bh + offs_e[None, :] * stride_s0_v + offs_e[:, None] * stride_s0_k
        ).to(tl.float32)

        for m in range(0, M):
            m64 = tl.full((), m, tl.int64)
            tl.store(
                H_hist_ptr + bh * stride_hh_bh + m64 * stride_hh_m + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v,
                H,
            )

            base_k = bh * stride_k_bh + m64 * stride_k_m
            base_g = bh * stride_g_bh + m64 * stride_g_m

            U_m = tl.load(U_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            P_m = tl.load(P_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            W_m = U_m - _grn_dot(P_m, H, DOT_PREC)
            tl.store(W_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, W_m)

            Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            g_m = tl.load(G_ptr + base_g + offs_c * stride_g_c).to(tl.float32)
            g_last = tl.load(G_ptr + base_g + (C - 1) * stride_g_c).to(tl.float32)
            g_end = tl.exp(g_last)
            d_end = tl.exp(tl.minimum(g_last - g_m, 0.0))

            Kw_dec = Kw_m * d_end[:, None]
            H = g_end * H + _grn_dot(tl.trans(Kw_dec), W_m, DOT_PREC)

        tl.store(
            S_out_ptr + bh * stride_s0_bh + offs_e[None, :] * stride_s0_v + offs_e[:, None] * stride_s0_k,
            H,
        )

    @triton.jit
    def _grn_chunk_output_fwd_kernel(
        R_ptr,
        Kw_ptr,
        W_ptr,
        H_hist_ptr,
        G_ptr,
        O_ptr,
        stride_k_bh,
        stride_k_m,
        stride_k_c,
        stride_k_e,
        stride_g_bh,
        stride_g_m,
        stride_g_c,
        stride_hh_bh,
        stride_hh_m,
        stride_hh_k,
        stride_hh_v,
        M,
        C: tl.constexpr,
        E: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        """Parallel per-chunk output: O_m = exp(G_m)*(R_m @ H_m) + tril(Dm * (R_m @ Kw_m^T)) @ W_m."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        bh = pid // M64
        m = pid % M64

        offs_c_i32 = tl.arange(0, C)
        offs_c = offs_c_i32.to(tl.int64)
        offs_e = tl.arange(0, E).to(tl.int64)
        base_k = bh * stride_k_bh + m * stride_k_m
        base_g = bh * stride_g_bh + m * stride_g_m
        base_h = bh * stride_hh_bh + m * stride_hh_m

        R_m = tl.load(R_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        W_m = tl.load(W_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        H_m = tl.load(H_hist_ptr + base_h + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v).to(tl.float32)
        g_m = tl.load(G_ptr + base_g + offs_c * stride_g_c).to(tl.float32)

        gexp = tl.exp(g_m)
        inter = gexp[:, None] * _grn_dot(R_m, H_m, DOT_PREC)

        dm = tl.exp(tl.minimum(g_m[:, None] - g_m[None, :], 0.0))
        causal_mask = offs_c_i32[:, None] >= offs_c_i32[None, :]
        scores = tl.where(causal_mask, dm * _grn_dot(R_m, tl.trans(Kw_m), DOT_PREC), 0.0)
        out_m = inter + _grn_dot(scores, W_m, DOT_PREC)

        tl.store(O_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, out_m)

    # -------------------------------------------------------------------------
    # Exact Analytic Reverse-Mode Backward Kernels
    # -------------------------------------------------------------------------

    @triton.jit
    def _grn_bwd_chunk_o_kernel(
        dO_ptr,
        R_ptr,
        Kw_ptr,
        W_ptr,
        H_hist_ptr,
        G_ptr,
        dH_o_ptr,
        dW_o_ptr,
        dR_ptr,
        dKw_o_ptr,
        dG_o_ptr,
        stride_k_bh,
        stride_k_m,
        stride_k_c,
        stride_k_e,
        stride_g_bh,
        stride_g_m,
        stride_g_c,
        stride_hh_bh,
        stride_hh_m,
        stride_hh_k,
        stride_hh_v,
        M,
        C: tl.constexpr,
        E: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        """Backward Stage 1 (parallel): gradients from O_m w.r.t. H_m, W_m, R_m, Kw_m, G_m."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        bh = pid // M64
        m = pid % M64

        offs_c_i32 = tl.arange(0, C)
        offs_c = offs_c_i32.to(tl.int64)
        offs_e = tl.arange(0, E).to(tl.int64)
        base_k = bh * stride_k_bh + m * stride_k_m
        base_g = bh * stride_g_bh + m * stride_g_m
        base_h = bh * stride_hh_bh + m * stride_hh_m

        dO_m = tl.load(dO_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        R_m = tl.load(R_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        W_m = tl.load(W_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        H_m = tl.load(H_hist_ptr + base_h + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v).to(tl.float32)
        g_m = tl.load(G_ptr + base_g + offs_c * stride_g_c).to(tl.float32)

        # Match forward expression association (M05): inter = gexp * (R_m @ H_m)
        gexp = tl.exp(g_m)
        inter = gexp[:, None] * _grn_dot(R_m, H_m, DOT_PREC)
        dG_inter = tl.sum(dO_m * inter, axis=1)

        dO_g = dO_m * gexp[:, None]
        dH_o = _grn_dot(tl.trans(R_m), dO_g, DOT_PREC)
        tl.store(dH_o_ptr + base_h + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v, dH_o)

        dm = tl.exp(tl.minimum(g_m[:, None] - g_m[None, :], 0.0))
        causal_mask = offs_c_i32[:, None] >= offs_c_i32[None, :]
        strict_lower = offs_c_i32[:, None] > offs_c_i32[None, :]
        RKw = _grn_dot(R_m, tl.trans(Kw_m), DOT_PREC)
        M_mat = tl.where(causal_mask, dm * RKw, 0.0)

        dW_o = _grn_dot(tl.trans(M_mat), dO_m, DOT_PREC)
        tl.store(dW_o_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dW_o)

        dM_mat = tl.where(causal_mask, _grn_dot(dO_m, tl.trans(W_m), DOT_PREC), 0.0)
        dM_dm = dM_mat * dm

        dR_m = _grn_dot(dO_g, tl.trans(H_m), DOT_PREC) + _grn_dot(dM_dm, Kw_m, DOT_PREC)
        tl.store(dR_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dR_m)

        dKw_o = _grn_dot(tl.trans(dM_dm), R_m, DOT_PREC)
        tl.store(dKw_o_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dKw_o)

        # Direct cancellation-free dlogA_o accumulation (P2-H01):
        #  - inter term: gexp[i] = prod_{t<=i} alpha_t -> reverse cumsum of dG_inter
        #  - intra term: M[i,j] (i>j) = prod_{j<t<=i} alpha_t -> sum_{j<t<=i} dM_M[i,j] (ZERO endpoint subtraction!)
        dM_M_strict = tl.where(strict_lower, dM_mat * M_mat, 0.0)
        dM_M_rev = tl.cumsum(dM_M_strict, axis=0, reverse=True)
        dlogA_intra = tl.sum(tl.where(strict_lower, dM_M_rev, 0.0), axis=1)
        dlogA_o = tl.cumsum(dG_inter, axis=0, reverse=True) + dlogA_intra
        tl.store(dG_o_ptr + base_g + offs_c * stride_g_c, dlogA_o)

    @triton.jit
    def _grn_bwd_inter_chunk_kernel(
        dS_out_ptr,
        dH_o_ptr,
        dW_o_ptr,
        H_hist_ptr,
        Kw_ptr,
        P_ptr,
        W_ptr,
        G_ptr,
        dU_ptr,
        dP_ptr,
        dKw_s_ptr,
        dG_s_ptr,
        dS0_ptr,
        stride_s0_bh,
        stride_s0_v,
        stride_s0_k,
        stride_k_bh,
        stride_k_m,
        stride_k_c,
        stride_k_e,
        stride_g_bh,
        stride_g_m,
        stride_g_c,
        stride_hh_bh,
        stride_hh_m,
        stride_hh_k,
        stride_hh_v,
        M,
        LAST_VALID_C,
        C: tl.constexpr,
        E: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        """Backward Stage 2 (persistent reverse state scan): propagates dH from M-1 down to 0."""
        bh = tl.program_id(0).to(tl.int64)
        offs_e = tl.arange(0, E).to(tl.int64)
        offs_c_i32 = tl.arange(0, C)
        offs_c = offs_c_i32.to(tl.int64)
        strict_lower = offs_c_i32[:, None] > offs_c_i32[None, :]

        dH = tl.load(
            dS_out_ptr + bh * stride_s0_bh + offs_e[None, :] * stride_s0_v + offs_e[:, None] * stride_s0_k
        ).to(tl.float32)

        for idx in range(0, M):
            m = M - 1 - idx
            m64 = tl.full((), m, tl.int64)
            base_k = bh * stride_k_bh + m64 * stride_k_m
            base_g = bh * stride_g_bh + m64 * stride_g_m
            base_h = bh * stride_hh_bh + m64 * stride_hh_m

            Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            dW_o = tl.load(dW_o_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)

            g_m = tl.load(G_ptr + base_g + offs_c * stride_g_c).to(tl.float32)
            g_last = tl.load(G_ptr + base_g + (C - 1) * stride_g_c).to(tl.float32)
            g_end = tl.exp(g_last)
            d_end = tl.exp(tl.minimum(g_last - g_m, 0.0))

            Kw_dec = Kw_m * d_end[:, None]
            dW_m = dW_o + _grn_dot(Kw_dec, dH, DOT_PREC)
            tl.store(dU_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dW_m)

            H_m = tl.load(H_hist_ptr + base_h + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v).to(tl.float32)
            dP_m = -_grn_dot(dW_m, tl.trans(H_m), DOT_PREC)
            tl.store(dP_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dP_m)

            W_m = tl.load(W_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            dKw_dec = _grn_dot(W_m, tl.trans(dH), DOT_PREC)
            dKw_s = dKw_dec * d_end[:, None]
            tl.store(dKw_s_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dKw_s)

            # Direct cancellation-free dlogA_s using real final-chunk length valid_c (P2-H02):
            #  - write at j < valid_c - 1 decays by prod_{j < t < valid_c} alpha_t -> strict exclusive prefix sum!
            #  - g_end = prod_{0 <= t < valid_c} alpha_t -> adds dg_end to all t < valid_c!
            valid_c = tl.where(m == (M - 1), LAST_VALID_C, C)
            w_j = tl.where(offs_c_i32 < (valid_c - 1), tl.sum(dKw_dec * Kw_m, axis=1) * d_end, 0.0)
            dlogA_dend = tl.sum(tl.where(strict_lower, w_j[None, :], 0.0), axis=1)
            dg_end = tl.sum(dH * H_m) * g_end
            dlogA_s = tl.where(offs_c_i32 < valid_c, dlogA_dend + dg_end, 0.0)
            tl.store(dG_s_ptr + base_g + offs_c * stride_g_c, dlogA_s)

            P_m = tl.load(P_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            dH_o = tl.load(dH_o_ptr + base_h + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v).to(tl.float32)
            dH = dH_o + g_end * dH - _grn_dot(tl.trans(P_m), dW_m, DOT_PREC)

        tl.store(
            dS0_ptr + bh * stride_s0_bh + offs_e[None, :] * stride_s0_v + offs_e[:, None] * stride_s0_k,
            dH,
        )

    @triton.jit
    def _grn_bwd_wy_solve_t_kernel(
        Kw_ptr,
        B_ptr,
        G_ptr,
        dU_ptr,
        dP_ptr,
        dYU_ptr,
        dYP_ptr,
        stride_k_bh,
        stride_k_m,
        stride_k_c,
        stride_k_e,
        stride_s_bh,
        stride_s_m,
        stride_s_c,
        M,
        C: tl.constexpr,
        E: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        """Backward Stage 3a (parallel): exact block backward substitution L_m^T [dYU, dYP] = [dU, dP]."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        bh = pid // M64
        m = pid % M64

        offs_e = tl.arange(0, E).to(tl.int64)
        base_k = bh * stride_k_bh + m * stride_k_m
        base_s = bh * stride_s_bh + m * stride_s_m

        offs16_i32 = tl.arange(0, 16)
        offs16 = offs16_i32.to(tl.int64)
        strict_lower_16 = offs16_i32[:, None] > offs16_i32[None, :]

        o0 = offs16
        k0 = tl.load(Kw_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        g0 = tl.load(G_ptr + base_s + o0 * stride_s_c).to(tl.float32)
        b0 = tl.load(B_ptr + base_s + o0 * stride_s_c).to(tl.float32)
        dU0 = tl.load(dU_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dP0 = tl.load(dP_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)

        o1 = 16 + offs16
        k1 = tl.load(Kw_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        g1 = tl.load(G_ptr + base_s + o1 * stride_s_c).to(tl.float32)
        b1 = tl.load(B_ptr + base_s + o1 * stride_s_c).to(tl.float32)
        dU1 = tl.load(dU_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dP1 = tl.load(dP_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)

        A00 = tl.where(strict_lower_16, b0[:, None] * tl.exp(tl.minimum(g0[:, None] - g0[None, :], 0.0)) * _grn_dot(k0, tl.trans(k0), DOT_PREC), 0.0)
        A10 = b1[:, None] * tl.exp(tl.minimum(g1[:, None] - g0[None, :], 0.0)) * _grn_dot(k1, tl.trans(k0), DOT_PREC)
        A11 = tl.where(strict_lower_16, b1[:, None] * tl.exp(tl.minimum(g1[:, None] - g1[None, :], 0.0)) * _grn_dot(k1, tl.trans(k1), DOT_PREC), 0.0)
        M00_T = tl.trans(_invert_unit_tril_16(A00))
        M11_T = tl.trans(_invert_unit_tril_16(A11))

        if C == 32:
            dYU1 = _grn_dot(M11_T, dU1, DOT_PREC)
            dYP1 = _grn_dot(M11_T, dP1, DOT_PREC)
            dYU0 = _grn_dot(M00_T, dU0 - _grn_dot(tl.trans(A10), dYU1, DOT_PREC), DOT_PREC)
            dYP0 = _grn_dot(M00_T, dP0 - _grn_dot(tl.trans(A10), dYP1, DOT_PREC), DOT_PREC)

            tl.store(dYU_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYU0)
            tl.store(dYU_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYU1)
            tl.store(dYP_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYP0)
            tl.store(dYP_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYP1)
        else:
            o2 = 32 + offs16
            k2 = tl.load(Kw_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            g2 = tl.load(G_ptr + base_s + o2 * stride_s_c).to(tl.float32)
            b2 = tl.load(B_ptr + base_s + o2 * stride_s_c).to(tl.float32)
            dU2 = tl.load(dU_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            dP2 = tl.load(dP_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)

            o3 = 48 + offs16
            k3 = tl.load(Kw_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            g3 = tl.load(G_ptr + base_s + o3 * stride_s_c).to(tl.float32)
            b3 = tl.load(B_ptr + base_s + o3 * stride_s_c).to(tl.float32)
            dU3 = tl.load(dU_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            dP3 = tl.load(dP_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)

            A20 = b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g0[None, :], 0.0)) * _grn_dot(k2, tl.trans(k0), DOT_PREC)
            A21 = b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g1[None, :], 0.0)) * _grn_dot(k2, tl.trans(k1), DOT_PREC)
            A22 = tl.where(strict_lower_16, b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g2[None, :], 0.0)) * _grn_dot(k2, tl.trans(k2), DOT_PREC), 0.0)
            A30 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g0[None, :], 0.0)) * _grn_dot(k3, tl.trans(k0), DOT_PREC)
            A31 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g1[None, :], 0.0)) * _grn_dot(k3, tl.trans(k1), DOT_PREC)
            A32 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g2[None, :], 0.0)) * _grn_dot(k3, tl.trans(k2), DOT_PREC)
            A33 = tl.where(strict_lower_16, b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g3[None, :], 0.0)) * _grn_dot(k3, tl.trans(k3), DOT_PREC), 0.0)

            M22_T = tl.trans(_invert_unit_tril_16(A22))
            M33_T = tl.trans(_invert_unit_tril_16(A33))

            dYU3 = _grn_dot(M33_T, dU3, DOT_PREC)
            dYP3 = _grn_dot(M33_T, dP3, DOT_PREC)

            dYU2 = _grn_dot(M22_T, dU2 - _grn_dot(tl.trans(A32), dYU3, DOT_PREC), DOT_PREC)
            dYP2 = _grn_dot(M22_T, dP2 - _grn_dot(tl.trans(A32), dYP3, DOT_PREC), DOT_PREC)

            dYU1 = _grn_dot(
                M11_T,
                dU1 - _grn_dot(tl.trans(A21), dYU2, DOT_PREC) - _grn_dot(tl.trans(A31), dYU3, DOT_PREC),
                DOT_PREC,
            )
            dYP1 = _grn_dot(
                M11_T,
                dP1 - _grn_dot(tl.trans(A21), dYP2, DOT_PREC) - _grn_dot(tl.trans(A31), dYP3, DOT_PREC),
                DOT_PREC,
            )

            dYU0 = _grn_dot(
                M00_T,
                dU0
                - _grn_dot(tl.trans(A10), dYU1, DOT_PREC)
                - _grn_dot(tl.trans(A20), dYU2, DOT_PREC)
                - _grn_dot(tl.trans(A30), dYU3, DOT_PREC),
                DOT_PREC,
            )
            dYP0 = _grn_dot(
                M00_T,
                dP0
                - _grn_dot(tl.trans(A10), dYP1, DOT_PREC)
                - _grn_dot(tl.trans(A20), dYP2, DOT_PREC)
                - _grn_dot(tl.trans(A30), dYP3, DOT_PREC),
                DOT_PREC,
            )

            tl.store(dYU_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYU0)
            tl.store(dYU_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYU1)
            tl.store(dYU_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYU2)
            tl.store(dYU_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYU3)
            tl.store(dYP_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYP0)
            tl.store(dYP_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYP1)
            tl.store(dYP_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYP2)
            tl.store(dYP_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dYP3)

    @triton.jit
    def _grn_bwd_wy_finalize_kernel(
        Kw_ptr,
        B_ptr,
        A_ptr,
        G_ptr,
        U_ptr,
        P_ptr,
        dYU_ptr,
        dYP_ptr,
        dKw_o_ptr,
        dKw_s_ptr,
        dG_o_ptr,
        dG_s_ptr,
        dKw_out_ptr,
        dB_out_ptr,
        dA_out_ptr,
        stride_k_bh,
        stride_k_m,
        stride_k_c,
        stride_k_e,
        stride_s_bh,
        stride_s_m,
        stride_s_c,
        M,
        C: tl.constexpr,
        E: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        """Backward Stage 3b (parallel): full C x C L-matrix adjoint, dKw/dB accumulation, and reverse cumsum for dA."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        bh = pid // M64
        m = pid % M64

        offs_c_i32 = tl.arange(0, C)
        offs_c = offs_c_i32.to(tl.int64)
        offs_e = tl.arange(0, E).to(tl.int64)
        base_k = bh * stride_k_bh + m * stride_k_m
        base_s = bh * stride_s_bh + m * stride_s_m

        Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        U_m = tl.load(U_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        P_m = tl.load(P_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dYU_m = tl.load(dYU_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dYP_m = tl.load(dYP_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dKw_o = tl.load(dKw_o_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dKw_s = tl.load(dKw_s_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)

        b_m = tl.load(B_ptr + base_s + offs_c * stride_s_c).to(tl.float32)
        a_m = tl.load(A_ptr + base_s + offs_c * stride_s_c).to(tl.float32)
        g_m = tl.load(G_ptr + base_s + offs_c * stride_s_c).to(tl.float32)
        dG_o = tl.load(dG_o_ptr + base_s + offs_c * stride_s_c).to(tl.float32)
        dG_s = tl.load(dG_s_ptr + base_s + offs_c * stride_s_c).to(tl.float32)

        gexp = tl.exp(g_m)
        bg = b_m * gexp

        dKw_yp = dYP_m * bg[:, None]
        dot_yp_k = tl.sum(dYP_m * Kw_m, axis=1)
        dB_yp = dot_yp_k * gexp
        dG_yp = dot_yp_k * bg

        strict_lower = offs_c_i32[:, None] > offs_c_i32[None, :]
        dL = tl.where(
            strict_lower,
            -(_grn_dot(dYU_m, tl.trans(U_m), DOT_PREC) + _grn_dot(dYP_m, tl.trans(P_m), DOT_PREC)),
            0.0,
        )
        dm = tl.exp(tl.minimum(g_m[:, None] - g_m[None, :], 0.0))
        KwKw = _grn_dot(Kw_m, tl.trans(Kw_m), DOT_PREC)
        L_strict = tl.where(strict_lower, b_m[:, None] * dm * KwKw, 0.0)

        dS_L = dL * b_m[:, None] * dm
        dKw_L = _grn_dot(dS_L, Kw_m, DOT_PREC) + _grn_dot(tl.trans(dS_L), Kw_m, DOT_PREC)
        dB_L = tl.sum(dL * dm * KwKw, axis=1)
        # Direct cancellation-free dlogA accumulation for Y_P and L_strict (P2-H01):
        dL_L = dL * L_strict
        dL_L_rev = tl.cumsum(dL_L, axis=0, reverse=True)
        dlogA_L = tl.sum(tl.where(strict_lower, dL_L_rev, 0.0), axis=1)
        dlogA_yp = tl.cumsum(dG_yp, axis=0, reverse=True)

        dKw_tot = dKw_o + dKw_s + dKw_yp + dKw_L
        dB_tot = dB_yp + dB_L
        dlogA_tot = dG_o + dG_s + dlogA_yp + dlogA_L
        dA_tot = dlogA_tot / a_m

        tl.store(dKw_out_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dKw_tot)
        tl.store(dB_out_ptr + base_s + offs_c * stride_s_c, dB_tot)
        tl.store(dA_out_ptr + base_s + offs_c * stride_s_c, dA_tot)

    # -------------------------------------------------------------------------
    # Fused Single-Token O(1) Decode Kernel
    # -------------------------------------------------------------------------

    @triton.jit
    def _grn_step_decode_kernel(
        S_in_ptr,
        Kw_ptr,
        R_ptr,
        Vw_ptr,
        B_ptr,
        A_ptr,
        Norm_ptr,
        S_out_ptr,
        O_out_ptr,
        stride_s_bh,
        stride_s_v,
        stride_s_k,
        stride_v_bh,
        stride_v_e,
        stride_n_h,
        stride_n_e,
        H: tl.constexpr,
        E: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Fused O(1) single-token recurrent update + HeadRMSNorm readout."""
        bh = tl.program_id(0).to(tl.int64)
        h = bh % H
        offs_e = tl.arange(0, E).to(tl.int64)

        S = tl.load(S_in_ptr + bh * stride_s_bh + offs_e[:, None] * stride_s_v + offs_e[None, :] * stride_s_k).to(tl.float32)
        kw = tl.load(Kw_ptr + bh * stride_v_bh + offs_e * stride_v_e).to(tl.float32)
        rt = tl.load(R_ptr + bh * stride_v_bh + offs_e * stride_v_e).to(tl.float32)
        vw = tl.load(Vw_ptr + bh * stride_v_bh + offs_e * stride_v_e).to(tl.float32)
        bt = tl.load(B_ptr + bh).to(tl.float32)
        at = tl.load(A_ptr + bh).to(tl.float32)
        nw = tl.load(Norm_ptr + h * stride_n_h + offs_e * stride_n_e).to(tl.float32)

        S_dec = at * S
        pred = tl.sum(S_dec * kw[None, :], axis=1)
        delta = vw - bt * pred
        S_new = S_dec + delta[:, None] * kw[None, :]
        o_t = tl.sum(S_new * rt[None, :], axis=1)
        inv_rms = tl.rsqrt(tl.sum(o_t * o_t, axis=0) / E + EPS)
        o_norm = o_t * inv_rms * nw

        tl.store(S_out_ptr + bh * stride_s_bh + offs_e[:, None] * stride_s_v + offs_e[None, :] * stride_s_k, S_new)
        tl.store(O_out_ptr + bh * stride_v_bh + offs_e * stride_v_e, o_norm)


# =============================================================================
# Input Validation & PyTorch Reference Fallback
# =============================================================================

def _validate_chunkwise_inputs(
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
    chunk_size: int,
) -> tuple[int, int, int, int]:
    if k_write.ndim != 4:
        raise ValueError(f"Expected 4D k_write (B, H, N, E), got shape {tuple(k_write.shape)}.")
    B, H, N, E = k_write.shape
    if B <= 0 or H <= 0 or N <= 0 or E <= 0:
        raise ValueError(f"All k_write dimensions must be positive, got {tuple(k_write.shape)}.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}.")
    dev = k_write.device
    for name, t, exp_shape in (
        ("read_vec", read_vec, (B, H, N, E)),
        ("v_write", v_write, (B, H, N, E)),
        ("beta", beta, (B, H, N)),
        ("alpha", alpha, (B, H, N)),
        ("S0", S0, (B, H, E, E)),
    ):
        if not isinstance(t, Tensor):
            raise TypeError(f"{name} must be a Tensor, got {type(t).__name__}.")
        if t.device != dev:
            raise ValueError(f"{name} device ({t.device}) does not match k_write device ({dev}).")
        if tuple(t.shape) != exp_shape:
            raise ValueError(f"{name} shape {tuple(t.shape)} != expected {exp_shape}.")
    return B, H, N, E


def _validate_step_inputs(
    S: Tensor,
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    out_norm: Tensor,
) -> tuple[int, int, int]:
    if S.ndim != 4:
        raise ValueError(f"Expected 4D S (B, H, E, E), got shape {tuple(S.shape)}.")
    B, H, E, E2 = S.shape
    if B <= 0 or H <= 0 or E <= 0 or E != E2:
        raise ValueError(f"Invalid S shape {tuple(S.shape)}.")
    dev = S.device
    for name, t, exp_shape in (
        ("k_write", k_write, (B, H, E)),
        ("read_vec", read_vec, (B, H, E)),
        ("v_write", v_write, (B, H, E)),
        ("beta", beta, (B, H)),
        ("alpha", alpha, (B, H)),
        ("out_norm", out_norm, (H, E)),
    ):
        if not isinstance(t, Tensor):
            raise TypeError(f"{name} must be a Tensor, got {type(t).__name__}.")
        if t.device != dev:
            raise ValueError(f"{name} device ({t.device}) does not match S device ({dev}).")
        if tuple(t.shape) != exp_shape:
            raise ValueError(f"{name} shape {tuple(t.shape)} != expected {exp_shape}.")
    return B, H, E


def _pytorch_grn_chunkwise_ref(
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Exact FP32 PyTorch reference implementation for verification and CPU fallback."""
    B, H, N, E = _validate_chunkwise_inputs(k_write, read_vec, v_write, beta, alpha, S0, chunk_size)
    C = chunk_size
    pad = (-N) % C
    T = N + pad
    M = T // C
    Kw = F.pad(k_write.float(), (0, 0, 0, pad)) if pad > 0 else k_write.float()
    R = F.pad(read_vec.float(), (0, 0, 0, pad)) if pad > 0 else read_vec.float()
    Vw = F.pad(v_write.float(), (0, 0, 0, pad)) if pad > 0 else v_write.float()
    B_c = F.pad(beta.float(), (0, pad)) if pad > 0 else beta.float()
    A_c = F.pad(alpha.float(), (0, pad), value=1.0) if pad > 0 else alpha.float()

    Kw = Kw.view(B, H, M, C, E)
    R = R.view(B, H, M, C, E)
    Vw = Vw.view(B, H, M, C, E)
    B_c = B_c.view(B, H, M, C)
    A_c = A_c.view(B, H, M, C)

    G = torch.log(A_c).cumsum(dim=-1)
    gexp = G.exp()
    tril_mask = torch.ones((C, C), dtype=torch.bool, device=k_write.device).tril(diagonal=0)
    g_diff = G[..., :, None] - G[..., None, :]
    Dm = torch.where(tril_mask, g_diff, torch.zeros_like(g_diff)).exp()
    KwKw = Kw @ Kw.transpose(-1, -2)

    eye = torch.eye(C, dtype=torch.float32, device=k_write.device)
    L_mat = (B_c[..., None] * Dm * KwKw).tril(diagonal=-1) + eye
    rhs_both = torch.cat([Vw, (B_c * gexp)[..., None] * Kw], dim=-1)
    sol_both = torch.linalg.solve_triangular(L_mat, rhs_both, upper=False)
    U_all, P_all = sol_both.split(E, dim=-1)

    d_end = Dm[..., -1, :]
    g_end = gexp[..., -1]
    Kw_dec = Kw * d_end[..., None]

    S = S0.float()
    S_list = []
    W_list = []
    for i in range(M):
        S_list.append(S)
        W_i = U_all[:, :, i] - P_all[:, :, i] @ S.transpose(-1, -2)
        W_list.append(W_i)
        S = g_end[:, :, i, None, None] * S + W_i.transpose(-1, -2) @ Kw_dec[:, :, i]

    S_hist = torch.stack(S_list, dim=2)
    W_all = torch.stack(W_list, dim=2)
    RKw = R @ Kw.transpose(-1, -2)
    out_all = gexp[..., None] * (R @ S_hist.transpose(-1, -2)) + (Dm * RKw).tril(diagonal=0) @ W_all
    return out_all.reshape(B, H, T, E)[:, :, :N], S


class _TritonGRNChunkwiseFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        k_write: Tensor,
        read_vec: Tensor,
        v_write: Tensor,
        beta: Tensor,
        alpha: Tensor,
        S0: Tensor,
        chunk_size: int,
        dot_precision: str,
    ) -> tuple[Tensor, Tensor]:
        B, H, N, E = k_write.shape
        device = k_write.device
        C = chunk_size
        pad = (-N) % C
        T = N + pad
        M = T // C
        BH = B * H
        if dot_precision not in ("ieee", "tf32", "bf16"):
            raise ValueError(f"Unsupported dot_precision={dot_precision!r}; expected 'ieee', 'tf32', or 'bf16'.")
        dot_prec = dot_precision

        with torch.cuda.device(device):
            Kw = (F.pad(k_write.float(), (0, 0, 0, pad)) if pad > 0 else k_write.float()).contiguous().view(BH, M, C, E)
            R = (F.pad(read_vec.float(), (0, 0, 0, pad)) if pad > 0 else read_vec.float()).contiguous().view(BH, M, C, E)
            Vw = (F.pad(v_write.float(), (0, 0, 0, pad)) if pad > 0 else v_write.float()).contiguous().view(BH, M, C, E)
            B_c = (F.pad(beta.float(), (0, pad)) if pad > 0 else beta.float()).contiguous().view(BH, M, C)
            A_c = (F.pad(alpha.float(), (0, pad), value=1.0) if pad > 0 else alpha.float()).contiguous().view(BH, M, C)
            S0_c = S0.float().contiguous().view(BH, E, E)

            U = torch.empty_like(Kw)
            P = torch.empty_like(Kw)
            G = torch.empty_like(A_c)
            H_hist = torch.empty((BH, M, E, E), dtype=torch.float32, device=device)
            W = torch.empty_like(Kw)
            S_out = torch.empty_like(S0_c)
            O = torch.empty_like(Kw)

            st_par = 1 if (C * E >= 4096) else 2
            _grn_chunk_wy_prep_fwd_kernel[(BH * M,)](
                Kw, Vw, B_c, A_c, U, P, G,
                Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
                A_c.stride(0), A_c.stride(1), A_c.stride(2),
                M=M, C=C, E=E, DOT_PREC=dot_prec,
                num_warps=4, num_stages=st_par,
            )
            _grn_inter_chunk_fwd_kernel[(BH,)](
                S0_c, Kw, U, P, G, H_hist, W, S_out,
                S0_c.stride(0), S0_c.stride(1), S0_c.stride(2),
                Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
                G.stride(0), G.stride(1), G.stride(2),
                H_hist.stride(0), H_hist.stride(1), H_hist.stride(2), H_hist.stride(3),
                M=M, C=C, E=E, DOT_PREC=dot_prec,
                num_warps=4, num_stages=1,
            )
            _grn_chunk_output_fwd_kernel[(BH * M,)](
                R, Kw, W, H_hist, G, O,
                Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
                G.stride(0), G.stride(1), G.stride(2),
                H_hist.stride(0), H_hist.stride(1), H_hist.stride(2), H_hist.stride(3),
                M=M, C=C, E=E, DOT_PREC=dot_prec,
                num_warps=4, num_stages=st_par,
            )

        ctx.save_for_backward(Kw, R, B_c, A_c, G, U, P, W, H_hist)
        ctx.meta = (B, H, N, T, M, C, E, pad, dot_prec, device)
        return O.view(B, H, T, E)[:, :, :N, :], S_out.view(B, H, E, E)

    @staticmethod
    def backward(ctx: Any, dO: Tensor | None, dS_out: Tensor | None) -> tuple[Tensor | None, ...]:
        Kw, R, B_c, A_c, G, U, P, W, H_hist = ctx.saved_tensors
        B, H, N, T, M, C, E, pad, dot_prec, device = ctx.meta
        BH = B * H

        with torch.cuda.device(device):
            if dO is None:
                dO_c = torch.zeros_like(Kw)
            else:
                if dO.device != device:
                    raise ValueError(f"dO device ({dO.device}) != forward device ({device}).")
                dO_f = dO.float()
                dO_c = (F.pad(dO_f, (0, 0, 0, pad)) if pad > 0 else dO_f).contiguous().view(BH, M, C, E)

            if dS_out is None:
                dS_out_c = torch.zeros((BH, E, E), dtype=torch.float32, device=device)
            else:
                if dS_out.device != device:
                    raise ValueError(f"dS_out device ({dS_out.device}) != forward device ({device}).")
                dS_out_c = dS_out.float().contiguous().view(BH, E, E)

            dH_o = torch.empty_like(H_hist)
            dW_o = torch.empty_like(Kw)
            dR = torch.empty_like(Kw)
            dKw_o = torch.empty_like(Kw)
            dG_o = torch.empty_like(G)

            st_par = 1 if (C * E >= 4096) else 2
            _grn_bwd_chunk_o_kernel[(BH * M,)](
                dO_c, R, Kw, W, H_hist, G,
                dH_o, dW_o, dR, dKw_o, dG_o,
                Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
                G.stride(0), G.stride(1), G.stride(2),
                H_hist.stride(0), H_hist.stride(1), H_hist.stride(2), H_hist.stride(3),
                M=M, C=C, E=E, DOT_PREC=dot_prec,
                num_warps=4, num_stages=st_par,
            )

            dU = torch.empty_like(Kw)
            dP = torch.empty_like(Kw)
            dKw_s = torch.empty_like(Kw)
            dG_s = torch.empty_like(G)
            dS0 = torch.empty_like(dS_out_c)

            last_valid_c = N - (M - 1) * C
            _grn_bwd_inter_chunk_kernel[(BH,)](
                dS_out_c, dH_o, dW_o, H_hist, Kw, P, W, G,
                dU, dP, dKw_s, dG_s, dS0,
                dS_out_c.stride(0), dS_out_c.stride(1), dS_out_c.stride(2),
                Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
                G.stride(0), G.stride(1), G.stride(2),
                H_hist.stride(0), H_hist.stride(1), H_hist.stride(2), H_hist.stride(3),
                M=M, LAST_VALID_C=last_valid_c, C=C, E=E, DOT_PREC=dot_prec,
                num_warps=4, num_stages=1,
            )

            dYU = torch.empty_like(Kw)
            dYP = torch.empty_like(Kw)

            _grn_bwd_wy_solve_t_kernel[(BH * M,)](
                Kw, B_c, G, dU, dP, dYU, dYP,
                Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
                G.stride(0), G.stride(1), G.stride(2),
                M=M, C=C, E=E, DOT_PREC=dot_prec,
                num_warps=4, num_stages=st_par,
            )

            dKw_out = torch.empty_like(Kw)
            dB_out = torch.empty_like(B_c)
            dA_out = torch.empty_like(A_c)

            _grn_bwd_wy_finalize_kernel[(BH * M,)](
                Kw, B_c, A_c, G, U, P, dYU, dYP, dKw_o, dKw_s, dG_o, dG_s,
                dKw_out, dB_out, dA_out,
                Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
                G.stride(0), G.stride(1), G.stride(2),
                M=M, C=C, E=E, DOT_PREC=dot_prec,
                num_warps=4, num_stages=st_par,
            )

        return (
            dKw_out.view(B, H, T, E)[:, :, :N, :],
            dR.view(B, H, T, E)[:, :, :N, :],
            dYU.view(B, H, T, E)[:, :, :N, :],
            dB_out.view(B, H, T)[:, :, :N],
            dA_out.view(B, H, T)[:, :, :N],
            dS0.view(B, H, E, E),
            None,
            None,
        )


def _pytorch_grn_sequential_fallback(
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
) -> tuple[Tensor, Tensor]:
    """Cancellation-free FP64-accumulated sequential fallback for gradient-enabled CPU / unsupported shapes (P3-H01)."""
    O_64, S_64 = _fp64_sequential_grn_oracle(k_write, read_vec, v_write, beta, alpha, S0)
    return O_64.float(), S_64.float()


def triton_grn_chunkwise(
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
    chunk_size: int = 64,
    triton_dot_allow_tf32: bool = True,
    dot_precision: str | None = None,
) -> tuple[Tensor, Tensor]:
    """Fused Triton chunkwise WY recurrence with strict shape/device checks and cancellation-free fallback."""
    _, _, _, E = _validate_chunkwise_inputs(k_write, read_vec, v_write, beta, alpha, S0, chunk_size)
    eff_prec = dot_precision if dot_precision is not None else ("tf32" if triton_dot_allow_tf32 else "ieee")
    if eff_prec not in ("ieee", "tf32", "bf16"):
        raise ValueError(f"Unsupported dot_precision={eff_prec!r}; expected 'ieee', 'tf32', or 'bf16'.")
    if (
        TRITON_AVAILABLE
        and k_write.is_cuda
        and chunk_size in (32, 64)
        and E in (32, 64)
    ):
        return _TritonGRNChunkwiseFn.apply(k_write, read_vec, v_write, beta, alpha, S0, chunk_size, eff_prec)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (k_write, read_vec, v_write, beta, alpha, S0)):
        return _pytorch_grn_sequential_fallback(k_write, read_vec, v_write, beta, alpha, S0)
    return _pytorch_grn_chunkwise_ref(k_write, read_vec, v_write, beta, alpha, S0, chunk_size=chunk_size)


def triton_grn_step(
    S: Tensor,
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    out_norm: Tensor,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Fused O(1) single-token recurrent update + HeadRMSNorm readout (strict shape/device checks)."""
    B, H, E = _validate_step_inputs(S, k_write, read_vec, v_write, beta, alpha, out_norm)
    device = S.device
    if TRITON_AVAILABLE and S.is_cuda and E in (32, 64, 128) and not torch.is_grad_enabled():
        BH = B * H
        with torch.cuda.device(device):
            S_c = S.float().contiguous().view(BH, E, E)
            Kw_c = k_write.float().contiguous().view(BH, E)
            R_c = read_vec.float().contiguous().view(BH, E)
            Vw_c = v_write.float().contiguous().view(BH, E)
            B_c = beta.float().contiguous().view(BH)
            A_c = alpha.float().contiguous().view(BH)
            N_c = out_norm.float().contiguous()
            S_out = torch.empty_like(S_c)
            O_out = torch.empty_like(Kw_c)
            _grn_step_decode_kernel[(BH,)](
                S_c, Kw_c, R_c, Vw_c, B_c, A_c, N_c, S_out, O_out,
                S_c.stride(0), S_c.stride(1), S_c.stride(2),
                Kw_c.stride(0), Kw_c.stride(1),
                N_c.stride(0), N_c.stride(1),
                H=H, E=E, EPS=float(eps),
            )
            return O_out.view(B, H, E), S_out.view(B, H, E, E)

    S_cur = alpha[..., None, None].float() * S.float()
    pred = torch.einsum("bhef,bhf->bhe", S_cur, k_write.float())
    S_new = S_cur + torch.einsum("bhe,bhf->bhef", v_write.float() - beta.float()[..., None] * pred, k_write.float())
    o_t = torch.einsum("bhef,bhf->bhe", S_new, read_vec.float())
    o_norm = o_t * torch.rsqrt(o_t.pow(2).mean(-1, keepdim=True) + eps) * out_norm.float()[None, :, :]
    return o_norm, S_new


# =============================================================================
# Non-Invasive Wrapper for GatedRelayNetV2 & GatedRelayNetV3
# =============================================================================

class TritonGRNWrapper(nn.Module):
    """Drop-in Triton-accelerated wrapper around GatedRelayNetV3 or GatedRelayNetV2.

    Preserves exact input/state validation and wrapped-mixer default step() detachment semantics
    (V3 defaults detach_state=True; V2 defaults detach_state=False to preserve recurrent BPTT).
    Note: wrapping registers `self.mixer`; use `unpatch_model_from_triton()` before saving
    canonical state_dicts so parameter keys remain identical to unpatched models.
    """

    def __init__(
        self,
        mixer: nn.Module,
        triton_dot_allow_tf32: bool = True,
        dot_precision: str | None = None,
    ) -> None:
        super().__init__()
        self.mixer = mixer
        self.triton_dot_allow_tf32 = triton_dot_allow_tf32
        self.dot_precision = dot_precision
        self._default_step_detach = hasattr(mixer, "n_relay_heads")  # True for V3, False for V2 (H02)
        self._state_cls = type(mixer.init_state(1, device=torch.device("meta")))  # Canonical NamedTuple class (P2-M02)
        self.train(mixer.training)

    def init_state(self, batch_size: int, device: torch.device | None = None) -> Any:
        return self.mixer.init_state(batch_size, device=device)

    def _validate_wrapped_state(self, state: Any, batch_size: int, device: torch.device) -> None:
        m = self.mixer
        if hasattr(m, "_validate_state"):
            m._validate_state(state, batch_size, device)
            return
        if not (isinstance(state, tuple) and len(state) == 3):
            raise TypeError(f"Expected 3-tuple state, got {type(state).__name__}.")
        S, k_prev, conv_hist = state
        exp_S = (batch_size, m.n_heads, m.head_dim, m.head_dim)
        exp_k = (batch_size, m.n_heads, m.head_dim)
        exp_c = (batch_size, 3, 3 * m.d_model)
        for nm, t, exp in (("state.S", S, exp_S), ("state.k_prev", k_prev, exp_k), ("state.conv_hist", conv_hist, exp_c)):
            if not isinstance(t, Tensor) or not t.is_floating_point():
                raise TypeError(f"{nm} must be a floating-point Tensor.")
            if t.device != device:
                raise ValueError(f"{nm} device ({t.device}) != input device ({device}).")
            if tuple(t.shape) != exp:
                raise ValueError(f"{nm} shape {tuple(t.shape)} != expected {exp}.")

    def forward(self, x: Tensor, state: Any = None, detach_state: bool = True) -> tuple[Tensor, Any]:
        m = self.mixer
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, N, D), got shape {tuple(x.shape)}.")
        B, N, D = x.shape
        if B <= 0 or N <= 0:
            raise ValueError(f"Batch size B={B} and sequence length N={N} must be positive.")
        if D != m.d_model:
            raise ValueError(f"Expected input dim D={m.d_model}, got D={D}.")
        H = m.n_heads
        H_r = getattr(m, "n_relay_heads", H)
        H_s = getattr(m, "n_semantic_heads", 0)

        if state is None:
            state = m.init_state(B, x.device)
        else:
            self._validate_wrapped_state(state, B, x.device)
        S, k_prev, conv_hist = state

        k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist = m._project_qkv_and_gates(x, conv_hist)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            last_k_relay = k_norm[:, N - 1, :H_r, :] if H_r > 0 else k_norm[:, N - 1, :0, :]
            if H_r == 0:
                k_write = k_norm
            else:
                k_relay_shift = torch.cat([k_prev.float()[:, None, :, :], k_norm[:, :-1, :H_r, :]], dim=1)
                k_write = k_relay_shift if H_s == 0 else torch.cat([k_relay_shift, k_norm[:, :, H_r:, :]], dim=2)

            Kw_bhne = k_write.permute(0, 2, 1, 3).contiguous()
            R_bhne = read_vec.permute(0, 2, 1, 3).contiguous()
            Vw_bhne = (w_gate * v).permute(0, 2, 1, 3).contiguous()
            B_bhn = beta.permute(0, 2, 1).contiguous()
            A_bhn = alpha.permute(0, 2, 1).contiguous()

            O, S_new = triton_grn_chunkwise(
                Kw_bhne, R_bhne, Vw_bhne, B_bhn, A_bhn, S.float(),
                chunk_size=m.chunk_size,
                triton_dot_allow_tf32=self.triton_dot_allow_tf32,
                dot_precision=self.dot_precision,
            )
            O = O * torch.rsqrt(O.pow(2).mean(-1, keepdim=True) + m.eps) * m.out_norm.float()[None, :, None, :]
            O_flat = O.permute(0, 2, 1, 3).reshape(B, N, D)

        gate_act = F.silu(m.out_gate(x))
        y = m.out_proj(O_flat.to(gate_act.dtype) * gate_act)

        st_cls = self._state_cls
        if detach_state:
            new_state = st_cls(
                S_new.detach().clone(memory_format=torch.contiguous_format),
                last_k_relay.detach().clone(memory_format=torch.contiguous_format),
                new_conv_hist.detach().clone(memory_format=torch.contiguous_format),
            )
        else:
            new_state = st_cls(
                S_new.clone(memory_format=torch.contiguous_format),
                last_k_relay.clone(memory_format=torch.contiguous_format),
                new_conv_hist.clone(memory_format=torch.contiguous_format),
            )
        return y.to(x.dtype), new_state

    def step(self, x_t: Tensor, state: Any = None, detach_state: bool | None = None) -> tuple[Tensor, Any]:
        m = self.mixer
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
        if D != m.d_model:
            raise ValueError(f"Expected input dim D={m.d_model}, got D={D}.")
        H_r = getattr(m, "n_relay_heads", m.n_heads)
        H_s = getattr(m, "n_semantic_heads", 0)
        eff_detach = self._default_step_detach if detach_state is None else detach_state

        if state is None:
            state = m.init_state(B, x_in.device)
        else:
            self._validate_wrapped_state(state, B, x_in.device)
        S, k_prev, conv_hist = state

        k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist = m._project_qkv_and_gates(x_in, conv_hist)

        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            kt = k_norm[:, 0]
            rt = read_vec[:, 0]
            vw = w_gate[:, 0] * v[:, 0]
            bt = beta[:, 0]
            at = alpha[:, 0]

            if H_r == 0:
                k_write_t = kt
            elif H_s == 0:
                k_write_t = k_prev.float()
            else:
                k_write_t = torch.cat([k_prev.float(), kt[:, H_r:, :]], dim=1)

            o_norm, S_new = triton_grn_step(S, k_write_t, rt, vw, bt, at, m.out_norm, eps=m.eps)
            o_flat = o_norm.reshape(B, 1, D)

        gate_act = F.silu(m.out_gate(x_in))
        y = m.out_proj(o_flat.to(gate_act.dtype) * gate_act)

        st_cls = self._state_cls
        k_next = kt[:, :H_r, :] if H_r > 0 else kt[:, :0, :]
        if eff_detach:
            new_state = st_cls(
                S_new.detach().clone(memory_format=torch.contiguous_format),
                k_next.detach().clone(memory_format=torch.contiguous_format),
                new_conv_hist.detach().clone(memory_format=torch.contiguous_format),
            )
        else:
            new_state = st_cls(
                S_new.clone(memory_format=torch.contiguous_format),
                k_next.clone(memory_format=torch.contiguous_format),
                new_conv_hist.clone(memory_format=torch.contiguous_format),
            )
        out = y[:, 0] if squeeze_seq else y
        return out.to(x_t.dtype), new_state


# Backward-compatible alias
TritonGRNV3 = TritonGRNWrapper


def patch_model_with_triton(
    model: nn.Module,
    triton_dot_allow_tf32: bool = True,
    dot_precision: str | None = None,
) -> nn.Module:
    """Wrap every block.mixer in a RelayLMV2/RelayLMV3 with TritonGRNWrapper in-place (preserving train/eval mode)."""
    for blk in model.blocks:
        if isinstance(blk.mixer, TritonGRNWrapper):
            blk.mixer.triton_dot_allow_tf32 = triton_dot_allow_tf32
            blk.mixer.dot_precision = dot_precision
        else:
            blk.mixer = TritonGRNWrapper(
                blk.mixer, triton_dot_allow_tf32=triton_dot_allow_tf32, dot_precision=dot_precision
            )
    return model


def unpatch_model_from_triton(model: nn.Module) -> nn.Module:
    """Unwrap TritonGRNWrapper in-place to restore canonical checkpoint state_dict keys (L04)."""
    for blk in model.blocks:
        if isinstance(blk.mixer, TritonGRNWrapper):
            blk.mixer = blk.mixer.mixer
    return model


# =============================================================================
# Verification Gate (Finite-Safe, All 6 (C, E) Pairs, IEEE + TF32 + BF16, V2 + V3)
# =============================================================================

def _require_finite_close(a: Tensor, b: Tensor, tol: float, label: str) -> float:
    if a.shape != b.shape:
        raise RuntimeError(f"[{label}] shape mismatch: ref={tuple(a.shape)} vs cand={tuple(b.shape)}")
    if not torch.isfinite(a).all().item():
        raise RuntimeError(f"[{label}] reference tensor contains non-finite values")
    if not torch.isfinite(b).all().item():
        raise RuntimeError(f"[{label}] candidate tensor contains non-finite values")
    diff = (a.float() - b.float()).abs().max().item() if a.numel() > 0 else 0.0
    if not (math.isfinite(diff) and diff < tol):
        raise RuntimeError(f"[{label}] max abs diff={diff:.2e} >= tol={tol:.2e}")
    return diff


def _fp64_sequential_grn_oracle(
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
) -> tuple[Tensor, Tensor]:
    """Independent exact FP64 sequential recurrence oracle (immune to FP32 WY cancellation, P2-M01)."""
    B, H, N, E = k_write.shape
    S = S0.double()
    outs = []
    for t in range(N):
        kt = k_write[:, :, t].double()
        rt = read_vec[:, :, t].double()
        vt = v_write[:, :, t].double()
        bt = beta[:, :, t].double()
        at = alpha[:, :, t].double()
        S_dec = at[..., None, None] * S
        pred = torch.einsum("bhef,bhf->bhe", S_dec, kt)
        S = S_dec + torch.einsum("bhe,bhf->bhef", vt - bt[..., None] * pred, kt)
        outs.append(torch.einsum("bhef,bhf->bhe", S, rt))
    return torch.stack(outs, dim=2), S


def verify_triton_grn(device: torch.device) -> None:
    """Comprehensive CUDA verification gate for Triton GRN kernels & V2/V3 wrappers."""
    if not (TRITON_AVAILABLE and device.type == "cuda"):
        raise RuntimeError("verify_triton_grn requires CUDA + Triton.")

    print(
        f"=== Triton GRN Verification Gate (device={device} [{torch.cuda.get_device_name(device)}], "
        f"torch={torch.__version__}, triton={triton.__version__}) ===",
        flush=True,
    )
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cu = torch.backends.cudnn.allow_tf32
    rng_cpu_state = torch.get_rng_state()
    rng_cuda_state = torch.cuda.get_rng_state(device)  # Selected device only (P3-L01)

    def _seed_isolated(seed: int) -> None:
        torch.default_generator.manual_seed(seed)
        torch.cuda.manual_seed(seed)  # Selected device only

    try:
        with torch.cuda.device(device):
            # 1. Strict IEEE FP32 across ALL 6 (C, E) pairs and key sequence lengths
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            for C in (32, 64):
                for E in (32, 64, 128):
                    n_vals = (1, C - 1, C, C + 1, 2 * C, 2 * C + 3) if E <= 64 else (1, C - 1, C + 3)
                    worst_o, worst_s, worst_g = 0.0, 0.0, 0.0
                    for N in n_vals:
                        _seed_isolated(42 + C * 7 + E * 13 + N)
                        B, H = 2, 2
                        kw0 = F.normalize(torch.randn(B, H, N, E, device=device), dim=-1)
                        r0 = F.normalize(torch.randn(B, H, N, E, device=device), dim=-1)
                        vw0 = torch.randn(B, H, N, E, device=device) * 0.5
                        b0 = torch.sigmoid(torch.randn(B, H, N, device=device) - 1.5)
                        a0 = torch.exp(-F.softplus(torch.randn(B, H, N, device=device) - 3.0)).clamp(min=1e-4)
                        s0 = torch.randn(B, H, E, E, device=device) * 0.1

                        gO = torch.randn(B, H, N, E, device=device)
                        gS = torch.randn(B, H, E, E, device=device)

                        # Test combined, output-only, and state-only loss modes on representative lengths
                        loss_modes = ("both", "out_only", "state_only") if N == C + 1 else ("both",)
                        for lmode in loss_modes:
                            ref_in = [t.detach().clone().requires_grad_(True) for t in (kw0, r0, vw0, b0, a0, s0)]
                            O_ref, S_ref = _pytorch_grn_chunkwise_ref(*ref_in, chunk_size=C)
                            if lmode == "out_only":
                                (O_ref * gO).sum().backward()
                            elif lmode == "state_only":
                                (S_ref * gS).sum().backward()
                            else:
                                ((O_ref * gO).sum() + (S_ref * gS).sum()).backward()

                            tri_in = [t.detach().clone().requires_grad_(True) for t in (kw0, r0, vw0, b0, a0, s0)]
                            O_tri, S_tri = triton_grn_chunkwise(*tri_in, chunk_size=C, triton_dot_allow_tf32=False)
                            if lmode == "out_only":
                                (O_tri * gO).sum().backward()
                            elif lmode == "state_only":
                                (S_tri * gS).sum().backward()
                            else:
                                ((O_tri * gO).sum() + (S_tri * gS).sum()).backward()

                            worst_o = max(worst_o, _require_finite_close(O_ref, O_tri, 1e-4, f"IEEE C={C} E={E} N={N} O"))
                            worst_s = max(worst_s, _require_finite_close(S_ref, S_tri, 1e-4, f"IEEE C={C} E={E} N={N} S"))
                            for gname, ra, tb in zip(("kw", "r", "vw", "b", "a", "S0"), ref_in, tri_in):
                                if ra.grad is None:
                                    if tb.grad is not None:
                                        worst_g = max(worst_g, _require_finite_close(torch.zeros_like(tb.grad), tb.grad, 1e-5, f"zero-grad {gname}"))
                                else:
                                    if tb.grad is None:
                                        raise RuntimeError(f"Missing grad for {gname}")
                                    worst_g = max(worst_g, _require_finite_close(ra.grad, tb.grad, 5e-4, f"IEEE C={C} E={E} N={N} {lmode} d_{gname}"))
                    print(f"  [IEEE C={C:2d} E={E:3d} ({len(n_vals)} lengths)] O={worst_o:.2e} | S={worst_s:.2e} | max_grad={worst_g:.2e}", flush=True)

            # 2. Extreme decay cancellation regression tests vs independent FP64 sequential oracle (P2-H01, P2-H02, P2-M01)
            for C in (32, 64):
                E = 32
                s_ex = torch.zeros(1, 1, E, E, device=device)
                s_ex[..., 0, 0] = 1.0

                # (a) P2-H01 mixed-decay 2-token output loss: alpha=[1e-4, 1.0], v=[10000, 0] -> exact d_alpha=[0.75, 5000.000025]
                k2 = torch.zeros(1, 1, 2, E, device=device)
                k2[..., 0] = 1.0
                v2 = torch.zeros(1, 1, 2, E, device=device)
                v2[..., 0, 0] = 10000.0
                a2 = torch.tensor([[[1e-4, 1.0]]], device=device)
                b2 = torch.full((1, 1, 2), 0.5, device=device)
                ex_2 = (k2, k2, v2, b2, a2, s_ex)
                o_in = [t.double().clone().requires_grad_(True) for t in ex_2]
                t_in = [t.clone().requires_grad_(True) for t in ex_2]
                _fp64_sequential_grn_oracle(*o_in)[0].sum().backward()
                triton_grn_chunkwise(*t_in, chunk_size=C, triton_dot_allow_tf32=False)[0].sum().backward()
                _require_finite_close(o_in[4].grad.float(), t_in[4].grad, 1e-2, f"P2-H01 mixed-decay 2-tok d_alpha C={C}")

                # (b) P2-H02 padded state-only losses at N=1, C-1, C+1 with alpha=1e-4, v=10000 -> exact d_alpha
                for N_pad in (1, C - 1, C + 1):
                    kp = torch.zeros(1, 1, N_pad, E, device=device)
                    kp[..., 0] = 1.0
                    vp = torch.zeros(1, 1, N_pad, E, device=device)
                    vp[..., N_pad - 1, 0] = 10000.0
                    if N_pad >= 2:
                        vp[..., N_pad - 2, 0] = 1.0
                    ap = torch.full((1, 1, N_pad), 1.0, device=device)
                    ap[..., N_pad - 1] = 1e-4
                    bp = torch.full((1, 1, N_pad), 0.5, device=device)
                    ex_p = (kp, kp, vp, bp, ap, s_ex)
                    op = [t.double().clone().requires_grad_(True) for t in ex_p]
                    tp = [t.clone().requires_grad_(True) for t in ex_p]
                    _fp64_sequential_grn_oracle(*op)[1].sum().backward()
                    triton_grn_chunkwise(*tp, chunk_size=C, triton_dot_allow_tf32=False)[1].sum().backward()
                    _require_finite_close(op[4].grad.float(), tp[4].grad, 1e-2, f"P2-H02 padded state d_alpha C={C} N={N_pad}")

                # (c) Strengthened M01 full-chunk state-only loss with penultimate write=1, final write=10000
                km = torch.zeros(1, 1, C, E, device=device)
                km[..., 0] = 1.0
                vm = torch.zeros(1, 1, C, E, device=device)
                vm[..., C - 2, 0] = 1.0
                vm[..., C - 1, 0] = 10000.0
                ex_m = (km, km, vm, torch.full((1, 1, C), 0.5, device=device), torch.full((1, 1, C), 1e-4, device=device), s_ex)
                om = [t.double().clone().requires_grad_(True) for t in ex_m]
                tm = [t.clone().requires_grad_(True) for t in ex_m]
                _fp64_sequential_grn_oracle(*om)[1].sum().backward()
                triton_grn_chunkwise(*tm, chunk_size=C, triton_dot_allow_tf32=False)[1].sum().backward()
                _require_finite_close(om[4].grad.float(), tm[4].grad, 1e-2, f"M01 strengthened state d_alpha C={C}")
            print("  [Independent FP64 oracle extreme cancellation tests (P2-H01 + P2-H02 + M01)] PASS", flush=True)

            # 3. TF32 verification
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            _seed_isolated(99)
            kw_t = F.normalize(torch.randn(2, 4, 137, 64, device=device), dim=-1)
            r_t = F.normalize(torch.randn(2, 4, 137, 64, device=device), dim=-1)
            vw_t = torch.randn(2, 4, 137, 64, device=device) * 0.5
            b_t = torch.sigmoid(torch.randn(2, 4, 137, device=device) - 1.5)
            a_t = torch.exp(-F.softplus(torch.randn(2, 4, 137, device=device) - 3.0)).clamp(min=1e-4)
            s_t = torch.randn(2, 4, 64, 64, device=device) * 0.1
            ri = [t.clone().requires_grad_(True) for t in (kw_t, r_t, vw_t, b_t, a_t, s_t)]
            ti = [t.clone().requires_grad_(True) for t in (kw_t, r_t, vw_t, b_t, a_t, s_t)]
            go = torch.randn(2, 4, 137, 64, device=device)
            O_r, S_r = _pytorch_grn_chunkwise_ref(*ri, chunk_size=64)
            (O_r * go).sum().backward()
            O_t, S_t = triton_grn_chunkwise(*ti, chunk_size=64, triton_dot_allow_tf32=True)
            (O_t * go).sum().backward()
            tf_o = _require_finite_close(O_r, O_t, 5e-3, "TF32 O")
            tf_s = _require_finite_close(S_r, S_t, 5e-3, "TF32 S")
            tf_g = 0.0
            tf_rel = 0.0
            for i, (a, b) in enumerate(zip(ri, ti)):
                if not (torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()):
                    raise RuntimeError(f"[TF32 grad[{i}]] non-finite")
                diff_t = (a.grad - b.grad).abs()
                denom = a.grad.abs().clamp(min=1.0)
                max_abs = float(diff_t.max().item())
                max_rel = float((diff_t / denom).max().item())
                if not bool((diff_t <= (2e-2 + 5e-3 * a.grad.abs())).all().item()):
                    raise RuntimeError(f"[TF32 grad[{i}]] max_abs={max_abs:.2e} max_rel={max_rel:.2e}")
                tf_g = max(tf_g, max_abs)
                tf_rel = max(tf_rel, max_rel)
            print(f"  [TF32 C=64 E=64 N=137] O={tf_o:.2e} | S={tf_s:.2e} | max_grad={tf_g:.2e} (rel={tf_rel:.2e})", flush=True)

            # 3b. BF16-operand Tensor Core verification (FP32 state & accumulators)
            bi = [t.clone().requires_grad_(True) for t in (kw_t, r_t, vw_t, b_t, a_t, s_t)]
            O_b, S_b = triton_grn_chunkwise(*bi, chunk_size=64, dot_precision="bf16")
            (O_b * go).sum().backward()
            bf_o = _require_finite_close(O_r, O_b, 5e-2, "BF16 O")
            bf_s = _require_finite_close(S_r, S_b, 5e-2, "BF16 S")
            bf_g = 0.0
            for i, (a, b) in enumerate(zip(ri, bi)):
                if not (torch.isfinite(b.grad).all()):
                    raise RuntimeError(f"[BF16 grad[{i}]] non-finite")
                diff_t = (a.grad - b.grad).abs()
                if not bool((diff_t <= (1e-1 + 5e-2 * a.grad.abs())).all().item()):
                    raise RuntimeError(f"[BF16 grad[{i}]] max_abs={float(diff_t.max().item()):.2e}")
                bf_g = max(bf_g, float(diff_t.max().item()))
            print(f"  [BF16 C=64 E=64 N=137] O={bf_o:.2e} | S={bf_s:.2e} | max_grad={bf_g:.2e}", flush=True)

            # 4. Full V3 (n_sem=0,6,12) & V2 wrapper parity: forward, streaming, causality, nonuniform out_norm, step(), detach_state, BF16 autocast
            from gated_relaynet_v2 import GatedRelayNetV2
            from gated_relaynet_v3 import GatedRelayNetV3

            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            for label, make_m in (
                ("V3(6R+6S)", lambda: GatedRelayNetV3(768, 12, n_layers=12, chunk_size=64, n_semantic_heads=6)),
                ("V3(12R+0S)", lambda: GatedRelayNetV3(768, 12, n_layers=12, chunk_size=64, n_semantic_heads=0)),
                ("V3(0R+12S)", lambda: GatedRelayNetV3(768, 12, n_layers=12, chunk_size=64, n_semantic_heads=12)),
                ("V2(canon)", lambda: GatedRelayNetV2(768, 12, n_layers=12, chunk_size=64)),
            ):
                _seed_isolated(7)
                me = make_m().to(device)
                with torch.no_grad():
                    if me.qkv_conv_weight is not None:
                        me.qkv_conv_weight.normal_(0.0, 0.25)
                    me.out_norm.normal_(1.0, 0.2)  # nonuniform RMSNorm weights (M06)
                    for pn, p in me.named_parameters():
                        if any(k in pn for k in ("erase_gate", "write_b", "decay_proj", "read_gate")) and p.ndim >= 2:
                            p.normal_(0.0, 0.05)
                mt = TritonGRNWrapper(me, triton_dot_allow_tf32=False)
                x = torch.randn(2, 137, 768, device=device)
                x_mod = x.clone()
                x_mod[:, 67:, :] += 1.0
                me.eval()
                mt.eval()
                with torch.no_grad():
                    ye, se = me(x)
                    yt, st = mt(x)
                    fd = _require_finite_close(ye, yt, 1e-4, f"{label} fwd")
                    sd = _require_finite_close(se.S, st.S, 1e-4, f"{label} fwd S")
                    _require_finite_close(se.k_prev, st.k_prev, 1e-5, f"{label} fwd k_prev")
                    _require_finite_close(se.conv_hist, st.conv_hist, 1e-5, f"{label} fwd conv_hist")
                    # Streaming split parity vs full forward
                    y1, s1 = mt(x[:, :53])
                    y2, s2 = mt(x[:, 53:], state=s1)
                    _require_finite_close(yt, torch.cat([y1, y2], dim=1), 1e-4, f"{label} streaming y")
                    _require_finite_close(st.S, s2.S, 1e-4, f"{label} streaming S")
                    _require_finite_close(st.k_prev, s2.k_prev, 1e-5, f"{label} streaming k_prev")
                    _require_finite_close(st.conv_hist, s2.conv_hist, 1e-5, f"{label} streaming conv_hist")
                    # Exact causality == 0.0
                    ymod, _ = mt(x_mod)
                    c_err = (yt[:, :67] - ymod[:, :67]).abs().max().item()
                    if not (math.isfinite(c_err) and c_err == 0.0):
                        raise RuntimeError(f"[{label}] causality violated: {c_err}")
                    # Fused step() parity against eager step() across all 3 state tensors
                    se_s = me.init_state(2, device)
                    st_s = mt.init_state(2, device)
                    max_sd = 0.0
                    for t_i in range(12):
                        yes, se_s = me.step(x[:, t_i], se_s)
                        yts, st_s = mt.step(x[:, t_i], st_s)
                        max_sd = max(max_sd, _require_finite_close(yes, yts, 1e-5, f"{label} step t={t_i}"))
                    _require_finite_close(se_s.S, st_s.S, 1e-5, f"{label} step S")
                    _require_finite_close(se_s.k_prev, st_s.k_prev, 1e-5, f"{label} step k_prev")
                    _require_finite_close(se_s.conv_hist, st_s.conv_hist, 1e-5, f"{label} step conv_hist")

                # Verify V2 vs V3 default step() detachment semantics (H02) + BF16 autocast training step
                me.train()
                mt.train()
                x0 = torch.randn(2, 768, device=device, requires_grad=True)
                x1 = torch.randn(2, 768, device=device, requires_grad=True)
                _, st_a = mt.step(x0)
                if label.startswith("V2"):
                    if not st_a.S.requires_grad:
                        raise RuntimeError("V2 wrapped step() unexpectedly detached recurrent state!")
                    yb_s, _ = mt.step(x1, st_a)
                    yb_s.pow(2).mean().backward()
                    if x0.grad is None or not torch.isfinite(x0.grad).all().item() or x0.grad.abs().max().item() == 0.0:
                        raise RuntimeError("V2 wrapped step() failed to propagate recurrent gradient to x0!")
                else:
                    if st_a.S.requires_grad:
                        raise RuntimeError("V3 wrapped step() unexpectedly retained recurrent graph by default!")
                mt.zero_grad(set_to_none=True)
                xb_bf = torch.randn(2, 137, 768, device=device, requires_grad=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    y_bf, _ = mt(xb_bf)
                    y_bf.float().pow(2).mean().backward()
                if not all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in me.parameters()):
                    raise RuntimeError(f"[{label}] non-finite BF16 autocast gradients")
                print(f"  [Wrapper {label:10s}] fwd={fd:.2e} | S={sd:.2e} | step={max_sd:.2e} | causal=0.0e+00 | bf16_ok=True", flush=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cu
        torch.set_rng_state(rng_cpu_state)
        torch.cuda.set_rng_state(rng_cuda_state, device)
    print("=== Triton GRN Verification Gate PASSED ===\n", flush=True)


# =============================================================================
# Suite 2 Head-to-Head Benchmark (Training & Prefilled Decode vs Transformer SDPA)
# =============================================================================

def _clone_states(states: list[Any]) -> list[Any]:
    out: list[Any] = []
    for st in states:
        if isinstance(st, tuple):
            cloned = [f.clone() if isinstance(f, Tensor) else f for f in st]
            out.append(type(st)(*cloned) if hasattr(st, "_fields") else tuple(cloned))
        elif isinstance(st, Tensor):
            out.append(st.clone())
        else:
            out.append(st)
    return out


def _clip_grad_finite(model: nn.Module) -> None:
    """Clip gradients and normalize any non-finite gradient norm to FloatingPointError (P3-M01)."""
    try:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    except RuntimeError as exc:
        if "non-finite" in str(exc).lower() or "nan" in str(exc).lower() or "inf" in str(exc).lower():
            raise FloatingPointError(str(exc)) from exc
        raise


def _bench_train_cell(
    builder: Callable[[], nn.Module],
    L: int,
    vocab: int,
    device: torch.device,
) -> tuple[float, float, int, int]:
    """Isolated per-cell training benchmark matching Suite 2 BF16 autocast + per-iter numerical guards (P3-M01)."""
    from run_suite import _chunked_train_ce_loss

    bs = max(1, 16384 // L)
    toks_per_iter = bs * L
    model = builder().to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, fused=True)
    g = torch.Generator(device="cpu").manual_seed(9999 + L)
    x = torch.randint(0, vocab, (bs, L), generator=g).to(device)
    y = torch.randint(0, vocab, (bs, L), generator=g).to(device)

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(x)
            loss = _chunked_train_ce_loss(model.lm_head, h, y, chunk_tokens=2048)
        lv = float(loss.item())
        if not math.isfinite(lv):
            raise FloatingPointError(f"Non-finite warmup training loss: {lv}")
        loss.backward()
        _clip_grad_finite(model)
        opt.step()

    if any(not torch.isfinite(p).all().item() for p in model.parameters()):
        raise FloatingPointError("Non-finite parameters after warmup updates")

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    n_iters = 5 if L <= 16384 else 3
    iter_times: list[float] = []
    loss_tensors: list[Tensor] = []
    grad_finite_flags: list[Tensor] = []
    for _ in range(n_iters):
        # Split timing mirroring run_suite.py:752-770 (diagnostics strictly outside timed regions, P3-M01)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(x)
            loss = _chunked_train_ce_loss(model.lm_head, h, y, chunk_tokens=2048)
        loss.backward()
        torch.cuda.synchronize(device)
        t_bwd = time.perf_counter() - t0

        loss_tensors.append(loss.detach())
        g_ok = torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all()
        grad_finite_flags.append(g_ok)
        torch.cuda.synchronize(device)

        t1 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize(device)
        t_opt = time.perf_counter() - t1
        iter_times.append(t_bwd + t_opt)

    if any(not math.isfinite(float(lt.item())) for lt in loss_tensors):
        raise FloatingPointError("Non-finite measured training loss")
    if any(not bool(gf.item()) for gf in grad_finite_flags):
        raise FloatingPointError("Non-finite measured training gradients")
    if any(not torch.isfinite(p).all().item() for p in model.parameters()):
        raise FloatingPointError("Non-finite parameters after measured training iterations")

    dt = sum(iter_times) / len(iter_times)
    tok_s = toks_per_iter / dt
    vram = torch.cuda.max_memory_allocated(device) / (1024**2)
    return tok_s, vram, bs, toks_per_iter


def _state_mem_mb(states: list[Any]) -> float:
    total_bytes = 0
    for st in states:
        if isinstance(st, tuple):
            for f in st:
                if isinstance(f, Tensor):
                    total_bytes += f.numel() * f.element_size()
        elif isinstance(st, Tensor):
            total_bytes += st.numel() * st.element_size()
    return total_bytes / (1024**2)


def _bench_decode_cell(
    builder: Callable[[], nn.Module],
    is_transformer: bool,
    ctx_len: int,
    vocab: int,
    device: torch.device,
    batch_size: int = 1,
) -> tuple[float, float, float]:
    """Isolated prefilled decode benchmark at batch_size B starting at exact context t under BF16 autocast."""
    n_warm = 8
    n_dec = 64 if batch_size > 1 else 100
    model = builder().to(device)
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(7777 + ctx_len + batch_size * 31)
    prompt = torch.randint(0, vocab, (batch_size, ctx_len), generator=g).to(device)
    x1 = torch.randint(0, vocab, (batch_size,), generator=g).to(device)

    with torch.no_grad():
        if is_transformer:
            states = model.init_static_states(
                batch_size, max_len=ctx_len + max(n_warm, n_dec) + 16, device=device, dtype=torch.bfloat16
            )
        else:
            states = model.init_states(batch_size, device=device)

        torch.cuda.synchronize(device)
        t_pre0 = time.time()
        seg = max(128, min(2048, 8192 // max(1, batch_size)))
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            for s in range(0, ctx_len, seg):
                _, states = model.forward_hidden(
                    prompt[:, s : min(s + seg, ctx_len)], states=states, detach_state=True, return_states=True
                )
        torch.cuda.synchronize(device)
        prefill_ms = 1000.0 * (time.time() - t_pre0)
        st_mb = _state_mem_mb(states)

        # Clone exact prefilled state so warmup does not advance measured starting context (P2-L01)
        warm_states = _clone_states(states)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(n_warm):
                h = model.tok_emb(x1)
                for idx, blk in enumerate(model.blocks):
                    h, warm_states[idx] = blk.step(h, warm_states[idx])
                logits_w = model.lm_head(model.norm_f(h))
        if not torch.isfinite(logits_w).all().item():
            raise FloatingPointError("Non-finite decode warmup logits")
        del warm_states, logits_w

        # Timed n_dec steps starting from exact context length `ctx_len` (tokens ctx_len .. ctx_len + n_dec - 1)
        all_logits_finite = torch.tensor(True, device=device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            for _ in range(n_dec):
                h = model.tok_emb(x1)
                for idx, blk in enumerate(model.blocks):
                    h, states[idx] = blk.step(h, states[idx])
                logits_d = model.lm_head(model.norm_f(h))
                all_logits_finite = all_logits_finite & torch.isfinite(logits_d).all()
        torch.cuda.synchronize(device)
        ms_per_step = 1000.0 * (time.perf_counter() - t0) / n_dec
        if not bool(all_logits_finite.item()):
            raise FloatingPointError("Non-finite measured decode logits")
    return ms_per_step, st_mb, prefill_ms


def bench_vs_sdpa(device: torch.device) -> None:
    """Head-to-head Suite 2 training & prefilled B=1 decode benchmark: Triton GRN-v3 vs Eager GRN-v3 vs Transformer (SDPA)."""
    from mixers import build_lm
    from run_v3_probe import RelayLMV3, match_v3_dff

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cu = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    unexpected_errors: list[str] = []

    try:
        with torch.cuda.device(device):
            d_model, n_heads, n_layers, vocab = 768, 12, 12, 50257
            dff_v3, ne_v3, _ = match_v3_dff(d_model, n_heads, n_layers, chunk_size=64, n_semantic_heads=6)

            torch.manual_seed(42)
            base_v3 = RelayLMV3(vocab, d_model, n_heads, n_layers, dff_v3, chunk_size=64, grad_checkpointing=True)
            v3_init_sd = {k: v.detach().cpu().clone() for k, v in base_v3.state_dict().items()}
            del base_v3

            def _build_tf() -> nn.Module:
                torch.manual_seed(42)
                return build_lm("transformer", vocab, d_model, n_heads, n_layers, grad_checkpointing=True)

            def _build_v3_eager() -> nn.Module:
                m = RelayLMV3(vocab, d_model, n_heads, n_layers, dff_v3, chunk_size=64, grad_checkpointing=True)
                m.load_state_dict(v3_init_sd, strict=True)
                return m

            def _build_v3_triton_tf32() -> nn.Module:
                m = _build_v3_eager()
                return patch_model_with_triton(m, dot_precision="tf32")

            def _build_v3_triton_bf16() -> nn.Module:
                m = _build_v3_eager()
                return patch_model_with_triton(m, dot_precision="bf16")

            tf_meta = _build_tf()
            _, ne_tf = tf_meta.count_params()
            del tf_meta

            flash_avail = getattr(torch.backends.cuda, "flash_sdp_enabled", lambda: False)()
            mem_eff_avail = getattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: False)()
            print(
                f"=== Suite 2 Head-to-Head Benchmark on {torch.cuda.get_device_name(device)} "
                f"(torch={torch.__version__}, triton={triton.__version__}, SDPA flash={flash_avail} mem_eff={mem_eff_avail}) ===",
                flush=True,
            )
            print(
                f"    d={d_model}, H={n_heads}, L={n_layers}, grad_ckpt=True | "
                f"non_emb: Transformer={ne_tf/1e6:.2f}M, GRN-v3={ne_v3/1e6:.2f}M",
                flush=True,
            )

            seq_lens = (512, 2048, 8192, 16384, 32768, 65536)
            col_hdrs = [f"L={L} (B={max(1, 16384//L)}, {max(1, 16384//L)*L//1024}K)" for L in seq_lens]
            print(f"{'Model':22s} | " + " | ".join(f"{h:19s}" for h in col_hdrs), flush=True)
            print("-" * (25 + 22 * len(seq_lens)), flush=True)

            configs = [
                ("Transformer (SDPA)", _build_tf, True),
                ("GRN-v3 (Eager)", _build_v3_eager, False),
                ("GRN-v3 (Triton TF32)", _build_v3_triton_tf32, False),
                ("GRN-v3 (Triton BF16)", _build_v3_triton_bf16, False),
            ]
            bench_report: dict[str, Any] = {
                "gpu": torch.cuda.get_device_name(device),
                "torch": torch.__version__,
                "triton": triton.__version__,
                "train": {},
                "decode_b1": {},
                "decode_batched": {},
            }

            for label, builder, _ in configs:
                cells = []
                row_rec: dict[str, Any] = {}
                for L in seq_lens:
                    try:
                        tok_s, vram, bs_used, tpi = _bench_train_cell(builder, L, vocab, device)
                        cells.append(f"{tok_s/1e3:5.1f}k ({vram:5.0f}M)")
                        row_rec[str(L)] = {"oom": False, "tok_s": round(tok_s, 1), "vram_mb": round(vram, 1), "bs": bs_used, "tokens_per_iter": tpi}
                    except torch.cuda.OutOfMemoryError:
                        cells.append("OOM")
                        row_rec[str(L)] = {"oom": True}
                    except FloatingPointError as exc:
                        cells.append("NUM_ERR")
                        row_rec[str(L)] = {"oom": False, "error": str(exc)}
                        unexpected_errors.append(f"train {label} L={L}: FloatingPointError: {exc}")
                    except Exception as exc:
                        cells.append(f"ERR({type(exc).__name__})")
                        row_rec[str(L)] = {"oom": False, "error": f"{type(exc).__name__}: {exc}"}
                        unexpected_errors.append(f"train {label} L={L}: {type(exc).__name__}: {exc}")
                    gc.collect()
                    torch.cuda.empty_cache()
                bench_report["train"][label] = row_rec
                print(f"{label:22s} | " + " | ".join(f"{c:19s}" for c in cells), flush=True)

            ctx_lens = (1024, 8192, 32768)
            decode_configs = [
                ("Transformer (SDPA)", _build_tf, True),
                ("GRN-v3 (Eager)", _build_v3_eager, False),
                ("GRN-v3 (Triton)", _build_v3_triton_bf16, False),
            ]
            print("\n=== Single-Token Autoregressive Decode (B=1, BF16 autocast, 100 steps starting at exact prefill t) ===", flush=True)
            print(f"{'Model':22s} | " + " | ".join(f"{'t=' + str(t) + ' (ms/tok, state)':24s}" for t in ctx_lens), flush=True)
            print("-" * (25 + 27 * len(ctx_lens)), flush=True)
            for label, builder, is_tf in decode_configs:
                cells = []
                row_rec = {}
                for ctx_len in ctx_lens:
                    try:
                        ms, st_mb, pre_ms = _bench_decode_cell(builder, is_tf, ctx_len, vocab, device, batch_size=1)
                        cells.append(f"{ms:5.2f} ms ({st_mb:6.1f} MB)")
                        row_rec[str(ctx_len)] = {"oom": False, "ms_per_tok": round(ms, 3), "tok_s": round(1000.0 / ms, 1), "state_mb": round(st_mb, 2), "prefill_ms": round(pre_ms, 1)}
                    except torch.cuda.OutOfMemoryError:
                        cells.append("OOM")
                        row_rec[str(ctx_len)] = {"oom": True}
                    except FloatingPointError as exc:
                        cells.append("NUM_ERR")
                        unexpected_errors.append(f"decode {label} t={ctx_len}: FloatingPointError: {exc}")
                    except Exception as exc:
                        cells.append(f"ERR({type(exc).__name__})")
                        unexpected_errors.append(f"decode {label} t={ctx_len}: {type(exc).__name__}: {exc}")
                    gc.collect()
                    torch.cuda.empty_cache()
                bench_report["decode_b1"][label] = row_rec
                print(f"{label:22s} | " + " | ".join(f"{c:24s}" for c in cells), flush=True)

            batch_cases = ((16, 8192), (16, 32768), (64, 8192), (64, 32768))
            print("\n=== Batched Autoregressive Decode (B=16/64, BF16 autocast, aggregate tok/s & state/KV MB) ===", flush=True)
            print(f"{'Model':22s} | " + " | ".join(f"{f'B={b} t={t}':24s}" for b, t in batch_cases), flush=True)
            print("-" * (25 + 27 * len(batch_cases)), flush=True)
            for label, builder, is_tf in (("Transformer (SDPA)", _build_tf, True), ("GRN-v3 (Triton)", _build_v3_triton_bf16, False)):
                cells = []
                row_rec = {}
                for b_sz, ctx_len in batch_cases:
                    ckey = f"B{b_sz}_t{ctx_len}"
                    try:
                        ms_step, st_mb, _ = _bench_decode_cell(builder, is_tf, ctx_len, vocab, device, batch_size=b_sz)
                        agg_tps = b_sz * 1000.0 / ms_step
                        cells.append(f"{agg_tps:6.0f} t/s ({st_mb:6.0f} MB)")
                        row_rec[ckey] = {"oom": False, "ms_per_step": round(ms_step, 3), "agg_tok_s": round(agg_tps, 1), "state_mb": round(st_mb, 2)}
                    except torch.cuda.OutOfMemoryError:
                        cells.append("OOM")
                        row_rec[ckey] = {"oom": True}
                    except FloatingPointError as exc:
                        cells.append("NUM_ERR")
                        unexpected_errors.append(f"batch_decode {label} {ckey}: FloatingPointError: {exc}")
                    except Exception as exc:
                        cells.append(f"ERR({type(exc).__name__})")
                        unexpected_errors.append(f"batch_decode {label} {ckey}: {type(exc).__name__}: {exc}")
                    gc.collect()
                    torch.cuda.empty_cache()
                bench_report["decode_batched"][label] = row_rec
                print(f"{label:22s} | " + " | ".join(f"{c:24s}" for c in cells), flush=True)

            import json
            from pathlib import Path

            out_json = Path("results") / "suite2_triton.json"
            out_json.parent.mkdir(parents=True, exist_ok=True)
            tmp_json = out_json.with_suffix(".json.tmp")
            tmp_json.write_text(json.dumps(bench_report, indent=2, allow_nan=False), encoding="utf-8")
            tmp_json.replace(out_json)
            print(f"\n[Saved Suite 2 Triton benchmark -> {out_json}]", flush=True)

            if unexpected_errors:
                print("\n[BENCHMARK ERRORS]", flush=True)
                for msg in unexpected_errors:
                    print(f"  - {msg}", flush=True)
                sys.exit(1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cu


def main() -> None:
    parser = argparse.ArgumentParser(description="Fused Triton GRN Chunkwise WY & Decode Kernel")
    parser.add_argument("--verify", action="store_true", help="Run full CUDA forward/backward/step parity verification")
    parser.add_argument("--bench", action="store_true", help="Run Suite 2 training & prefilled decode benchmark vs Transformer (SDPA)")
    parser.add_argument("--gpu", type=str, default="gpu1", choices=("gpu1", "gpu0", "any"), help="Expected isolated single-GPU worker (default: gpu1)")
    args = parser.parse_args()
    if not (args.verify or args.bench):
        parser.error("Specify --verify and/or --bench.")

    if args.gpu in ("gpu1", "gpu0"):
        from run_suite import setup_and_verify_gpu

        device = setup_and_verify_gpu(args.gpu)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Triton verification/benchmarking.")
        vis = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
        if len(vis) != 1:
            raise RuntimeError(
                f"Single-device isolation required for --gpu any: set CUDA_VISIBLE_DEVICES to exactly one GPU (got {vis!r})."
            )
        device = torch.device("cuda:0")

    if args.verify:
        verify_triton_grn(device)
    if args.bench:
        bench_vs_sdpa(device)


if __name__ == "__main__":
    main()

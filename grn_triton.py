"""Gated RelayNet (GRN) — Standalone Optimized Triton Implementation.

High-occupancy V-tiled (`BV=16`) WY chunkwise forward and cancellation-free backward
kernels registered via `torch.library.custom_op` (zero graph breaks under `torch.compile`),
plus a fused O(1) single-token recurrent decode kernel (`triton_grn_step`).

Key engineering features:
  1. V-tiled inter-chunk state scan (`grid=(B*H, E // 16)`): 4x higher SM occupancy at
     small batch sizes and zero register spilling while keeping recurrent state `H_v` in FP32.
  2. Cancellation-free reverse-mode backward moving `dP`, `dKw_s`, and `dG_s` out of the
     serial inter-chunk scan into a fully parallel `(B*H*M,)` kernel.
  3. Optional BF16 saved activations (`save_bf16=True`) cutting activation VRAM ~2x at
     long sequences (up to 64K tokens on a single 16 GB GPU) while preserving FP32 state scans.
  4. Drop-in `GatedRelayNetTriton(GatedRelayNet)` subclass with identical `state_dict` keys
     and automatic PyTorch fallback on CPU or non-standard `(chunk_size, head_dim)` shapes.

Standalone: depends only on Python stdlib, PyTorch, Triton (optional on CPU), and `grn.py`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from grn import GRNConfig, GRNState, GatedRelayNet, _pack_state_tensor

__all__ = [
    "TRITON_AVAILABLE",
    "triton_grn_chunkwise",
    "triton_grn_step",
    "GatedRelayNetTriton",
]

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False


# =============================================================================
# Triton Kernels (64-bit offsets, V-tiled serial scans, fused O(1) decode)
# =============================================================================

if TRITON_AVAILABLE:

    @triton.jit
    def _v2_inv_tril16(A_blk):
        offs = tl.arange(0, 16)
        rows = offs[:, None]
        cols = offs[None, :]
        M = tl.where(rows == cols, 1.0, 0.0).to(tl.float32)
        for r in tl.static_range(1, 16):
            a_r = tl.sum(tl.where(rows == r, A_blk, 0.0), axis=0)
            m_r = -tl.sum(a_r[:, None] * M, axis=0)
            row_val = m_r + tl.where(offs == r, 1.0, 0.0)
            M = tl.where(rows == r, row_val[None, :], M)
        return M

    @triton.jit
    def _v2_dot(a, b, DOT_PREC: tl.constexpr):
        if DOT_PREC == "bf16":
            return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        else:
            return tl.dot(a, b, input_precision=DOT_PREC)

    @triton.jit
    def _v2_wy_prep_fwd_kernel(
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
        """Stage 1 (parallel BH*M): exact 16x16 block forward substitution for U, P, G."""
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
        A00 = tl.where(strict_lower_16, b0[:, None] * dm00 * _v2_dot(k0, tl.trans(k0), DOT_PREC), 0.0)
        M00 = _v2_inv_tril16(A00)
        U0 = _v2_dot(M00, v0, DOT_PREC)
        P0 = _v2_dot(M00, yp0, DOT_PREC)
        tl.store(U_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, U0)
        tl.store(P_ptr + base_k + o0[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, P0)

        o1 = 16 + offs16
        k1 = tl.load(Kw_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        v1 = tl.load(Vw_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        a1 = tl.load(A_ptr + base_s + o1 * stride_s_c).to(tl.float32)
        b1 = tl.load(B_ptr + base_s + o1 * stride_s_c).to(tl.float32)
        g1 = g0_end + tl.cumsum(tl.log(a1), axis=0)
        tl.store(G_ptr + base_s + o1 * stride_s_c, g1)
        g1_end = tl.sum(tl.where(is_last16, g1, 0.0), axis=0)
        yp1 = (b1 * tl.exp(g1))[:, None] * k1

        A10 = b1[:, None] * tl.exp(tl.minimum(g1[:, None] - g0[None, :], 0.0)) * _v2_dot(k1, tl.trans(k0), DOT_PREC)
        A11 = tl.where(
            strict_lower_16,
            b1[:, None] * tl.exp(tl.minimum(g1[:, None] - g1[None, :], 0.0)) * _v2_dot(k1, tl.trans(k1), DOT_PREC),
            0.0,
        )
        M11 = _v2_inv_tril16(A11)
        U1 = _v2_dot(M11, v1 - _v2_dot(A10, U0, DOT_PREC), DOT_PREC)
        P1 = _v2_dot(M11, yp1 - _v2_dot(A10, P0, DOT_PREC), DOT_PREC)
        tl.store(U_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, U1)
        tl.store(P_ptr + base_k + o1[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, P1)

        if C == 64:
            o2 = 32 + offs16
            k2 = tl.load(Kw_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            v2 = tl.load(Vw_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            a2 = tl.load(A_ptr + base_s + o2 * stride_s_c).to(tl.float32)
            b2 = tl.load(B_ptr + base_s + o2 * stride_s_c).to(tl.float32)
            g2 = g1_end + tl.cumsum(tl.log(a2), axis=0)
            tl.store(G_ptr + base_s + o2 * stride_s_c, g2)
            g2_end = tl.sum(tl.where(is_last16, g2, 0.0), axis=0)
            yp2 = (b2 * tl.exp(g2))[:, None] * k2

            A20 = b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g0[None, :], 0.0)) * _v2_dot(k2, tl.trans(k0), DOT_PREC)
            A21 = b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g1[None, :], 0.0)) * _v2_dot(k2, tl.trans(k1), DOT_PREC)
            A22 = tl.where(
                strict_lower_16,
                b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g2[None, :], 0.0)) * _v2_dot(k2, tl.trans(k2), DOT_PREC),
                0.0,
            )
            M22 = _v2_inv_tril16(A22)
            U2 = _v2_dot(M22, v2 - _v2_dot(A20, U0, DOT_PREC) - _v2_dot(A21, U1, DOT_PREC), DOT_PREC)
            P2 = _v2_dot(M22, yp2 - _v2_dot(A20, P0, DOT_PREC) - _v2_dot(A21, P1, DOT_PREC), DOT_PREC)
            tl.store(U_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, U2)
            tl.store(P_ptr + base_k + o2[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, P2)

            o3 = 48 + offs16
            k3 = tl.load(Kw_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            v3 = tl.load(Vw_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
            a3 = tl.load(A_ptr + base_s + o3 * stride_s_c).to(tl.float32)
            b3 = tl.load(B_ptr + base_s + o3 * stride_s_c).to(tl.float32)
            g3 = g2_end + tl.cumsum(tl.log(a3), axis=0)
            tl.store(G_ptr + base_s + o3 * stride_s_c, g3)
            yp3 = (b3 * tl.exp(g3))[:, None] * k3

            A30 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g0[None, :], 0.0)) * _v2_dot(k3, tl.trans(k0), DOT_PREC)
            A31 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g1[None, :], 0.0)) * _v2_dot(k3, tl.trans(k1), DOT_PREC)
            A32 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g2[None, :], 0.0)) * _v2_dot(k3, tl.trans(k2), DOT_PREC)
            A33 = tl.where(
                strict_lower_16,
                b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g3[None, :], 0.0)) * _v2_dot(k3, tl.trans(k3), DOT_PREC),
                0.0,
            )
            M33 = _v2_inv_tril16(A33)
            U3 = _v2_dot(
                M33,
                v3 - _v2_dot(A30, U0, DOT_PREC) - _v2_dot(A31, U1, DOT_PREC) - _v2_dot(A32, U2, DOT_PREC),
                DOT_PREC,
            )
            P3 = _v2_dot(
                M33,
                yp3 - _v2_dot(A30, P0, DOT_PREC) - _v2_dot(A31, P1, DOT_PREC) - _v2_dot(A32, P2, DOT_PREC),
                DOT_PREC,
            )
            tl.store(U_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, U3)
            tl.store(P_ptr + base_k + o3[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, P3)

    @triton.jit
    def _v2_inter_chunk_fwd_vtiled_kernel(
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
        BV: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        """Stage 2 (V-tiled grid (BH, E // BV)): high occupancy FP32 inter-chunk state scan."""
        bh = tl.program_id(0).to(tl.int64)
        v_bid = tl.program_id(1).to(tl.int64)
        offs_k = tl.arange(0, E).to(tl.int64)
        offs_v = v_bid * BV + tl.arange(0, BV).to(tl.int64)
        offs_c = tl.arange(0, C).to(tl.int64)

        H_v = tl.load(
            S0_ptr + bh * stride_s0_bh + offs_v[None, :] * stride_s0_v + offs_k[:, None] * stride_s0_k
        ).to(tl.float32)

        for m in range(0, M):
            m64 = tl.full((), m, tl.int64)
            base_k = bh * stride_k_bh + m64 * stride_k_m
            base_g = bh * stride_g_bh + m64 * stride_g_m
            base_h = bh * stride_hh_bh + m64 * stride_hh_m

            tl.store(H_hist_ptr + base_h + offs_k[:, None] * stride_hh_k + offs_v[None, :] * stride_hh_v, H_v)

            U_v = tl.load(U_ptr + base_k + offs_c[:, None] * stride_k_c + offs_v[None, :] * stride_k_e).to(tl.float32)
            P_m = tl.load(P_ptr + base_k + offs_c[:, None] * stride_k_c + offs_k[None, :] * stride_k_e).to(tl.float32)
            W_v = U_v - _v2_dot(P_m, H_v, DOT_PREC)
            tl.store(W_ptr + base_k + offs_c[:, None] * stride_k_c + offs_v[None, :] * stride_k_e, W_v)

            g_m = tl.load(G_ptr + base_g + offs_c * stride_g_c).to(tl.float32)
            g_last = tl.load(G_ptr + base_g + (C - 1) * stride_g_c).to(tl.float32)
            g_end = tl.exp(g_last)
            d_end = tl.exp(tl.minimum(g_last - g_m, 0.0))

            Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_k[None, :] * stride_k_e).to(tl.float32)
            Kw_dec = Kw_m * d_end[:, None]
            H_v = g_end * H_v + _v2_dot(tl.trans(Kw_dec), W_v, DOT_PREC)

        tl.store(
            S_out_ptr + bh * stride_s0_bh + offs_v[None, :] * stride_s0_v + offs_k[:, None] * stride_s0_k,
            H_v,
        )

    @triton.jit
    def _v2_chunk_output_fwd_kernel(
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
        """Stage 3 (parallel BH*M): O_m = exp(G_m)*(R_m @ H_m) + tril(Dm * (R_m @ Kw_m^T)) @ W_m."""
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
        H_m = tl.load(H_hist_ptr + base_h + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v).to(tl.float32)
        g_m = tl.load(G_ptr + base_g + offs_c * stride_g_c).to(tl.float32)
        inter = tl.exp(g_m)[:, None] * _v2_dot(R_m, H_m, DOT_PREC)

        Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        W_m = tl.load(W_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dm = tl.exp(tl.minimum(g_m[:, None] - g_m[None, :], 0.0))
        causal_mask = offs_c_i32[:, None] >= offs_c_i32[None, :]
        scores = tl.where(causal_mask, dm * _v2_dot(R_m, tl.trans(Kw_m), DOT_PREC), 0.0)
        out_m = inter + _v2_dot(scores, W_m, DOT_PREC)

        tl.store(O_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, out_m)

    @triton.jit
    def _v2_bwd_chunk_o_kernel(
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
        """Backward Stage 1 (parallel BH*M): cancellation-free output grads."""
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
        H_m = tl.load(H_hist_ptr + base_h + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v).to(tl.float32)
        g_m = tl.load(G_ptr + base_g + offs_c * stride_g_c).to(tl.float32)

        gexp = tl.exp(g_m)
        inter = gexp[:, None] * _v2_dot(R_m, H_m, DOT_PREC)
        dG_inter = tl.sum(dO_m * inter, axis=1)

        dO_g = dO_m * gexp[:, None]
        dH_o = _v2_dot(tl.trans(R_m), dO_g, DOT_PREC)
        tl.store(dH_o_ptr + base_h + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v, dH_o)

        Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        W_m = tl.load(W_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)

        dm = tl.exp(tl.minimum(g_m[:, None] - g_m[None, :], 0.0))
        causal_mask = offs_c_i32[:, None] >= offs_c_i32[None, :]
        strict_lower = offs_c_i32[:, None] > offs_c_i32[None, :]
        M_mat = tl.where(causal_mask, dm * _v2_dot(R_m, tl.trans(Kw_m), DOT_PREC), 0.0)

        dW_o = _v2_dot(tl.trans(M_mat), dO_m, DOT_PREC)
        tl.store(dW_o_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dW_o)

        dM_mat = tl.where(causal_mask, _v2_dot(dO_m, tl.trans(W_m), DOT_PREC), 0.0)
        dM_dm = dM_mat * dm

        dR_m = _v2_dot(dO_g, tl.trans(H_m), DOT_PREC) + _v2_dot(dM_dm, Kw_m, DOT_PREC)
        tl.store(dR_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dR_m)

        dKw_o = _v2_dot(tl.trans(dM_dm), R_m, DOT_PREC)
        tl.store(dKw_o_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dKw_o)

        dM_M_strict = tl.where(strict_lower, dM_mat * M_mat, 0.0)
        dM_M_rev = tl.cumsum(dM_M_strict, axis=0, reverse=True)
        dlogA_o = tl.cumsum(dG_inter, axis=0, reverse=True) + tl.sum(tl.where(strict_lower, dM_M_rev, 0.0), axis=1)
        tl.store(dG_o_ptr + base_g + offs_c * stride_g_c, dlogA_o)

    @triton.jit
    def _v2_bwd_inter_chunk_vtiled_kernel(
        dS_out_ptr,
        dH_o_ptr,
        dW_o_ptr,
        Kw_ptr,
        P_ptr,
        G_ptr,
        dH_hist_ptr,
        dU_ptr,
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
        C: tl.constexpr,
        E: tl.constexpr,
        BV: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        """Backward Stage 2 (V-tiled grid (BH, E // BV)): minimal serial scan for dH_hist, dU, dS0."""
        bh = tl.program_id(0).to(tl.int64)
        v_bid = tl.program_id(1).to(tl.int64)
        offs_k = tl.arange(0, E).to(tl.int64)
        offs_v = v_bid * BV + tl.arange(0, BV).to(tl.int64)
        offs_c = tl.arange(0, C).to(tl.int64)

        dH_v = tl.load(
            dS_out_ptr + bh * stride_s0_bh + offs_v[None, :] * stride_s0_v + offs_k[:, None] * stride_s0_k
        ).to(tl.float32)

        for idx in range(0, M):
            m = M - 1 - idx
            m64 = tl.full((), m, tl.int64)
            base_k = bh * stride_k_bh + m64 * stride_k_m
            base_g = bh * stride_g_bh + m64 * stride_g_m
            base_h = bh * stride_hh_bh + m64 * stride_hh_m

            tl.store(dH_hist_ptr + base_h + offs_k[:, None] * stride_hh_k + offs_v[None, :] * stride_hh_v, dH_v)

            g_m = tl.load(G_ptr + base_g + offs_c * stride_g_c).to(tl.float32)
            g_last = tl.load(G_ptr + base_g + (C - 1) * stride_g_c).to(tl.float32)
            g_end = tl.exp(g_last)
            d_end = tl.exp(tl.minimum(g_last - g_m, 0.0))

            Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_k[None, :] * stride_k_e).to(tl.float32)
            dW_o_v = tl.load(dW_o_ptr + base_k + offs_c[:, None] * stride_k_c + offs_v[None, :] * stride_k_e).to(tl.float32)
            dW_v = dW_o_v + _v2_dot(Kw_m * d_end[:, None], dH_v, DOT_PREC)
            tl.store(dU_ptr + base_k + offs_c[:, None] * stride_k_c + offs_v[None, :] * stride_k_e, dW_v)

            P_m = tl.load(P_ptr + base_k + offs_c[:, None] * stride_k_c + offs_k[None, :] * stride_k_e).to(tl.float32)
            dH_o_v = tl.load(dH_o_ptr + base_h + offs_k[:, None] * stride_hh_k + offs_v[None, :] * stride_hh_v).to(tl.float32)
            dH_v = dH_o_v + g_end * dH_v - _v2_dot(tl.trans(P_m), dW_v, DOT_PREC)

        tl.store(
            dS0_ptr + bh * stride_s0_bh + offs_v[None, :] * stride_s0_v + offs_k[:, None] * stride_s0_k,
            dH_v,
        )

    @triton.jit
    def _v2_bwd_dp_dkw_dg_kernel(
        H_hist_ptr,
        dH_hist_ptr,
        dU_ptr,
        W_ptr,
        Kw_ptr,
        G_ptr,
        dP_ptr,
        dKw_s_ptr,
        dG_s_ptr,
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
        """Backward Stage 2b (parallel BH*M): dP, dKw_s, and cancellation-free dG_s off the serial path."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        bh = pid // M64
        m = pid % M64

        offs_c_i32 = tl.arange(0, C)
        offs_c = offs_c_i32.to(tl.int64)
        offs_e = tl.arange(0, E).to(tl.int64)
        strict_lower = offs_c_i32[:, None] > offs_c_i32[None, :]

        base_k = bh * stride_k_bh + m * stride_k_m
        base_g = bh * stride_g_bh + m * stride_g_m
        base_h = bh * stride_hh_bh + m * stride_hh_m

        H_m = tl.load(H_hist_ptr + base_h + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v).to(tl.float32)
        dW_m = tl.load(dU_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dP_m = -_v2_dot(dW_m, tl.trans(H_m), DOT_PREC)
        tl.store(dP_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dP_m)

        dH_m = tl.load(dH_hist_ptr + base_h + offs_e[:, None] * stride_hh_k + offs_e[None, :] * stride_hh_v).to(tl.float32)
        W_m = tl.load(W_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        g_m = tl.load(G_ptr + base_g + offs_c * stride_g_c).to(tl.float32)
        g_last = tl.load(G_ptr + base_g + (C - 1) * stride_g_c).to(tl.float32)
        g_end = tl.exp(g_last)
        d_end = tl.exp(tl.minimum(g_last - g_m, 0.0))

        dKw_dec = _v2_dot(W_m, tl.trans(dH_m), DOT_PREC)
        tl.store(dKw_s_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dKw_dec * d_end[:, None])

        valid_c = tl.where(m == (M - 1), LAST_VALID_C, C)
        w_j = tl.where(offs_c_i32 < (valid_c - 1), tl.sum(dKw_dec * Kw_m, axis=1) * d_end, 0.0)
        dlogA_dend = tl.sum(tl.where(strict_lower, w_j[None, :], 0.0), axis=1)
        dg_end = tl.sum(dH_m * H_m) * g_end
        dlogA_s = tl.where(offs_c_i32 < valid_c, dlogA_dend + dg_end, 0.0)
        tl.store(dG_s_ptr + base_g + offs_c * stride_g_c, dlogA_s)

    @triton.jit
    def _v2_bwd_wy_solve_t_kernel(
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
        """Backward Stage 3a (parallel BH*M): exact block backward substitution L_m^T [dYU, dYP] = [dU, dP]."""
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

        A00 = tl.where(
            strict_lower_16,
            b0[:, None] * tl.exp(tl.minimum(g0[:, None] - g0[None, :], 0.0)) * _v2_dot(k0, tl.trans(k0), DOT_PREC),
            0.0,
        )
        A10 = b1[:, None] * tl.exp(tl.minimum(g1[:, None] - g0[None, :], 0.0)) * _v2_dot(k1, tl.trans(k0), DOT_PREC)
        A11 = tl.where(
            strict_lower_16,
            b1[:, None] * tl.exp(tl.minimum(g1[:, None] - g1[None, :], 0.0)) * _v2_dot(k1, tl.trans(k1), DOT_PREC),
            0.0,
        )
        M00_T = tl.trans(_v2_inv_tril16(A00))
        M11_T = tl.trans(_v2_inv_tril16(A11))

        if C == 32:
            dYU1 = _v2_dot(M11_T, dU1, DOT_PREC)
            dYP1 = _v2_dot(M11_T, dP1, DOT_PREC)
            dYU0 = _v2_dot(M00_T, dU0 - _v2_dot(tl.trans(A10), dYU1, DOT_PREC), DOT_PREC)
            dYP0 = _v2_dot(M00_T, dP0 - _v2_dot(tl.trans(A10), dYP1, DOT_PREC), DOT_PREC)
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

            A20 = b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g0[None, :], 0.0)) * _v2_dot(k2, tl.trans(k0), DOT_PREC)
            A21 = b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g1[None, :], 0.0)) * _v2_dot(k2, tl.trans(k1), DOT_PREC)
            A22 = tl.where(
                strict_lower_16,
                b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g2[None, :], 0.0)) * _v2_dot(k2, tl.trans(k2), DOT_PREC),
                0.0,
            )
            A30 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g0[None, :], 0.0)) * _v2_dot(k3, tl.trans(k0), DOT_PREC)
            A31 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g1[None, :], 0.0)) * _v2_dot(k3, tl.trans(k1), DOT_PREC)
            A32 = b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g2[None, :], 0.0)) * _v2_dot(k3, tl.trans(k2), DOT_PREC)
            A33 = tl.where(
                strict_lower_16,
                b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g3[None, :], 0.0)) * _v2_dot(k3, tl.trans(k3), DOT_PREC),
                0.0,
            )

            M22_T = tl.trans(_v2_inv_tril16(A22))
            M33_T = tl.trans(_v2_inv_tril16(A33))

            dYU3 = _v2_dot(M33_T, dU3, DOT_PREC)
            dYP3 = _v2_dot(M33_T, dP3, DOT_PREC)
            dYU2 = _v2_dot(M22_T, dU2 - _v2_dot(tl.trans(A32), dYU3, DOT_PREC), DOT_PREC)
            dYP2 = _v2_dot(M22_T, dP2 - _v2_dot(tl.trans(A32), dYP3, DOT_PREC), DOT_PREC)
            dYU1 = _v2_dot(M11_T, dU1 - _v2_dot(tl.trans(A21), dYU2, DOT_PREC) - _v2_dot(tl.trans(A31), dYU3, DOT_PREC), DOT_PREC)
            dYP1 = _v2_dot(M11_T, dP1 - _v2_dot(tl.trans(A21), dYP2, DOT_PREC) - _v2_dot(tl.trans(A31), dYP3, DOT_PREC), DOT_PREC)
            dYU0 = _v2_dot(
                M00_T,
                dU0 - _v2_dot(tl.trans(A10), dYU1, DOT_PREC) - _v2_dot(tl.trans(A20), dYU2, DOT_PREC) - _v2_dot(tl.trans(A30), dYU3, DOT_PREC),
                DOT_PREC,
            )
            dYP0 = _v2_dot(
                M00_T,
                dP0 - _v2_dot(tl.trans(A10), dYP1, DOT_PREC) - _v2_dot(tl.trans(A20), dYP2, DOT_PREC) - _v2_dot(tl.trans(A30), dYP3, DOT_PREC),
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
    def _v2_bwd_wy_finalize_kernel(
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
        """Backward Stage 3b (parallel BH*M): cancellation-free dKw, dB, dA."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = tl.full((), M, tl.int64)
        bh = pid // M64
        m = pid % M64

        offs_c_i32 = tl.arange(0, C)
        offs_c = offs_c_i32.to(tl.int64)
        offs_e = tl.arange(0, E).to(tl.int64)
        strict_lower = offs_c_i32[:, None] > offs_c_i32[None, :]

        base_k = bh * stride_k_bh + m * stride_k_m
        base_s = bh * stride_s_bh + m * stride_s_m

        Kw_m = tl.load(Kw_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        U_m = tl.load(U_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        P_m = tl.load(P_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dYU_m = tl.load(dYU_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dYP_m = tl.load(dYP_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        b_m = tl.load(B_ptr + base_s + offs_c * stride_s_c).to(tl.float32)
        a_m = tl.load(A_ptr + base_s + offs_c * stride_s_c).to(tl.float32)
        g_m = tl.load(G_ptr + base_s + offs_c * stride_s_c).to(tl.float32)

        dL_m = tl.where(
            strict_lower,
            -(_v2_dot(dYU_m, tl.trans(U_m), DOT_PREC) + _v2_dot(dYP_m, tl.trans(P_m), DOT_PREC)),
            0.0,
        )
        dm = tl.exp(tl.minimum(g_m[:, None] - g_m[None, :], 0.0))
        KwKw = _v2_dot(Kw_m, tl.trans(Kw_m), DOT_PREC)

        dS_L = dL_m * b_m[:, None] * dm
        dKw_L = _v2_dot(dS_L, Kw_m, DOT_PREC) + _v2_dot(tl.trans(dS_L), Kw_m, DOT_PREC)
        gexp = tl.exp(g_m)
        dKw_yp = dYP_m * (b_m * gexp)[:, None]

        dKw_o = tl.load(dKw_o_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        dKw_s = tl.load(dKw_s_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e).to(tl.float32)
        tl.store(dKw_out_ptr + base_k + offs_c[:, None] * stride_k_c + offs_e[None, :] * stride_k_e, dKw_o + dKw_s + dKw_L + dKw_yp)

        dB_L = tl.sum(dL_m * dm * KwKw, axis=1)
        dB_yp = gexp * tl.sum(dYP_m * Kw_m, axis=1)
        tl.store(dB_out_ptr + base_s + offs_c * stride_s_c, dB_L + dB_yp)

        dG_yp = b_m * gexp * tl.sum(dYP_m * Kw_m, axis=1)
        dL_A_strict = tl.where(strict_lower, dL_m * b_m[:, None] * dm * KwKw, 0.0)
        dL_A_rev = tl.cumsum(dL_A_strict, axis=0, reverse=True)
        dlogA_L = tl.sum(tl.where(strict_lower, dL_A_rev, 0.0), axis=1)
        dlogA_o = tl.load(dG_o_ptr + base_s + offs_c * stride_s_c).to(tl.float32)
        dlogA_s = tl.load(dG_s_ptr + base_s + offs_c * stride_s_c).to(tl.float32)
        dlogA_tot = dlogA_o + dlogA_s + dlogA_L + tl.cumsum(dG_yp, axis=0, reverse=True)
        tl.store(dA_out_ptr + base_s + offs_c * stride_s_c, dlogA_tot / a_m)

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
# torch.library.custom_op Registration (torch.compile Compatible)
# =============================================================================

@torch.library.custom_op("grn_final::chunkwise_fwd", mutates_args=())
def _chunkwise_fwd_op(
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
    chunk_size: int,
    dot_precision: str,
    save_bf16: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, H, N, E = k_write.shape
    device = k_write.device
    C = chunk_size
    pad = (-N) % C
    T = N + pad
    M = T // C
    BH = B * H
    BV = 16
    act_dtype = torch.bfloat16 if save_bf16 else torch.float32

    with torch.cuda.device(device):
        Kw = (F.pad(k_write.to(act_dtype), (0, 0, 0, pad)) if pad > 0 else k_write.to(act_dtype)).contiguous().view(BH, M, C, E)
        R = (F.pad(read_vec.to(act_dtype), (0, 0, 0, pad)) if pad > 0 else read_vec.to(act_dtype)).contiguous().view(BH, M, C, E)
        Vw = (F.pad(v_write.to(act_dtype), (0, 0, 0, pad)) if pad > 0 else v_write.to(act_dtype)).contiguous().view(BH, M, C, E)
        B_c = (F.pad(beta.float(), (0, pad)) if pad > 0 else beta.float()).contiguous().view(BH, M, C)
        A_c = (F.pad(alpha.float(), (0, pad), value=1.0) if pad > 0 else alpha.float()).contiguous().view(BH, M, C)
        S0_c = S0.float().contiguous().view(BH, E, E)

        U = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        P = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        G = torch.empty((BH, M, C), dtype=torch.float32, device=device)
        H_hist = torch.empty((BH, M, E, E), dtype=act_dtype, device=device)
        W = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        S_out = torch.empty_like(S0_c)
        O = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)

        st_par = 1 if (C * E >= 4096 and not save_bf16) else 2
        _v2_wy_prep_fwd_kernel[(BH * M,)](
            Kw, Vw, B_c, A_c, U, P, G,
            Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
            A_c.stride(0), A_c.stride(1), A_c.stride(2),
            M=M, C=C, E=E, DOT_PREC=dot_precision,
            num_warps=4, num_stages=st_par,
        )
        _v2_inter_chunk_fwd_vtiled_kernel[(BH, E // BV)](
            S0_c, Kw, U, P, G, H_hist, W, S_out,
            S0_c.stride(0), S0_c.stride(1), S0_c.stride(2),
            Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
            G.stride(0), G.stride(1), G.stride(2),
            H_hist.stride(0), H_hist.stride(1), H_hist.stride(2), H_hist.stride(3),
            M=M, C=C, E=E, BV=BV, DOT_PREC=dot_precision,
            num_warps=4, num_stages=2,
        )
        _v2_chunk_output_fwd_kernel[(BH * M,)](
            R, Kw, W, H_hist, G, O,
            Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
            G.stride(0), G.stride(1), G.stride(2),
            H_hist.stride(0), H_hist.stride(1), H_hist.stride(2), H_hist.stride(3),
            M=M, C=C, E=E, DOT_PREC=dot_precision,
            num_warps=4, num_stages=st_par,
        )

    O_ret = O.view(B, H, T, E)[:, :, :N, :].contiguous() if pad > 0 else O.view(B, H, N, E)
    return O_ret, S_out.view(B, H, E, E), G, U, P, W, H_hist


@_chunkwise_fwd_op.register_fake
def _chunkwise_fwd_fake(
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
    chunk_size: int,
    dot_precision: str,
    save_bf16: bool,
):
    B, H, N, E = k_write.shape
    C = chunk_size
    pad = (-N) % C
    M = (N + pad) // C
    BH = B * H
    act_dtype = torch.bfloat16 if save_bf16 else torch.float32
    return (
        torch.empty((B, H, N, E), dtype=act_dtype, device=k_write.device),
        torch.empty((B, H, E, E), dtype=torch.float32, device=k_write.device),
        torch.empty((BH, M, C), dtype=torch.float32, device=k_write.device),
        torch.empty((BH, M, C, E), dtype=act_dtype, device=k_write.device),
        torch.empty((BH, M, C, E), dtype=act_dtype, device=k_write.device),
        torch.empty((BH, M, C, E), dtype=act_dtype, device=k_write.device),
        torch.empty((BH, M, E, E), dtype=act_dtype, device=k_write.device),
    )


@torch.library.custom_op("grn_final::chunkwise_bwd", mutates_args=())
def _chunkwise_bwd_op(
    dO: Tensor,
    dS_out: Tensor,
    k_write: Tensor,
    read_vec: Tensor,
    beta: Tensor,
    alpha: Tensor,
    G: Tensor,
    U: Tensor,
    P: Tensor,
    W: Tensor,
    H_hist: Tensor,
    chunk_size: int,
    dot_precision: str,
    save_bf16: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, H, N, E = k_write.shape
    C = chunk_size
    pad = (-N) % C
    T = N + pad
    M = T // C
    BH = B * H
    device = k_write.device
    BV = 16
    act_dtype = torch.bfloat16 if save_bf16 else torch.float32
    st_par = 1 if (C * E >= 4096 and not save_bf16) else 2

    with torch.cuda.device(device):
        Kw = (F.pad(k_write.to(act_dtype), (0, 0, 0, pad)) if pad > 0 else k_write.to(act_dtype)).contiguous().view(BH, M, C, E)
        R = (F.pad(read_vec.to(act_dtype), (0, 0, 0, pad)) if pad > 0 else read_vec.to(act_dtype)).contiguous().view(BH, M, C, E)
        B_c = (F.pad(beta.float(), (0, pad)) if pad > 0 else beta.float()).contiguous().view(BH, M, C)
        A_c = (F.pad(alpha.float(), (0, pad), value=1.0) if pad > 0 else alpha.float()).contiguous().view(BH, M, C)
        dO_t = dO.to(act_dtype)
        dO_c = (F.pad(dO_t, (0, 0, 0, pad)) if pad > 0 else dO_t).contiguous().view(BH, M, C, E)
        dS_out_c = dS_out.float().contiguous().view(BH, E, E)

        dH_o = torch.empty((BH, M, E, E), dtype=act_dtype, device=device)
        dW_o = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        dR = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        dKw_o = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        dG_o = torch.empty((BH, M, C), dtype=torch.float32, device=device)

        _v2_bwd_chunk_o_kernel[(BH * M,)](
            dO_c, R, Kw, W, H_hist, G,
            dH_o, dW_o, dR, dKw_o, dG_o,
            Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
            G.stride(0), G.stride(1), G.stride(2),
            H_hist.stride(0), H_hist.stride(1), H_hist.stride(2), H_hist.stride(3),
            M=M, C=C, E=E, DOT_PREC=dot_precision,
            num_warps=4, num_stages=st_par,
        )
        del dO_c, dO_t

        dH_hist = torch.empty((BH, M, E, E), dtype=act_dtype, device=device)
        dU = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        dS0 = torch.empty((BH, E, E), dtype=torch.float32, device=device)

        _v2_bwd_inter_chunk_vtiled_kernel[(BH, E // BV)](
            dS_out_c, dH_o, dW_o, Kw, P, G,
            dH_hist, dU, dS0,
            dS_out_c.stride(0), dS_out_c.stride(1), dS_out_c.stride(2),
            Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
            G.stride(0), G.stride(1), G.stride(2),
            H_hist.stride(0), H_hist.stride(1), H_hist.stride(2), H_hist.stride(3),
            M=M, C=C, E=E, BV=BV, DOT_PREC=dot_precision,
            num_warps=4, num_stages=2,
        )
        del dH_o, dW_o

        dP = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        dKw_s = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        dG_s = torch.empty((BH, M, C), dtype=torch.float32, device=device)
        last_valid_c = N - (M - 1) * C

        _v2_bwd_dp_dkw_dg_kernel[(BH * M,)](
            H_hist, dH_hist, dU, W, Kw, G,
            dP, dKw_s, dG_s,
            Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
            G.stride(0), G.stride(1), G.stride(2),
            H_hist.stride(0), H_hist.stride(1), H_hist.stride(2), H_hist.stride(3),
            M=M, LAST_VALID_C=last_valid_c, C=C, E=E, DOT_PREC=dot_precision,
            num_warps=4, num_stages=st_par,
        )
        del dH_hist

        dYU = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        dYP = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        _v2_bwd_wy_solve_t_kernel[(BH * M,)](
            Kw, B_c, G, dU, dP, dYU, dYP,
            Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
            G.stride(0), G.stride(1), G.stride(2),
            M=M, C=C, E=E, DOT_PREC=dot_precision,
            num_warps=4, num_stages=st_par,
        )
        del dU, dP

        dKw_out = torch.empty((BH, M, C, E), dtype=act_dtype, device=device)
        dB_out = torch.empty((BH, M, C), dtype=torch.float32, device=device)
        dA_out = torch.empty((BH, M, C), dtype=torch.float32, device=device)
        _v2_bwd_wy_finalize_kernel[(BH * M,)](
            Kw, B_c, A_c, G, U, P, dYU, dYP, dKw_o, dKw_s, dG_o, dG_s,
            dKw_out, dB_out, dA_out,
            Kw.stride(0), Kw.stride(1), Kw.stride(2), Kw.stride(3),
            G.stride(0), G.stride(1), G.stride(2),
            M=M, C=C, E=E, DOT_PREC=dot_precision,
            num_warps=4, num_stages=st_par,
        )
        del dYP, dKw_o, dKw_s, dG_o, dG_s

    return (
        dKw_out.view(B, H, T, E)[:, :, :N, :],
        dR.view(B, H, T, E)[:, :, :N, :],
        dYU.view(B, H, T, E)[:, :, :N, :],
        dB_out.view(B, H, T)[:, :, :N],
        dA_out.view(B, H, T)[:, :, :N],
        dS0.view(B, H, E, E),
    )


@_chunkwise_bwd_op.register_fake
def _chunkwise_bwd_fake(
    dO: Tensor,
    dS_out: Tensor,
    k_write: Tensor,
    read_vec: Tensor,
    beta: Tensor,
    alpha: Tensor,
    G: Tensor,
    U: Tensor,
    P: Tensor,
    W: Tensor,
    H_hist: Tensor,
    chunk_size: int,
    dot_precision: str,
    save_bf16: bool,
):
    B, H, N, E = k_write.shape
    act_dtype = torch.bfloat16 if save_bf16 else torch.float32
    return (
        torch.empty((B, H, N, E), dtype=act_dtype, device=k_write.device),
        torch.empty((B, H, N, E), dtype=act_dtype, device=k_write.device),
        torch.empty((B, H, N, E), dtype=act_dtype, device=k_write.device),
        torch.empty((B, H, N), dtype=torch.float32, device=k_write.device),
        torch.empty((B, H, N), dtype=torch.float32, device=k_write.device),
        torch.empty((B, H, E, E), dtype=torch.float32, device=k_write.device),
    )


def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    k_write, read_vec, _, beta, alpha, _, chunk_size, dot_precision, save_bf16 = inputs
    _, _, G, U, P, W, H_hist = output
    ctx.save_for_backward(k_write, read_vec, beta, alpha, G, U, P, W, H_hist)
    ctx.shape_meta = (chunk_size, dot_precision, save_bf16)


def _backward(ctx: Any, dO: Tensor | None, dS_out: Tensor | None, *_unused: Any):
    k_write, read_vec, beta, alpha, G, U, P, W, H_hist = ctx.saved_tensors
    chunk_size, dot_precision, save_bf16 = ctx.shape_meta
    B, H, N, E = k_write.shape
    act_dtype = torch.bfloat16 if save_bf16 else torch.float32
    dO_in = torch.zeros((B, H, N, E), dtype=act_dtype, device=k_write.device) if dO is None else dO
    dS_in = torch.zeros((B, H, E, E), dtype=torch.float32, device=k_write.device) if dS_out is None else dS_out
    dKw, dR, dVw, dB, dA, dS0 = _chunkwise_bwd_op(
        dO_in, dS_in, k_write, read_vec, beta, alpha, G, U, P, W, H_hist, chunk_size, dot_precision, save_bf16
    )
    return dKw, dR, dVw, dB, dA, dS0, None, None, None


_chunkwise_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def _pytorch_chunkwise_fallback(
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Exact pure-PyTorch FP32 WY fallback for CPU or unsupported (C, E) shapes."""
    B, H, N, E = k_write.shape
    C = chunk_size
    pad = (-N) % C
    T = N + pad
    M = T // C
    Kw = (F.pad(k_write.float(), (0, 0, 0, pad)) if pad > 0 else k_write.float()).view(B, H, M, C, E)
    R = (F.pad(read_vec.float(), (0, 0, 0, pad)) if pad > 0 else read_vec.float()).view(B, H, M, C, E)
    Vw = (F.pad(v_write.float(), (0, 0, 0, pad)) if pad > 0 else v_write.float()).view(B, H, M, C, E)
    B_c = (F.pad(beta.float(), (0, pad)) if pad > 0 else beta.float()).view(B, H, M, C)
    A_c = (F.pad(alpha.float(), (0, pad), value=1.0) if pad > 0 else alpha.float()).view(B, H, M, C)

    G = torch.log(A_c).cumsum(dim=-1)
    gexp = G.exp()
    Dm = (G[..., :, None] - G[..., None, :]).clamp(max=0.0).exp()
    KwKw = Kw @ Kw.transpose(-1, -2)
    eye = torch.eye(C, dtype=torch.float32, device=k_write.device)
    L_mat = (B_c[..., None] * Dm * KwKw).tril(diagonal=-1) + eye
    rhs = torch.cat([Vw, (B_c * gexp)[..., None] * Kw], dim=-1)
    U_all, P_all = torch.linalg.solve_triangular(L_mat, rhs, upper=False).split(E, dim=-1)

    d_end = Dm[..., -1, :]
    g_end = gexp[..., -1]
    Kw_dec = Kw * d_end[..., None]

    S_cur = S0.float()
    S_list, W_list = [], []
    for i in range(M):
        S_list.append(S_cur)
        W_i = U_all[:, :, i] - P_all[:, :, i] @ S_cur.transpose(-1, -2)
        W_list.append(W_i)
        S_cur = g_end[:, :, i, None, None] * S_cur + W_i.transpose(-1, -2) @ Kw_dec[:, :, i]

    S_hist = torch.stack(S_list, dim=2)
    W_all = torch.stack(W_list, dim=2)
    RKw = R @ Kw.transpose(-1, -2)
    O = (gexp[..., None] * (R @ S_hist.transpose(-1, -2)) + (Dm * RKw).tril(diagonal=0) @ W_all).reshape(B, H, T, E)[
        :, :, :N
    ]
    return O, S_cur


def triton_grn_chunkwise(
    k_write: Tensor,
    read_vec: Tensor,
    v_write: Tensor,
    beta: Tensor,
    alpha: Tensor,
    S0: Tensor,
    chunk_size: int = 64,
    dot_precision: str = "bf16",
    save_bf16: bool = True,
) -> tuple[Tensor, Tensor]:
    """V-tiled Triton WY chunkwise recurrence (with automatic PyTorch fallback on CPU / non-standard shapes)."""
    if dot_precision not in ("bf16", "tf32", "ieee"):
        raise ValueError(f"dot_precision must be one of ('bf16', 'tf32', 'ieee'), got {dot_precision!r}.")
    B, H, N, E = k_write.shape
    if TRITON_AVAILABLE and k_write.is_cuda and chunk_size in (32, 64) and E in (32, 64, 128):
        O, S_out, *_ = _chunkwise_fwd_op(
            k_write, read_vec, v_write, beta, alpha, S0, chunk_size, dot_precision, save_bf16
        )
        return O, S_out
    return _pytorch_chunkwise_fallback(k_write, read_vec, v_write, beta, alpha, S0, chunk_size)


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
    """Fused O(1) single-token recurrent update + HeadRMSNorm readout."""
    B, H, E, E2 = S.shape
    if E != E2:
        raise ValueError(f"Expected square state (B, H, E, E), got {tuple(S.shape)}.")
    if TRITON_AVAILABLE and S.is_cuda and E in (32, 64, 128) and not torch.is_grad_enabled():
        BH = B * H
        with torch.cuda.device(S.device):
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
# Drop-In Triton-Accelerated GatedRelayNet Subclass (Identical state_dict Keys)
# =============================================================================

class GatedRelayNetTriton(GatedRelayNet):
    """Drop-in Triton-accelerated `GatedRelayNet` with identical parameter names and `state_dict`."""

    def __init__(
        self,
        config_or_d_model: GRNConfig | int = 256,
        *args: Any,
        dot_precision: str = "bf16",
        save_bf16: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(config_or_d_model, *args, **kwargs)
        if dot_precision not in ("bf16", "tf32", "ieee"):
            raise ValueError(f"dot_precision must be one of ('bf16', 'tf32', 'ieee'), got {dot_precision!r}.")
        self.dot_precision = dot_precision
        self.save_bf16 = bool(save_bf16)

    @classmethod
    def from_pytorch(
        cls,
        module: GatedRelayNet,
        *,
        dot_precision: str = "bf16",
        save_bf16: bool = True,
    ) -> GatedRelayNetTriton:
        """Construct a `GatedRelayNetTriton` sharing the exact config and weights of a `GatedRelayNet`."""
        inst = cls(module.config, dot_precision=dot_precision, save_bf16=save_bf16)
        inst.to(device=module.out_proj.weight.device, dtype=module.out_proj.weight.dtype)
        inst.load_state_dict(module.state_dict(), strict=True)
        inst.train(module.training)
        return inst

    def _project_triton(self, x: Tensor, conv_hist: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute projections/gates using native autocast dtype for linear layers and FP32 for norms/gates."""
        B, N, D = x.shape
        H, E = self.n_heads, self.head_dim
        H_r = self.n_relay_heads

        qkv_raw = self.qkv_proj(x)
        if self.qkv_conv_weight is not None:
            w = self.qkv_conv_weight.to(qkv_raw.dtype)
            hist_c = conv_hist.to(qkv_raw.dtype)
            xp = torch.cat([hist_c, qkv_raw], dim=1)
            c = (
                xp[:, 0:N] * w[:, 0]
                + xp[:, 1 : N + 1] * w[:, 1]
                + xp[:, 2 : N + 2] * w[:, 2]
                + xp[:, 3 : N + 3] * w[:, 3]
            )
            qkv_act = F.silu(c)
            new_conv_hist = xp[:, -3:].float()
        else:
            qkv_act = F.silu(qkv_raw)
            new_conv_hist = conv_hist.float()

        q, k, v = qkv_act.view(B, N, 3, H, E).unbind(dim=2)
        qv = torch.cat([q.reshape(B, N, D), v.reshape(B, N, D)], dim=-1)
        gl = self.erase_gate(qv).float()
        beta = torch.sigmoid(gl[..., :H]) * torch.sigmoid(gl[..., H:])
        w_gate = torch.sigmoid(self.write_b(self.write_a(qv)).float()).view(B, N, H, E)

        d_logits = self.decay_proj(x).float()
        alpha = torch.exp(-F.softplus(d_logits))
        if self.max_alpha is not None:
            alpha = alpha.clamp(min=1e-4, max=self.max_alpha)
        else:
            alpha = alpha.clamp(min=1e-4)

        k_norm = F.normalize(k.float(), dim=-1, eps=self.eps)
        q_norm = F.normalize(q.float(), dim=-1, eps=self.eps)

        if H_r == 0:
            read_vec = q_norm
        else:
            assert self.read_gate is not None
            rho = torch.sigmoid(self.read_gate(x).float())
            r_relay = F.normalize(
                (1.0 - rho[..., None]) * k_norm[:, :, :H_r, :] + rho[..., None] * q_norm[:, :, :H_r, :],
                dim=-1,
                eps=self.eps,
            )
            read_vec = r_relay if self.n_semantic_heads == 0 else torch.cat([r_relay, q_norm[:, :, H_r:, :]], dim=2)

        return k_norm, read_vec, v.float(), beta, w_gate, alpha, new_conv_hist

    def forward(
        self,
        x: Tensor,
        state: GRNState | None = None,
        detach_state: bool = True,
    ) -> tuple[Tensor, GRNState]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, N, D), got shape {tuple(x.shape)}.")
        B, N, D = x.shape
        if B <= 0 or N <= 0:
            raise ValueError(f"Batch size B={B} and sequence length N={N} must be positive.")
        if D != self.d_model:
            raise ValueError(f"Expected input dim D={self.d_model}, got D={D}.")
        H_r = self.n_relay_heads

        if state is None:
            state = self.init_state(B, x.device)
        else:
            self._validate_state(state, B, x.device)
        S, k_prev, conv_hist = state

        k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist = self._project_triton(x, conv_hist)

        last_k_relay = k_norm[:, N - 1, :H_r, :]
        if H_r == 0:
            k_write = k_norm
        else:
            k_relay_shift = torch.cat([k_prev.float()[:, None, :, :], k_norm[:, :-1, :H_r, :]], dim=1)
            k_write = k_relay_shift if self.n_semantic_heads == 0 else torch.cat([k_relay_shift, k_norm[:, :, H_r:, :]], dim=2)

        Kw_bhne = k_write.permute(0, 2, 1, 3).contiguous()
        R_bhne = read_vec.permute(0, 2, 1, 3).contiguous()
        Vw_bhne = (w_gate * v).permute(0, 2, 1, 3).contiguous()
        B_bhn = beta.permute(0, 2, 1).contiguous()
        A_bhn = alpha.permute(0, 2, 1).contiguous()

        O, S_new = triton_grn_chunkwise(
            Kw_bhne,
            R_bhne,
            Vw_bhne,
            B_bhn,
            A_bhn,
            S.float(),
            chunk_size=self.chunk_size,
            dot_precision=self.dot_precision,
            save_bf16=self.save_bf16,
        )
        O_f = O.float()
        O_norm = O_f * torch.rsqrt(O_f.pow(2).mean(-1, keepdim=True) + self.eps) * self.out_norm.float()[None, :, None, :]
        O_flat = O_norm.permute(0, 2, 1, 3).reshape(B, N, D)

        gate_act = F.silu(self.out_gate(x))
        y = self.out_proj(O_flat.to(gate_act.dtype) * gate_act)

        new_state = GRNState(
            _pack_state_tensor(S_new, detach_state),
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
        if x_t.ndim == 2:
            squeeze = True
            x_in = x_t.unsqueeze(1)
        elif x_t.ndim == 3 and x_t.shape[1] == 1:
            squeeze = False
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

        k_norm, read_vec, v, beta, w_gate, alpha, new_conv_hist = self._project_triton(x_in, conv_hist)
        kt = k_norm[:, 0]
        rt = read_vec[:, 0]
        vw = w_gate[:, 0] * v[:, 0]
        bt = beta[:, 0]
        at = alpha[:, 0]

        if H_r == 0:
            k_write_t = kt
        elif self.n_semantic_heads == 0:
            k_write_t = k_prev.float()
        else:
            k_write_t = torch.cat([k_prev.float(), kt[:, H_r:, :]], dim=1)

        o_norm, S_new = triton_grn_step(S.float(), k_write_t, rt, vw, bt, at, self.out_norm.float(), eps=self.eps)
        o_flat = o_norm.reshape(B, 1, D)
        gate_act = F.silu(self.out_gate(x_in))
        y = self.out_proj(o_flat.to(gate_act.dtype) * gate_act)

        new_state = GRNState(
            _pack_state_tensor(S_new, detach_state),
            _pack_state_tensor(kt[:, :H_r, :], detach_state),
            _pack_state_tensor(new_conv_hist, detach_state),
        )
        out = y[:, 0] if squeeze else y
        return out.to(x_t.dtype), new_state

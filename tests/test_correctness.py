"""Correctness tests for GatedRelayNet (PyTorch) and GatedRelayNetTriton."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grn import GRNConfig, GRNState, GatedRelayNet
from grn_triton import TRITON_AVAILABLE, GatedRelayNetTriton


def _randomize_gates(layer: GatedRelayNet) -> None:
    """Perturb zero-initialized gate projections so every branch is actively exercised."""
    with torch.no_grad():
        if layer.qkv_conv_weight is not None:
            layer.qkv_conv_weight.normal_(0.0, 0.25)
        for name, p in layer.named_parameters():
            if any(k in name for k in ("erase_gate", "write_b", "decay_proj", "read_gate")) and p.ndim >= 2:
                p.normal_(0.0, 0.05)


def test_chunkwise_step_and_streaming_parity() -> None:
    torch.manual_seed(0)
    B, L, D, H = 2, 137, 128, 4
    x = torch.randn(B, L, D)

    for use_conv in (True, False):
        for n_sem in (0, 1, H // 2, H - 1, H):
            cfg = GRNConfig(d_model=D, n_heads=H, n_layers=4, chunk_size=32, n_semantic_heads=n_sem, use_conv=use_conv)
            layer = GatedRelayNet(cfg).eval()
            _randomize_gates(layer)

            init_st = GRNState(
                S=torch.randn(B, H, D // H, D // H) * 0.1,
                k_prev=F.normalize(torch.randn(B, H - n_sem, D // H), dim=-1)
                if (H - n_sem) > 0
                else torch.zeros(B, 0, D // H),
                conv_hist=torch.randn(B, 3, 3 * D) * 0.1,
            )

            with torch.no_grad():
                y_full, st_full = layer(x, state=init_st)

                # Sequential O(1) step()
                st = init_st
                ys = []
                for t in range(L):
                    yt, st = layer.step(x[:, t], st)
                    ys.append(yt)
                y_step = torch.stack(ys, dim=1)

                assert (y_full - y_step).abs().max().item() < 1e-5
                assert (st_full.S - st.S).abs().max().item() < 1e-5
                if st_full.k_prev.numel() > 0:
                    assert (st_full.k_prev - st.k_prev).abs().max().item() < 1e-5
                assert (st_full.conv_hist - st.conv_hist).abs().max().item() < 1e-5

                # Unaligned 3-segment streaming
                y1, s1 = layer(x[:, :45], state=init_st)
                y2, s2 = layer(x[:, 45:103], state=s1)
                y3, s3 = layer(x[:, 103:], state=s2)
                y_stream = torch.cat([y1, y2, y3], dim=1)

                assert (y_full - y_stream).abs().max().item() < 1e-5
                assert (st_full.S - s3.S).abs().max().item() < 1e-5
                assert (st_full.conv_hist - s3.conv_hist).abs().max().item() < 1e-5
                for field in s3:
                    assert field.untyped_storage().nbytes() == field.numel() * field.element_size()


def test_triton_vs_pytorch_forward_and_step_parity() -> None:
    if not (torch.cuda.is_available() and TRITON_AVAILABLE):
        return

    device = torch.device("cuda")
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cu = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(7)
        B, L, D, H = 2, 140, 256, 4
        x = torch.randn(B, L, D, device=device, dtype=torch.float32)

        for n_sem in (0, H // 2, H):
            cfg = GRNConfig(d_model=D, n_heads=H, n_layers=4, chunk_size=64, n_semantic_heads=n_sem)
            ref = GatedRelayNet(cfg).to(device).eval()
            _randomize_gates(ref)
            tri = GatedRelayNetTriton.from_pytorch(ref, dot_precision="ieee", save_bf16=False).eval()

            init_st = ref.init_state(B, device)
            with torch.no_grad():
                y_ref, s_ref = ref(x, state=init_st)
                y_tri, s_tri = tri(x, state=init_st)
                assert (y_ref - y_tri).abs().max().item() < 1e-4
                assert (s_ref.S - s_tri.S).abs().max().item() < 1e-4

                # Single-token Triton fused step parity
                st_r, st_t = init_st, init_st
                for t in range(16):
                    yr, st_r = ref.step(x[:, t], st_r)
                    yt, st_t = tri.step(x[:, t], st_t)
                    assert (yr - yt).abs().max().item() < 1e-5
                    assert (st_r.S - st_t.S).abs().max().item() < 1e-5
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cu


def test_validation_guards() -> None:
    m = GatedRelayNet(GRNConfig(d_model=64, n_heads=4))
    assert math.isfinite(m.decay_proj.bias.float().abs().max().item())

    for bad_kwargs in (
        {"d_model": 65, "n_heads": 4},
        {"d_model": 64, "n_heads": 4, "n_semantic_heads": 5},
        {"d_model": 64, "n_heads": 4, "eps": 0.0},
    ):
        raised = False
        try:
            GatedRelayNet(GRNConfig(**bad_kwargs))
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {bad_kwargs}"


if __name__ == "__main__":
    test_chunkwise_step_and_streaming_parity()
    print("[PASS] test_chunkwise_step_and_streaming_parity")
    if torch.cuda.is_available() and TRITON_AVAILABLE:
        test_triton_vs_pytorch_forward_and_step_parity()
        print("[PASS] test_triton_vs_pytorch_forward_and_step_parity")
    else:
        print("[SKIP] test_triton_vs_pytorch_forward_and_step_parity (CUDA/Triton unavailable)")
    test_validation_guards()
    print("[PASS] test_validation_guards")

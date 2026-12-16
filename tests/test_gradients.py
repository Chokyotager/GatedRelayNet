"""Gradient finiteness, liveness, and PyTorch-vs-Triton backward parity tests."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grn import GRNConfig, GatedRelayNet
from grn_triton import TRITON_AVAILABLE, GatedRelayNetTriton


def _randomize_gates(layer: GatedRelayNet) -> None:
    with torch.no_grad():
        if layer.qkv_conv_weight is not None:
            layer.qkv_conv_weight.normal_(0.0, 0.25)
        for name, p in layer.named_parameters():
            if any(k in name for k in ("erase_gate", "write_b", "decay_proj", "read_gate")) and p.ndim >= 2:
                p.normal_(0.0, 0.05)


def test_pytorch_live_finite_gradients_and_state_bptt() -> None:
    torch.manual_seed(11)
    B, L, D, H = 2, 96, 128, 4
    x = torch.randn(B, L, D)

    for n_sem in (0, H // 2, H):
        layer = GatedRelayNet(GRNConfig(d_model=D, n_heads=H, n_layers=4, chunk_size=32, n_semantic_heads=n_sem))
        _randomize_gates(layer)
        layer.train()

        # Pass through two chunks with detach_state=False to verify gradient flow through state S
        x_in = x.clone().detach().requires_grad_(True)
        y1, s1 = layer(x_in[:, :48], detach_state=False)
        y2, s2 = layer(x_in[:, 48:], state=s1, detach_state=False)
        loss = (y1.pow(2).mean() + y2.pow(2).mean() + 0.01 * s2.S.pow(2).mean())
        loss.backward()

        assert x_in.grad is not None and torch.isfinite(x_in.grad).all()
        for name, p in layer.named_parameters():
            assert p.grad is not None, f"Missing gradient on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
            assert p.grad.abs().max().item() > 0.0, f"Zero gradient on {name}"


def test_zero_input_min_eps_backward() -> None:
    layer = GatedRelayNet(GRNConfig(d_model=32, n_heads=4, decay_bias_range=(-3e38, 3e38), eps=1e-12))
    assert torch.isfinite(layer.decay_proj.bias).all()
    xz = torch.zeros(1, 8, 32, requires_grad=True)
    yz, _ = layer(xz)
    yz.sum().backward()
    assert torch.isfinite(yz).all() and torch.isfinite(xz.grad).all()


def test_triton_backward_parity_and_bf16_autocast() -> None:
    if not (torch.cuda.is_available() and TRITON_AVAILABLE):
        return

    device = torch.device("cuda")
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cu = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(23)
        B, L, D, H = 2, 140, 256, 4
        cfg = GRNConfig(d_model=D, n_heads=H, n_layers=4, chunk_size=64, n_semantic_heads=H // 2)
        ref = GatedRelayNet(cfg).to(device).train()
        _randomize_gates(ref)
        tri = GatedRelayNetTriton.from_pytorch(ref, dot_precision="ieee", save_bf16=False).train()

        x = torch.randn(B, L, D, device=device, dtype=torch.float32)
        xr = x.clone().detach().requires_grad_(True)
        xt = x.clone().detach().requires_grad_(True)

        yr, sr = ref(xr, detach_state=False)
        yt, st = tri(xt, detach_state=False)
        (yr.pow(2).mean() + 0.05 * sr.S.pow(2).mean()).backward()
        (yt.pow(2).mean() + 0.05 * st.S.pow(2).mean()).backward()

        assert (xr.grad - xt.grad).abs().max().item() < 2e-4
        for (n1, p1), (n2, p2) in zip(ref.named_parameters(), tri.named_parameters()):
            assert n1 == n2
            assert p1.grad is not None and p2.grad is not None
            assert (p1.grad - p2.grad).abs().max().item() < 5e-4, f"Backward mismatch on {n1}"

        # Production BF16 autocast + save_bf16=True finiteness check
        tri_bf = GatedRelayNetTriton.from_pytorch(ref, dot_precision="bf16", save_bf16=True).train()
        xb = x.bfloat16().detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yb, _ = tri_bf(xb)
            loss = yb.float().pow(2).mean()
        loss.backward()
        assert torch.isfinite(xb.grad).all()
        for name, p in tri_bf.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite bf16 grad on {name}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cu


if __name__ == "__main__":
    test_pytorch_live_finite_gradients_and_state_bptt()
    print("[PASS] test_pytorch_live_finite_gradients_and_state_bptt")
    test_zero_input_min_eps_backward()
    print("[PASS] test_zero_input_min_eps_backward")
    if torch.cuda.is_available() and TRITON_AVAILABLE:
        test_triton_backward_parity_and_bf16_autocast()
        print("[PASS] test_triton_backward_parity_and_bf16_autocast")
    else:
        print("[SKIP] test_triton_backward_parity_and_bf16_autocast (CUDA/Triton unavailable)")

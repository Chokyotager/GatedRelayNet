"""Exact causality tests (0.0 leakage under future perturbation) for PyTorch and Triton."""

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


def test_pytorch_exact_causality() -> None:
    torch.manual_seed(42)
    B, L, D, H = 2, 137, 128, 4
    cut = 65
    x = torch.randn(B, L, D)
    x_mod = x.clone()
    x_mod[:, cut:, :] += 2.5

    for use_conv in (True, False):
        for n_sem in (0, H // 2, H):
            layer = GatedRelayNet(
                GRNConfig(d_model=D, n_heads=H, n_layers=4, chunk_size=32, n_semantic_heads=n_sem, use_conv=use_conv)
            ).eval()
            _randomize_gates(layer)

            with torch.no_grad():
                y_orig, _ = layer(x)
                y_mod, _ = layer(x_mod)
            leak = (y_orig[:, :cut] - y_mod[:, :cut]).abs().max().item()
            assert leak == 0.0, f"PyTorch causality leak={leak} (use_conv={use_conv}, n_sem={n_sem})"


def test_triton_exact_causality() -> None:
    if not (torch.cuda.is_available() and TRITON_AVAILABLE):
        return

    device = torch.device("cuda")
    torch.manual_seed(42)
    B, L, D, H = 2, 192, 256, 4
    cut = 70
    x = torch.randn(B, L, D, device=device, dtype=torch.bfloat16)
    x_mod = x.clone()
    x_mod[:, cut:, :] += 2.5

    for n_sem in (0, H // 2, H):
        layer = GatedRelayNetTriton(
            GRNConfig(d_model=D, n_heads=H, n_layers=4, chunk_size=64, n_semantic_heads=n_sem),
            dot_precision="bf16",
            save_bf16=True,
        ).to(device).eval()
        _randomize_gates(layer)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_orig, _ = layer(x)
            y_mod, _ = layer(x_mod)
        leak = (y_orig[:, :cut].float() - y_mod[:, :cut].float()).abs().max().item()
        assert leak == 0.0, f"Triton causality leak={leak} (n_sem={n_sem})"


if __name__ == "__main__":
    test_pytorch_exact_causality()
    print("[PASS] test_pytorch_exact_causality")
    if torch.cuda.is_available() and TRITON_AVAILABLE:
        test_triton_exact_causality()
        print("[PASS] test_triton_exact_causality")
    else:
        print("[SKIP] test_triton_exact_causality (CUDA/Triton unavailable)")

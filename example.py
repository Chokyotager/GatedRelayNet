"""Minimal working example for Gated RelayNet (PyTorch & Triton)."""

from __future__ import annotations

import torch

from grn import GRNConfig, GatedRelayNet
from grn_triton import TRITON_AVAILABLE, GatedRelayNetTriton


def main() -> None:
    torch.manual_seed(0)
    cfg = GRNConfig(d_model=256, n_heads=4, n_layers=6, chunk_size=64)

    # 1. Pure PyTorch: chunkwise-parallel forward + O(1) recurrent step
    x = torch.randn(2, 128, cfg.d_model)
    grn = GatedRelayNet(cfg).eval()

    with torch.no_grad():
        y_chunk, state_chunk = grn(x)

        state = grn.init_state(batch_size=2)
        ys = []
        for t in range(x.shape[1]):
            y_t, state = grn.step(x[:, t], state)
            ys.append(y_t)
        y_step = torch.stack(ys, dim=1)

    max_diff = (y_chunk - y_step).abs().max().item()
    print(f"[PyTorch] output shape={tuple(y_chunk.shape)}, chunk-vs-step max diff={max_diff:.2e}")

    # 2. Multi-chunk streaming state continuation
    with torch.no_grad():
        y_a, s_a = grn(x[:, :50])
        y_b, s_b = grn(x[:, 50:], state=s_a)
        stream_diff = (y_chunk - torch.cat([y_a, y_b], dim=1)).abs().max().item()
    print(f"[PyTorch] streaming max diff={stream_diff:.2e}, state ||S||_F={s_b.S.norm().item():.3f}")

    # 3. Optimized Triton implementation on CUDA (if available)
    if torch.cuda.is_available() and TRITON_AVAILABLE:
        device = torch.device("cuda")
        x_cuda = x.to(device=device, dtype=torch.bfloat16)
        grn_cuda = grn.to(device)
        grn_triton = GatedRelayNetTriton.from_pytorch(grn_cuda, dot_precision="bf16", save_bf16=True).eval()

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_pt, _ = grn_cuda(x_cuda)
            y_tr, st_tr = grn_triton(x_cuda)
            y_tr_step, _ = grn_triton.step(x_cuda[:, 0], grn_triton.init_state(2, device))

        tr_diff = (y_pt.float() - y_tr.float()).abs().max().item()
        print(
            f"[Triton]  output shape={tuple(y_tr.shape)}, step shape={tuple(y_tr_step.shape)}, "
            f"bf16 PyTorch-vs-Triton max diff={tr_diff:.2e}"
        )
    else:
        print("[Triton]  CUDA/Triton not available; skipped GPU example.")


if __name__ == "__main__":
    main()

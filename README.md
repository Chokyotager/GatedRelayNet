# Gated Relay Networks (GRN)

**Gated Relay Networks (GRN)** is a linear-complexity sequence mixer that unifies **Lag-1 associative relay** ($k_{t-1} \mapsto v_t$) and **Lag-0 content-addressed semantic memory** ($k_t \mapsto v_t$) inside a single vectorised scalar-key WY chunkwise recurrence with exact $O(1)$ recurrent decoding.

Paper: [`paper/GatedRelayNetworks.pdf`](paper/GatedRelayNetworks.pdf) · DOI: [`10.5281/zenodo.25278460`](https://doi.org/10.5281/zenodo.25278460) (*Gated Relay Networks: dual-lag delta rules for linear-time sequence modelling*, Hilbert Yuen In Lam, 2026).

![Gated Relay Networks Architecture](figures/fig1_architecture.png)

## How It Works

1. **Shared Post-QKV Short Convolution:** Input projections $Q, K, V$ each pass through a causal depthwise 4-tap convolution followed by $\mathrm{SiLU}$, with head-wise $\ell_2$ normalisation on $Q$ and $K$.
2. **Symmetric Dual-Lag Head Partition:** The $H$ fast-weight heads are split evenly between a **Relay bank** ($H/2$ heads) and a **Semantic bank** ($H/2$ heads) inside one batched triangular solve:
   - **Relay heads (Lag-1):** write with the shifted key $k_{w,t} = k_{t-1}$ and read with an input-gated blend $r_t = \mathrm{normalise}((1 - \rho_t) k_t + \rho_t q_t)$.
   - **Semantic heads (Lag-0):** write with the current key $k_{w,t} = k_t$ and read with the query $r_t = q_t$.
3. **Decoupled Scalar-Erase & Channel-Write Update:** Each head updates $S_t \in \mathbb{R}^{E \times E}$ via
   $$S_t = \alpha_t S_{t-1}\bigl(I - \beta_t k_{w,t} k_{w,t}^\top\bigr) + (w_t \odot v_t)\, k_{w,t}^\top, \qquad o_t = \mathrm{HeadRMSNorm}(S_t r_t), \qquad y_t = W_o\bigl(o_t \odot \mathrm{SiLU}(W_g x_t)\bigr)$$
   where $\beta_t \in (0, 1)$ is a scalar key-side erase gate (ensuring $\|I - \beta_t k_{w,t} k_{w,t}^\top\|_2 \le 1$ without runtime projection guards), $w_t \in (0, 1)^E$ is a low-rank $[q_t, v_t]$-conditioned channel-wise write gate, and $\alpha_t = \exp(-\mathrm{softplus}(W_d x_t + b_d))$ uses per-bank log-spaced multi-timescale decay.
4. **Vectorised WY Training & Optimised Triton Kernels:** All heads share a single chunkwise WY recurrence in [`grn.py`](grn.py) and a V-tiled (`BV=16`), cancellation-free Triton kernel with fused $O(1)$ decode in [`grn_triton.py`](grn_triton.py).

## Quick Usage

```python
import torch
from grn import GRNConfig, GatedRelayNet
from grn_triton import GatedRelayNetTriton

cfg = GRNConfig(d_model=768, n_heads=12, n_layers=12, chunk_size=64)

# Pure PyTorch (CPU or CUDA)
mixer = GatedRelayNet(cfg)
x = torch.randn(2, 1024, cfg.d_model)
y, state = mixer(x)  # chunkwise-parallel forward

# Exact O(1) autoregressive decoding
state = mixer.init_state(batch_size=2)
y_step, state = mixer.step(x[:, 0], state)

# Optimised Triton drop-in replacement on CUDA (identical state_dict keys)
mixer_triton = GatedRelayNetTriton.from_pytorch(mixer.cuda(), dot_precision="bf16", save_bf16=True)
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    y_cuda, state_cuda = mixer_triton(x.cuda().bfloat16())
```

See [`example.py`](example.py) for a complete runnable example.

## Key Results

![Scaling and Throughput](figures/fig3_scaling_throughput.png)

**125M Language Modelling (1B FineWeb-Edu tokens, ~87.4M non-embedding parameters, RTX 4080 SUPER):**

| Model | Val PPL $\downarrow$ | 32K Extrap PPL $\downarrow$ | WikiText-103 PPL $\downarrow$ | 65K Throughput $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: |
| **GRN (Dual-Lag)** | **25.66** | **24.16** | **50.95** | **36.1k tok/s (3.05×)** |
| GDN-2 (official NVlabs) | 26.82 | 25.43 | 55.14 | — |
| Transformer (RoPE, compiled SDPA) | 26.65 | 793.46 | 51.44 | 11.8k tok/s (1.00×) |

Full multi-seed results, factorial ablations, causal bank interventions, and long-context retrieval analyses are in [`paper/GatedRelayNetworks.pdf`](paper/GatedRelayNetworks.pdf) and [`experiments/`](experiments/README.md).

## Installation & Testing

```bash
pip install -r requirements.txt
python example.py
python tests/test_correctness.py
python tests/test_gradients.py
python tests/test_causality.py
```

## Licence

MIT Licence — see [`LICENSE`](LICENSE).

## Citation

```bibtex
@article{lam2026gatedrelaynet,
  author = {Lam, Hilbert Yuen In},
  title  = {Gated Relay Networks: dual-lag delta rules for linear-time sequence modelling},
  year   = {2026},
  doi    = {10.5281/zenodo.25278460},
  url    = {https://github.com/Chokyotager/GatedRelayNet}
}
```

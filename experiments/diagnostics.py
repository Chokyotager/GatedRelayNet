"""Zero-training-cost mechanistic and long-range context utilization diagnostics for Suite 1 checkpoints.

Resolves all Astra 6.3 Pass 1 findings (H02, H03, H04, H05, M09, M10, L06-L08):
  - H02: Per-model, per-diagnostic complete fingerprinting (checkpoint SHA-256 + 8-file source hash +
         cache manifest hash + GPU name/UUID + arch + probe config + precision). Stale results are
         automatically invalidated and recomputed; Suite 1 32K cross-checks run on cached hits too.
  - H05: Strict checkpoint identity validation (`ck['mixer'] == model_key`, expected Suite 1 geometry,
         d_ff and manifest_hash cross-check against Suite 1 JSONs, `strict=True` state_dict load).
  - H03/H04: Efficiency collector records full hardware, token-budget, cache, compilation, checkpointing,
         and timing-protocol provenance (`same_gpu_verified`, `same_token_budget_verified`, `same_cache_verified`).
  - M09: Centered streaming Chan parallel covariance merge in float64 per `(layer, head)` — reports
         within-head mean correlation (free of between-head mean confounding) alongside pooled correlation,
         returning `None` for constant/degenerate gates.
  - M10: Consistent paired LAMBADA statistics on a single valid-passage population (`pref_len >= 2`),
         keeping token-weighted prefix mean under its own name and returning `None` when variance is zero.
  - L06-L08: Nullable empty-population & infinite-half-life handling, float64 batch reduction with tight
         full-precision 32K cross-check (`< 5e-3`), and zero-4-gram-overlap verified spaced needle-in-filler
         retrieval with per-sample standard errors.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_prep import CACHE_DIR, verify_cache_manifest
from evals import _autocast_ctx, _compute_bigram_induction_mask, _safe_ppl
from mixers import RelayLM
from run_suite import (
    CKPT_DIR,
    RESULTS_DIR,
    VOCAB_SIZE,
    gpu_info_dict,
    load_cached_tokens,
    load_json,
    save_json_atomic,
    setup_and_verify_gpu,
)
from v2a_ablations import RelayLMV2Variant


SUITE1_MODELS = ("grn_v2a", "grn", "gdn2", "falcon1", "transformer")
POS_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("0-1K", 0, 1024),
    ("1K-2K", 1024, 2048),
    ("2K-4K", 2048, 4096),
    ("4K-8K", 4096, 8192),
    ("8K-16K", 8192, 16384),
    ("16K-32K", 16384, 32768),
)
DIAG_SOURCE_DEPS = (
    "gated_relaynet.py",
    "gated_relaynet_v2.py",
    "mixers.py",
    "data_prep.py",
    "evals.py",
    "run_suite.py",
    "v2a_ablations.py",
    "diagnostics.py",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verified_common_str(values: list[Any]) -> tuple[bool, str | None]:
    """Completeness-before-uniqueness provenance check (H2-02)."""
    if not values or not all(isinstance(v, str) and v.strip() for v in values):
        return False, None
    s = {v.strip() for v in values}
    return (len(s) == 1), (next(iter(s)) if len(s) == 1 else None)


def _verified_common_int(values: list[Any]) -> tuple[bool, int | None]:
    if not values or not all(type(v) is int and v > 0 for v in values):
        return False, None
    s = set(values)
    return (len(s) == 1), (next(iter(s)) if len(s) == 1 else None)


def _compute_diag_source_hash() -> str:
    base_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in DIAG_SOURCE_DEPS:
        p = base_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing diagnostic source dependency: {p}")
        h.update(fname.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _gpu_provenance(device: torch.device) -> dict[str, Any]:
    info = gpu_info_dict(device)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        uuid = getattr(props, "uuid", None)
        if uuid is not None:
            info["gpu_uuid"] = str(uuid)
    return info


def _make_fingerprint(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def _as_dict(obj: Any) -> dict[str, Any]:
    """Null-safe dictionary accessor helper preventing AttributeError on null JSON containers (L6-02)."""
    return obj if isinstance(obj, dict) else {}


def _is_fin_num(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _is_fin_list(val: Any, length: int) -> bool:
    return isinstance(val, list) and len(val) == length and all(_is_fin_num(v) for v in val)


def _suite1_reference_entry(model_key: str, s1_json: dict[str, Any], v2_json: dict[str, Any]) -> dict[str, Any] | None:
    if model_key == "grn_v2a":
        ent = _as_dict(v2_json).get("suite1")
        return ent if (isinstance(ent, dict) and ent.get("status") == "done") else None
    ent = _as_dict(_as_dict(s1_json).get("runs")).get(model_key)
    return ent if (isinstance(ent, dict) and ent.get("status") == "done") else None


def load_suite1_checkpoint(
    model_key: str,
    device: torch.device,
    s1_json: dict[str, Any],
    v2_json: dict[str, Any],
    dry_run: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load Suite 1 checkpoint from a single open FD with strict identity & manifest validation (H05, H2-04)."""
    ckpt_path = CKPT_DIR / f"suite1_{model_key}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing Suite 1 checkpoint: {ckpt_path}")

    # H2-04: Hash and load from the EXACT SAME open file descriptor (no TOCTOU race)
    h = hashlib.sha256()
    with open(ckpt_path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
        ckpt_sha256 = h.hexdigest()
        f.seek(0)
        ck = torch.load(f, map_location="cpu", weights_only=False)

    ck_mixer = ck.get("mixer")
    if ck_mixer != model_key:
        raise ValueError(f"Checkpoint identity mismatch for {ckpt_path}: ck['mixer']={ck_mixer!r} != {model_key!r}")

    d_model = int(ck["d_model"])
    n_heads = int(ck["n_heads"])
    n_layers = int(ck["n_layers"])
    d_ff = int(ck["d_ff"])
    vocab_size = int(ck.get("vocab_size", VOCAB_SIZE))
    if (d_model, n_heads, n_layers, vocab_size) != (768, 12, 12, VOCAB_SIZE):
        raise ValueError(
            f"Unexpected Suite 1 architecture in {ckpt_path}: "
            f"(d={d_model}, H={n_heads}, L={n_layers}, V={vocab_size})"
        )

    ref_ent = _suite1_reference_entry(model_key, s1_json, v2_json)
    if ref_ent is None and not dry_run:
        raise ValueError(f"H2-04: Missing completed Suite 1 reference record for {model_key}")

    identity_status = "unverified_dry_run"
    if ref_ent is not None:
        ref_dff = int(ref_ent["train"]["d_ff"])
        if d_ff != ref_dff:
            raise ValueError(f"Checkpoint d_ff mismatch for {model_key}: {d_ff} != {ref_dff}")
        ref_mhash = ref_ent.get("manifest_hash")
        ck_mhash = ck.get("manifest_hash")
        ref_sha = ref_ent.get("checkpoint_sha256")
        if model_key != "grn_v2a":
            # M3-04: Baselines MUST carry and match manifest_hash (never silently downgrade to legacy!)
            if not (isinstance(ref_mhash, str) and ref_mhash.strip() and isinstance(ck_mhash, str) and ck_mhash.strip()):
                raise ValueError(f"M3-04: Baseline {model_key} missing required manifest_hash (ref={ref_mhash!r}, ck={ck_mhash!r})")
            if ck_mhash != ref_mhash:
                raise ValueError(f"H2-04: Baseline checkpoint manifest_hash mismatch for {model_key}: {ck_mhash!r} != {ref_mhash!r}")
        elif ref_mhash is not None:
            if not ck_mhash or ck_mhash != ref_mhash:
                raise ValueError(f"H2-04: Checkpoint manifest_hash mismatch for {model_key}: {ck_mhash!r} != {ref_mhash!r}")
        if ref_sha is not None:
            if ckpt_sha256 != ref_sha:
                raise ValueError(f"H2-04: Checkpoint SHA-256 mismatch for {model_key}: {ckpt_sha256} != {ref_sha}")
        if ref_sha is not None and ref_mhash is not None:
            identity_status = "sha256_and_manifest_verified"
        elif ref_mhash is not None:
            identity_status = "manifest_verified"
        elif ref_sha is not None:
            identity_status = "sha256_verified"
        else:
            # Allowed strictly for standalone grn_v2a checkpoint lacking manifest/sha256 in reference JSON
            identity_status = "legacy_standalone_v2a_32k_crosschecked"

    if model_key == "grn_v2a":
        model: nn.Module = RelayLMV2Variant(
            variant_name="grn_v2a",
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            chunk_size=64,
        )
    else:
        chunk_size = 32 if model_key == "gdn2" else 64
        model = RelayLM(
            mixer_name=model_key,
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            chunk_size=chunk_size,
        )

    model.load_state_dict(ck["state_dict"], strict=True)
    ck_meta = {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha256,
        "checkpoint_manifest_hash": ck.get("manifest_hash"),
        "identity_verification": identity_status,
        "mixer": model_key,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "d_ff": d_ff,
        "vocab_size": vocab_size,
    }
    del ck
    model = model.to(device).eval()
    return model, ck_meta


# =============================================================================
# Streaming Centered Chan Covariance Accumulator (M09)
# =============================================================================

class _ChanCovAccumulator:
    """Exact streaming float64 centered mean/variance/covariance via Chan's parallel merge."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.n = np.zeros(shape, dtype=np.float64)
        self.mean_x = np.zeros(shape, dtype=np.float64)
        self.mean_y = np.zeros(shape, dtype=np.float64)
        self.m2_x = np.zeros(shape, dtype=np.float64)
        self.m2_y = np.zeros(shape, dtype=np.float64)
        self.c_xy = np.zeros(shape, dtype=np.float64)

    def update_slice(self, idx: int, x_batch: np.ndarray, y_batch: np.ndarray) -> None:
        """Update row `idx` with arrays of shape (N_obs, H) in float64 with strict finiteness checks (L2-01)."""
        x_b = np.asarray(x_batch, dtype=np.float64)
        y_b = np.asarray(y_batch, dtype=np.float64)
        if x_b.ndim != 2 or x_b.shape != y_b.shape or x_b.shape[1] != self.n.shape[1]:
            raise ValueError(f"Expected equal (N, {self.n.shape[1]}) arrays, got {x_b.shape} and {y_b.shape}")
        nb = float(x_b.shape[0])
        if nb <= 0.0:
            return
        if not (np.isfinite(x_b).all() and np.isfinite(y_b).all()):
            raise ValueError("Non-finite observations encountered in _ChanCovAccumulator.update_slice")
        mx_b = x_b.mean(axis=0)
        my_b = y_b.mean(axis=0)
        dx_b = x_b - mx_b
        dy_b = y_b - my_b
        m2x_b = (dx_b * dx_b).sum(axis=0)
        m2y_b = (dy_b * dy_b).sum(axis=0)
        cxy_b = (dx_b * dy_b).sum(axis=0)

        na = self.n[idx]
        n_new = na + nb
        delta_x = mx_b - self.mean_x[idx]
        delta_y = my_b - self.mean_y[idx]
        scale = np.where(n_new > 0.0, (na * nb) / np.maximum(n_new, 1.0), 0.0)

        self.mean_x[idx] = np.where(n_new > 0.0, self.mean_x[idx] + delta_x * (nb / np.maximum(n_new, 1.0)), 0.0)
        self.mean_y[idx] = np.where(n_new > 0.0, self.mean_y[idx] + delta_y * (nb / np.maximum(n_new, 1.0)), 0.0)
        self.m2_x[idx] += m2x_b + delta_x * delta_x * scale
        self.m2_y[idx] += m2y_b + delta_y * delta_y * scale
        self.c_xy[idx] += cxy_b + delta_x * delta_y * scale
        self.n[idx] = n_new

    @staticmethod
    def _merge_cells(
        ns: np.ndarray, mxs: np.ndarray, mys: np.ndarray, m2xs: np.ndarray, m2ys: np.ndarray, cxys: np.ndarray
    ) -> float | None:
        """Merge a 1D collection of Chan cells into one exact pooled Pearson correlation (or None if degenerate)."""
        n_tot = 0.0
        mx = 0.0
        my = 0.0
        m2x = 0.0
        m2y = 0.0
        cxy = 0.0
        for nb, mxb, myb, m2xb, m2yb, cxyb in zip(ns, mxs, mys, m2xs, m2ys, cxys):
            if nb <= 0.0:
                continue
            if n_tot == 0.0:
                n_tot, mx, my, m2x, m2y, cxy = float(nb), float(mxb), float(myb), float(m2xb), float(m2yb), float(cxyb)
            else:
                n_new = n_tot + float(nb)
                dx = float(mxb) - mx
                dy = float(myb) - my
                scale = (n_tot * float(nb)) / n_new
                mx += dx * (float(nb) / n_new)
                my += dy * (float(nb) / n_new)
                m2x += float(m2xb) + dx * dx * scale
                m2y += float(m2yb) + dy * dy * scale
                cxy += float(cxyb) + dx * dy * scale
                n_tot = n_new
        if n_tot < 2.0 or m2x <= 1e-18 or m2y <= 1e-18:
            return None
        r = cxy / math.sqrt(m2x * m2y)
        if not math.isfinite(r):
            raise FloatingPointError(f"Non-finite pooled correlation computed: {r}")
        return float(max(-1.0, min(1.0, r)))

    def corr_matrix(self) -> tuple[list[list[float | None]], int]:
        L, H = self.n.shape
        out: list[list[float | None]] = []
        degen = 0
        for l_idx in range(L):
            row: list[float | None] = []
            for h_idx in range(H):
                if self.n[l_idx, h_idx] < 2.0 or self.m2_x[l_idx, h_idx] <= 1e-18 or self.m2_y[l_idx, h_idx] <= 1e-18:
                    row.append(None)
                    degen += 1
                else:
                    r = self.c_xy[l_idx, h_idx] / math.sqrt(self.m2_x[l_idx, h_idx] * self.m2_y[l_idx, h_idx])
                    if not math.isfinite(r):
                        raise FloatingPointError(f"Non-finite head correlation at ({l_idx}, {h_idx}): {r}")
                    row.append(round(float(max(-1.0, min(1.0, r))), 4))
            out.append(row)
        return out, degen

    def pooled_per_layer(self) -> list[float | None]:
        res: list[float | None] = []
        for l_idx in range(self.n.shape[0]):
            r = self._merge_cells(
                self.n[l_idx], self.mean_x[l_idx], self.mean_y[l_idx],
                self.m2_x[l_idx], self.m2_y[l_idx], self.c_xy[l_idx],
            )
            res.append(None if r is None else round(r, 4))
        return res

    def pooled_global(self) -> float | None:
        r = self._merge_cells(
            self.n.ravel(), self.mean_x.ravel(), self.mean_y.ravel(),
            self.m2_x.ravel(), self.m2_y.ravel(), self.c_xy.ravel(),
        )
        return None if r is None else round(r, 4)


# =============================================================================
# Diagnostic A: Exact Mechanistic Gate Analysis on suite1_grn_v2a.pt
# =============================================================================

@torch.no_grad()
def _extract_layer_gates(
    blk: nn.Module, x_in: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact (rho, alpha, beta, w_gate) in FP32 matching GatedRelayNetV2 forward policy."""
    x_norm = blk.norm1(x_in)
    B = x_norm.shape[0]
    conv_hist = blk.mixer.init_state(B, device=x_norm.device).conv_hist
    _, _, _, beta, w_gate, alpha, _ = blk.mixer._project_qkv_and_gates(x_norm, conv_hist)
    with torch.amp.autocast(device_type=x_norm.device.type, enabled=False):
        r_logits = F.linear(x_norm.float(), blk.mixer.read_gate.weight.float(), blk.mixer.read_gate.bias.float())
        rho = torch.sigmoid(r_logits)
    return rho, alpha, beta, w_gate


def _safe_paired_t(diffs: list[float]) -> tuple[float | None, float | None, float | None]:
    """Return unrounded finite (mean, se, t_stat) or None when n < 2 or variance is degenerate (M10, L2-07)."""
    n = len(diffs)
    if n == 0:
        return None, None, None
    arr = np.asarray(diffs, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite observations encountered in _safe_paired_t")
    mu = float(arr.mean())
    if not math.isfinite(mu):
        raise FloatingPointError(f"Non-finite mean in _safe_paired_t: {mu}")
    if n < 2:
        return mu, None, None
    sd = float(arr.std(ddof=1))
    if not math.isfinite(sd):
        raise FloatingPointError(f"Non-finite std in _safe_paired_t: {sd}")
    if sd <= 1e-15:
        return mu, 0.0, None
    se = sd / math.sqrt(n)
    t_val = mu / se
    if not math.isfinite(t_val):
        raise FloatingPointError(f"Non-finite t-stat in _safe_paired_t: {t_val}")
    return mu, se, t_val


@torch.no_grad()
def run_v2a_gate_diagnostics(
    model: RelayLMV2Variant,
    val_arr: np.ndarray,
    lambada_items: list[dict[str, Any]],
    device: torch.device,
    n_val_seqs: int = 64,
    seq_len: int = 1024,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Extract exact gate behavior of GRN-v2a on FineWeb-Edu val and LAMBADA (M09, M10, L06)."""
    model.eval()
    L_layers = model.n_layers
    H = model.n_heads

    rho_all_sum = np.zeros((L_layers, H), dtype=np.float64)
    rho_all_cnt = 0
    rho_ind_sum = np.zeros((L_layers, H), dtype=np.float64)
    rho_ind_cnt = 0
    rho_non_sum = np.zeros((L_layers, H), dtype=np.float64)
    rho_non_cnt = 0

    alpha_sum = np.zeros((L_layers, H), dtype=np.float64)
    log_alpha_sum = np.zeros((L_layers, H), dtype=np.float64)
    beta_sum = np.zeros((L_layers, H), dtype=np.float64)
    w_mean_sum = np.zeros((L_layers, H), dtype=np.float64)
    w_chan_std_sum = np.zeros((L_layers, H), dtype=np.float64)

    bw_chan = _ChanCovAccumulator((L_layers, H))

    max_seqs = (len(val_arr) - 1) // seq_len
    n_seqs = min(n_val_seqs, max_seqs)
    if n_seqs <= 0:
        raise ValueError(f"L2-02: No valid FineWeb sequences available (len={len(val_arr)}, seq_len={seq_len}, n_val_seqs={n_val_seqs})")

    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        seqs = np.stack([val_arr[i * seq_len : i * seq_len + seq_len + 1] for i in range(start, end)], axis=0)
        ind_mask_np = _compute_bigram_induction_mask(seqs)
        ind_mask = torch.from_numpy(ind_mask_np).to(device)
        non_mask = ~ind_mask

        x_ids = torch.from_numpy(seqs[:, :-1].astype(np.int64)).to(device)
        cur_toks = int(x_ids.numel())
        cur_ind = int(ind_mask.sum().item())
        cur_non = int(non_mask.sum().item())

        with _autocast_ctx(device):
            x = model.tok_emb(x_ids)
            for l_idx, blk in enumerate(model.blocks):
                rho, alpha, beta, w_gate = _extract_layer_gates(blk, x)
                w_m = w_gate.mean(dim=-1)
                w_s = w_gate.std(dim=-1, unbiased=False)

                rho_all_sum[l_idx] += rho.double().sum(dim=(0, 1)).cpu().numpy()
                if cur_ind > 0:
                    rho_ind_sum[l_idx] += rho[ind_mask].double().sum(dim=0).cpu().numpy()
                if cur_non > 0:
                    rho_non_sum[l_idx] += rho[non_mask].double().sum(dim=0).cpu().numpy()

                alpha_sum[l_idx] += alpha.double().sum(dim=(0, 1)).cpu().numpy()
                log_alpha_sum[l_idx] += torch.log(alpha.double()).sum(dim=(0, 1)).cpu().numpy()
                beta_sum[l_idx] += beta.double().sum(dim=(0, 1)).cpu().numpy()
                w_mean_sum[l_idx] += w_m.double().sum(dim=(0, 1)).cpu().numpy()
                w_chan_std_sum[l_idx] += w_s.double().sum(dim=(0, 1)).cpu().numpy()

                b_np = beta.double().reshape(-1, H).cpu().numpy()
                w_np = w_m.double().reshape(-1, H).cpu().numpy()
                bw_chan.update_slice(l_idx, b_np, w_np)

                x, _ = blk(x, state=None, detach_state=True)

        rho_all_cnt += cur_toks
        rho_ind_cnt += cur_ind
        rho_non_cnt += cur_non

    rho_all_mat = rho_all_sum / max(1, rho_all_cnt)
    rho_ind_mat = (rho_ind_sum / rho_ind_cnt) if rho_ind_cnt > 0 else None
    rho_non_mat = (rho_non_sum / rho_non_cnt) if rho_non_cnt > 0 else None
    alpha_mat = alpha_sum / max(1, rho_all_cnt)
    mean_log_alpha = log_alpha_sum / max(1, rho_all_cnt)
    beta_mat = beta_sum / max(1, rho_all_cnt)
    w_mean_mat = w_mean_sum / max(1, rho_all_cnt)
    w_std_mat = w_chan_std_sum / max(1, rho_all_cnt)

    # L06: Explicit nullable half-life representation for all-one decay heads
    half_life_mat: list[list[float | None]] = []
    finite_hls: list[float] = []
    inf_hl_heads = 0
    for l_idx in range(L_layers):
        row_hl: list[float | None] = []
        for h_idx in range(H):
            mla = float(mean_log_alpha[l_idx, h_idx])
            if mla >= -1e-12:
                row_hl.append(None)
                inf_hl_heads += 1
            else:
                hl = -math.log(2.0) / mla
                row_hl.append(round(hl, 2))
                finite_hls.append(hl)
        half_life_mat.append(row_hl)

    hl_head_medians: list[float | None] = []
    for h_idx in range(H):
        col_vals = [half_life_mat[l_idx][h_idx] for l_idx in range(L_layers) if half_life_mat[l_idx][h_idx] is not None]
        hl_head_medians.append(round(float(np.median(col_vals)), 2) if col_vals else None)

    # M09: Centered per-head, within-head mean, and pooled correlations
    corr_lh_mat, degen_heads = bw_chan.corr_matrix()
    per_layer_within_head: list[float | None] = []
    all_finite_lh: list[float] = []
    for row_c in corr_lh_mat:
        fin = [v for v in row_c if v is not None]
        all_finite_lh.extend(fin)
        per_layer_within_head.append(round(float(np.mean(fin)), 4) if fin else None)
    within_head_mean_corr = round(float(np.mean(all_finite_lh)), 4) if all_finite_lh else None
    pooled_global_corr = bw_chan.pooled_global()
    pooled_per_layer = bw_chan.pooled_per_layer()

    # LAMBADA gate analysis (M10: unified valid-passage population for passage means & paired diffs!)
    lam_pref_tok_rho = np.zeros((L_layers, H), dtype=np.float64)
    lam_pref_tok_cnt = 0
    lam_pref_pass_rho = np.zeros((L_layers, H), dtype=np.float64)
    lam_trig_pass_rho = np.zeros((L_layers, H), dtype=np.float64)
    n_valid_pairs = 0
    lam_pref_beta = np.zeros(L_layers, dtype=np.float64)
    lam_trig_beta = np.zeros(L_layers, dtype=np.float64)
    lam_pref_w = np.zeros(L_layers, dtype=np.float64)
    lam_trig_w = np.zeros(L_layers, dtype=np.float64)

    passage_diffs: list[float] = []
    passage_diffs_per_layer: list[list[float]] = [[] for _ in range(L_layers)]

    lam_bs = 16
    for start in range(0, len(lambada_items), lam_bs):
        batch = lambada_items[start : start + lam_bs]
        seqs_l: list[list[int]] = []
        pref_lens: list[int] = []
        for item in batch:
            pref = item["prefix_ids"]
            tgt = item["target_ids"]
            max_pref = max(1, seq_len - len(tgt))
            if len(pref) > max_pref:
                pref = pref[-max_pref:]
            seqs_l.append(pref + tgt)
            pref_lens.append(len(pref))

        max_len = max(len(s) for s in seqs_l)
        inp = torch.zeros((len(seqs_l), max_len), dtype=torch.long, device=device)
        for idx, s in enumerate(seqs_l):
            inp[idx, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        cur_b = len(seqs_l)
        item_pref_acc = np.zeros((cur_b, L_layers), dtype=np.float64)
        item_trig_acc = np.zeros((cur_b, L_layers), dtype=np.float64)

        with _autocast_ctx(device):
            x = model.tok_emb(inp[:, :-1])
            for l_idx, blk in enumerate(model.blocks):
                rho, _, beta, w_gate = _extract_layer_gates(blk, x)
                w_m = w_gate.mean(dim=-1)
                rho_cpu = rho.double().cpu().numpy()
                beta_cpu = beta.double().cpu().numpy()
                w_cpu = w_m.double().cpu().numpy()

                for bi, plen in enumerate(pref_lens):
                    trig_pos = plen - 1
                    if trig_pos <= 0:
                        continue  # M10: exclude passages without prefix context from paired population
                    pref_mean_h = rho_cpu[bi, :trig_pos].mean(axis=0)
                    trig_h = rho_cpu[bi, trig_pos]
                    lam_pref_pass_rho[l_idx] += pref_mean_h
                    lam_trig_pass_rho[l_idx] += trig_h
                    lam_pref_tok_rho[l_idx] += rho_cpu[bi, :trig_pos].sum(axis=0)
                    lam_pref_beta[l_idx] += float(beta_cpu[bi, :trig_pos].mean())
                    lam_trig_beta[l_idx] += float(beta_cpu[bi, trig_pos].mean())
                    lam_pref_w[l_idx] += float(w_cpu[bi, :trig_pos].mean())
                    lam_trig_w[l_idx] += float(w_cpu[bi, trig_pos].mean())
                    item_pref_acc[bi, l_idx] = float(pref_mean_h.mean())
                    item_trig_acc[bi, l_idx] = float(trig_h.mean())

                x, _ = blk(x, state=None, detach_state=True)

        for bi, plen in enumerate(pref_lens):
            trig_pos = plen - 1
            if trig_pos <= 0:
                continue
            n_valid_pairs += 1
            lam_pref_tok_cnt += trig_pos
            passage_diffs.append(float(item_trig_acc[bi].mean() - item_pref_acc[bi].mean()))
            for l_idx in range(L_layers):
                passage_diffs_per_layer[l_idx].append(float(item_trig_acc[bi, l_idx] - item_pref_acc[bi, l_idx]))

    pdiff_mean, pdiff_se, pdiff_t = _safe_paired_t(passage_diffs)
    layer_t_stats: list[float | None] = []
    for l_idx in range(L_layers):
        _, _, tl = _safe_paired_t(passage_diffs_per_layer[l_idx])
        layer_t_stats.append(tl)

    lam_pref_pass_mat = (lam_pref_pass_rho / n_valid_pairs) if n_valid_pairs > 0 else None
    lam_trig_pass_mat = (lam_trig_pass_rho / n_valid_pairs) if n_valid_pairs > 0 else None
    lam_pref_tok_mat = (lam_pref_tok_rho / lam_pref_tok_cnt) if lam_pref_tok_cnt > 0 else None

    return {
        "n_val_seqs": n_seqs,
        "val_tokens": rho_all_cnt,
        "val_induction_tokens": rho_ind_cnt,
        "val_non_induction_tokens": rho_non_cnt,
        "rho_init": round(1.0 / (1.0 + math.exp(2.0)), 4),
        "fineweb": {
            "rho_overall_mean": round(float(rho_all_mat.mean()), 5),
            "rho_induction_mean": (round(float(rho_ind_mat.mean()), 5) if rho_ind_mat is not None else None),
            "rho_non_induction_mean": (round(float(rho_non_mat.mean()), 5) if rho_non_mat is not None else None),
            "rho_per_layer": [round(float(v), 5) for v in rho_all_mat.mean(axis=1)],
            "rho_induction_per_layer": (
                [round(float(v), 5) for v in rho_ind_mat.mean(axis=1)] if rho_ind_mat is not None else None
            ),
            "rho_non_induction_per_layer": (
                [round(float(v), 5) for v in rho_non_mat.mean(axis=1)] if rho_non_mat is not None else None
            ),
            "rho_layer_head_matrix": [[round(float(v), 4) for v in row] for row in rho_all_mat],
            "alpha_per_layer_head": [[round(float(v), 5) for v in row] for row in alpha_mat],
            "half_life_tokens_layer_head": half_life_mat,
            "half_life_tokens_per_head_median": hl_head_medians,
            "half_life_tokens_min": (round(float(min(finite_hls)), 2) if finite_hls else None),
            "half_life_tokens_max": (round(float(max(finite_hls)), 2) if finite_hls else None),
            "infinite_half_life_heads": inf_hl_heads,
            "beta_overall_mean": round(float(beta_mat.mean()), 5),
            "w_overall_mean": round(float(w_mean_mat.mean()), 5),
            "w_channel_std_overall": round(float(w_std_mat.mean()), 5),
            "beta_per_layer": [round(float(v), 5) for v in beta_mat.mean(axis=1)],
            "w_mean_per_layer": [round(float(v), 5) for v in w_mean_mat.mean(axis=1)],
            "w_channel_std_per_layer": [round(float(v), 5) for v in w_std_mat.mean(axis=1)],
            "beta_w_corr_within_head_mean": within_head_mean_corr,
            "beta_w_corr_within_head_per_layer": per_layer_within_head,
            "beta_w_corr_layer_head_matrix": corr_lh_mat,
            "beta_w_corr_degenerate_heads": degen_heads,
            "beta_w_pearson_corr_global": pooled_global_corr,
            "beta_w_pearson_corr_per_layer": pooled_per_layer,
        },
        "lambada": {
            "n_passages_total": len(lambada_items),
            "n_valid_pairs": n_valid_pairs,
            "prefix_tokens": lam_pref_tok_cnt,
            "bonferroni_num_layers": L_layers,
            "rho_prefix_mean": (round(float(lam_pref_pass_mat.mean()), 5) if lam_pref_pass_mat is not None else None),
            "rho_trigger_mean": (round(float(lam_trig_pass_mat.mean()), 5) if lam_trig_pass_mat is not None else None),
            "rho_prefix_token_weighted_mean": (
                round(float(lam_pref_tok_mat.mean()), 5) if lam_pref_tok_mat is not None else None
            ),
            "rho_paired_diff_mean": pdiff_mean,
            "rho_paired_diff_se": pdiff_se,
            "rho_paired_t_stat": pdiff_t,
            "rho_prefix_per_layer": (
                [round(float(v), 5) for v in lam_pref_pass_mat.mean(axis=1)] if lam_pref_pass_mat is not None else None
            ),
            "rho_trigger_per_layer": (
                [round(float(v), 5) for v in lam_trig_pass_mat.mean(axis=1)] if lam_trig_pass_mat is not None else None
            ),
            "rho_trigger_vs_prefix_t_per_layer": layer_t_stats,
            "beta_prefix_per_layer": (
                [round(float(v / n_valid_pairs), 5) for v in lam_pref_beta] if n_valid_pairs > 0 else None
            ),
            "beta_trigger_per_layer": (
                [round(float(v / n_valid_pairs), 5) for v in lam_trig_beta] if n_valid_pairs > 0 else None
            ),
            "w_prefix_per_layer": (
                [round(float(v / n_valid_pairs), 5) for v in lam_pref_w] if n_valid_pairs > 0 else None
            ),
            "w_trigger_per_layer": (
                [round(float(v / n_valid_pairs), 5) for v in lam_trig_w] if n_valid_pairs > 0 else None
            ),
        },
    }


# =============================================================================
# Diagnostic B1: Position-Bucketed 32K FineWeb-Edu Loss (All 5 Suite 1 Models)
# =============================================================================

@torch.no_grad()
def eval_position_bucketed_32k(
    model: nn.Module,
    model_key: str,
    val_arr: np.ndarray,
    device: torch.device,
    max_tokens: int = 262_144,
    stream_seg_len: int = 2048,
) -> dict[str, Any]:
    """Compute exact per-position-bucket NLL & PPL on 32,768-token FineWeb-Edu windows (L07)."""
    model.eval()
    L = 32768
    usable = min(len(val_arr) - 1, max_tokens)
    n_seqs = usable // L
    if n_seqs <= 0:
        raise ValueError(f"Not enough val tokens ({len(val_arr)}) for L={L}")

    bucket_nll = [0.0 for _ in POS_BUCKETS]
    bucket_cnt = [0 for _ in POS_BUCKETS]
    is_recurrent = model_key != "transformer"

    def _accumulate_segment(h_seg: torch.Tensor, y_seg: torch.Tensor, pos_offset: int) -> None:
        B_cur, S_cur, _ = h_seg.shape
        pos_losses = torch.empty((B_cur, S_cur), dtype=torch.float32, device=device)
        step_s = max(1, 2048 // max(1, B_cur))
        for s in range(0, S_cur, step_s):
            e = min(s + step_s, S_cur)
            logits = model.lm_head(h_seg[:, s:e, :]).float()
            loss_blk = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_seg[:, s:e].reshape(-1), reduction="none")
            if not torch.isfinite(loss_blk).all():
                raise FloatingPointError(f"Non-finite position-bucket loss in {model_key} at offset {pos_offset + s}")
            pos_losses[:, s:e] = loss_blk.view(B_cur, e - s)

        # L07: Float64 reduction directly from per-token losses
        pos_sum_cpu = pos_losses.sum(dim=0, dtype=torch.float64).cpu().numpy()
        for bi_idx, (_, lo, hi) in enumerate(POS_BUCKETS):
            ov_lo = max(lo, pos_offset)
            ov_hi = min(hi, pos_offset + S_cur)
            if ov_hi > ov_lo:
                bucket_nll[bi_idx] += float(pos_sum_cpu[ov_lo - pos_offset : ov_hi - pos_offset].sum())
                bucket_cnt[bi_idx] += B_cur * (ov_hi - ov_lo)

    if is_recurrent:
        bs = 2
        for start in range(0, n_seqs, bs):
            end = min(start + bs, n_seqs)
            cur_b = end - start
            seqs = np.stack([val_arr[i * L : i * L + L + 1] for i in range(start, end)], axis=0)
            states = model.init_states(cur_b, device=device)
            for seg_start in range(0, L, stream_seg_len):
                seg_end = min(seg_start + stream_seg_len, L)
                x = torch.from_numpy(seqs[:, seg_start:seg_end].astype(np.int64)).to(device, non_blocking=True)
                y = torch.from_numpy(seqs[:, seg_start + 1 : seg_end + 1].astype(np.int64)).to(device, non_blocking=True)
                with _autocast_ctx(device):
                    h, states = model.forward_hidden(x, states=states, detach_state=True, return_states=True)
                _accumulate_segment(h, y, pos_offset=seg_start)
    else:
        for i in range(n_seqs):
            seq = val_arr[i * L : i * L + L + 1]
            x = torch.from_numpy(seq[:-1].astype(np.int64)).unsqueeze(0).to(device)
            y = torch.from_numpy(seq[1:].astype(np.int64)).unsqueeze(0).to(device)
            with _autocast_ctx(device):
                h = model.forward_hidden(x)
            _accumulate_segment(h, y, pos_offset=0)
            del h, x, y

    buckets_out: dict[str, dict[str, float]] = {}
    tot_nll = 0.0
    tot_cnt = 0
    for (label, lo, hi), bn, bc in zip(POS_BUCKETS, bucket_nll, bucket_cnt):
        mean_l = bn / max(1, bc)
        buckets_out[label] = {
            "start": lo,
            "end": hi,
            "loss": round(mean_l, 5),
            "ppl": round(_safe_ppl(mean_l), 3),
            "tokens": bc,
        }
        tot_nll += bn
        tot_cnt += bc

    overall_loss = tot_nll / max(1, tot_cnt)
    return {
        "n_seqs": n_seqs,
        "total_tokens": tot_cnt,
        "overall_loss_exact": overall_loss,
        "overall_loss": round(overall_loss, 5),
        "overall_ppl": round(_safe_ppl(overall_loss), 3),
        "buckets": buckets_out,
    }


def _verify_32k_reference_consistency(
    model_key: str, pb: dict[str, Any], s1_json: dict[str, Any], v2_json: dict[str, Any], dry_run: bool
) -> None:
    """Verify full-precision 32K loss and sequence count strictly match Suite 1 JSON (H02, L07, L2-03)."""
    if dry_run:
        return
    ref_ent = _suite1_reference_entry(model_key, s1_json, v2_json)
    if ref_ent is None:
        raise RuntimeError(f"L2-03: Missing completed Suite 1 reference for 32K consistency check ({model_key})")
    ex32 = _as_dict(ref_ent.get("extrapolation")).get("32768")
    if not isinstance(ex32, dict) or "loss" not in ex32 or "n_seqs" not in ex32:
        raise RuntimeError(f"L2-03: Incomplete Suite 1 32K reference for {model_key}")
    ref_loss_raw = ex32["loss"]
    ref_n_seqs = ex32["n_seqs"]
    pb_n_seqs = pb.get("n_seqs")
    if type(ref_n_seqs) is not int or type(pb_n_seqs) is not int or pb_n_seqs != ref_n_seqs:
        raise RuntimeError(f"L3-01: 32K n_seqs mismatch for {model_key}: {pb_n_seqs!r} != {ref_n_seqs!r}")
    if "overall_loss_exact" not in pb:
        raise RuntimeError(f"L2-03: Missing full-precision overall_loss_exact in {model_key}")
    exact_loss_raw = pb["overall_loss_exact"]
    if not (_is_fin_num(ref_loss_raw) and _is_fin_num(exact_loss_raw)):
        raise ValueError(f"L9-02: Non-finite or overflowing 32K losses for {model_key}: exact={exact_loss_raw!r}, ref={ref_loss_raw!r}")
    ref_loss = float(ref_loss_raw)
    exact_loss = float(exact_loss_raw)
    diff = abs(exact_loss - ref_loss)
    pb["suite1_32k_loss_diff"] = round(diff, 6)
    if not math.isfinite(diff) or diff >= 5e-3:
        raise RuntimeError(f"32K loss cross-check mismatch for {model_key}: {exact_loss:.6f} vs {ref_loss:.6f} (diff={diff:.6f})")


# =============================================================================
# Diagnostic B2: Causal Spaced Needle-in-Filler Retrieval Probe (L08)
# =============================================================================

@torch.no_grad()
def _score_tail_per_sample(
    model: nn.Module,
    model_key: str,
    seqs_np: np.ndarray,
    score_start: int,
    device: torch.device,
    stream_seg_len: int = 2048,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Score tail positions [score_start, L-1) per sample. Returns (per_sample_mean_loss, per_sample_acc, n_targets_per_sample)."""
    n_samples, L_full = seqs_np.shape
    L_in = L_full - 1
    n_tgt = L_in - score_start
    is_recurrent = model_key != "transformer"
    bs = (4 if L_in <= 4096 else 2) if is_recurrent else (2 if L_in <= 4096 else 1)

    sample_losses = np.zeros(n_samples, dtype=np.float64)
    sample_accs = np.zeros(n_samples, dtype=np.float64)

    for start in range(0, n_samples, bs):
        end = min(start + bs, n_samples)
        cur_b = end - start
        batch = seqs_np[start:end]

        if is_recurrent:
            states = model.init_states(cur_b, device=device)
            h_slices = []
            for seg_start in range(0, L_in, stream_seg_len):
                seg_end = min(seg_start + stream_seg_len, L_in)
                x = torch.from_numpy(batch[:, seg_start:seg_end].astype(np.int64)).to(device, non_blocking=True)
                with _autocast_ctx(device):
                    h, states = model.forward_hidden(x, states=states, detach_state=True, return_states=True)
                if seg_end > score_start:
                    lo = max(0, score_start - seg_start)
                    h_slices.append(h[:, lo:, :])
            h_tail = torch.cat(h_slices, dim=1)
        else:
            x = torch.from_numpy(batch[:, :-1].astype(np.int64)).to(device, non_blocking=True)
            with _autocast_ctx(device):
                h = model.forward_hidden(x)
            h_tail = h[:, score_start:, :].clone()
            del h, x

        y_tail = torch.from_numpy(batch[:, score_start + 1 :].astype(np.int64)).to(device)
        assert h_tail.shape[1] == y_tail.shape[1] == n_tgt
        logits = model.lm_head(h_tail).float()
        tok_losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_tail.reshape(-1), reduction="none").view(cur_b, n_tgt)
        if not torch.isfinite(tok_losses).all():
            raise FloatingPointError(f"Non-finite needle retrieval loss in {model_key}")
        preds = logits.argmax(dim=-1)
        sample_losses[start:end] = tok_losses.mean(dim=1, dtype=torch.float64).cpu().numpy()
        sample_accs[start:end] = (preds == y_tail).float().mean(dim=1, dtype=torch.float64).cpu().numpy()
        del h_tail, y_tail, logits, tok_losses

    return sample_losses, sample_accs, n_tgt


def _has_4gram_overlap(filler: np.ndarray, needle_prefix: np.ndarray) -> bool:
    if len(filler) < len(needle_prefix):
        return False
    windows = np.lib.stride_tricks.sliding_window_view(filler, len(needle_prefix))
    return bool(np.any(np.all(windows == needle_prefix, axis=1)))


@torch.no_grad()
def eval_spaced_needle_retrieval(
    model: nn.Module,
    model_key: str,
    val_arr: np.ndarray,
    device: torch.device,
    distances: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384),
    needle_len: int = 64,
    n_samples: int = 16,
) -> dict[str, dict[str, Any]]:
    """Causal spaced copy/needle retrieval across natural FineWeb-Edu filler text (L08).

    Compares:
      - Primed   : [needle (64), filler[64:D] (D-64), needle (64)]
      - Unprimed : [filler[0:64] (64), filler[64:D] (D-64), needle (64)]
    Explicitly verifies ZERO 4-gram overlap of `needle[:4]` inside `filler` for every sample.
    """
    model.eval()
    half_split = 131_072
    # L3-02: Exact minimum token count required for at least 1 filler window of length max(distances)
    if len(val_arr) < half_split + max(distances):
        raise ValueError(f"Insufficient val tokens ({len(val_arr)}) for half_split={half_split} + max(D)={max(distances)}")

    out: dict[str, dict[str, Any]] = {}
    for D in distances:
        assert D >= needle_len
        primed_seqs = []
        unprimed_seqs = []
        # M2-06 FIX: Include final legal offset (+1) and enumerate sequentially with stride 1 (guaranteed cycle-free!)
        n_offsets = len(val_arr) - half_split - D + 1
        if n_offsets <= 0:
            raise ValueError(f"Insufficient filler tokens for D={D}: len={len(val_arr)}, half_split={half_split}")
        relocated_count = 0

        for i in range(n_samples):
            off_n = i * 4096
            assert off_n + needle_len < half_split
            needle = val_arr[off_n : off_n + needle_len]
            n_pref4 = needle[:4]

            base_off = (i * 7919) % n_offsets
            chosen_filler: np.ndarray | None = None
            for attempt in range(n_offsets):
                off_f = half_split + ((base_off + attempt) % n_offsets)
                cand = val_arr[off_f : off_f + D]
                if not _has_4gram_overlap(cand, n_pref4):
                    chosen_filler = cand
                    if attempt > 0:
                        relocated_count += 1
                    break
            if chosen_filler is None:
                raise RuntimeError(f"No prefix-4-gram-disjoint filler exists for sample {i} at D={D}")

            primed = np.concatenate([needle, chosen_filler[needle_len:], needle], axis=0)
            unprimed = np.concatenate([chosen_filler, needle], axis=0)
            assert len(primed) == D + needle_len and len(unprimed) == D + needle_len
            primed_seqs.append(primed)
            unprimed_seqs.append(unprimed)

        p_arr = np.stack(primed_seqs, axis=0)
        u_arr = np.stack(unprimed_seqs, axis=0)

        p_losses, p_accs, n_tgt = _score_tail_per_sample(model, model_key, p_arr, score_start=D, device=device)
        u_losses, u_accs, _ = _score_tail_per_sample(model, model_key, u_arr, score_start=D, device=device)
        gains = u_losses - p_losses
        gain_se: float | None = round(float(gains.std(ddof=1) / math.sqrt(n_samples)), 5) if n_samples > 1 else None

        out[str(D)] = {
            "distance": D,
            "filler_len": D - needle_len,
            "needle_len": needle_len,
            "n_samples": n_samples,
            "targets": n_samples * n_tgt,
            "zero_prefix4_overlap_verified": True,
            "relocated_fillers": relocated_count,
            "primed_loss": round(float(p_losses.mean()), 5),
            "unprimed_loss": round(float(u_losses.mean()), 5),
            "retrieval_gain_nats": round(float(gains.mean()), 5),
            "retrieval_gain_se": gain_se,
            "primed_acc": round(float(p_accs.mean()), 4),
            "unprimed_acc": round(float(u_accs.mean()), 4),
            "acc_gain": round(float((p_accs - u_accs).mean()), 4),
        }
    return out


# =============================================================================
# Diagnostic C: Verified Apples-to-Apples GPU 1 Suite 1 Efficiency Summary (H03/H04)
# =============================================================================

def collect_suite1_efficiency(s1_json: dict[str, Any], v2_json: dict[str, Any]) -> dict[str, Any]:
    """Collect Suite 1 efficiency metadata with completeness-before-uniqueness checks & honest timing labels (H2-02, H2-03, L6-02)."""
    s1_meta = _as_dict(_as_dict(s1_json).get("meta"))
    v2_meta = _as_dict(_as_dict(v2_json).get("meta"))
    gpu_s1 = _as_dict(s1_meta.get("gpu")).get("device_name")
    gpu_v2 = _as_dict(v2_meta.get("gpu")).get("device_name")
    cache_s1 = s1_meta.get("cache_hash")
    cache_v2 = v2_meta.get("cache_hash")

    entries: dict[str, Any] = {}
    v2_s1 = _as_dict(v2_json).get("suite1")
    if isinstance(v2_s1, dict) and v2_s1.get("status") == "done":
        r = v2_s1
        tr = r["train"]
        toks = int(tr["tokens_trained"])
        steady = float(tr["steady_tok_s"])
        entries["grn_v2a"] = {
            "gpu": gpu_v2,
            "cache_hash": cache_v2,
            "tokens_trained": toks,
            "seq_len": int(tr.get("seq_len", 1024)),
            "batch_tokens": int(tr.get("batch_tokens", 65536)),
            "compiled": True,
            "grad_checkpointing": False,
            "timing_protocol": "historical_standalone_v2a_no_midrun_resume_saves",
            "wall_time_s": tr["wall_time_s"],
            "wall_time_h": round(tr["wall_time_s"] / 3600.0, 3),
            "steady_rate_equivalent_h": round(toks / (steady * 3600.0), 3),
            "steady_tok_s": steady,
            "peak_vram_mb": tr["peak_vram_mb"],
            "val_ppl": r["val"]["val_ppl"],
            "ppl_32k": r["extrapolation"]["32768"]["ppl"],
            "wt103_ppl": r["wikitext103"]["ppl"],
            "lambada_ppl": r["lambada"]["ppl"],
            "lambada_acc": r["lambada"]["acc"],
        }
    s1_runs = _as_dict(_as_dict(s1_json).get("runs"))
    for m in ("grn", "gdn2", "falcon1", "transformer"):
        r = s1_runs.get(m)
        if isinstance(r, dict) and r.get("status") == "done":
            tr = r["train"]
            toks = int(tr["tokens_trained"])
            steady = float(tr["steady_tok_s"])
            # Cross-check per-run manifest GPU/cache against file metadata when present (H2-02, L7-01)
            man = _as_dict(r.get("manifest"))
            man_gpu = _as_dict(man.get("gpu")).get("device_name")
            man_cache = man.get("cache_hash")
            eff_gpu = man_gpu if (man_gpu and man_gpu == gpu_s1) else (None if man_gpu else gpu_s1)
            eff_cache = man_cache if (man_cache and man_cache == cache_s1) else (None if man_cache else cache_s1)
            entries[m] = {
                "gpu": eff_gpu,
                "cache_hash": eff_cache,
                "tokens_trained": toks,
                "seq_len": int(tr.get("seq_len", 1024)),
                "batch_tokens": int(tr.get("batch_tokens", 65536)),
                "compiled": bool(tr.get("compiled", False)),
                "grad_checkpointing": bool(tr.get("grad_checkpointing", False)),
                "timing_protocol": "historical_run_suite_steady_interval_includes_periodic_resume_io",
                "wall_time_s": tr["wall_time_s"],
                "wall_time_h": round(tr["wall_time_s"] / 3600.0, 3),
                "steady_rate_equivalent_h": round(toks / (steady * 3600.0), 3),
                "steady_tok_s": steady,
                "peak_vram_mb": tr["peak_vram_mb"],
                "val_ppl": r["val"]["val_ppl"],
                "ppl_32k": r["extrapolation"]["32768"]["ppl"],
                "wt103_ppl": r["wikitext103"]["ppl"],
                "lambada_ppl": r["lambada"]["ppl"],
                "lambada_acc": r["lambada"]["acc"],
            }

    same_gpu, verified_gpu = _verified_common_str([e.get("gpu") for e in entries.values()])
    same_cache, _ = _verified_common_str([e.get("cache_hash") for e in entries.values()])
    same_budget, verified_toks = _verified_common_int([e.get("tokens_trained") for e in entries.values()])
    same_proto, _ = _verified_common_str([e.get("timing_protocol") for e in entries.values()])

    return {
        "same_gpu_verified": same_gpu,
        "same_token_budget_verified": same_budget,
        "same_cache_verified": same_cache,
        "timing_protocol_identical": same_proto,
        "gpu_name": verified_gpu,
        "verified_tokens_trained": verified_toks,
        "models": entries,
    }


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX24_RE = re.compile(r"^[0-9a-f]{24}$")


CANONICAL_NEEDLE_DISTANCES: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384)
CANONICAL_NEEDLE_LEN = 64
CANONICAL_NEEDLE_SAMPLES = 16
CANONICAL_GATE_VAL_SEQS = 64
CANONICAL_GATE_LAM_N = 512
CANONICAL_POS_MAX_TOKENS = 262_144


def validate_diagnostic_probe(
    rec: Any,
    model_key: str,
    expected_probe: str,
    expected_shared: dict[str, Any],
    s1_json: dict[str, Any] | None,
    v2_json: dict[str, Any] | None,
    expected_sha: str | None = None,
    expected_fp: str | None = None,
) -> str:
    """Single shared validator for diagnostic probes across cache invalidation, reuse, and publication (H4-01..H5-01, M5-03, L5-01)."""
    label = f"{expected_probe}[{model_key}]"
    if not isinstance(rec, dict):
        raise ValueError(f"H4-01: Malformed diagnostic record {label}")
    fp = rec.get("fingerprint")
    payload = rec.get("fingerprint_payload")
    sha = rec.get("checkpoint_sha256")
    bp = rec.get("base_provenance")
    if not (isinstance(fp, str) and _HEX24_RE.fullmatch(fp)):
        raise ValueError(f"H4-01: Invalid 24-hex fingerprint in {label}: {fp!r}")
    if not (isinstance(sha, str) and _HEX64_RE.fullmatch(sha)):
        raise ValueError(f"H4-01: Invalid 64-hex checkpoint_sha256 in {label}: {sha!r}")
    if expected_sha is not None and sha != expected_sha:
        raise ValueError(f"H4-01: Checkpoint SHA-256 mismatch in {label}: {sha} != {expected_sha}")
    if expected_fp is not None and fp != expected_fp:
        raise ValueError(f"H4-01: Expected fingerprint mismatch in {label}: {fp} != {expected_fp}")
    if not isinstance(payload, dict) or payload.get("probe") != expected_probe or payload.get("dry_run") is not False:
        raise ValueError(f"H4-01: Invalid or dry-run fingerprint_payload in {label}")

    recomp = _make_fingerprint(payload)
    if recomp != fp:
        raise ValueError(f"H4-01: Recomputed fingerprint mismatch in {label}: {recomp} != {fp}")

    if bp != expected_shared:
        raise ValueError(f"H4-01: Stale base_provenance mismatch in {label}: {bp} != {expected_shared}")
    for k in ("source_hash", "cache_hash", "precision", "gpu_name"):
        if payload.get(k) != expected_shared.get(k):
            raise ValueError(f"H4-01: Payload {k!r} mismatch in {label}: {payload.get(k)!r} != {expected_shared.get(k)!r}")

    # H5-01 + H6-01 FIX: Independently enforce canonical production probe parameters AND nested result contents!
    if expected_probe == "gate_mechanics":
        if payload.get("n_val_seqs") != CANONICAL_GATE_VAL_SEQS or payload.get("n_lam") != CANONICAL_GATE_LAM_N:
            raise ValueError(
                f"H5-01: Non-canonical gate_mechanics params in {label}: "
                f"n_val_seqs={payload.get('n_val_seqs')!r}, n_lam={payload.get('n_lam')!r}"
            )
        # M8-01 + L9-03 FIX: Exact canonical rho_init equality + full scalar/array & matrix reconciliation!
        exp_rho0 = round(1.0 / (1.0 + math.exp(2.0)), 4)
        if (
            rec.get("n_val_seqs") != CANONICAL_GATE_VAL_SEQS
            or rec.get("val_tokens") != CANONICAL_GATE_VAL_SEQS * 1024
            or not _is_fin_num(rec.get("rho_init"))
            or float(rec["rho_init"]) != exp_rho0
        ):
            raise ValueError(f"L9-03: Invalid top-level gate_mechanics fields or rho_init in {label}")
        fw = rec.get("fineweb")
        lm = rec.get("lambada")
        if not (isinstance(fw, dict) and isinstance(lm, dict)):
            raise ValueError(f"H5-01: Missing fineweb/lambada sections in {label}")
        for k in ("rho_overall_mean", "beta_overall_mean", "w_overall_mean", "w_channel_std_overall"):
            if not _is_fin_num(fw.get(k)) or not (0.0 <= float(fw[k]) <= 1.0):
                raise ValueError(f"H6-01: Missing, non-finite, or out-of-range fineweb.{k} in {label}")
        for k in ("rho_induction_mean", "rho_non_induction_mean"):
            v_opt = fw.get(k)
            if v_opt is not None and (not _is_fin_num(v_opt) or not (0.0 <= float(v_opt) <= 1.0)):
                raise ValueError(f"M8-01: Invalid fineweb.{k} in {label}: {v_opt!r}")
        for k in ("beta_w_corr_within_head_mean", "beta_w_pearson_corr_global"):
            v_opt = fw.get(k)
            if v_opt is not None and (not _is_fin_num(v_opt) or not (-1.0 <= float(v_opt) <= 1.0)):
                raise ValueError(f"M8-01: Invalid correlation fineweb.{k} in {label}: {v_opt!r}")
        for k in ("rho_per_layer", "beta_per_layer", "w_mean_per_layer", "w_channel_std_per_layer"):
            if not _is_fin_list(fw.get(k), 12) or not all(0.0 <= float(v) <= 1.0 for v in fw[k]):
                raise ValueError(f"H6-01: Missing or invalid 12-layer fineweb.{k} in {label}")
        for k in ("rho_induction_per_layer", "rho_non_induction_per_layer"):
            arr_opt = fw.get(k)
            if arr_opt is not None and (not _is_fin_list(arr_opt, 12) or not all(0.0 <= float(v) <= 1.0 for v in arr_opt)):
                raise ValueError(f"M7-01: Invalid optional 12-layer fineweb.{k} in {label}")
        # M9-01 FIX: Reconcile scalar FineWeb means against their 12-layer arrays!
        for sk, ak in (
            ("rho_overall_mean", "rho_per_layer"),
            ("beta_overall_mean", "beta_per_layer"),
            ("w_overall_mean", "w_mean_per_layer"),
            ("w_channel_std_overall", "w_channel_std_per_layer"),
            ("rho_induction_mean", "rho_induction_per_layer"),
            ("rho_non_induction_mean", "rho_non_induction_per_layer"),
        ):
            sv, av = fw.get(sk), fw.get(ak)
            if (sv is None) != (av is None):
                raise ValueError(f"M9-01: Nullability mismatch between fineweb.{sk} and fineweb.{ak} in {label}")
            if sv is not None and av is not None and abs(float(sv) - float(np.mean(av))) > 1e-4:
                raise ValueError(f"M9-01: fineweb.{sk} ({sv}) contradicts mean(fineweb.{ak}) ({float(np.mean(av)):.5f}) in {label}")
        hl_mat = fw.get("half_life_tokens_layer_head")
        if (
            not isinstance(hl_mat, list) or len(hl_mat) != 12
            or not all(isinstance(row, list) and len(row) == 12 and all((v is None) or (_is_fin_num(v) and float(v) > 0.0) for v in row) for row in hl_mat)
        ):
            raise ValueError(f"H6-01: Invalid 12x12 half_life_tokens_layer_head in {label}")
        # M9-02 FIX: Reconcile half_life_tokens_min/max and infinite_half_life_heads directly from the 12x12 matrix!
        flat_hl = [v for row in hl_mat for v in row]
        exp_inf = sum(1 for v in flat_hl if v is None)
        fin_hl = [float(v) for v in flat_hl if v is not None]
        if type(fw.get("infinite_half_life_heads")) is not int or fw["infinite_half_life_heads"] != exp_inf:
            raise ValueError(f"M9-02: infinite_half_life_heads ({fw.get('infinite_half_life_heads')!r}) != matrix count ({exp_inf}) in {label}")
        hl_min, hl_max = fw.get("half_life_tokens_min"), fw.get("half_life_tokens_max")
        if not fin_hl:
            if hl_min is not None or hl_max is not None:
                raise ValueError(f"M9-02: Expected None half_life min/max for all-infinite matrix in {label}")
        else:
            if not (_is_fin_num(hl_min) and _is_fin_num(hl_max)) or abs(float(hl_min) - min(fin_hl)) > 0.02 or abs(float(hl_max) - max(fin_hl)) > 0.02:
                raise ValueError(
                    f"M9-02: half_life min/max ({hl_min!r}, {hl_max!r}) contradicts matrix extrema ({min(fin_hl):.2f}, {max(fin_hl):.2f}) in {label}"
                )
        # M7-01 + M8-01 + M9-01 FIX: Enforce LAMBADA passage bounds & reconcile scalar means against 12-layer arrays!
        if (
            lm.get("n_passages_total") != CANONICAL_GATE_LAM_N
            or type(lm.get("n_valid_pairs")) is not int
            or not (0 < lm["n_valid_pairs"] <= CANONICAL_GATE_LAM_N)
        ):
            raise ValueError(f"M7-01: Invalid lambada passage counts in {label}: {lm.get('n_valid_pairs')!r}/{lm.get('n_passages_total')!r}")
        for k in ("rho_prefix_mean", "rho_trigger_mean"):
            if not _is_fin_num(lm.get(k)) or not (0.0 <= float(lm[k]) <= 1.0):
                raise ValueError(f"M8-01: Invalid lambada.{k} in {label}: {lm.get(k)!r}")
        if not _is_fin_num(lm.get("rho_paired_diff_mean")) or abs(float(lm["rho_paired_diff_mean"]) - (float(lm["rho_trigger_mean"]) - float(lm["rho_prefix_mean"]))) > 2e-4:
            raise ValueError(f"M8-01: lambada.rho_paired_diff_mean inconsistent with trigger - prefix in {label}")
        if lm.get("rho_paired_t_stat") is not None and not _is_fin_num(lm.get("rho_paired_t_stat")):
            raise ValueError(f"M8-01: Non-finite lambada.rho_paired_t_stat in {label}")
        if (
            not _is_fin_list(lm.get("rho_trigger_per_layer"), 12)
            or not _is_fin_list(lm.get("rho_prefix_per_layer"), 12)
            or not all(0.0 <= float(v) <= 1.0 for v in lm["rho_trigger_per_layer"] + lm["rho_prefix_per_layer"])
        ):
            raise ValueError(f"H6-01: Missing or invalid 12-layer lambada rho arrays in {label}")
        if abs(float(lm["rho_trigger_mean"]) - float(np.mean(lm["rho_trigger_per_layer"]))) > 1e-4:
            raise ValueError(f"M9-01: lambada.rho_trigger_mean contradicts mean(rho_trigger_per_layer) in {label}")
        if abs(float(lm["rho_prefix_mean"]) - float(np.mean(lm["rho_prefix_per_layer"]))) > 1e-4:
            raise ValueError(f"M9-01: lambada.rho_prefix_mean contradicts mean(rho_prefix_per_layer) in {label}")
    elif expected_probe == "position_bucketed_32k":
        exp_b = [list(b) for b in POS_BUCKETS]
        if payload.get("max_tokens") != CANONICAL_POS_MAX_TOKENS or payload.get("buckets") != exp_b:
            raise ValueError(f"H5-01: Non-canonical position_bucketed_32k params in {label}")
        rec_b = rec.get("buckets")
        if not isinstance(rec_b, dict) or set(rec_b.keys()) != {b[0] for b in POS_BUCKETS}:
            raise ValueError(f"H5-01: Incomplete position buckets in {label}")
        rec_n_seqs_pre = rec.get("n_seqs")
        if type(rec_n_seqs_pre) is not int or rec_n_seqs_pre <= 0:
            raise ValueError(f"H6-01: Invalid n_seqs in {label}: {rec_n_seqs_pre!r}")
        for b_lbl, b_lo, b_hi in POS_BUCKETS:
            b_ent = rec_b.get(b_lbl)
            if (
                not isinstance(b_ent, dict)
                or b_ent.get("start") != b_lo
                or b_ent.get("end") != b_hi
                or type(b_ent.get("tokens")) is not int
                or b_ent["tokens"] != rec_n_seqs_pre * (b_hi - b_lo)
                or not _is_fin_num(b_ent.get("loss"))
                or not _is_fin_num(b_ent.get("ppl"))
                or not (0.0 <= float(b_ent["loss"]) < 700.0)
                or float(b_ent["ppl"]) <= 0.0
            ):
                raise ValueError(f"H6-01: Malformed or incomplete position bucket {b_lbl!r} in {label}")
            # H7-01 FIX: Enforce rounding-aware mathematical consistency between bucket loss and bucket PPL!
            exp_bppl = math.exp(float(b_ent["loss"]))
            if abs(float(b_ent["ppl"]) - exp_bppl) > max(0.01, 5e-4 * exp_bppl):
                raise ValueError(
                    f"H7-01: Bucket {b_lbl!r} PPL ({b_ent['ppl']}) inconsistent with loss ({b_ent['loss']}, exp={exp_bppl:.3f}) in {label}"
                )
    elif expected_probe == "spaced_needle_retrieval":
        if (
            payload.get("distances") != list(CANONICAL_NEEDLE_DISTANCES)
            or payload.get("needle_len") != CANONICAL_NEEDLE_LEN
            or payload.get("n_samples") != CANONICAL_NEEDLE_SAMPLES
        ):
            raise ValueError(
                f"H5-01: Non-canonical spaced_needle_retrieval params in {label}: "
                f"distances={payload.get('distances')!r}, needle_len={payload.get('needle_len')!r}, n_samples={payload.get('n_samples')!r}"
            )
        rec_d = rec.get("distances")
        if not isinstance(rec_d, dict) or set(rec_d.keys()) != {str(d) for d in CANONICAL_NEEDLE_DISTANCES}:
            raise ValueError(f"H5-01: Incomplete needle retrieval distances in {label}")
        for d_val in CANONICAL_NEEDLE_DISTANCES:
            d_ent = rec_d.get(str(d_val))
            if (
                not isinstance(d_ent, dict)
                or d_ent.get("distance") != d_val
                or d_ent.get("filler_len") != d_val - CANONICAL_NEEDLE_LEN
                or d_ent.get("needle_len") != CANONICAL_NEEDLE_LEN
                or d_ent.get("n_samples") != CANONICAL_NEEDLE_SAMPLES
                or d_ent.get("targets") != CANONICAL_NEEDLE_SAMPLES * (CANONICAL_NEEDLE_LEN - 1)
                or d_ent.get("zero_prefix4_overlap_verified") is not True
                or not all(
                    _is_fin_num(d_ent.get(k))
                    for k in ("primed_loss", "unprimed_loss", "retrieval_gain_nats", "retrieval_gain_se", "primed_acc", "unprimed_acc", "acc_gain")
                )
            ):
                raise ValueError(f"H6-01: Malformed or non-canonical retrieval entry D={d_val} in {label}")
            # H7-01 FIX: Enforce metric bounds & rounding-aware algebraic identities for retrieval gain and acc gain!
            pl, ul, rg, se = float(d_ent["primed_loss"]), float(d_ent["unprimed_loss"]), float(d_ent["retrieval_gain_nats"]), float(d_ent["retrieval_gain_se"])
            pa, ua, ag = float(d_ent["primed_acc"]), float(d_ent["unprimed_acc"]), float(d_ent["acc_gain"])
            if pl < 0.0 or ul < 0.0 or se < 0.0 or not (0.0 <= pa <= 1.0 and 0.0 <= ua <= 1.0):
                raise ValueError(f"H7-01: Out-of-bounds retrieval metrics at D={d_val} in {label}")
            if abs(rg - (ul - pl)) > 2e-4:
                raise ValueError(f"H7-01: retrieval_gain_nats ({rg}) != unprimed - primed ({ul - pl:.5f}) at D={d_val} in {label}")
            if abs(ag - (pa - ua)) > 2e-3:
                raise ValueError(f"H7-01: acc_gain ({ag}) != primed_acc - unprimed_acc ({pa - ua:.4f}) at D={d_val} in {label}")
    else:
        raise ValueError(f"H5-01: Unknown probe {expected_probe!r}")

    ck_p = payload.get("checkpoint")
    if not isinstance(ck_p, dict):
        raise ValueError(f"H4-01: Missing checkpoint metadata in payload of {label}")
    if ck_p.get("mixer") != model_key:
        raise ValueError(f"H4-01: Payload checkpoint mixer mismatch in {label}: {ck_p.get('mixer')!r} != {model_key!r}")
    if ck_p.get("checkpoint_sha256") != sha:
        raise ValueError(f"H4-01: Payload checkpoint_sha256 disagrees with record digest in {label}")

    # H4-02 + L4-02 + L5-01: Null-safe type-checked external Suite 1 reference binding!
    if model_key == "grn_v2a":
        ref_file = v2_json if isinstance(v2_json, dict) else None
        ref_ent = ref_file.get("suite1") if ref_file is not None else None
    else:
        ref_file = s1_json if isinstance(s1_json, dict) else None
        runs_dict = ref_file.get("runs") if ref_file is not None else None
        ref_ent = runs_dict.get(model_key) if isinstance(runs_dict, dict) else None

    if not (isinstance(ref_file, dict) and isinstance(ref_ent, dict) and ref_ent.get("status") == "done"):
        raise ValueError(f"H4-02: Missing completed external Suite 1 reference for {label}")

    ref_meta = ref_file.get("meta")
    if not isinstance(ref_meta, dict):
        raise ValueError(f"L5-01: Missing or null meta dict in external Suite 1 reference for {label}")
    ref_cache = ref_meta.get("cache_hash")
    if not (isinstance(ref_cache, str) and ref_cache == expected_shared.get("cache_hash")):
        raise ValueError(f"H4-02: External Suite 1 cache_hash mismatch for {label}: {ref_cache!r} != {expected_shared.get('cache_hash')!r}")

    ref_mhash = ref_ent.get("manifest_hash")
    ck_mhash = ck_p.get("checkpoint_manifest_hash")
    if model_key != "grn_v2a":
        if not (isinstance(ref_mhash, str) and ref_mhash.strip() and ck_mhash == ref_mhash):
            raise ValueError(f"H4-01: External baseline manifest_hash mismatch for {label}: {ck_mhash!r} != {ref_mhash!r}")
    elif ref_mhash is not None and ck_mhash != ref_mhash:
        raise ValueError(f"H4-01: External v2a manifest_hash mismatch for {label}: {ck_mhash!r} != {ref_mhash!r}")

    ref_sha = ref_ent.get("checkpoint_sha256")
    if ref_sha is not None and sha != ref_sha:
        raise ValueError(f"H4-01: External checkpoint_sha256 mismatch for {label}: {sha} != {ref_sha}")

    if expected_probe == "position_bucketed_32k":
        extrap_dict = ref_ent.get("extrapolation")
        if not isinstance(extrap_dict, dict):
            raise ValueError(f"L5-01: Missing or null extrapolation dict in external Suite 1 reference for {label}")
        ex32 = extrap_dict.get("32768")
        if not isinstance(ex32, dict) or "loss" not in ex32 or "n_seqs" not in ex32:
            raise ValueError(f"H4-02: Incomplete external Suite 1 32K reference for {label}")
        ref_n_seqs = ex32["n_seqs"]
        rec_n_seqs = rec.get("n_seqs")
        if type(ref_n_seqs) is not int or ref_n_seqs <= 0 or type(rec_n_seqs) is not int or rec_n_seqs != ref_n_seqs:
            raise ValueError(f"H4-02: 32K n_seqs mismatch for {label}: {rec_n_seqs!r} != {ref_n_seqs!r}")
        ref_loss = ex32.get("loss")
        cur_loss = rec.get("overall_loss_exact")
        # L8-01 FIX: Guard BOTH external and recorded overall losses with overflow-safe _is_fin_num()!
        if not (_is_fin_num(ref_loss) and _is_fin_num(cur_loss)) or abs(float(cur_loss) - float(ref_loss)) >= 5e-3:
            raise ValueError(f"H4-02: External Suite 1 32K loss binding failed for {label}: {cur_loss!r} vs {ref_loss!r}")
        # H8-01 FIX: Reconcile token-weighted bucket mean loss against externally verified overall_loss_exact!
        rec_b = rec["buckets"]
        w_loss_sum = sum(int(rec_b[b_lbl]["tokens"]) * float(rec_b[b_lbl]["loss"]) for b_lbl, _, _ in POS_BUCKETS)
        w_tok_sum = sum(int(rec_b[b_lbl]["tokens"]) for b_lbl, _, _ in POS_BUCKETS)
        if w_tok_sum <= 0 or abs((w_loss_sum / w_tok_sum) - float(cur_loss)) > 2e-4:
            raise ValueError(
                f"H8-01: Token-weighted bucket loss ({w_loss_sum / max(1, w_tok_sum):.6f}) contradicts "
                f"overall_loss_exact ({float(cur_loss):.6f}) in {label}"
            )
        # M5-03 + L6-01 FIX: Require exact equality with deterministically rounded expected PPL!
        exp_ppl = round(_safe_ppl(float(cur_loss)), 3)
        rec_ppl = rec.get("overall_ppl")
        if not _is_fin_num(rec_ppl) or float(rec_ppl) != exp_ppl:
            raise ValueError(f"L6-01: overall_ppl ({rec_ppl!r}) != exact rounded expected ({exp_ppl})")

    return sha


def _invalidate_stale_diagnostics(
    data: dict[str, Any],
    shared_prov: dict[str, Any],
    requested_models: list[str],
    s1_json: dict[str, Any],
    v2_json: dict[str, Any],
    dry_run: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(published_data, reuse_candidates)` separating validated retained bundles from unvalidated requested cache (M6-01, L6-02)."""
    prev_meta = _as_dict(_as_dict(data).get("meta"))
    prev_shared = {
        "source_hash": prev_meta.get("source_hash"),
        "cache_hash": prev_meta.get("cache_hash"),
        "precision": prev_meta.get("precision"),
        "gpu_name": _as_dict(prev_meta.get("gpu")).get("device_name"),
    }
    empty_pub: dict[str, Any] = {"position_bucketed_32k": {}, "spaced_needle_retrieval": {}}
    empty_reuse: dict[str, Any] = {"position_bucketed_32k": {}, "spaced_needle_retrieval": {}, "v2a_gate_mechanics": None}
    if dry_run or prev_meta.get("dry_run") is not False or prev_shared != shared_prov:
        return empty_pub, empty_reuse

    req_set = set(requested_models)
    raw_pos = _as_dict(_as_dict(data).get("position_bucketed_32k"))
    raw_ndl = _as_dict(_as_dict(data).get("spaced_needle_retrieval"))
    raw_gm = _as_dict(data).get("v2a_gate_mechanics")

    # Separate reuse candidates ONLY for requested models (never published until re-validated per model!)
    reuse_candidates = {
        "position_bucketed_32k": {m: raw_pos[m] for m in req_set if m in raw_pos},
        "spaced_needle_retrieval": {m: raw_ndl[m] for m in req_set if m in raw_ndl},
        "v2a_gate_mechanics": raw_gm if "grn_v2a" in req_set else None,
    }

    def _probe_ok(rec: Any, model_key: str, probe_name: str, disk_sha: str | None) -> bool:
        if disk_sha is None:
            return False
        try:
            validate_diagnostic_probe(
                rec, model_key, probe_name, shared_prov, s1_json, v2_json, expected_sha=disk_sha
            )
            return True
        except ValueError:
            return False

    pub_pos: dict[str, Any] = {}
    pub_ndl: dict[str, Any] = {}
    pub_gm: dict[str, Any] | None = None
    retained_models = (set(raw_pos.keys()) | set(raw_ndl.keys())) - req_set
    retained_shas: dict[str, str] = {}
    for rm in retained_models:
        ckpt_path = CKPT_DIR / f"suite1_{rm}.pt"
        disk_sha = _sha256_file(ckpt_path) if ckpt_path.exists() else None
        p_ok = _probe_ok(raw_pos.get(rm), rm, "position_bucketed_32k", disk_sha)
        n_ok = _probe_ok(raw_ndl.get(rm), rm, "spaced_needle_retrieval", disk_sha)
        g_ok = True if rm != "grn_v2a" else _probe_ok(raw_gm, rm, "gate_mechanics", disk_sha)
        if p_ok and n_ok and g_ok:
            assert disk_sha is not None
            pub_pos[rm] = raw_pos[rm]
            pub_ndl[rm] = raw_ndl[rm]
            if rm == "grn_v2a" and isinstance(raw_gm, dict):
                pub_gm = raw_gm
            retained_shas[rm] = disk_sha

    # M5-02 FIX: Drop any retained unrequested models sharing a duplicate checkpoint SHA-256!
    sha_counts: dict[str, int] = {}
    for sh in retained_shas.values():
        sha_counts[sh] = sha_counts.get(sh, 0) + 1
    for rm, sh in retained_shas.items():
        if sha_counts[sh] > 1:
            pub_pos.pop(rm, None)
            pub_ndl.pop(rm, None)
            if rm == "grn_v2a":
                pub_gm = None

    published: dict[str, Any] = {"position_bucketed_32k": pub_pos, "spaced_needle_retrieval": pub_ndl}
    if pub_gm is not None:
        published["v2a_gate_mechanics"] = pub_gm
    return published, reuse_candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-cost Suite 1 mechanistic & long-range diagnostics")
    parser.add_argument("--models", nargs="+", choices=list(SUITE1_MODELS), default=list(SUITE1_MODELS))
    parser.add_argument("--dry-run", action="store_true", help="Fast smoke test (fewer samples/shorter distances)")
    parser.add_argument("--allow-any-gpu", action="store_true")
    args = parser.parse_args()

    device = setup_and_verify_gpu("gpu1", allow_any_gpu=args.allow_any_gpu)
    cache_hash = verify_cache_manifest(CACHE_DIR)
    diag_src_hash = _compute_diag_source_hash()
    gpu_prov = _gpu_provenance(device)
    precision_str = "cuda_bf16_amp_fp32_scan" if device.type == "cuda" else "cpu_fp32"
    shared_prov = {
        "source_hash": diag_src_hash,
        "cache_hash": cache_hash,
        "precision": precision_str,
        "gpu_name": gpu_prov.get("device_name", "cpu"),
    }

    _, val_arr, _, lambada_items = load_cached_tokens(CACHE_DIR)
    s1_json = load_json(RESULTS_DIR / "suite1.json")
    v2_json = load_json(RESULTS_DIR / "grn_v2a_validation.json")

    out_path = RESULTS_DIR / ("diagnostics_suite1_dryrun.json" if args.dry_run else "diagnostics_suite1.json")
    raw_existing = load_json(out_path)
    data, reuse_cand = _invalidate_stale_diagnostics(raw_existing, shared_prov, args.models, s1_json, v2_json, args.dry_run)
    data["meta"] = {
        "gpu": gpu_prov,
        "source_hash": diag_src_hash,
        "cache_hash": cache_hash,
        "precision": precision_str,
        "dry_run": args.dry_run,
    }
    pos_out = data.setdefault("position_bucketed_32k", {})
    ndl_out = data.setdefault("spaced_needle_retrieval", {})

    def _can_reuse_probe(rec: Any, model_key: str, probe_name: str, exp_sha: str, exp_fp: str) -> bool:
        if args.dry_run:
            return False
        try:
            validate_diagnostic_probe(
                rec, model_key, probe_name, shared_prov, s1_json, v2_json,
                expected_sha=exp_sha, expected_fp=exp_fp,
            )
            return True
        except ValueError:
            return False

    t_all = time.time()
    for m in args.models:
        print(f"\n================ DIAGNOSTICS: {m} ================", flush=True)
        model, ck_meta = load_suite1_checkpoint(m, device, s1_json, v2_json, dry_run=args.dry_run)
        ckpt_sha = ck_meta["checkpoint_sha256"]
        base_fp_fields = {
            **shared_prov,
            "gpu_uuid": gpu_prov.get("gpu_uuid"),
            "checkpoint": ck_meta,
            "dry_run": args.dry_run,
        }

        # H2-01 + M6-01: Read reuse candidates ONLY from isolated `reuse_cand`; publish only validated bundles!
        bundle_gm: dict[str, Any] | None = None
        if m == "grn_v2a":
            n_val = 8 if args.dry_run else CANONICAL_GATE_VAL_SEQS
            lam_sub = lambada_items[:32] if args.dry_run else lambada_items
            gate_payload = {**base_fp_fields, "probe": "gate_mechanics", "n_val_seqs": n_val, "n_lam": len(lam_sub)}
            gate_fp = _make_fingerprint(gate_payload)
            existing_gm = reuse_cand.get("v2a_gate_mechanics")
            if _can_reuse_probe(existing_gm, m, "gate_mechanics", ckpt_sha, gate_fp):
                bundle_gm = existing_gm
                print(f"  [Gate Mechanics {m}] Reusing verified cached result (fp={gate_fp[:12]})", flush=True)
            else:
                t0 = time.time()
                bundle_gm = run_v2a_gate_diagnostics(model, val_arr, lam_sub, device, n_val_seqs=n_val)
                bundle_gm["fingerprint"] = gate_fp
                bundle_gm["fingerprint_payload"] = gate_payload
                bundle_gm["checkpoint_sha256"] = ckpt_sha
                bundle_gm["identity_verification"] = ck_meta["identity_verification"]
                bundle_gm["base_provenance"] = shared_prov
                fw = bundle_gm["fineweb"]
                lm = bundle_gm["lambada"]
                print(
                    f"  [Gate Mechanics {m}] ({time.time()-t0:.1f}s) "
                    f"| rho: ind={fw['rho_induction_mean']} non={fw['rho_non_induction_mean']} "
                    f"LAM_pref={lm['rho_prefix_mean']} LAM_trig={lm['rho_trigger_mean']} (t={lm['rho_paired_t_stat']}) "
                    f"| half-life=[{fw['half_life_tokens_min']}, {fw['half_life_tokens_max']}] tok "
                    f"| within_head_r={fw['beta_w_corr_within_head_mean']} pooled_r={fw['beta_w_pearson_corr_global']}",
                    flush=True,
                )

        max_tok = 32_768 if args.dry_run else CANONICAL_POS_MAX_TOKENS
        pos_payload = {**base_fp_fields, "probe": "position_bucketed_32k", "max_tokens": max_tok, "buckets": [list(b) for b in POS_BUCKETS]}
        pos_fp = _make_fingerprint(pos_payload)
        existing_pb = reuse_cand["position_bucketed_32k"].get(m)
        if _can_reuse_probe(existing_pb, m, "position_bucketed_32k", ckpt_sha, pos_fp):
            _verify_32k_reference_consistency(m, existing_pb, s1_json, v2_json, args.dry_run)
            bundle_pb = existing_pb
            print(f"  [32K Buckets {m}] Reusing verified cached result (fp={pos_fp[:12]})", flush=True)
        else:
            t0 = time.time()
            bundle_pb = eval_position_bucketed_32k(model, m, val_arr, device, max_tokens=max_tok)
            _verify_32k_reference_consistency(m, bundle_pb, s1_json, v2_json, args.dry_run)
            bundle_pb["fingerprint"] = pos_fp
            bundle_pb["fingerprint_payload"] = pos_payload
            bundle_pb["checkpoint_sha256"] = ckpt_sha
            bundle_pb["identity_verification"] = ck_meta["identity_verification"]
            bundle_pb["base_provenance"] = shared_prov
            b_str = " | ".join(f"{k}:{v['ppl']:.2f}" for k, v in bundle_pb["buckets"].items())
            print(f"  [32K Buckets {m}] ({time.time()-t0:.1f}s) overall={bundle_pb['overall_ppl']:.2f} | {b_str}", flush=True)

        dists = (512, 2048) if args.dry_run else CANONICAL_NEEDLE_DISTANCES
        n_s = 4 if args.dry_run else CANONICAL_NEEDLE_SAMPLES
        ndl_payload = {**base_fp_fields, "probe": "spaced_needle_retrieval", "distances": list(dists), "needle_len": CANONICAL_NEEDLE_LEN, "n_samples": n_s}
        ndl_fp = _make_fingerprint(ndl_payload)
        existing_nr = reuse_cand["spaced_needle_retrieval"].get(m)
        if _can_reuse_probe(existing_nr, m, "spaced_needle_retrieval", ckpt_sha, ndl_fp):
            bundle_nr = existing_nr
            print(f"  [Needle Retrieval {m}] Reusing verified cached result (fp={ndl_fp[:12]})", flush=True)
        else:
            t0 = time.time()
            nr = eval_spaced_needle_retrieval(model, m, val_arr, device, distances=dists, needle_len=CANONICAL_NEEDLE_LEN, n_samples=n_s)
            bundle_nr = {
                "fingerprint": ndl_fp,
                "fingerprint_payload": ndl_payload,
                "checkpoint_sha256": ckpt_sha,
                "identity_verification": ck_meta["identity_verification"],
                "base_provenance": shared_prov,
                "distances": nr,
            }
            n_str = " | ".join(
                f"D={d}:+{v['retrieval_gain_nats']:.2f}" + (f"±{v['retrieval_gain_se']:.2f}" if v['retrieval_gain_se'] is not None else "") + f"n({v['primed_acc']*100:.1f}%)"
                for d, v in nr.items()
            )
            print(f"  [Needle Retrieval {m}] ({time.time()-t0:.1f}s) {n_str}", flush=True)

        # M5-02: Pre-save uniqueness check — reject if checkpoint digest duplicates another model's digest!
        for other_m, other_rec in pos_out.items():
            if other_m != m and isinstance(other_rec, dict) and other_rec.get("checkpoint_sha256") == ckpt_sha:
                raise RuntimeError(f"M5-02: Checkpoint SHA-256 collision between {m} and {other_m}: {ckpt_sha}")

        # Atomic per-model bundle publication (H2-01)
        if bundle_gm is not None:
            data["v2a_gate_mechanics"] = bundle_gm
        pos_out[m] = bundle_pb
        ndl_out[m] = bundle_nr
        data["suite1_efficiency"] = collect_suite1_efficiency(s1_json, v2_json)
        save_json_atomic(out_path, data)

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n=== ALL SUITE 1 DIAGNOSTICS COMPLETE ({time.time()-t_all:.1f}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()

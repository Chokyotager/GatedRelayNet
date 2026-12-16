"""Experiment 3 — Bank-Specific Causal Interventions on Trained GRN-v3 Checkpoints.

Applies zero-parameter, evaluation-mode causal interventions immediately BEFORE `out_proj`
(after per-head RMSNorm and `SiLU(out_gate)`), leaving the intervened layer's own recurrent
state update untouched (while allowing downstream layers to observe the intervened residual
stream), to test whether trained Relay (heads 0..5) and Semantic (heads 6..11) banks exhibit
functionally differentiated contributions beyond general degradation or activation scale.

Intervention Conditions (predetermined RNG masks, identical evaluation examples across all arms):
  A. `intact`: unmodified checkpoint
  B. `ablate_all_relay`: zero heads 0..5 in all 12 layers
  C. `ablate_all_semantic`: zero heads 6..11 in all 12 layers
  D. `ablate_random6`: zero 6 random heads/layer across 20 predetermined masks
  E. `ablate_balanced_3r3s`: zero 3 random Relay + 3 random Semantic heads/layer across 20 masks
  + Layer-group localized controls: Early (0..3), Middle (4..7), Late (8..11) x {relay, semantic, 3r3s x 5}
  + Partial ablation controls: 3R (5 masks), 3S (5 masks), 2R (5 masks), 2S (5 masks)
  + Activation-energy-matched controls: calibrated on disjoint FineWeb validation windows (Region 2,
    63 x 1024-tok windows), measuring and reporting per-task realized squared-L2 perturbation energy
    (including position-restricted induction vs. non-induction energy) during every intervention.

Evaluation Tasks (strictly non-overlapping 4-region partition of fineweb_val.bin, zero cross-example filler reuse):
  1. FineWeb-Edu validation CE & PPL (Region 1: 63 x 1024-tok windows)
  2. Repeated-bigram induction loss & exact-bin-matched non-induction loss (Region 1, same 63 windows)
  3. String copying at L = 512, 1024, 2048 (16 samples each)
  4. Primed-vs-unprimed spaced needle retrieval at D = 512 (64 counterbalanced independent-filler examples)
  5. Controlled successor-association retrieval (128 natural-text swapped-mapping counterfactual examples)
  6. Controlled same-position feature binding (128 2-entity contrastive examples, with explicit competence gate)

Writes exclusively to `results/exp3_bank_interventions.json`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import math
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_prep import CACHE_DIR, get_tokenizer, verify_cache_manifest
from evals import _compute_bigram_induction_mask
from run_suite import (
    CKPT_DIR,
    RESULTS_DIR,
    VOCAB_SIZE,
    load_cached_tokens,
    setup_and_verify_gpu,
)
from v3_ablations import (
    _atomic_write_json,
    _check,
    _device_info,
    _read_json_or_empty,
    _sha256_file_stream,
    _suite_and_gpu_lock,
    build_v3_lm,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_EXP3_PATH = RESULTS_DIR / "exp3_bank_interventions.json"
SOURCE_DEPS = (
    "gated_relaynet_v3.py",
    "evals.py",
    "v3_ablations.py",
    "exp3_bank_interventions.py",
)


def _source_hash() -> str:
    h = hashlib.sha256()
    for rel in SOURCE_DEPS:
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update((REPO_ROOT / rel).read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:16]


STARTUP_HASH = _source_hash()


def _load_grn_v3_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    _check(ckpt_path.is_file(), f"Missing GRN-v3 checkpoint: {ckpt_path}")
    sha = _sha256_file_stream(ckpt_path)
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    d_model = int(obj["d_model"])
    n_heads = int(obj["n_heads"])
    n_layers = int(obj["n_layers"])
    d_ff = int(obj["d_ff"])
    _check(n_heads % 2 == 0 and n_heads >= 6, f"Exp3 requires even n_heads >= 6 (3+ heads/bank for partial ablations), got {n_heads}")
    model = build_v3_lm("grn_v3", VOCAB_SIZE, d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=64)
    _check(model.d_ff == d_ff, f"Checkpoint d_ff={d_ff} != model d_ff={model.d_ff}")
    for li, blk in enumerate(model.blocks):
        _check(
            blk.mixer.n_relay_heads == n_heads // 2 and blk.mixer.n_semantic_heads == n_heads // 2,
            f"Layer {li} bank split mismatch: {blk.mixer.n_relay_heads}R+{blk.mixer.n_semantic_heads}S != {n_heads//2}R+{n_heads//2}S",
        )
    model.load_state_dict(obj["state_dict"], strict=True)
    model.to(device).eval()
    meta = {
        "path": str(ckpt_path),
        "sha256": sha,
        "manifest_hash": str(obj.get("manifest_hash", "")),
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "d_ff": d_ff,
    }
    return model, meta


@contextmanager
def _apply_head_masks(
    model: nn.Module,
    layer_head_scales: np.ndarray,
    device: torch.device,
    energy_tracker: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Multiply per-head pre-out_proj activations by `layer_head_scales` (L, H).

    Optionally accumulates realized squared perturbation energy `||z_in - z_mod||_2^2` per layer.
    """
    L = len(model.blocks)
    H = model.n_heads
    E = model.d_model // H
    _check(layer_head_scales.shape == (L, H), f"Expected mask shape {(L, H)}, got {layer_head_scales.shape}")
    handles = []
    if energy_tracker is not None:
        energy_tracker["delta_sq"] = np.zeros(L, dtype=np.float64)
        energy_tracker["tokens"] = np.zeros(L, dtype=np.int64)
        energy_tracker["active_task"] = None
        energy_tracker["pos_masks"] = None
        energy_tracker["by_task"] = {}
    try:
        for l_idx, blk in enumerate(model.blocks):
            scales_t = torch.tensor(layer_head_scales[l_idx], dtype=torch.float32, device=device).view(1, 1, H, 1)

            def _make_hook(li: int, sc: torch.Tensor):
                def _pre_hook(_mod: nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
                    z = args[0]
                    B, N, D = z.shape
                    z_mod = (z.view(B, N, H, E) * sc.to(dtype=z.dtype)).reshape(B, N, D)
                    if energy_tracker is not None:
                        diff_tok = (z.detach().float() - z_mod.detach().float()).pow(2).sum(dim=-1)  # (B, N)
                        diff = float(diff_tok.sum().item())
                        energy_tracker["delta_sq"][li] += diff
                        energy_tracker["tokens"][li] += B * N
                        tname = energy_tracker.get("active_task")
                        if tname is not None:
                            tb = energy_tracker["by_task"].setdefault(
                                tname,
                                {"delta_sq": np.zeros(L, dtype=np.float64), "tokens": np.zeros(L, dtype=np.int64)},
                            )
                            tb["delta_sq"][li] += diff
                            tb["tokens"][li] += B * N
                        pmasks = energy_tracker.get("pos_masks")
                        if pmasks:
                            for pm_name, pm_t in pmasks.items():
                                cnt = int(pm_t.sum().item())
                                if cnt > 0:
                                    pb = energy_tracker["by_task"].setdefault(
                                        pm_name,
                                        {"delta_sq": np.zeros(L, dtype=np.float64), "tokens": np.zeros(L, dtype=np.int64)},
                                    )
                                    pb["delta_sq"][li] += float(diff_tok[pm_t].sum().item())
                                    pb["tokens"][li] += cnt
                    return (z_mod,) + args[1:]

                return _pre_hook

            handles.append(blk.mixer.out_proj.register_forward_pre_hook(_make_hook(l_idx, scales_t)))
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def _verify_intervention_hook(device: torch.device) -> None:
    """Verify hook zeroes exact head slices immediately pre-out_proj and preserves layer-0 state (S, k_prev, conv_hist)."""
    torch.manual_seed(0)
    model = build_v3_lm("grn_v3", VOCAB_SIZE, d_model=128, n_heads=4, n_layers=2, chunk_size=32).to(device).eval()
    x = torch.randint(0, VOCAB_SIZE, (2, 32), device=device)

    captured_intact: list[torch.Tensor] = []
    h0 = model.blocks[0].mixer.out_proj.register_forward_pre_hook(lambda _m, a: captured_intact.append(a[0].detach().clone()))
    y0, st0 = model(x, return_states=True)
    h0.remove()

    # Ones mask must be bit-exact identical to intact
    with _apply_head_masks(model, np.ones((2, 4), dtype=np.float32), device):
        y_ones, st_ones = model(x, return_states=True)
    _check((y0 - y_ones).abs().max().item() == 0.0, "Ones mask changed logits!")
    for s0, s1 in zip(st0, st_ones):
        _check(
            torch.equal(s0.S, s1.S) and torch.equal(s0.k_prev, s1.k_prev) and torch.equal(s0.conv_hist, s1.conv_hist),
            "Ones mask changed state!",
        )

    # Ablating Relay heads [0, 1] in layer 0 must zero ONLY channels [0:64] entering out_proj and preserve ALL layer-0 state fields
    m_l0 = np.ones((2, 4), dtype=np.float32)
    m_l0[0, :2] = 0.0
    captured_ab: list[torch.Tensor] = []
    tracker: dict[str, Any] = {}
    with _apply_head_masks(model, m_l0, device, energy_tracker=tracker):
        # Register observer AFTER the mask hook so it inspects the modified input arriving at out_proj
        h_obs = model.blocks[0].mixer.out_proj.register_forward_pre_hook(lambda _m, a: captured_ab.append(a[0].detach().clone()))
        try:
            y_ab, st_ab = model(x, return_states=True)
        finally:
            h_obs.remove()

    _check(
        torch.equal(st0[0].S, st_ab[0].S)
        and torch.equal(st0[0].k_prev, st_ab[0].k_prev)
        and torch.equal(st0[0].conv_hist, st_ab[0].conv_hist),
        "Layer-0 intervention altered Layer-0 recurrent state (S, k_prev, or conv_hist)!",
    )
    z_in, z_ab = captured_intact[0].view(2, 32, 4, 32), captured_ab[0].view(2, 32, 4, 32)
    _check(z_ab[:, :, :2, :].abs().max().item() == 0.0, "Ablated Relay head slice was not identically zero!")
    _check(torch.equal(z_in[:, :, 2:, :], z_ab[:, :, 2:, :]), "Unaffected Semantic head slice was modified!")
    _check((y0 - y_ab).abs().max().item() > 1e-6, "Relay head ablation had zero effect on logits!")
    _check(tracker["delta_sq"][0] > 0.0 and tracker["delta_sq"][1] == 0.0, "Realized energy tracker mismatch!")
    del model
    print("  [PASS Exp3 Hook Verification] Exact head-slice zeroing + Layer-0 (S, k_prev, conv_hist) bit-exact invariant.", flush=True)


@torch.no_grad()
def _measure_bank_activation_stats(model: nn.Module, cal_seqs: np.ndarray, device: torch.device) -> dict[str, Any]:
    """Measure per-layer Relay vs Semantic pre-out_proj activation RMS and L2 energy on disjoint calibration windows."""
    L, H, E = len(model.blocks), model.n_heads, model.d_model // model.n_heads
    H_r = H // 2
    sum_sq = np.zeros((L, H), dtype=np.float64)
    tok_count = 0

    handles = []
    for l_idx, blk in enumerate(model.blocks):
        def _make_probe(li: int):
            def _pre_hook(_mod: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
                z = args[0].detach().float()
                B, N, _ = z.shape
                zh = z.view(B, N, H, E)
                sum_sq[li] += zh.pow(2).sum(dim=(0, 1, 3)).cpu().numpy()
            return _pre_hook
        handles.append(blk.mixer.out_proj.register_forward_pre_hook(_make_probe(l_idx)))

    try:
        bs = 8
        for i in range(0, len(cal_seqs), bs):
            batch = torch.from_numpy(cal_seqs[i : i + bs, :-1].astype(np.int64)).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = model(batch)
            tok_count += batch.numel()
    finally:
        for h in handles:
            h.remove()

    per_head_energy = sum_sq / max(1, tok_count)
    relay_energy = per_head_energy[:, :H_r].sum(axis=1)
    sem_energy = per_head_energy[:, H_r:].sum(axis=1)
    total_energy = relay_energy + sem_energy
    return {
        "calibration_windows": int(len(cal_seqs)),
        "tokens_measured": int(tok_count),
        "per_layer_relay_energy": [float(v) for v in relay_energy],
        "per_layer_semantic_energy": [float(v) for v in sem_energy],
        "per_layer_relay_rms": [float(math.sqrt(v / (H_r * E))) for v in relay_energy],
        "per_layer_semantic_rms": [float(math.sqrt(v / ((H - H_r) * E))) for v in sem_energy],
        "mean_relay_energy": float(relay_energy.mean()),
        "mean_semantic_energy": float(sem_energy.mean()),
        "mean_total_energy": float(total_energy.mean()),
        "energy_ratio_relay_to_semantic": float(relay_energy.mean() / max(1e-12, sem_energy.mean())),
    }


def _has_bigram(arr_1d: np.ndarray, b0: int, b1: int) -> bool:
    return bool(np.any((arr_1d[:-1] == b0) & (arr_1d[1:] == b1)))


def _build_eval_datasets(val_arr: np.ndarray, enc: Any) -> dict[str, Any]:
    """Construct deterministic, strictly non-overlapping evaluation & calibration datasets across 4 regions of `val_arr`.

    Strict 4-region disjoint partition of `fineweb_val.bin` (262,144 tokens):
      - Region 1 `[0, 65_536)`:        FineWeb-Edu eval (64 x 1024) + exact-bin-matched induction vs non-induction
      - Region 2 `[65_536, 131_072)`:  Disjoint energy-calibration windows ONLY (64 x 1024)
      - Region 3 `[131_072, 196_608)`: Disjoint Copy probes (512, 1024, 2048 — 16 non-overlapping spans each)
      - Region 4 `[196_608, 262_144)`: Disjoint Spaced retrieval (64 independent-filler pairs) + Successor & Binding fillers
    """
    rng = np.random.default_rng(202603)
    _check(len(val_arr) >= 262_144, f"Expected >= 262,144 val tokens, got {len(val_arr)}")

    # Region 1: [0, 65_536) -> 63 full 1024-tok windows (index 0..64512) so last token index <= 65_535!
    # Region 2: [65_536, 131_072) -> 63 full 1024-tok calibration windows strictly inside [65_536, 131_072)!
    L_val = 1024
    n_win = 63
    val_seqs = np.stack([val_arr[i * L_val : i * L_val + L_val + 1] for i in range(n_win)], axis=0)
    cal_base = 65_536
    cal_seqs = np.stack([val_arr[cal_base + i * L_val : cal_base + i * L_val + L_val + 1] for i in range(n_win)], axis=0)
    _check((n_win - 1) * L_val + L_val < cal_base, "Region 1 overlapped Region 2")
    _check(cal_base + (n_win - 1) * L_val + L_val < 131_072, "Region 2 overlapped Region 3")

    raw_ind_mask = _compute_bigram_induction_mask(val_seqs)
    # EXACT position-bin matching: in every (window, bin), subsample BOTH induction and non-induction to min(n_ind, n_non)
    ind_mask = np.zeros_like(raw_ind_mask)
    non_ind_mask = np.zeros_like(raw_ind_mask)
    n_bins = 16
    bin_sz = L_val // n_bins
    for w in range(len(val_seqs)):
        for b in range(n_bins):
            s, e = b * bin_sz, (b + 1) * bin_sz
            ind_cands = np.where(raw_ind_mask[w, s:e])[0]
            non_cands = np.where(~raw_ind_mask[w, s:e])[0]
            k = min(len(ind_cands), len(non_cands))
            if k == 0:
                continue
            pick_ind = rng.choice(ind_cands, size=k, replace=False) if len(ind_cands) > k else ind_cands
            pick_non = rng.choice(non_cands, size=k, replace=False) if len(non_cands) > k else non_cands
            ind_mask[w, s + pick_ind] = True
            non_ind_mask[w, s + pick_non] = True
    # Verify exact 100% bin-by-bin position histogram match across every window and bin
    for b in range(n_bins):
        s, e = b * bin_sz, (b + 1) * bin_sz
        _check(
            np.array_equal(ind_mask[:, s:e].sum(axis=1), non_ind_mask[:, s:e].sum(axis=1)),
            f"Position bin {b} mismatch between induction and non-induction masks",
        )

    # Region 3: [131_072, 196_608) -> strictly non-overlapping Copy probes (512, 1024, 2048; 16 samples each)
    # Total source tokens needed: 16*256 (4096) + 16*512 (8192) + 16*1024 (16384) = 28,672 < 65,536!
    copy_sets: dict[int, np.ndarray] = {}
    c_cursor = 131_072
    for clen in (512, 1024, 2048):
        half = clen // 2
        n_s = 16
        arrs = []
        for _ in range(n_s):
            sl = val_arr[c_cursor : c_cursor + half]
            arrs.append(np.concatenate([sl, sl]))
            c_cursor += half
        copy_sets[clen] = np.stack(arrs, axis=0)
    _check(c_cursor <= 196_608, f"Region 3 copy cursor {c_cursor} exceeded 196,608")

    # Region 4: [196_608, 262_144) -> Strictly non-overlapping sub-partitions (ZERO cross-example token reuse!):
    #   [196_608, 200_704) (4,096 tok):  512 disjoint 8-tok needle pool A
    #   [200_704, 204_800) (4,096 tok):  512 disjoint 8-tok needle pool B
    #   [204_800, 237_568) (32,768 tok): 64 strictly non-overlapping 512-tok spaced-retrieval fillers
    #   [237_568, 253_952) (16,384 tok): 128 strictly non-overlapping 128-tok successor fillers
    #   [253_952, 260_096) (6,144 tok):  128 strictly non-overlapping 48-tok binding fillers
    needle_len = 8
    D_sp = 512
    n_sp = 64
    primed_sp, unprimed_sp = [], []
    attempt = 0
    while len(primed_sp) < n_sp and attempt < 512:
        off_a = 196_608 + attempt * needle_len
        off_b = 200_704 + attempt * needle_len
        off_f = 204_800 + len(primed_sp) * D_sp
        if off_a + needle_len > 200_704 or off_b + needle_len > 204_800 or off_f + D_sp > 237_568:
            break
        n_a = val_arr[off_a : off_a + needle_len].astype(np.int64)
        n_b = val_arr[off_b : off_b + needle_len].astype(np.int64)
        filler = val_arr[off_f : off_f + D_sp].astype(np.int64)
        attempt += 1
        target_n, alt_n = (n_a, n_b) if (len(primed_sp) % 2 == 0) else (n_b, n_a)
        b0, b1 = int(target_n[0]), int(target_n[1])
        if (
            not _has_bigram(np.concatenate([alt_n, filler]), b0, b1)
            and not _has_bigram(np.concatenate([target_n[1:], filler]), b0, b1)
            and not (int(filler[-1]) == b0 and int(target_n[0]) == b1)
        ):
            primed_sp.append(np.concatenate([target_n, filler, target_n]))
            unprimed_sp.append(np.concatenate([alt_n, filler, target_n]))
    _check(len(primed_sp) == n_sp, f"Built {len(primed_sp)}/{n_sp} spaced retrieval pairs")
    spaced_primed = np.stack(primed_sp, axis=0)
    spaced_unprimed = np.stack(unprimed_sp, axis=0)

    # 5. Controlled successor-association retrieval (128 strictly non-overlapping 128-tok fillers; counterbalanced + swapped!)
    cues = [
        " blue", " gold", " iron", " pine", " rose", " salt", " silk", " snow",
        " star", " wind", " wolf", " bear", " bird", " boat", " book", " cake",
        " card", " clay", " coal", " corn", " desk", " door", " duck", " fire",
        " fish", " frog", " glass", " grass", " leaf", " moon", " oak", " rain",
    ]
    targets = [
        " city", " farm", " fort", " gate", " hall", " hill", " home", " lake",
        " lane", " mill", " mine", " park", " path", " peak", " pier", " pond",
        " port", " road", " rock", " roof", " room", " shop", " tent", " town",
        " tree", " wall", " well", " wood", " yard", " bank", " barn", " camp",
    ]
    cue_ids = list(dict.fromkeys(enc.encode_ordinary(w)[0] for w in cues if len(enc.encode_ordinary(w)) == 1))
    tgt_ids = list(dict.fromkeys(enc.encode_ordinary(w)[0] for w in targets if len(enc.encode_ordinary(w)) == 1))
    _check(len(cue_ids) >= 24 and len(tgt_ids) >= 24, f"Insufficient single-token words: cues={len(cue_ids)}, tgts={len(tgt_ids)}")
    _check(set(cue_ids).isdisjoint(set(tgt_ids)), "Cue and target vocabularies must be disjoint")
    safe_rep_id = enc.encode_ordinary(" the")[0]
    _check(safe_rep_id not in cue_ids and safe_rep_id not in tgt_ids, "Safe replacement token collides with cue/target vocab")

    succ_primed, succ_swapped, succ_tgt_pairs = [], [], []
    n_succ = 128
    filler_len_s = 128
    rec_toks = enc.encode_ordinary("Record:")
    sep_toks = enc.encode_ordinary(". Record:")
    end_toks = enc.encode_ordinary(". ")
    q_toks = enc.encode_ordinary(" Record:")
    for i in range(n_succ):
        c1, c2 = [int(v) for v in rng.choice(cue_ids, size=2, replace=False)]
        t1, t2 = [int(v) for v in rng.choice(tgt_ids, size=2, replace=False)]
        f_start = 237_568 + i * filler_len_s
        _check(f_start + filler_len_s <= 253_952, "Successor filler exceeded disjoint sub-region")
        filler = val_arr[f_start : f_start + filler_len_s].astype(np.int64)
        filler = np.where(np.isin(filler, [c1, c2, t1, t2]), safe_rep_id, filler)
        if i % 2 == 0:
            q_cue, q_tgt, q_alt = c1, t1, t2
        else:
            q_cue, q_tgt, q_alt = c2, t2, t1
        p_pref = rec_toks + [c1, t1] + sep_toks + [c2, t2] + end_toks
        s_pref = rec_toks + [c1, t2] + sep_toks + [c2, t1] + end_toks
        q_suf = q_toks + [q_cue, q_tgt]
        succ_primed.append(np.array(p_pref + filler.tolist() + q_suf, dtype=np.int64))
        succ_swapped.append(np.array(s_pref + filler.tolist() + q_suf, dtype=np.int64))
        succ_tgt_pairs.append((q_tgt, q_alt))

    # 6. Controlled same-position feature-binding probe (128 strictly non-overlapping 48-tok fillers; symmetric + swapped!)
    names = [" Alice", " David", " Maria", " James", " Elena", " Henry", " Sarah", " Peter", " Clara", " Lucas", " Grace", " Oscar", " Helen", " Simon", " Nora", " Felix"]
    cities = [" Paris", " Tokyo", " Rome", " Berlin", " Cairo", " Madrid", " Vienna", " Athens", " Dublin", " Lisbon", " Prague", " Oslo", " Boston", " London", " Milan", " Seoul"]
    name_ok = [w for w in names if len(enc.encode_ordinary(w)) == 1]
    city_ok = [w for w in cities if len(enc.encode_ordinary(w)) == 1]
    _check(len(name_ok) >= 12 and len(city_ok) >= 12, f"Insufficient single-token names/cities: {len(name_ok)}/{len(city_ok)}")
    bind_primed, bind_swapped, bind_tgt_pairs = [], [], []
    for i in range(128):
        n1, n2 = rng.choice(name_ok, size=2, replace=False)
        a1, a2 = rng.choice(city_ok, size=2, replace=False)
        n1_id, n2_id = enc.encode_ordinary(n1)[0], enc.encode_ordinary(n2)[0]
        a1_id, a2_id = enc.encode_ordinary(a1)[0], enc.encode_ordinary(a2)[0]
        f_start = 253_952 + i * 48
        _check(f_start + 48 <= 260_096, "Binding filler exceeded disjoint sub-region")
        f_toks = val_arr[f_start : f_start + 48].astype(np.int64)
        f_toks = np.where(np.isin(f_toks, [n1_id, n2_id, a1_id, a2_id]), safe_rep_id, f_toks)
        filler_txt = enc.decode(f_toks.tolist())
        if i % 2 == 0:
            q_name, q_tgt_id, q_alt_id = n1, a1_id, a2_id
        else:
            q_name, q_tgt_id, q_alt_id = n2, a2_id, a1_id
        p_prompt = f"{n1.strip()} lives in{a1}.{n2} lives in{a2}. Notes: {filler_txt} Question: Where does{q_name} live? Answer:"
        s_prompt = f"{n1.strip()} lives in{a2}.{n2} lives in{a1}. Notes: {filler_txt} Question: Where does{q_name} live? Answer:"
        bind_primed.append(np.array(enc.encode_ordinary(p_prompt) + [q_tgt_id], dtype=np.int64))
        bind_swapped.append(np.array(enc.encode_ordinary(s_prompt) + [q_tgt_id], dtype=np.int64))
        bind_tgt_pairs.append((q_tgt_id, q_alt_id))

    return {
        "region_partition": {
            "region1_val_and_induction": [0, 65_536],
            "region2_disjoint_energy_calibration": [65_536, 131_072],
            "region3_disjoint_copy_probes": [131_072, 196_608],
            "region4_disjoint_retrieval_and_fillers": [196_608, 262_144],
        },
        "val_seqs": val_seqs,
        "cal_seqs": cal_seqs,
        "ind_mask": ind_mask,
        "non_ind_mask": non_ind_mask,
        "copy_sets": copy_sets,
        "spaced_primed": spaced_primed,
        "spaced_unprimed": spaced_unprimed,
        "needle_len": needle_len,
        "succ_primed": succ_primed,
        "succ_swapped": succ_swapped,
        "succ_tgt_pairs": succ_tgt_pairs,
        "bind_primed": bind_primed,
        "bind_swapped": bind_swapped,
        "bind_tgt_pairs": bind_tgt_pairs,
    }


@torch.no_grad()
def _evaluate_all_tasks(
    model: nn.Module,
    data: dict[str, Any],
    device: torch.device,
    energy_tracker: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all 7 tasks under current hooks, tracking per-task realized squared L2 perturbation energy."""
    use_amp = device.type == "cuda"

    def _set_task(name: str | None, pos_masks: dict[str, torch.Tensor] | None = None) -> None:
        if energy_tracker is not None:
            energy_tracker["active_task"] = name
            energy_tracker["pos_masks"] = pos_masks

    # 1 & 2. FineWeb-Edu val, induction, and exact-bin-matched non-induction (with position-restricted energy tracking!)
    val_seqs = data["val_seqs"]
    ind_mask = data["ind_mask"]
    non_ind_mask = data["non_ind_mask"]
    val_ce_win, ind_ce_win, non_ind_ce_win = [], [], []
    for i in range(0, len(val_seqs), 8):
        seg = val_seqs[i : i + 8]
        inp = torch.from_numpy(seg[:, :-1].astype(np.int64)).to(device)
        tgt = torch.from_numpy(seg[:, 1:].astype(np.int64)).to(device)
        pm = {
            "bigram_induction": torch.from_numpy(ind_mask[i : i + len(seg)]).to(device),
            "matched_non_induction": torch.from_numpy(non_ind_mask[i : i + len(seg)]).to(device),
        }
        _set_task("fineweb_val", pos_masks=pm)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(inp)
        nll = F.cross_entropy(logits.float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="none").view(inp.shape).cpu().numpy()
        for j in range(len(seg)):
            w = i + j
            val_ce_win.append(float(nll[j].mean()))
            im, nm = ind_mask[w], non_ind_mask[w]
            if im.any():
                ind_ce_win.append(float(nll[j][im].mean()))
            if nm.any():
                non_ind_ce_win.append(float(nll[j][nm].mean()))
    _set_task(None, pos_masks=None)

    # 3. Copy probes (512, 1024, 2048)
    copy_per_ex: dict[str, dict[str, list[float]]] = {}
    for clen, cseqs in data["copy_sets"].items():
        _set_task(f"copy_{clen}")
        half = clen // 2
        ces, accs = [], []
        cbs = 8 if clen <= 1024 else 4
        for i in range(0, len(cseqs), cbs):
            seg = cseqs[i : i + cbs]
            inp = torch.from_numpy(seg[:, :-1].astype(np.int64)).to(device)
            tgt = torch.from_numpy(seg[:, 1:].astype(np.int64)).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(inp)
            sl_logits = logits[:, half - 1 :, :].float()
            sl_tgt = tgt[:, half - 1 :]
            nll = F.cross_entropy(sl_logits.reshape(-1, VOCAB_SIZE), sl_tgt.reshape(-1), reduction="none").view(sl_tgt.shape)
            acc = (sl_logits.argmax(dim=-1) == sl_tgt).float()
            for j in range(len(seg)):
                ces.append(float(nll[j].mean().item()))
                accs.append(float(acc[j].mean().item()))
        copy_per_ex[str(clen)] = {"ce": ces, "acc": accs}

    # 4. Spaced retrieval D=512 (independent-filler counterbalanced primed vs unprimed)
    _set_task("spaced_retrieval")
    k_sc = data["needle_len"] - 1
    sp_p_ce, sp_u_ce, sp_gain = [], [], []
    for i in range(0, len(data["spaced_primed"]), 8):
        seg_p = data["spaced_primed"][i : i + 8]
        seg_u = data["spaced_unprimed"][i : i + 8]
        ip = torch.from_numpy(seg_p[:, :-1].astype(np.int64)).to(device)
        tp = torch.from_numpy(seg_p[:, 1:].astype(np.int64)).to(device)
        iu = torch.from_numpy(seg_u[:, :-1].astype(np.int64)).to(device)
        tu = torch.from_numpy(seg_u[:, 1:].astype(np.int64)).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            lp = model(ip)
            lu = model(iu)
        np_l = F.cross_entropy(lp[:, -k_sc:, :].float().reshape(-1, VOCAB_SIZE), tp[:, -k_sc:].reshape(-1), reduction="none").view(len(seg_p), k_sc)
        nu_l = F.cross_entropy(lu[:, -k_sc:, :].float().reshape(-1, VOCAB_SIZE), tu[:, -k_sc:].reshape(-1), reduction="none").view(len(seg_u), k_sc)
        for j in range(len(seg_p)):
            pv, uv = float(np_l[j].mean().item()), float(nu_l[j].mean().item())
            sp_p_ce.append(pv)
            sp_u_ce.append(uv)
            sp_gain.append(uv - pv)

    # 5. Controlled successor-association retrieval (counterbalanced queried record + swapped counterfactual)
    _set_task("successor")
    succ_p_ce, succ_s_ce, succ_gain, succ_margin_shift, succ_acc, succ_swapped_acc = [], [], [], [], [], []
    for p_seq, s_seq, (qt, qa) in zip(data["succ_primed"], data["succ_swapped"], data["succ_tgt_pairs"]):
        ip = torch.from_numpy(p_seq[:-1][None, :]).to(device)
        isw = torch.from_numpy(s_seq[:-1][None, :]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            lp = model(ip)[0, -1, :].float()
            ls = model(isw)[0, -1, :].float()
        lsm_p = F.log_softmax(lp, dim=-1)
        lsm_s = F.log_softmax(ls, dim=-1)
        p_t, p_a = float(lsm_p[qt].item()), float(lsm_p[qa].item())
        s_t, s_a = float(lsm_s[qt].item()), float(lsm_s[qa].item())
        succ_p_ce.append(-p_t)
        succ_s_ce.append(-s_t)
        succ_gain.append((-s_t) - (-p_t))
        succ_margin_shift.append((p_t - p_a) - (s_t - s_a))
        succ_acc.append(1.0 if p_t > p_a else 0.0)
        succ_swapped_acc.append(1.0 if s_a > s_t else 0.0)

    # 6. Controlled same-position feature binding (symmetric predicate + counterbalanced entity + swapped counterfactual!)
    _set_task("binding")
    bind_p_ce, bind_s_ce, bind_margin_shift, bind_acc, bind_swapped_acc = [], [], [], [], []
    for p_seq, s_seq, (qt, qa) in zip(data["bind_primed"], data["bind_swapped"], data["bind_tgt_pairs"]):
        ip = torch.from_numpy(p_seq[:-1][None, :]).to(device)
        isw = torch.from_numpy(s_seq[:-1][None, :]).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            lp = model(ip)[0, -1, :].float()
            ls = model(isw)[0, -1, :].float()
        lsm_p = F.log_softmax(lp, dim=-1)
        lsm_s = F.log_softmax(ls, dim=-1)
        p_t, p_a = float(lsm_p[qt].item()), float(lsm_p[qa].item())
        s_t, s_a = float(lsm_s[qt].item()), float(lsm_s[qa].item())
        bind_p_ce.append(-p_t)
        bind_s_ce.append(-s_t)
        bind_margin_shift.append((p_t - p_a) - (s_t - s_a))
        bind_acc.append(1.0 if p_t > p_a else 0.0)
        bind_swapped_acc.append(1.0 if s_a > s_t else 0.0)

    _set_task(None)
    return {
        "fineweb_val_ce": val_ce_win,
        "fineweb_val_ppl": float(math.exp(min(20.0, float(np.mean(val_ce_win))))),
        "bigram_induction_ce": ind_ce_win,
        "matched_non_induction_ce": non_ind_ce_win,
        "copy_512_ce": copy_per_ex["512"]["ce"],
        "copy_512_acc": copy_per_ex["512"]["acc"],
        "copy_1024_ce": copy_per_ex["1024"]["ce"],
        "copy_1024_acc": copy_per_ex["1024"]["acc"],
        "copy_2048_ce": copy_per_ex["2048"]["ce"],
        "copy_2048_acc": copy_per_ex["2048"]["acc"],
        "spaced_retrieval_primed_ce": sp_p_ce,
        "spaced_retrieval_unprimed_ce": sp_u_ce,
        "spaced_retrieval_gain": sp_gain,
        "successor_primed_ce": succ_p_ce,
        "successor_swapped_ce": succ_s_ce,
        "successor_gain": succ_gain,
        "successor_margin_shift": succ_margin_shift,
        "successor_2way_acc": succ_acc,
        "successor_swapped_2way_acc": succ_swapped_acc,
        "binding_ce": bind_p_ce,
        "binding_swapped_ce": bind_s_ce,
        "binding_margin_shift": bind_margin_shift,
        "binding_2way_acc": bind_acc,
        "binding_swapped_2way_acc": bind_swapped_acc,
    }


def _paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    _check(n > 0, "Empty diffs in bootstrap")
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    return {
        "mean": float(diffs.mean()),
        "se": float(diffs.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
        "n": int(n),
    }


METRIC_KEYS = (
    "fineweb_val_ce",
    "bigram_induction_ce",
    "matched_non_induction_ce",
    "copy_512_ce",
    "copy_1024_ce",
    "copy_2048_ce",
    "spaced_retrieval_primed_ce",
    "spaced_retrieval_gain",
    "successor_primed_ce",
    "successor_gain",
    "successor_margin_shift",
    "successor_2way_acc",
    "binding_ce",
    "binding_margin_shift",
    "binding_2way_acc",
)


def _summarize_condition(res: dict[str, Any], intact: dict[str, Any], realized_energy: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"fineweb_val_ppl": res["fineweb_val_ppl"], "metrics": {}}
    if realized_energy is not None:
        out["realized_squared_l2_perturbation"] = realized_energy
    for mk in METRIC_KEYS:
        a = np.asarray(res[mk], dtype=np.float64)
        b = np.asarray(intact[mk], dtype=np.float64)
        out["metrics"][mk] = {
            "mean": float(a.mean()),
            "delta_vs_intact": _paired_bootstrap_ci(a - b),
        }
    return out


def _generate_conditions(L: int, H: int, energy_stats: dict[str, Any]) -> list[tuple[str, str, np.ndarray]]:
    H_r = H // 2
    rng = np.random.default_rng(202604)
    conds: list[tuple[str, str, np.ndarray]] = []

    conds.append(("intact", "intact", np.ones((L, H), dtype=np.float32)))

    m_r = np.ones((L, H), dtype=np.float32)
    m_r[:, :H_r] = 0.0
    conds.append(("ablate_all_relay", "all_relay", m_r))

    m_s = np.ones((L, H), dtype=np.float32)
    m_s[:, H_r:] = 0.0
    conds.append(("ablate_all_semantic", "all_semantic", m_s))

    for k in range(20):
        m = np.ones((L, H), dtype=np.float32)
        for li in range(L):
            m[li, rng.choice(H, size=H_r, replace=False)] = 0.0
        conds.append(("ablate_random6", f"rand6_m{k:02d}", m))

    half_b = H_r // 2
    for k in range(20):
        m = np.ones((L, H), dtype=np.float32)
        for li in range(L):
            m[li, rng.choice(H_r, size=half_b, replace=False)] = 0.0
            m[li, rng.choice(np.arange(H_r, H), size=H_r - half_b, replace=False)] = 0.0
        conds.append(("ablate_balanced_3r3s", f"bal3r3s_m{k:02d}", m))

    for gname, lrange in [("early", range(0, L // 3)), ("middle", range(L // 3, 2 * L // 3)), ("late", range(2 * L // 3, L))]:
        mr, ms = np.ones((L, H), dtype=np.float32), np.ones((L, H), dtype=np.float32)
        for li in lrange:
            mr[li, :H_r] = 0.0
            ms[li, H_r:] = 0.0
        conds.append((f"{gname}_ablate_relay", f"{gname}_relay", mr))
        conds.append((f"{gname}_ablate_semantic", f"{gname}_semantic", ms))
        for k in range(5):
            mb = np.ones((L, H), dtype=np.float32)
            for li in lrange:
                mb[li, rng.choice(H_r, size=half_b, replace=False)] = 0.0
                mb[li, rng.choice(np.arange(H_r, H), size=H_r - half_b, replace=False)] = 0.0
            conds.append((f"{gname}_ablate_3r3s", f"{gname}_3r3s_m{k:02d}", mb))

    for n_drop in (3, 2):
        for k in range(5):
            m_pr, m_ps = np.ones((L, H), dtype=np.float32), np.ones((L, H), dtype=np.float32)
            for li in range(L):
                m_pr[li, rng.choice(H_r, size=n_drop, replace=False)] = 0.0
                m_ps[li, rng.choice(np.arange(H_r, H), size=n_drop, replace=False)] = 0.0
            conds.append((f"partial_ablate_{n_drop}r", f"part_{n_drop}r_m{k:02d}", m_pr))
            conds.append((f"partial_ablate_{n_drop}s", f"part_{n_drop}s_m{k:02d}", m_ps))

    # Disjoint-calibrated activation-energy-matched controls
    e_r = np.asarray(energy_stats["per_layer_relay_energy"], dtype=np.float64)
    e_s = np.asarray(energy_stats["per_layer_semantic_energy"], dtype=np.float64)
    e_tot = e_r + e_s
    m_eq_r, m_eq_s = np.ones((L, H), dtype=np.float32), np.ones((L, H), dtype=np.float32)
    m_uni_r, m_uni_s = np.ones((L, H), dtype=np.float32), np.ones((L, H), dtype=np.float32)
    for li in range(L):
        e_min = min(e_r[li], e_s[li])
        m_eq_r[li, :H_r] = float(max(0.0, 1.0 - math.sqrt(e_min / max(1e-12, e_r[li]))))
        m_eq_s[li, H_r:] = float(max(0.0, 1.0 - math.sqrt(e_min / max(1e-12, e_s[li]))))
        m_uni_r[li, :] = float(max(0.0, 1.0 - math.sqrt(e_r[li] / max(1e-12, e_tot[li]))))
        m_uni_s[li, :] = float(max(0.0, 1.0 - math.sqrt(e_s[li] / max(1e-12, e_tot[li]))))
    conds.append(("energy_matched_relay_minbank", "eq_relay_minbank", m_eq_r))
    conds.append(("energy_matched_semantic_minbank", "eq_semantic_minbank", m_eq_s))
    conds.append(("energy_matched_uniform_like_relay", "uni_like_relay", m_uni_r))
    conds.append(("energy_matched_uniform_like_semantic", "uni_like_semantic", m_uni_s))
    return conds


def _compute_interactions(
    raw_by_id: dict[str, dict[str, Any]],
    competence: dict[str, Any],
    *,
    arm_a_id: str = "all_relay",
    arm_b_id: str = "all_semantic",
) -> dict[str, Any]:
    """Compute Bank x Task interaction contrasts (`arm_a - arm_b`) using explicit pairing rules and competence gate flags."""
    intact = raw_by_id["intact"]
    rel = raw_by_id[arm_a_id]
    sem = raw_by_id[arm_b_id]

    def _bank_task_interaction(task_a: str, task_b: str, *, same_examples: bool, gate_ok: bool = True, gate_note: str = "") -> dict[str, Any]:
        # Within-example Relay-vs-Semantic contrast: diff_k[i] = (loss_R[i] - loss_intact[i]) - (loss_S[i] - loss_intact[i])
        diff_a = (np.asarray(rel[task_a]) - np.asarray(intact[task_a])) - (np.asarray(sem[task_a]) - np.asarray(intact[task_a]))
        diff_b = (np.asarray(rel[task_b]) - np.asarray(intact[task_b])) - (np.asarray(sem[task_b]) - np.asarray(intact[task_b]))
        if same_examples:
            _check(len(diff_a) == len(diff_b), "same_examples=True requires identical example count")
            res = _paired_bootstrap_ci(diff_a - diff_b)
            res["resampling"] = "paired_same_examples"
        else:
            rng = np.random.default_rng(1234)
            ba = diff_a[rng.integers(0, len(diff_a), size=(1000, len(diff_a)))].mean(axis=1)
            bb = diff_b[rng.integers(0, len(diff_b), size=(1000, len(diff_b)))].mean(axis=1)
            inter = ba - bb
            res = {
                "mean": float(diff_a.mean() - diff_b.mean()),
                "ci95_lo": float(np.percentile(inter, 2.5)),
                "ci95_hi": float(np.percentile(inter, 97.5)),
                "n_a": int(len(diff_a)),
                "n_b": int(len(diff_b)),
                "resampling": "independent_cross_task_bootstrap",
            }
        res["competence_gate_passed"] = bool(gate_ok)
        if not gate_ok:
            res["competence_gate_status"] = f"FAILED ({gate_note}) — do not interpret as selective impairment"
        else:
            res["competence_gate_status"] = "PASS"
        return res

    succ_ok = bool(competence["successor_competent"])
    bind_ok = bool(competence["binding_competent"])

    def _mapping_sensitivity_contrast(metric: str, *, gate_ok: bool, gate_note: str) -> dict[str, Any]:
        # Higher margin_shift = stronger mapping sensitivity; impairment = intact - ablated
        imp_r = np.asarray(intact[metric], dtype=np.float64) - np.asarray(rel[metric], dtype=np.float64)
        imp_s = np.asarray(intact[metric], dtype=np.float64) - np.asarray(sem[metric], dtype=np.float64)
        res = _paired_bootstrap_ci(imp_r - imp_s)
        res["resampling"] = "paired_same_examples"
        res["direction"] = f"positive means {arm_a_id} impairs mapping sensitivity more than {arm_b_id}"
        res["competence_gate_passed"] = bool(gate_ok)
        res["competence_gate_status"] = "PASS" if gate_ok else f"FAILED ({gate_note}) — do not interpret as selective impairment"
        return res

    return {
        "induction_vs_matched_non_induction": _bank_task_interaction(
            "bigram_induction_ce", "matched_non_induction_ce", same_examples=True
        ),
        "copy512_vs_general_val": _bank_task_interaction(
            "copy_512_ce", "fineweb_val_ce", same_examples=False
        ),
        "copy2048_vs_general_val": _bank_task_interaction(
            "copy_2048_ce", "fineweb_val_ce", same_examples=False
        ),
        "successor_ce_vs_general_val": _bank_task_interaction(
            "successor_primed_ce", "fineweb_val_ce", same_examples=False, gate_ok=succ_ok, gate_note="intact successor probe below threshold"
        ),
        "successor_mapping_sensitivity_R_minus_S": _mapping_sensitivity_contrast(
            "successor_margin_shift", gate_ok=succ_ok, gate_note="intact successor probe below threshold"
        ),
        "successor_vs_binding_ce": _bank_task_interaction(
            "successor_primed_ce", "binding_ce", same_examples=False, gate_ok=(succ_ok and bind_ok), gate_note="successor or binding probe failed intact competence gate"
        ),
        "binding_ce_vs_general_val": _bank_task_interaction(
            "binding_ce", "fineweb_val_ce", same_examples=False, gate_ok=bind_ok, gate_note="intact binding probe below threshold"
        ),
        "binding_mapping_sensitivity_R_minus_S": _mapping_sensitivity_contrast(
            "binding_margin_shift", gate_ok=bind_ok, gate_note="intact binding probe below threshold"
        ),
    }


def run_exp3(checkpoints: list[Path], device: torch.device) -> None:
    exec_lock = RESULTS_DIR / ".exec_exp3_interventions.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        _verify_intervention_hook(device)
        cache_hash = verify_cache_manifest(CACHE_DIR)
        _, val_arr, _, _ = load_cached_tokens(CACHE_DIR)
        enc = get_tokenizer()
        data = _build_eval_datasets(val_arr, enc)
        env = _device_info(device)

        doc = _read_json_or_empty(OUT_EXP3_PATH)
        doc["meta"] = {
            "suite": "exp3_bank_interventions",
            "region_partition": data["region_partition"],
            "last_run": {"source_hash": STARTUP_HASH, "cache_hash": cache_hash, "env": env},
        }

        for ck_path in checkpoints:
            t0 = time.perf_counter()
            model, ck_meta = _load_grn_v3_checkpoint(ck_path, device)
            ck_key = f"{ck_path.stem}__{ck_meta['sha256']}"
            print(f"\n[Exp3] Evaluating {ck_key} ({ck_path}, sha={ck_meta['sha256'][:12]})...", flush=True)

            # Calibrate nominal activation energies strictly on DISJOINT Region 2 windows!
            energy_stats = _measure_bank_activation_stats(model, data["cal_seqs"], device)
            print(
                f"  [Disjoint-Calibrated Activation Energy] Relay={energy_stats['mean_relay_energy']:.4f} | "
                f"Semantic={energy_stats['mean_semantic_energy']:.4f} | ratio(R/S)={energy_stats['energy_ratio_relay_to_semantic']:.3f}",
                flush=True,
            )

            conds = _generate_conditions(len(model.blocks), model.n_heads, energy_stats)
            raw_by_id: dict[str, dict[str, Any]] = {}
            realized_energy_by_id: dict[str, dict[str, Any]] = {}
            group_members: dict[str, list[str]] = {}

            for gname, cid, mask in conds:
                tracker: dict[str, Any] = {}
                with _apply_head_masks(model, mask, device, energy_tracker=tracker):
                    res = _evaluate_all_tasks(model, data, device, energy_tracker=tracker)
                raw_by_id[cid] = res
                per_l = (tracker["delta_sq"] / np.maximum(1, tracker["tokens"])).tolist()
                by_task_sq: dict[str, float] = {}
                for tname, tb in tracker["by_task"].items():
                    by_task_sq[tname] = float(np.mean(tb["delta_sq"] / np.maximum(1, tb["tokens"])))
                realized_energy_by_id[cid] = {
                    "mean_removed_squared_l2_per_layer_tok": float(np.mean(per_l)),
                    "per_layer_removed_squared_l2_per_tok": [float(v) for v in per_l],
                    "by_task_removed_squared_l2_per_layer_tok": by_task_sq,
                }
                group_members.setdefault(gname, []).append(cid)

            # Explicit per-task realized squared-L2 energy match check across ALL energy-matched pairs (incl. induction/non-induction!)
            def _ratio_by_task(id_num: str, id_den: str) -> dict[str, float]:
                bt_n = realized_energy_by_id[id_num]["by_task_removed_squared_l2_per_layer_tok"]
                bt_d = realized_energy_by_id[id_den]["by_task_removed_squared_l2_per_layer_tok"]
                return {tn: float(bt_n[tn] / max(1e-12, bt_d[tn])) for tn in sorted(bt_n.keys())}

            energy_match_diag = {
                "note": "Nominal scales calibrated on disjoint Region 2 intact activations; ratios report realized downstream squared-L2 perturbation energy per task (including position-restricted bigram_induction & matched_non_induction).",
                "eq_relay_to_eq_semantic_squared_l2_ratio_by_task": _ratio_by_task("eq_relay_minbank", "eq_semantic_minbank"),
                "all_relay_to_uni_like_relay_squared_l2_ratio_by_task": _ratio_by_task("all_relay", "uni_like_relay"),
                "all_semantic_to_uni_like_semantic_squared_l2_ratio_by_task": _ratio_by_task("all_semantic", "uni_like_semantic"),
            }

            intact = raw_by_id["intact"]
            succ_acc_0 = float(np.mean(intact["successor_2way_acc"]))
            succ_sw_acc_0 = float(np.mean(intact["successor_swapped_2way_acc"]))
            succ_gain_0 = float(np.mean(intact["successor_gain"]))
            succ_mshift_0 = float(np.mean(intact["successor_margin_shift"]))
            bind_acc_0 = float(np.mean(intact["binding_2way_acc"]))
            bind_sw_acc_0 = float(np.mean(intact["binding_swapped_2way_acc"]))
            bind_mshift_0 = float(np.mean(intact["binding_margin_shift"]))
            # Competence gate requires BOTH original AND swapped mapping reversal (>55% each) plus positive margin shift!
            competence = {
                "successor_2way_acc": succ_acc_0,
                "successor_swapped_2way_acc": succ_sw_acc_0,
                "successor_gain_nats": succ_gain_0,
                "successor_margin_shift": succ_mshift_0,
                "successor_competent": bool(succ_acc_0 > 0.55 and succ_sw_acc_0 > 0.55 and succ_mshift_0 > 0.1),
                "binding_2way_acc": bind_acc_0,
                "binding_swapped_2way_acc": bind_sw_acc_0,
                "binding_margin_shift": bind_mshift_0,
                "binding_competent": bool(bind_acc_0 > 0.55 and bind_sw_acc_0 > 0.55 and bind_mshift_0 > 0.1),
            }
            print(
                f"  [Intact Competence] Val={intact['fineweb_val_ppl']:.2f} | Ind={np.mean(intact['bigram_induction_ce']):.3f} | "
                f"NonInd={np.mean(intact['matched_non_induction_ce']):.3f} | Copy512={np.mean(intact['copy_512_ce']):.3f} | "
                f"SuccAcc={succ_acc_0*100:.1f}%/sw={succ_sw_acc_0*100:.1f}% (mshift={succ_mshift_0:+.2f}) | "
                f"BindAcc={bind_acc_0*100:.1f}%/sw={bind_sw_acc_0*100:.1f}% (mshift={bind_mshift_0:+.3f})",
                flush=True,
            )

            per_mask_summary = {
                cid: _summarize_condition(res, intact, realized_energy=realized_energy_by_id.get(cid))
                for cid, res in raw_by_id.items()
            }
            group_summary: dict[str, Any] = {}
            for gname, cids in group_members.items():
                if len(cids) == 1:
                    group_summary[gname] = per_mask_summary[cids[0]]
                else:
                    g_agg: dict[str, Any] = {"n_masks": len(cids), "mask_ids": cids, "metrics": {}}
                    for mk in METRIC_KEYS:
                        # Mask-level distribution across predetermined masks
                        d_means = np.array([per_mask_summary[cid]["metrics"][mk]["delta_vs_intact"]["mean"] for cid in cids])
                        v_means = np.array([per_mask_summary[cid]["metrics"][mk]["mean"] for cid in cids])
                        # Joint example-level paired bootstrap CI conditional on the predetermined mask set
                        per_ex_deltas = np.mean(
                            [np.asarray(raw_by_id[cid][mk], dtype=np.float64) - np.asarray(intact[mk], dtype=np.float64) for cid in cids],
                            axis=0,
                        )
                        g_agg["metrics"][mk] = {
                            "mean_across_masks": float(v_means.mean()),
                            "delta_mean_across_masks": float(d_means.mean()),
                            "delta_std_across_masks": float(d_means.std(ddof=1)),
                            "delta_min": float(d_means.min()),
                            "delta_max": float(d_means.max()),
                            "delta_example_bootstrap_ci": _paired_bootstrap_ci(per_ex_deltas),
                        }
                    group_summary[gname] = g_agg

            interactions = {
                "full_bank_all_relay_vs_all_semantic": _compute_interactions(
                    raw_by_id, competence, arm_a_id="all_relay", arm_b_id="all_semantic"
                ),
                "energy_matched_minbank_relay_vs_semantic": _compute_interactions(
                    raw_by_id, competence, arm_a_id="eq_relay_minbank", arm_b_id="eq_semantic_minbank"
                ),
                "full_relay_vs_energy_matched_uniform": _compute_interactions(
                    raw_by_id, competence, arm_a_id="all_relay", arm_b_id="uni_like_relay"
                ),
                "full_semantic_vs_energy_matched_uniform": _compute_interactions(
                    raw_by_id, competence, arm_a_id="all_semantic", arm_b_id="uni_like_semantic"
                ),
            }
            doc.setdefault("checkpoints", {})[ck_key] = {
                "checkpoint": ck_meta,
                "provenance": {"source_hash": STARTUP_HASH, "cache_hash": cache_hash, "env": env},
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "baseline_activation_energy_disjoint_cal": energy_stats,
                "energy_match_diagnostics": energy_match_diag,
                "realized_squared_l2_perturbation": realized_energy_by_id,
                "intact_competence": competence,
                "group_summary": group_summary,
                "bank_by_task_interactions": interactions,
                "per_mask_summary": per_mask_summary,
                "raw_per_example_core": {
                    cid: raw_by_id[cid]
                    for cid in (
                        "intact",
                        "all_relay",
                        "all_semantic",
                        "eq_relay_minbank",
                        "eq_semantic_minbank",
                        "uni_like_relay",
                        "uni_like_semantic",
                    )
                },
            }
            _atomic_write_json(OUT_EXP3_PATH, doc)
            print(
                f"  [Exp3 DONE {ck_key}] dVal(R={group_summary['ablate_all_relay']['metrics']['fineweb_val_ce']['delta_vs_intact']['mean']:+.3f}, "
                f"S={group_summary['ablate_all_semantic']['metrics']['fineweb_val_ce']['delta_vs_intact']['mean']:+.3f}, "
                f"Rand6={group_summary['ablate_random6']['metrics']['fineweb_val_ce']['delta_mean_across_masks']:+.3f}) | "
                f"dInd(R={group_summary['ablate_all_relay']['metrics']['bigram_induction_ce']['delta_vs_intact']['mean']:+.3f}, "
                f"S={group_summary['ablate_all_semantic']['metrics']['bigram_induction_ce']['delta_vs_intact']['mean']:+.3f}) | "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: Bank-Specific Causal Interventions on GRN-v3")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=[str(CKPT_DIR / "suite1_grn_v3.pt"), str(CKPT_DIR / "scaling1b_grn_v3.pt")],
    )
    parser.add_argument("--gpu", type=str, default="gpu1", choices=("gpu0", "gpu1"))
    args = parser.parse_args()

    if args.verify_only:
        dev = torch.device("cpu") if args.cpu else setup_and_verify_gpu(args.gpu)
        _verify_intervention_hook(dev)
        # Also verify dataset builder against real validation cache and tokenizer!
        _, val_arr, _, _ = load_cached_tokens(CACHE_DIR)
        ds_chk = _build_eval_datasets(val_arr, get_tokenizer())
        print(
            f"  [PASS Exp3 Dataset Verification] val={len(ds_chk['val_seqs'])} | cal={len(ds_chk['cal_seqs'])} | "
            f"ind_toks={int(ds_chk['ind_mask'].sum())}==non_ind={int(ds_chk['non_ind_mask'].sum())} | "
            f"spaced={len(ds_chk['spaced_primed'])} | succ={len(ds_chk['succ_primed'])} | bind={len(ds_chk['bind_primed'])}",
            flush=True,
        )
        return

    ckpts: list[Path] = []
    for p_str in args.checkpoints:
        p = Path(p_str)
        _check(p.is_file(), f"Requested checkpoint does not exist: {p}")
        ckpts.append(p)
    _check(len(ckpts) > 0, "No checkpoints specified")
    device = setup_and_verify_gpu(args.gpu)
    run_exp3(ckpts, device)


if __name__ == "__main__":
    main()

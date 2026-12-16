"""Comprehensive evaluation suite for Gated RelayNet experiments.

Fixes from Audit Pass 1:
  - C01: Chunked LM-head cross-entropy (`_chunked_lm_head_nll`) avoids 15+ GiB vocab-logit OOM at 32K.
  - M01: Copy Probe starts at `half - 1` so ALL `half` tokens of the repeated half are scored (asserted).
  - M06: Strict finiteness validation on all NLL/PPL metrics (never masks inf/NaN via min(loss, 30)).
  - M10: Zero-shot evaluation raises cleanly if any required benchmark cache is missing or empty.
  - L01: Explicit `max_pref >= 1` guard for LAMBADA and zero-shot context truncation.
  - L02: Sample-count-weighted batch aggregation of per-layer state Frobenius norm ||S||_F.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from data_prep import EXPECTED_ZEROSHOT_COUNTS, ZEROSHOT_SPEC_VERSION
from mixers import RelayLM, mean_state_frobenius_norm


def _autocast_ctx(device: torch.device):
    return torch.amp.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=(device.type == "cuda"),
    )


def _safe_ppl(mean_nll: float) -> float:
    if not math.isfinite(mean_nll) or mean_nll >= 700.0:
        raise FloatingPointError(f"Non-finite or unrepresentable NLL during evaluation: {mean_nll}")
    return math.exp(mean_nll)


def _chunked_lm_head_nll(
    model: RelayLM,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = 2048,
) -> float:
    """Compute exact summed cross-entropy from hidden states (B, L, D) in token blocks (C01).

    Peak vocab-logit memory is bounded by (chunk_tokens, vocab_size) (~0.4 GiB instead of 15+ GiB).
    """
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    y_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    total_nll = 0.0
    for s in range(0, n_tok, chunk_tokens):
        e = min(s + chunk_tokens, n_tok)
        logits = model.lm_head(h_flat[s:e]).float()
        nll = F.cross_entropy(logits, y_flat[s:e], reduction="sum")
        val = float(nll.item())
        if not math.isfinite(val):
            raise FloatingPointError(f"Non-finite chunk NLL at tokens [{s}:{e}]: {val}")
        total_nll += val
    return total_nll


def _compute_bigram_induction_mask(seq_np: np.ndarray) -> np.ndarray:
    """Given token sequences of shape (B, L + 1), return bool mask (B, L) for conditional repeated-bigram positions.

    Position t (predicting seq[t+1] given seq[t]) is an induction position iff there exists
    s < t - 1 such that seq[s] == seq[t] and seq[s+1] == seq[t+1].
    """
    B, Lp1 = seq_np.shape
    L = Lp1 - 1
    mask = np.zeros((B, L), dtype=bool)
    for b in range(B):
        row = seq_np[b]
        seen: dict[tuple[int, int], int] = {}
        for t in range(L):
            bg = (int(row[t]), int(row[t + 1]))
            prev = seen.get(bg)
            if prev is not None and prev < t - 1:
                mask[b, t] = True
            elif prev is None:
                seen[bg] = t
    return mask


@torch.no_grad()
def eval_val_and_bigram(
    model: RelayLM,
    val_tokens: np.ndarray,
    seq_len: int,
    batch_size: int = 8,
    device: torch.device | None = None,
    max_tokens: int = 262_144,
) -> dict[str, float]:
    """Evaluate validation PPL and conditional repeated-bigram induction loss on non-overlapping windows."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    usable = min(len(val_tokens) - 1, max_tokens)
    n_seqs = usable // seq_len
    if n_seqs <= 0:
        raise ValueError(f"Not enough val tokens ({len(val_tokens)}) for seq_len={seq_len}")

    total_nll = 0.0
    total_toks = 0
    ind_nll = 0.0
    ind_toks = 0

    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        seqs = np.stack(
            [val_tokens[i * seq_len : i * seq_len + seq_len + 1] for i in range(start, end)],
            axis=0,
        )
        ind_mask = _compute_bigram_induction_mask(seqs)

        x = torch.from_numpy(seqs[:, :-1].astype(np.int64)).to(device, non_blocking=True)
        y = torch.from_numpy(seqs[:, 1:].astype(np.int64)).to(device, non_blocking=True)

        with _autocast_ctx(device):
            h = model.forward_hidden(x)

        # Compute per-token loss in token blocks to keep peak VRAM small
        B_cur, L_cur, D = h.shape
        h_flat = h.reshape(-1, D)
        y_flat = y.reshape(-1)
        m_flat = torch.from_numpy(ind_mask.reshape(-1)).to(device)
        for s in range(0, h_flat.shape[0], 2048):
            e = min(s + 2048, h_flat.shape[0])
            logits = model.lm_head(h_flat[s:e]).float()
            losses = F.cross_entropy(logits, y_flat[s:e], reduction="none")
            s_sum = float(losses.sum().item())
            if not math.isfinite(s_sum):
                raise FloatingPointError(f"Non-finite validation loss encountered: {s_sum}")
            total_nll += s_sum
            total_toks += e - s
            ms = m_flat[s:e]
            if ms.any():
                ind_nll += float(losses[ms].sum().item())
                ind_toks += int(ms.sum().item())

    val_loss = total_nll / max(1, total_toks)
    bigram_loss: float | None = (ind_nll / ind_toks) if ind_toks > 0 else None  # L2-04: JSON-safe None
    return {
        "val_loss": val_loss,
        "val_ppl": _safe_ppl(val_loss),
        "bigram_ind_loss": bigram_loss,
        "bigram_ind_count": ind_toks,
        "eval_tokens": total_toks,
    }


@torch.no_grad()
def eval_copy_probe(
    model: RelayLM,
    val_tokens: np.ndarray,
    lengths: tuple[int, ...] = (512, 1024, 2048),
    n_samples: int = 16,
    device: torch.device | None = None,
) -> dict[str, dict[str, float]]:
    """Copy Probe: feed [chunk, chunk] of total length P and score ALL `half` targets of the repeated 2nd half (M01)."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    results: dict[str, dict[str, float]] = {}
    for P in lengths:
        half = P // 2
        stride = max(half, (len(val_tokens) - half) // max(1, n_samples))
        seqs = []
        for i in range(n_samples):
            off = (i * stride) % max(1, len(val_tokens) - half)
            chunk = val_tokens[off : off + half]
            seqs.append(np.concatenate([chunk, chunk], axis=0))
        arr = np.stack(seqs, axis=0)  # (n_samples, P)

        total_nll = 0.0
        total_correct = 0
        total_count = 0
        bs = 4 if P <= 1024 else 2

        for start in range(0, n_samples, bs):
            batch = arr[start : start + bs]
            x = torch.from_numpy(batch[:, :-1].astype(np.int64)).to(device)
            y = torch.from_numpy(batch[:, 1:].astype(np.int64)).to(device)
            with _autocast_ctx(device):
                h = model.forward_hidden(x)
            # y[:, half - 1 :] corresponds to batch[:, half : P], i.e., ALL `half` tokens of the 2nd copy (M01)
            h_2 = h[:, half - 1 :, :]
            y_2 = y[:, half - 1 :]
            assert y_2.shape[1] == half, f"Expected {half} copy targets, got {y_2.shape[1]}"

            h_flat = h_2.reshape(-1, h_2.shape[-1])
            y_flat = y_2.reshape(-1)
            for s in range(0, h_flat.shape[0], 2048):
                e = min(s + 2048, h_flat.shape[0])
                logits_2 = model.lm_head(h_flat[s:e]).float()
                loss_2 = F.cross_entropy(logits_2, y_flat[s:e], reduction="sum")
                preds_2 = logits_2.argmax(dim=-1)
                total_nll += float(loss_2.item())
                total_correct += int((preds_2 == y_flat[s:e]).sum().item())
                total_count += e - s

        mean_loss = total_nll / max(1, total_count)
        results[str(P)] = {
            "loss": mean_loss,
            "ppl": _safe_ppl(mean_loss),
            "acc": total_correct / max(1, total_count),
            "targets_per_sample": half,
        }
    return results


@torch.no_grad()
def eval_length_extrapolation(
    model: RelayLM,
    val_tokens: np.ndarray,
    lengths: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 32768),
    device: torch.device | None = None,
    max_tokens: int = 262_144,
    stream_seg_len: int = 2048,
) -> dict[str, dict[str, float | None]]:
    """Evaluate PPL and sample-weighted mean per-layer state norm ||S||_F across lengths up to 32K (C01, L02)."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    usable = min(len(val_tokens) - 1, max_tokens)
    is_recurrent = model.mixer_name != "transformer"
    results: dict[str, dict[str, float | None]] = {}

    for L in lengths:
        n_seqs = usable // L
        if n_seqs <= 0:
            continue

        total_nll = 0.0
        total_toks = 0
        weighted_norm_sum = 0.0
        norm_sample_count = 0

        if is_recurrent:
            bs = 8 if L <= 2048 else (4 if L <= 8192 else 2)
            for start in range(0, n_seqs, bs):
                end = min(start + bs, n_seqs)
                cur_b = end - start
                seqs = np.stack(
                    [val_tokens[i * L : i * L + L + 1] for i in range(start, end)],
                    axis=0,
                )
                states = model.init_states(cur_b, device=device)
                for seg_start in range(0, L, stream_seg_len):
                    seg_end = min(seg_start + stream_seg_len, L)
                    x = torch.from_numpy(seqs[:, seg_start:seg_end].astype(np.int64)).to(device, non_blocking=True)
                    y = torch.from_numpy(seqs[:, seg_start + 1 : seg_end + 1].astype(np.int64)).to(device, non_blocking=True)
                    with _autocast_ctx(device):
                        h, states = model.forward_hidden(x, states=states, detach_state=True, return_states=True)
                    total_nll += _chunked_lm_head_nll(model, h, y, chunk_tokens=2048)
                    total_toks += int(y.numel())

                sn = mean_state_frobenius_norm(states)
                if sn is not None:
                    weighted_norm_sum += sn * cur_b
                    norm_sample_count += cur_b
        else:
            # Transformer (RoPE): full-sequence SDPA FlashAttention + chunked LM-head CE (C01 fix!)
            bs = 4 if L <= 2048 else (2 if L <= 8192 else 1)
            for start in range(0, n_seqs, bs):
                end = min(start + bs, n_seqs)
                seqs = np.stack(
                    [val_tokens[i * L : i * L + L + 1] for i in range(start, end)],
                    axis=0,
                )
                x = torch.from_numpy(seqs[:, :-1].astype(np.int64)).to(device, non_blocking=True)
                y = torch.from_numpy(seqs[:, 1:].astype(np.int64)).to(device, non_blocking=True)
                with _autocast_ctx(device):
                    h = model.forward_hidden(x)
                total_nll += _chunked_lm_head_nll(model, h, y, chunk_tokens=2048)
                total_toks += int(y.numel())
                del h, x, y

        mean_loss = total_nll / max(1, total_toks)
        results[str(L)] = {
            "loss": mean_loss,
            "ppl": _safe_ppl(mean_loss),
            "state_norm": (weighted_norm_sum / norm_sample_count if norm_sample_count > 0 else None),
            "n_seqs": n_seqs,
        }
    return results


@torch.no_grad()
def eval_wikitext103(
    model: RelayLM,
    wiki_tokens: np.ndarray,
    seq_len: int,
    batch_size: int = 8,
    device: torch.device | None = None,
    max_tokens: int = 131_072,
) -> dict[str, float]:
    """Evaluate WikiText-103 test PPL over first 128K tokens."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    usable = min(len(wiki_tokens) - 1, max_tokens)
    n_seqs = usable // seq_len
    if n_seqs <= 0:
        raise ValueError(f"Not enough WikiText-103 tokens ({len(wiki_tokens)}) for seq_len={seq_len}")
    total_nll = 0.0
    total_toks = 0

    for start in range(0, n_seqs, batch_size):
        end = min(start + batch_size, n_seqs)
        seqs = np.stack(
            [wiki_tokens[i * seq_len : i * seq_len + seq_len + 1] for i in range(start, end)],
            axis=0,
        )
        x = torch.from_numpy(seqs[:, :-1].astype(np.int64)).to(device, non_blocking=True)
        y = torch.from_numpy(seqs[:, 1:].astype(np.int64)).to(device, non_blocking=True)
        with _autocast_ctx(device):
            h = model.forward_hidden(x)
        total_nll += _chunked_lm_head_nll(model, h, y, chunk_tokens=2048)
        total_toks += int(y.numel())

    loss = total_nll / max(1, total_toks)
    return {"loss": loss, "ppl": _safe_ppl(loss), "eval_tokens": total_toks}


@torch.no_grad()
def eval_lambada(
    model: RelayLM,
    lambada_items: list[dict[str, Any]],
    max_seq_len: int = 1024,
    batch_size: int = 16,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Evaluate LAMBADA target-word PPL (word-level) and exact-match accuracy."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    total_word_nll = 0.0
    total_exact = 0
    n_eval = 0

    for start in range(0, len(lambada_items), batch_size):
        batch = lambada_items[start : start + batch_size]
        seqs: list[list[int]] = []
        tgt_spans: list[tuple[int, int]] = []
        for item in batch:
            pref = item["prefix_ids"]
            tgt = item["target_ids"]
            if len(tgt) >= max_seq_len:
                raise ValueError(f"LAMBADA target length {len(tgt)} >= max_seq_len {max_seq_len}")
            max_pref = max(1, max_seq_len - len(tgt))  # L01 guard
            if len(pref) > max_pref:
                pref = pref[-max_pref:]
            full = pref + tgt
            seqs.append(full)
            tgt_spans.append((len(pref), len(full)))

        max_len = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for idx, s in enumerate(seqs):
            inp[idx, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        with _autocast_ctx(device):
            h = model.forward_hidden(inp[:, :-1])  # L2-06: only apply lm_head on scored target positions!

        for idx, (pref_len, full_len) in enumerate(tgt_spans):
            pos_start = pref_len - 1
            pos_end = full_len - 1
            tgt_toks = inp[idx, pref_len:full_len]
            h_slice = h[idx, pos_start:pos_end]  # (tgt_len, D)
            lp_slice = F.log_softmax(model.lm_head(h_slice).float(), dim=-1)
            word_lp = lp_slice.gather(-1, tgt_toks[:, None]).squeeze(-1).sum().item()
            if not math.isfinite(word_lp):
                raise FloatingPointError(f"Non-finite LAMBADA logprob: {word_lp}")
            preds = lp_slice.argmax(dim=-1)
            exact = bool((preds == tgt_toks).all().item())

            total_word_nll += -word_lp
            total_exact += int(exact)
            n_eval += 1
        del h, inp

    mean_nll = total_word_nll / max(1, n_eval)
    return {
        "ppl": _safe_ppl(mean_nll),
        "word_nll": mean_nll,
        "acc": total_exact / max(1, n_eval),
        "n": n_eval,
    }


@torch.no_grad()
def _score_loglikelihood_pairs(
    model: RelayLM,
    pairs: list[tuple[list[int], list[int]]],
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
) -> tuple[list[float], list[float]]:
    """Score (ctx_ids, cont_ids) pairs -> (raw_sum_logprob, token_len_norm_logprob)."""
    raw_scores: list[float] = []
    norm_scores: list[float] = []

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        seqs: list[list[int]] = []
        spans: list[tuple[int, int]] = []
        for ctx, cont in batch:
            if not ctx or not cont:
                raise ValueError("Empty context or continuation in zero-shot benchmark")
            if len(cont) >= max_seq_len:
                raise ValueError(f"Zero-shot continuation length {len(cont)} >= max_seq_len {max_seq_len}")
            max_ctx = max(1, max_seq_len - len(cont))
            if len(ctx) > max_ctx:
                ctx = ctx[-max_ctx:]
            full = ctx + cont
            seqs.append(full)
            spans.append((len(ctx), len(full)))

        max_len = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        for idx, s in enumerate(seqs):
            inp[idx, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        with _autocast_ctx(device):
            h = model.forward_hidden(inp[:, :-1])  # L2-06: gather scored hidden positions only

        for idx, (ctx_len, full_len) in enumerate(spans):
            cont_len = full_len - ctx_len
            tgt_toks = inp[idx, ctx_len:full_len]
            h_slice = h[idx, ctx_len - 1 : full_len - 1]
            lp_slice = F.log_softmax(model.lm_head(h_slice).float(), dim=-1)
            s_lp = float(lp_slice.gather(-1, tgt_toks[:, None]).squeeze(-1).sum().item())
            if not math.isfinite(s_lp):
                raise FloatingPointError(f"Non-finite zero-shot logprob: {s_lp}")
            raw_scores.append(s_lp)
            norm_scores.append(s_lp / cont_len)
        del h, inp

    return raw_scores, norm_scores


@torch.no_grad()
def eval_zeroshot_benchmarks(
    model: RelayLM,
    cache_dir: Path,
    max_seq_len: int = 1024,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate zero-shot log-likelihood accuracy on PIQA, HellaSwag-500, WinoGrande, and ARC-Easy (M10)."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    # M2-08: Enforce frozen zeroshot_spec.json contract & expected item counts before evaluation
    spec_path = cache_dir / "zeroshot_spec.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"Missing {spec_path}; run `python data_prep.py` first.")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("spec_version") != ZEROSHOT_SPEC_VERSION:
        raise RuntimeError(f"Zero-shot spec version mismatch: {spec.get('spec_version')!r} != {ZEROSHOT_SPEC_VERSION!r}")

    tasks = [
        ("piqa", cache_dir / "zeroshot_piqa.json"),
        ("hellaswag", cache_dir / "zeroshot_hellaswag_500.json"),
        ("winogrande", cache_dir / "zeroshot_winogrande.json"),
        ("arc_easy", cache_dir / "zeroshot_arc_easy.json"),
    ]
    out: dict[str, dict[str, float]] = {}

    for name, path in tasks:
        if not path.exists():
            raise FileNotFoundError(f"Missing required zero-shot cache file: {path}")
        items = json.loads(path.read_text(encoding="utf-8"))
        exp_n = EXPECTED_ZEROSHOT_COUNTS[name]
        if len(items) != exp_n:
            raise RuntimeError(f"Zero-shot {name} count mismatch: got {len(items)}, expected {exp_n}")
        if spec.get("tasks", {}).get(name, {}).get("count") != exp_n:
            raise RuntimeError(f"Zero-shot spec count mismatch for {name}")
        pairs: list[tuple[list[int], list[int]]] = []
        choice_counts: list[int] = []
        labels: list[int] = []

        for item in items:
            if item.get("mode") == "per_choice_ctx":
                ctxs = item["ctx_ids_list"]
                cont = item["cont_ids"]
                for ctx in ctxs:
                    pairs.append((ctx, cont))
                choice_counts.append(len(ctxs))
            else:
                ctx = item["ctx_ids"]
                choices = item["choice_ids"]
                for ch in choices:
                    pairs.append((ctx, ch))
                choice_counts.append(len(choices))
            labels.append(int(item["label"]))

        raw_scores, norm_scores = _score_loglikelihood_pairs(model, pairs, max_seq_len, batch_size, device)

        correct_raw = 0
        correct_norm = 0
        ptr = 0
        for n_c, lbl in zip(choice_counts, labels):
            rs = raw_scores[ptr : ptr + n_c]
            ns = norm_scores[ptr : ptr + n_c]
            ptr += n_c
            if int(np.argmax(rs)) == lbl:
                correct_raw += 1
            if int(np.argmax(ns)) == lbl:
                correct_norm += 1

        n_items = len(labels)
        out[name] = {
            "acc": correct_raw / n_items,
            "acc_norm": correct_norm / n_items,
            "n": n_items,
        }
    return out

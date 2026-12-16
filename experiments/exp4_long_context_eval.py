"""Experiment 4 — Identical-Suffix Long-Context Perplexity & Distance-Controlled Retrieval (n=128).

Separates extrapolation stability from genuine long-range context utilization across all trained
125M checkpoints (canonical GRN-v3, decoupled All-Relay GRN-v2a, readout-matched All-Relay Exp 1,
GDN-2, Transformer RoPE, Falcon-1, Mamba-2, plus 1B checkpoints):

  Data (`--prep-heldout`, CPU):
    Streams 12M tokens from a pinned HuggingFace revision of the FineWeb-Edu tail shard
    (`sample/10BT/013_00000.parquet`, ~8.3B tokens past the end of `fineweb_train_1b.bin`) into
    `data_cache/fineweb_val_long.bin` + `fineweb_val_long_meta.json` with verified monotonic
    document spans (`doc_spans`, every span ending on EOT) and direct 64-token exact fingerprint
    disjointness verification across ALL alignments against `fineweb_val.bin`, `fineweb_train.bin`,
    and `fineweb_train_1b.bin`. Never modifies existing `data_cache/fineweb_*.bin` or `cache_manifest.json`.

  Part A — Identical-Suffix Perplexity (`L in {1024, 2048, 4096, 8192, 16384, 32768}`):
    - Fixed 512-token scored suffix; prefix extended backwards keeping scored targets & document
      positions identical across all context lengths; independent state reset per length.
    - Separates packed-document windows (`n=128` strictly non-overlapping 32K windows in `[0, 5.2M)`
      with unrelated donors drawn strictly from `[5.2M, 10.4M)`) from pure within-document windows
      (single long documents with zero EOT tokens in natural, unrelated, and shuffled prefixes).
    - Controls at every L > 1024: `natural`, `unrelated` (distant prefix >1024 replaced by disjoint
      unrelated text preserving final 512 local prefix + 512 suffix), and `shuffled` (32-token
      block-shuffled distant prefix preserving final 1,024 tokens).
    - Reports mean CE & PPL, delta vs 1K, doubling increments, natural-vs-unrelated & natural-vs-shuffled
      differences, all with 1,000-resample paired bootstrap 95% CIs.

  Part B — Distance-Controlled Spaced Retrieval (`D in {512, 1024, 2048, 4096, 8192, 16384, 32000}`):
    - Uses `n=128` matched `(target_needle, alt_needle, filler_32k)` tuples across ALL 7 distances so
      every distance evaluates the exact same 128 needles/targets.
    - Both `target_needle` and `alt_needle` are sampled independently of `filler` (eliminating
      opening-seam confounds), counterbalanced across even/odd items, with 2 distractors inserted
      at 1/3 and 2/3 distance and strict zero-bigram-overlap checks across all fillers, distractors,
      and seams at every distance.
    - Reports both `filler_distance` (`D`) and `needle_separation` (`D + needle_len`), primed/unprimed
      CE, retrieval gain (nats/tok), primed/unprimed accuracy, accuracy gain, and paired bootstrap CIs.

Writes exclusively to `results/exp4_long_context_eval.json`.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_prep import CACHE_DIR, get_tokenizer, verify_cache_manifest
from exp1_matched_all_relay import CKPT_EXP1_DIR
from mamba2_baseline import Mamba2LM
from mixers import build_lm
from run_factorial_2x2 import RelayLMFactorial
from run_suite import (
    CKPT_DIR,
    RESULTS_DIR,
    VOCAB_SIZE,
    setup_and_verify_gpu,
)
from v2a_ablations import build_v2a_lm
from v3_ablations import (
    _atomic_write_json,
    _check,
    _device_info,
    _fsync_dir,
    _read_json_or_empty,
    _sha256_file_stream,
    _suite_and_gpu_lock,
    build_v3_lm,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_EXP4_PATH = RESULTS_DIR / "exp4_long_context_eval.json"
LONG_VAL_BIN = CACHE_DIR / "fineweb_val_long.bin"
LONG_VAL_META = CACHE_DIR / "fineweb_val_long_meta.json"
LONG_VAL_LOCK = CACHE_DIR / ".prep_val_long.lock"
LONG_VAL_MIN_TOKENS = 12_000_000
TAIL_SHARD_REL = "sample/10BT/013_00000.parquet"
PINNED_HF_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
LONG_VAL_SCHEMA_VER = 3

CONTEXT_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
RETRIEVAL_DISTANCES = (512, 1024, 2048, 4096, 8192, 16384, 32000)

SOURCE_DEPS = (
    "gated_relaynet_v3.py",
    "mixers.py",
    "mamba2_baseline.py",
    "run_factorial_2x2.py",
    "exp4_long_context_eval.py",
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


def _is_hex_sha256(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _find_overlapping_doc_indices(
    doc_fps: list[tuple[int, bytes]],
    ref_path: Path,
    *,
    required: bool = True,
    chunk_tokens: int = 8_000_000,
) -> set[int]:
    """Exact zero-false-negative 64-token overlap check across ALL token alignments in `ref_path`."""
    if required:
        _check(ref_path.is_file(), f"Required reference cache missing for decontamination: {ref_path}")
    elif not ref_path.is_file():
        return set()
    if not doc_fps:
        return set()
    fp_by_u64: dict[int, list[tuple[int, bytes]]] = {}
    for doc_idx, fp_bytes in doc_fps:
        k = int(np.frombuffer(fp_bytes[:8], dtype=np.uint64)[0])
        fp_by_u64.setdefault(k, []).append((doc_idx, fp_bytes))
    key_arr = np.fromiter(fp_by_u64.keys(), dtype=np.uint64)

    n_ref = ref_path.stat().st_size // 2
    ref_mm = np.memmap(ref_path, dtype=np.uint16, mode="r", shape=(n_ref,))
    matched: set[int] = set()
    step = chunk_tokens - 64
    for start in range(0, max(1, n_ref - 63), step):
        end = min(n_ref, start + chunk_tokens)
        seg = np.ascontiguousarray(ref_mm[start:end])
        n_seg = len(seg)
        if n_seg < 64:
            continue
        for phase in range(4):
            lim = ((n_seg - phase) // 4) * 4
            if lim < 4:
                continue
            u64_view = seg[phase : phase + lim].view(np.uint64)
            hits = np.flatnonzero(np.isin(u64_view, key_arr))
            for h_idx in hits:
                tok_pos = phase + int(h_idx) * 4
                if tok_pos + 64 > n_seg:
                    continue
                k = int(u64_view[h_idx])
                cand_bytes = seg[tok_pos : tok_pos + 64].tobytes()
                for doc_idx, ref_b in fp_by_u64[k]:
                    if cand_bytes == ref_b:
                        matched.add(doc_idx)
    del ref_mm
    return matched


def _extract_doc_tiles_64(toks: np.ndarray) -> list[bytes]:
    """Tile EVERY non-overlapping 64-token block across a document (guarantees catching ANY >=127-tok exact match!)."""
    if len(toks) < 65:
        return []
    content = toks[:-1]  # exclude trailing EOT
    m = len(content)
    tiles = [content[o : o + 64].tobytes() for o in range(0, m - 63, 64)]
    if m >= 64 and (m % 64) != 0:
        tiles.append(content[m - 64 : m].tobytes())
    return tiles


def _hash_1b_and_prefix(path: Path, prefix_bytes: int) -> tuple[str, str]:
    """Single-pass streaming SHA-256 of both full `fineweb_train_1b.bin` and its exact 510M prefix."""
    h_full = hashlib.sha256()
    h_pref = hashlib.sha256()
    rem = prefix_bytes
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h_full.update(chunk)
            if rem > 0:
                take = min(rem, len(chunk))
                h_pref.update(chunk[:take])
                rem -= take
    _check(rem == 0, f"{path} shorter than expected 510M prefix ({prefix_bytes} bytes)")
    return h_full.hexdigest(), h_pref.hexdigest()


def _current_ref_hashes() -> dict[str, Any]:
    """Authenticate current on-disk validation and training caches directly from bytes for decontamination provenance."""
    cache_hash = verify_cache_manifest(CACHE_DIR)
    manifest = json.loads((CACHE_DIR / "cache_manifest.json").read_text(encoding="utf-8"))
    val_sha = manifest["files"]["fineweb_val.bin"]["sha256"]
    train_510m_sha = manifest["files"]["fineweb_train.bin"]["sha256"]
    train_510m_bytes = (CACHE_DIR / "fineweb_train.bin").stat().st_size
    train_1b_p = CACHE_DIR / "fineweb_train_1b.bin"
    train_1b_meta_p = CACHE_DIR / "fineweb_train_1b_meta.json"
    train_1b_sha: str | None = None
    train_1b_covers_510m = False
    if train_1b_p.is_file():
        _check(train_1b_meta_p.is_file(), "fineweb_train_1b.bin present without fineweb_train_1b_meta.json")
        m1b = json.loads(train_1b_meta_p.read_text(encoding="utf-8"))
        _check(_is_hex_sha256(m1b.get("sha256")), "Invalid fineweb_train_1b_meta.json sha256")
        actual_1b_sha, actual_pref_sha = _hash_1b_and_prefix(train_1b_p, train_510m_bytes)
        _check(actual_1b_sha == m1b["sha256"], f"fineweb_train_1b.bin SHA mismatch: {actual_1b_sha} != {m1b['sha256']}")
        train_1b_sha = actual_1b_sha
        train_1b_covers_510m = bool(
            m1b.get("val_prefix_verified") is True
            and actual_pref_sha == train_510m_sha
            and m1b.get("legacy_train_prefix_sha256") == train_510m_sha
        )
    return {
        "cache_manifest_hash": cache_hash,
        "fineweb_val_sha256": val_sha,
        "fineweb_train_510m_sha256": train_510m_sha,
        "fineweb_train_1b_sha256": train_1b_sha,
        "train_1b_verified_superset_of_510m": train_1b_covers_510m,
    }


def _validate_doc_spans(arr: np.ndarray, doc_spans: list[list[int]], eot: int) -> None:
    _check(isinstance(doc_spans, list) and len(doc_spans) > 0, "Empty doc_spans")
    prev_e = 0
    for idx, span in enumerate(doc_spans):
        _check(isinstance(span, list) and len(span) == 2, f"Malformed doc_span at {idx}")
        s, e = int(span[0]), int(span[1])
        _check(s == prev_e and s < e <= len(arr), f"Non-monotonic doc_span at {idx}: [{s}, {e}) after {prev_e}")
        _check(int(arr[e - 1]) == eot, f"doc_span {idx} [{s}, {e}) does not end with EOT")
        prev_e = e
    _check(prev_e == len(arr), f"Trailing unverified partial tokens after final doc_span: {prev_e} != {len(arr)}")


def prepare_disjoint_long_val_cache(force_rebuild: bool = False) -> dict[str, Any]:
    """Stream >=12M complete-document tokens from hardcoded pinned HF revision with full-tile 64-gram decontamination."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    enc = get_tokenizer()
    eot = enc.eot_token
    ref_hashes = _current_ref_hashes()

    with open(LONG_VAL_LOCK, "a+") as lock_fd:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        try:
            if not force_rebuild and LONG_VAL_BIN.is_file() and LONG_VAL_META.is_file():
                meta = json.loads(LONG_VAL_META.read_text(encoding="utf-8"))
                n_toks = int(meta.get("tokens", 0))
                if (
                    meta.get("schema_version") == LONG_VAL_SCHEMA_VER
                    and n_toks >= LONG_VAL_MIN_TOKENS
                    and LONG_VAL_BIN.stat().st_size == n_toks * 2
                    and _is_hex_sha256(meta.get("sha256"))
                    and _sha256_file_stream(LONG_VAL_BIN) == meta["sha256"]
                    and meta.get("tail_shard") == TAIL_SHARD_REL
                    and meta.get("hf_revision") == PINNED_HF_REVISION
                    and meta.get("ref_hashes") == ref_hashes
                    and meta.get("val_64gram_tile_overlaps") == 0
                    and meta.get("train_510m_64gram_tile_overlaps") == 0
                    and (
                        ref_hashes["fineweb_train_1b_sha256"] is None
                        or meta.get("train_1b_64gram_tile_overlaps") == 0
                    )
                ):
                    arr_chk = np.memmap(LONG_VAL_BIN, dtype=np.uint16, mode="r", shape=(n_toks,))
                    _validate_doc_spans(arr_chk, meta["doc_spans"], eot)
                    del arr_chk
                    print(
                        f"[LongVal Cache] Verified v{LONG_VAL_SCHEMA_VER} on disk ({n_toks:,} tok, {meta['n_docs']:,} complete docs, "
                        f"rev={PINNED_HF_REVISION[:12]}, tile_overlaps val/510M/1B="
                        f"{meta['val_64gram_tile_overlaps']}/{meta['train_510m_64gram_tile_overlaps']}/{meta['train_1b_64gram_tile_overlaps']}, "
                        f"long_docs>=8K={meta['n_docs_ge_8k']}, >=16K={meta['n_docs_ge_16k']}, >=32K={meta['n_docs_ge_32k']})",
                        flush=True,
                    )
                    return meta

            from datasets import load_dataset

            t0 = time.time()
            raw_target = int(LONG_VAL_MIN_TOKENS * 1.30)  # 30% buffer for full-tile 64-gram decontamination
            print(
                f"[LongVal Cache] Streaming ~{raw_target:,} raw tokens from hardcoded pinned revision "
                f"{PINNED_HF_REVISION[:12]} ({TAIL_SHARD_REL}) for full-tile 64-gram decontamination...",
                flush=True,
            )
            url = f"hf://datasets/HuggingFaceFW/fineweb-edu@{PINNED_HF_REVISION}/{TAIL_SHARD_REL}"
            ds = load_dataset("parquet", data_files=url, split="train", streaming=True)

            raw_docs: list[np.ndarray] = []
            raw_tok_count = 0
            for row in ds:
                text = row.get("text", "")
                if not text:
                    continue
                toks = enc.encode_ordinary(text)
                if not toks:
                    continue
                toks.append(eot)
                arr_d = np.asarray(toks, dtype=np.uint16)
                raw_docs.append(arr_d)
                raw_tok_count += len(arr_d)
                if raw_tok_count >= raw_target:
                    break
            _check(raw_tok_count >= LONG_VAL_MIN_TOKENS, f"Tail shard ended early at {raw_tok_count:,} < {LONG_VAL_MIN_TOKENS:,}")

            # Tile EVERY non-overlapping 64-token block (+ tail tile) of every document against ALL alignments in val + train caches!
            t_chk = time.time()
            raw_fps: list[tuple[int, bytes]] = []
            for d_idx, d_arr in enumerate(raw_docs):
                for fp_b in _extract_doc_tiles_64(d_arr):
                    raw_fps.append((d_idx, fp_b))
            bad_val = _find_overlapping_doc_indices(raw_fps, CACHE_DIR / "fineweb_val.bin", required=True)
            train_1b_p = CACHE_DIR / "fineweb_train_1b.bin"
            if train_1b_p.is_file() and ref_hashes["train_1b_verified_superset_of_510m"]:
                # Verified exact superset: single scan of 1.01B covers both 510M and 1B!
                bad_1b = _find_overlapping_doc_indices(raw_fps, train_1b_p, required=True)
                bad_510m = bad_1b
            else:
                bad_510m = _find_overlapping_doc_indices(raw_fps, CACHE_DIR / "fineweb_train.bin", required=True)
                bad_1b = _find_overlapping_doc_indices(raw_fps, train_1b_p, required=False) if train_1b_p.is_file() else set()
            bad_docs = bad_val | bad_510m | bad_1b
            clean_docs = [d_arr for d_idx, d_arr in enumerate(raw_docs) if d_idx not in bad_docs]
            print(
                f"  [Full-Tile Decontamination in {time.time()-t_chk:.1f}s] {len(raw_fps):,} 64-tok tiles -> "
                f"filtered {len(bad_docs)}/{len(raw_docs)} docs (val={len(bad_val)}, train_510m/1b={len(bad_510m)}/{len(bad_1b)})",
                flush=True,
            )

            # Pack ONLY complete documents until total >= LONG_VAL_MIN_TOKENS (zero unverified trailing partial doc!)
            packed_docs: list[np.ndarray] = []
            doc_spans: list[list[int]] = []
            pos = 0
            for d_arr in clean_docs:
                packed_docs.append(d_arr)
                doc_spans.append([pos, pos + len(d_arr)])
                pos += len(d_arr)
                if pos >= LONG_VAL_MIN_TOKENS:
                    break
            _check(pos >= LONG_VAL_MIN_TOKENS, f"Decontaminated complete-doc stream ended early at {pos:,} < {LONG_VAL_MIN_TOKENS:,}")
            n_toks = pos

            tmp_path = CACHE_DIR / f".fineweb_val_long.bin.tmp.{os.getpid()}"
            mm: np.memmap | None = None
            try:
                mm = np.memmap(tmp_path, dtype=np.uint16, mode="w+", shape=(n_toks,))
                for (s, e), d_arr in zip(doc_spans, packed_docs):
                    mm[s:e] = d_arr
                mm.flush()
                del mm
                mm = None
                with open(tmp_path, "rb") as f:
                    os.fsync(f.fileno())
                sha = _sha256_file_stream(tmp_path)

                arr_tmp = np.memmap(tmp_path, dtype=np.uint16, mode="r", shape=(n_toks,))
                _validate_doc_spans(arr_tmp, doc_spans, eot)

                # Independent post-pack verification across EVERY 64-token tile of EVERY packed document!
                final_fps: list[tuple[int, bytes]] = []
                for d_idx, (s, e) in enumerate(doc_spans):
                    for fp_b in _extract_doc_tiles_64(arr_tmp[s:e]):
                        final_fps.append((d_idx, fp_b))
                ov_val = len(_find_overlapping_doc_indices(final_fps, CACHE_DIR / "fineweb_val.bin", required=True))
                if train_1b_p.is_file() and ref_hashes["train_1b_verified_superset_of_510m"]:
                    ov_1b = len(_find_overlapping_doc_indices(final_fps, train_1b_p, required=True))
                    ov_510m = ov_1b
                else:
                    ov_510m = len(_find_overlapping_doc_indices(final_fps, CACHE_DIR / "fineweb_train.bin", required=True))
                    ov_1b = len(_find_overlapping_doc_indices(final_fps, train_1b_p, required=True)) if train_1b_p.is_file() else -1
                del arr_tmp
                _check(
                    ov_val == 0 and ov_510m == 0 and (not train_1b_p.is_file() or ov_1b == 0),
                    f"Post-pack full-tile overlap persisted: val={ov_val}, 510M={ov_510m}, 1B={ov_1b}",
                )

                LONG_VAL_META.unlink(missing_ok=True)
                _fsync_dir(CACHE_DIR)
                os.replace(tmp_path, LONG_VAL_BIN)
                _fsync_dir(CACHE_DIR)

                lens = [e - s for s, e in doc_spans]
                meta = {
                    "schema_version": LONG_VAL_SCHEMA_VER,
                    "dataset": "HuggingFaceFW/fineweb-edu",
                    "hf_revision": PINNED_HF_REVISION,
                    "tail_shard": TAIL_SHARD_REL,
                    "decontamination_method": "all_nonoverlapping_64tok_tiles_plus_tail_vs_all_reference_alignments (guarantees zero exact >=127-tok matches)",
                    "ref_hashes": ref_hashes,
                    "tokens": n_toks,
                    "n_docs": len(doc_spans),
                    "n_docs_filtered_overlap": len(bad_docs),
                    "n_docs_ge_4k": sum(1 for x in lens if x >= 4096 + 2),
                    "n_docs_ge_8k": sum(1 for x in lens if x >= 8192 + 2),
                    "n_docs_ge_16k": sum(1 for x in lens if x >= 16384 + 2),
                    "n_docs_ge_32k": sum(1 for x in lens if x >= 32768 + 2),
                    "n_tiles_64_checked": len(final_fps),
                    "val_64gram_tile_overlaps": ov_val,
                    "train_510m_64gram_tile_overlaps": ov_510m,
                    "train_1b_64gram_tile_overlaps": ov_1b,
                    "sha256": sha,
                    "elapsed_s": round(time.time() - t0, 1),
                    "doc_spans": doc_spans,
                }
                _atomic_write_json(LONG_VAL_META, meta)
                print(
                    f"[LongVal Cache OK] Cached {n_toks:,} tok ({len(doc_spans):,} complete clean docs, filtered {len(bad_docs)}; "
                    f">=8K:{meta['n_docs_ge_8k']}, >=16K:{meta['n_docs_ge_16k']}, >=32K:{meta['n_docs_ge_32k']}) in {time.time()-t0:.1f}s",
                    flush=True,
                )
                return meta
            except BaseException:
                if mm is not None:
                    del mm
                tmp_path.unlink(missing_ok=True)
                raise
        finally:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)


def _discover_checkpoints() -> list[tuple[str, str, Path]]:
    """Return list of (model_label, arch_kind, ckpt_path) for all available trained 125M checkpoints."""
    cands = [
        ("grn_v3", "grn_v3", CKPT_DIR / "suite1_grn_v3.pt"),
        ("grn_v2a", "grn_v2a", CKPT_DIR / "suite1_grn_v2a.pt"),
        ("matched_all_relay_s42", "matched_all_relay", CKPT_EXP1_DIR / "matched_all_relay_s42.pt"),
        ("gdn2", "mixers_gdn2", CKPT_DIR / "suite1_gdn2.pt"),
        ("transformer", "mixers_transformer", CKPT_DIR / "suite1_transformer.pt"),
        ("falcon1", "mixers_falcon1", CKPT_DIR / "suite1_falcon1.pt"),
        ("mamba2", "mamba2", CKPT_DIR / "suite1_mamba2.pt"),
        ("grn_v3_1b", "grn_v3", CKPT_DIR / "scaling1b_grn_v3.pt"),
        ("transformer_1b", "mixers_transformer", CKPT_DIR / "scaling1b_transformer.pt"),
        ("gdn2_1b", "mixers_gdn2", CKPT_DIR / "scaling1b_gdn2.pt"),
    ]
    return [(lbl, kind, p) for lbl, kind, p in cands if p.is_file()]


def _load_checkpoint_model(kind: str, ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    sha = _sha256_file_stream(ckpt_path)
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    d_model = int(obj.get("d_model", 768))
    n_heads = int(obj.get("n_heads", 12))
    n_layers = int(obj.get("n_layers", 12))
    d_ff = int(obj["d_ff"])
    sd = obj["state_dict"]

    if kind == "grn_v3":
        model = build_v3_lm("grn_v3", VOCAB_SIZE, d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=64)
    elif kind == "grn_v2a":
        model = build_v2a_lm("grn_v2a", VOCAB_SIZE, d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=64)
    elif kind == "matched_all_relay":
        model = RelayLMFactorial(
            "matched_all_relay",
            VOCAB_SIZE,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            write_mode="all_lag1",
            read_mode="half_blended",
            chunk_size=64,
        )
    elif kind == "mamba2":
        model = Mamba2LM(VOCAB_SIZE, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff, chunk_size=64)
    elif kind.startswith("mixers_"):
        mname = kind[len("mixers_") :]
        model = build_lm(mname, VOCAB_SIZE, d_model=d_model, n_heads=n_heads, n_layers=n_layers, chunk_size=64, grad_checkpointing=False)
    else:
        raise ValueError(f"Unknown checkpoint kind: {kind}")

    _check(model.d_ff == d_ff, f"{ckpt_path}: d_ff={d_ff} != built d_ff={model.d_ff}")
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, {"path": str(ckpt_path), "sha256": sha, "d_model": d_model, "n_heads": n_heads, "n_layers": n_layers, "d_ff": d_ff}


@torch.no_grad()
def _score_suffix_nll(
    model: nn.Module,
    seq_1d: np.ndarray,
    score_last_k: int,
    device: torch.device,
    is_transformer: bool,
    stream_chunk: int = 1024,
) -> tuple[float, float]:
    """Score mean NLL and next-token accuracy on the final `score_last_k` target tokens of `seq_1d` (length L+1).

    Runs `lm_head` in identical FP32 precision inside `autocast(enabled=False)` for BOTH Transformer
    and recurrent models. Resets recurrent state independently on every call.
    """
    L = len(seq_1d) - 1
    _check(0 < score_last_k <= L, f"Invalid score_last_k={score_last_k} for L={L}")
    use_amp = device.type == "cuda"
    lm_w_fp32 = model.lm_head.weight.float()

    if is_transformer:
        inp = torch.from_numpy(seq_1d[:-1][None, :].astype(np.int64)).to(device)
        tgt = torch.from_numpy(seq_1d[-score_last_k:][None, :].astype(np.int64)).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            h = model.forward_hidden(inp)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            logits = F.linear(h[:, -score_last_k:, :].float(), lm_w_fp32)
        nll = float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1)).item())
        acc = float((logits.argmax(dim=-1) == tgt).float().mean().item())
        return nll, acc

    states = None
    score_start = L - score_last_k
    nll_sum = 0.0
    acc_sum = 0.0
    scored = 0
    pos = 0
    while pos < L:
        end = min(L, pos + stream_chunk)
        inp = torch.from_numpy(seq_1d[pos:end][None, :].astype(np.int64)).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            h, states = model.forward_hidden(inp, states=states, detach_state=True, return_states=True)
        if end > score_start:
            lo = max(0, score_start - pos)
            tgt = torch.from_numpy(seq_1d[pos + lo + 1 : end + 1][None, :].astype(np.int64)).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                logits = F.linear(h[:, lo:, :].float(), lm_w_fp32)
            n_tok = tgt.numel()
            nll_sum += float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="sum").item())
            acc_sum += float((logits.argmax(dim=-1) == tgt).float().sum().item())
            scored += n_tok
        pos = end
    _check(scored == score_last_k, f"Scored {scored} != expected {score_last_k}")
    return nll_sum / scored, acc_sum / scored


def _paired_bootstrap(arr: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "se": float(arr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
        "n": int(n),
    }


def _extract_non_eot_donor(arr: np.ndarray, start_offset: int, needed: int, eot: int, forbid_lo: int, forbid_hi: int) -> np.ndarray:
    """Collect `needed` consecutive non-EOT tokens strictly outside `[forbid_lo, forbid_hi)`."""
    out = np.empty(needed, dtype=np.int64)
    filled = 0
    cur = start_offset
    n_arr = len(arr)
    steps = 0
    while filled < needed:
        if forbid_lo <= cur < forbid_hi:
            cur = forbid_hi
        if cur >= n_arr:
            cur = 0
            if forbid_lo <= cur < forbid_hi:
                cur = forbid_hi
        chunk_end = min(n_arr, cur + 65_536)
        if cur < forbid_lo < chunk_end:
            chunk_end = forbid_lo
        sl = arr[cur:chunk_end]
        sl_clean = sl[sl != eot]
        take = min(len(sl_clean), needed - filled)
        if take > 0:
            out[filled : filled + take] = sl_clean[:take].astype(np.int64)
            filled += take
        cur = chunk_end
        steps += 1
        _check(steps < 2000, "Failed to collect non-EOT donor tokens")
    _check(not np.any(out == eot), "EOT leaked into non-EOT donor prefix")
    return out


def _shuffle_distant_for_length(nat: np.ndarray, L: int, rng: np.random.Generator) -> np.ndarray:
    """Shuffle ONLY the (L - 1024) distant prefix tokens belonging to length-L window (32-tok blocks), preserving final 1024+1."""
    win = nat[-(L + 1) :]
    dist = win[: L - 1024].reshape(-1, 32).copy()
    rng.shuffle(dist)
    return np.concatenate([dist.reshape(-1), win[L - 1024 :]])


def _build_part_a_windows(arr: np.ndarray, meta: dict[str, Any], n_packed: int = 128, suffix_len: int = 512) -> dict[str, Any]:
    """Build identical-suffix packed-document (n=128) and within-document cohorts with per-length shuffled controls.

    Region layout in `fineweb_val_long.bin` (>=12,000,000 tokens):
      - Packed natural windows: `[0, 5_160_000)` (`128` non-overlapping `32,769`-tok windows, stride `40,000`)
      - Packed unrelated donor pool: `[5_200_000, 10_400_000)` (strictly disjoint from all packed natural windows!)
      - Within-document single long docs: scanned across all `doc_spans` (zero EOT in natural/unrelated/shuffled).
    """
    rng = np.random.default_rng(202605)
    max_L = max(CONTEXT_LENGTHS)  # 32768
    eot = get_tokenizer().eot_token

    packed_stride = 40_000
    packed_ends = [max_L + i * packed_stride for i in range(n_packed)]
    _check(packed_ends[-1] + 1 <= 5_160_000, "Packed windows exceed [0, 5.16M) disjoint partition")
    donor_base = 5_200_000
    donor_stride = 40_000
    _check(donor_base + (n_packed - 1) * donor_stride + (max_L - 1024) <= 10_400_000, "Packed donors exceed [5.2M, 10.4M)")

    packed_items = []
    for idx, end in enumerate(packed_ends):
        nat = arr[end - max_L : end + 1].astype(np.int64)
        unrel_off = donor_base + idx * donor_stride
        unrel_pref = arr[unrel_off : unrel_off + (max_L - 1024)].astype(np.int64)
        unrel = np.concatenate([unrel_pref, nat[-(1024 + 1) :]])
        shuf_by_L = {L: _shuffle_distant_for_length(nat, L, rng) for L in CONTEXT_LENGTHS if L > 1024}
        n_eots_32k = int((nat[:-1] == eot).sum())
        packed_items.append({"id": idx, "natural": nat, "unrelated": unrel, "shuffled_by_L": shuf_by_L, "n_eots_32k": n_eots_32k})

    doc_spans = meta["doc_spans"]
    within_by_max_L: dict[int, list[dict[str, Any]]] = {}
    for target_L in (8192, 16384, 32768):
        cands = [(int(s), int(e)) for s, e in doc_spans if (int(e) - int(s)) >= target_L + 2]
        picked = cands[:128]
        tier_Ls = [L for L in CONTEXT_LENGTHS if 1024 < L <= target_L]
        items = []
        for idx, (s, e) in enumerate(picked):
            end = e - 2
            nat = arr[end - target_L : end + 1].astype(np.int64)
            _check(len(nat) == target_L + 1 and not np.any(nat == eot), f"EOT leaked into within-doc natural ({s},{e})")
            donor_start = (e + 2_000_000 + idx * 32_768) % len(arr)
            unrel_pref = _extract_non_eot_donor(arr, donor_start, target_L - 1024, eot, forbid_lo=s, forbid_hi=e)
            unrel = np.concatenate([unrel_pref, nat[-(1024 + 1) :]])
            _check(not np.any(unrel == eot), "EOT leaked into within-doc unrelated")
            shuf_by_L = {L: _shuffle_distant_for_length(nat, L, rng) for L in tier_Ls}
            for L, sv in shuf_by_L.items():
                _check(not np.any(sv == eot), f"EOT leaked into within-doc shuffled L={L}")
            items.append({"id": idx, "doc_len": int(e - s), "natural": nat, "unrelated": unrel, "shuffled_by_L": shuf_by_L})
        within_by_max_L[target_L] = items

    return {
        "packed": packed_items,
        "within_doc": within_by_max_L,
        "suffix_len": suffix_len,
        "partition_note": (
            "Packed natural windows drawn from [0, 5.16M) and packed unrelated donors strictly from [5.2M, 10.4M). "
            "Shuffled controls shuffle ONLY each length-L window's own (L-1024) distant prefix (isolating order from token selection). "
            "Within-document single-doc windows scan all complete doc_spans (zero EOT in natural/unrelated/shuffled) with "
            "disjoint EOT-stripped donors >= 2M tokens outside the target document."
        ),
    }


def _has_bigram(seq: np.ndarray, b0: int, b1: int) -> bool:
    if len(seq) < 2:
        return False
    return bool(np.any((seq[:-1] == b0) & (seq[1:] == b1)))


def _build_part_b_retrieval(arr: np.ndarray, n_per_dist: int = 128, needle_len: int = 8) -> dict[int, list[dict[str, Any]]]:
    """Build n=128 MATCHED primed-vs-unprimed retrieval tuples evaluated across ALL 7 distances (512..32K).

    Eliminates opening-seam confounds by drawing `filler_32k` independently of BOTH `target_needle` and
    `alt_needle`, counterbalances target/alt roles across even/odd examples, inserts 2 distractors at
    D//3 and 2D//3, and verifies zero overlap of the target's leading bigram across all fillers,
    distractors, and boundary seams at EVERY distance.
    """
    max_D = max(RETRIEVAL_DISTANCES)  # 32000
    # Draw independent pools from strictly separated regions of the 12M-token held-out stream
    filler_cursor = 100_000
    filler_stride = 36_000  # 128 accepted non-overlapping 32K fillers = 4.61M < 5.7M budget
    needle_base_a = 6_000_000
    needle_base_b = 7_500_000
    dist_base_1 = 9_000_000
    dist_base_2 = 10_500_000

    base_tuples: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    attempt = 0
    max_attempts = 1400  # 1400 * 1024 = 1.43M < 1.5M per needle/distractor pool
    while len(base_tuples) < n_per_dist and attempt < max_attempts and filler_cursor + max_D + 128 < 5_800_000:
        cand_a = arr[needle_base_a + attempt * 1024 : needle_base_a + attempt * 1024 + needle_len].astype(np.int64)
        cand_b = arr[needle_base_b + attempt * 1024 : needle_base_b + attempt * 1024 + needle_len].astype(np.int64)
        dist1 = arr[dist_base_1 + attempt * 1024 : dist_base_1 + attempt * 1024 + needle_len].astype(np.int64)
        dist2 = arr[dist_base_2 + attempt * 1024 : dist_base_2 + attempt * 1024 + needle_len].astype(np.int64)
        filler_32k = arr[filler_cursor : filler_cursor + max_D].astype(np.int64)
        attempt += 1

        # Counterbalance which independent pool serves as target vs alt
        if len(base_tuples) % 2 == 0:
            target, alt = cand_a, cand_b
        else:
            target, alt = cand_b, cand_a

        b0, b1 = int(target[0]), int(target[1])
        # Reject if target leading bigram appears in alt, full 32K filler, either distractor, or ANY seam across all 7 distances!
        if (
            _has_bigram(alt, b0, b1)
            or _has_bigram(filler_32k, b0, b1)
            or _has_bigram(dist1, b0, b1)
            or _has_bigram(dist2, b0, b1)
        ):
            continue
        seam_bad = False
        for D in RETRIEVAL_DISTANCES:
            f_d = filler_32k[:D].copy()
            p1 = D // 3
            p2 = (2 * D) // 3
            f_d[p1 : p1 + needle_len] = dist1
            f_d[p2 : p2 + needle_len] = dist2
            # Check full unprimed prefix [alt, f_d] AND primed post-opening prefix [target[1:], f_d] AND seam into final target
            if _has_bigram(np.concatenate([alt, f_d]), b0, b1):
                seam_bad = True
                break
            if _has_bigram(np.concatenate([target[1:], f_d]), b0, b1):
                seam_bad = True
                break
            if int(f_d[-1]) == b0 and int(target[0]) == b1:
                seam_bad = True
                break
        if seam_bad:
            continue
        base_tuples.append((target, alt, filler_32k, dist1, dist2))
        filler_cursor += filler_stride

    _check(len(base_tuples) == n_per_dist, f"Only built {len(base_tuples)}/{n_per_dist} matched retrieval tuples")

    out: dict[int, list[dict[str, Any]]] = {}
    for D in RETRIEVAL_DISTANCES:
        items: list[dict[str, Any]] = []
        p1 = D // 3
        p2 = (2 * D) // 3
        for idx, (target, alt, filler_32k, dist1, dist2) in enumerate(base_tuples):
            f_d = filler_32k[:D].copy()
            f_d[p1 : p1 + needle_len] = dist1
            f_d[p2 : p2 + needle_len] = dist2
            primed = np.concatenate([target, f_d, target])
            unprimed = np.concatenate([alt, f_d, target])
            items.append({"id": idx, "primed": primed, "unprimed": unprimed})
        out[D] = items
    return out


def _eval_part_a_model(
    model: nn.Module,
    model_label: str,
    is_transformer: bool,
    part_a: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    suffix_len = int(part_a["suffix_len"])
    packed = part_a["packed"]
    res_packed: dict[str, Any] = {}

    for cond in ("natural", "unrelated", "shuffled"):
        cond_out: dict[str, Any] = {}
        for L in CONTEXT_LENGTHS:
            if cond != "natural" and L == 1024:
                continue  # At L=1024 there is no distant prefix beyond the preserved 1,024-tok local window
            try:
                ces = []
                for it in packed:
                    seq_win = it["shuffled_by_L"][L] if cond == "shuffled" else it[cond][-(L + 1) :]
                    ce, _ = _score_suffix_nll(model, seq_win, suffix_len, device, is_transformer=is_transformer)
                    ces.append(ce)
                arr_ce = np.asarray(ces, dtype=np.float64)
                cond_out[str(L)] = {
                    "oom": False,
                    "ce": _paired_bootstrap(arr_ce),
                    "ppl": float(math.exp(min(20.0, float(arr_ce.mean())))),
                    "per_window_ce": [float(v) for v in arr_ce],
                }
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                cond_out[str(L)] = {"oom": True}
        res_packed[cond] = cond_out

    contrasts_packed: dict[str, Any] = {"delta_vs_1k": {}, "doubling_increment": {}, "natural_minus_unrelated": {}, "natural_minus_shuffled": {}}
    base_1k = (
        np.asarray(res_packed["natural"]["1024"]["per_window_ce"], dtype=np.float64)
        if not res_packed["natural"]["1024"].get("oom")
        else None
    )
    for L in CONTEXT_LENGTHS[1:]:
        lk = str(L)
        prev_lk = str(L // 2)
        if not res_packed["natural"][lk].get("oom"):
            cur = np.asarray(res_packed["natural"][lk]["per_window_ce"], dtype=np.float64)
            if base_1k is not None:
                contrasts_packed["delta_vs_1k"][lk] = _paired_bootstrap(cur - base_1k)
            if prev_lk in res_packed["natural"] and not res_packed["natural"][prev_lk].get("oom"):
                prev_arr = np.asarray(res_packed["natural"][prev_lk]["per_window_ce"], dtype=np.float64)
                contrasts_packed["doubling_increment"][lk] = _paired_bootstrap(cur - prev_arr)
            if lk in res_packed["unrelated"] and not res_packed["unrelated"][lk].get("oom"):
                unr = np.asarray(res_packed["unrelated"][lk]["per_window_ce"], dtype=np.float64)
                contrasts_packed["natural_minus_unrelated"][lk] = _paired_bootstrap(cur - unr)
            if lk in res_packed["shuffled"] and not res_packed["shuffled"][lk].get("oom"):
                shf = np.asarray(res_packed["shuffled"][lk]["per_window_ce"], dtype=np.float64)
                contrasts_packed["natural_minus_shuffled"][lk] = _paired_bootstrap(cur - shf)

    # Pure within-document cohort (report all non-empty single-doc tiers transparently with exact n_docs!)
    res_within: dict[str, Any] = {}
    for max_doc_L, items in part_a["within_doc"].items():
        if len(items) == 0:
            continue
        tier_lengths = [L for L in CONTEXT_LENGTHS if L <= max_doc_L]
        tier_out: dict[str, Any] = {
            "n_docs": len(items),
            "natural": {},
            "unrelated": {},
            "shuffled": {},
            "delta_vs_1k": {},
            "natural_minus_unrelated": {},
            "natural_minus_shuffled": {},
        }
        for cond in ("natural", "unrelated", "shuffled"):
            for L in tier_lengths:
                if cond != "natural" and L == 1024:
                    continue
                try:
                    ces = [
                        _score_suffix_nll(
                            model,
                            it["shuffled_by_L"][L] if cond == "shuffled" else it[cond][-(L + 1) :],
                            suffix_len,
                            device,
                            is_transformer=is_transformer,
                        )[0]
                        for it in items
                    ]
                    arr_ce = np.asarray(ces, dtype=np.float64)
                    tier_out[cond][str(L)] = {
                        "oom": False,
                        "ce": _paired_bootstrap(arr_ce),
                        "ppl": float(math.exp(min(20.0, float(arr_ce.mean())))),
                        "per_doc_ce": [float(v) for v in arr_ce],
                    }
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    tier_out[cond][str(L)] = {"oom": True}
        w_base = (
            np.asarray(tier_out["natural"]["1024"]["per_doc_ce"], dtype=np.float64)
            if not tier_out["natural"]["1024"].get("oom")
            else None
        )
        for L in tier_lengths[1:]:
            lk = str(L)
            if not tier_out["natural"][lk].get("oom"):
                cur = np.asarray(tier_out["natural"][lk]["per_doc_ce"], dtype=np.float64)
                if w_base is not None:
                    tier_out["delta_vs_1k"][lk] = _paired_bootstrap(cur - w_base)
                if lk in tier_out["unrelated"] and not tier_out["unrelated"][lk].get("oom"):
                    unr = np.asarray(tier_out["unrelated"][lk]["per_doc_ce"], dtype=np.float64)
                    tier_out["natural_minus_unrelated"][lk] = _paired_bootstrap(cur - unr)
                if lk in tier_out["shuffled"] and not tier_out["shuffled"][lk].get("oom"):
                    shf = np.asarray(tier_out["shuffled"][lk]["per_doc_ce"], dtype=np.float64)
                    tier_out["natural_minus_shuffled"][lk] = _paired_bootstrap(cur - shf)
        res_within[f"docs_ge_{max_doc_L}"] = tier_out

    ppl_parts = []
    for L in CONTEXT_LENGTHS:
        entry = res_packed["natural"][str(L)]
        ppl_parts.append(f"{L // 1024}K=OOM" if entry.get("oom") else f"{L // 1024}K={entry['ppl']:.2f}")
    print(f"  [Exp4 Part A {model_label:22s}] Packed PPL: " + " | ".join(ppl_parts), flush=True)
    return {
        "packed_doc_n": len(packed),
        "packed_mean_eots_at_32k": float(np.mean([it["n_eots_32k"] for it in packed])),
        "partition_note": part_a["partition_note"],
        "packed": res_packed,
        "packed_contrasts": contrasts_packed,
        "within_document": res_within,
    }


def _eval_part_b_model(
    model: nn.Module,
    model_label: str,
    is_transformer: bool,
    part_b: dict[int, list[dict[str, Any]]],
    needle_len: int,
    device: torch.device,
) -> dict[str, Any]:
    k_sc = needle_len - 1
    out: dict[str, Any] = {}
    summary_parts = []
    for D, items in part_b.items():
        try:
            p_ces, u_ces, p_accs, u_accs = [], [], [], []
            for it in items:
                pc, pa = _score_suffix_nll(model, it["primed"], k_sc, device, is_transformer=is_transformer)
                uc, ua = _score_suffix_nll(model, it["unprimed"], k_sc, device, is_transformer=is_transformer)
                p_ces.append(pc)
                u_ces.append(uc)
                p_accs.append(pa)
                u_accs.append(ua)
            ap, au = np.asarray(p_ces, dtype=np.float64), np.asarray(u_ces, dtype=np.float64)
            acc_p, acc_u = np.asarray(p_accs, dtype=np.float64), np.asarray(u_accs, dtype=np.float64)
            gain_nats = au - ap
            gain_acc = acc_p - acc_u
            out[str(D)] = {
                "oom": False,
                "n": len(items),
                "filler_distance": int(D),
                "needle_separation": int(D + needle_len),
                "primed_ce": _paired_bootstrap(ap),
                "unprimed_ce": _paired_bootstrap(au),
                "retrieval_gain_nats": _paired_bootstrap(gain_nats),
                "primed_acc": _paired_bootstrap(acc_p),
                "unprimed_acc": _paired_bootstrap(acc_u),
                "acc_gain": _paired_bootstrap(gain_acc),
            }
            summary_parts.append(f"D={D}:{gain_nats.mean():+.3f}({acc_p.mean()*100:.1f}%)")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            out[str(D)] = {"oom": True, "n": len(items), "filler_distance": int(D), "needle_separation": int(D + needle_len)}
            summary_parts.append(f"D={D}:OOM")
    print(f"  [Exp4 Part B {model_label:22s}] " + " | ".join(summary_parts), flush=True)
    return out


def verify_exp4_cpu() -> None:
    """Verify all Exp 4 data, seam, EOT, matched-target, per-length shuffle, and FP32 streaming-scoring invariants on CPU."""
    long_meta = prepare_disjoint_long_val_cache()
    n_toks = int(long_meta["tokens"])
    arr = np.memmap(LONG_VAL_BIN, dtype=np.uint16, mode="r", shape=(n_toks,))
    eot = get_tokenizer().eot_token

    part_a = _build_part_a_windows(arr, long_meta, n_packed=128, suffix_len=512)
    _check(len(part_a["packed"]) == 128, "Expected 128 packed windows")
    for it in part_a["packed"]:
        _check(np.array_equal(it["natural"][-1025:], it["unrelated"][-1025:]), "Packed unrelated altered local 1K suffix")
        for L, sv in it["shuffled_by_L"].items():
            _check(len(sv) == L + 1 and np.array_equal(it["natural"][-1025:], sv[-1025:]), f"Packed shuffled L={L} altered local 1K")
            # Verify shuffled L preserves exact multiset of tokens from length-L distant prefix!
            nat_dist = np.sort(it["natural"][-(L + 1) : -1025])
            shf_dist = np.sort(sv[:-1025])
            _check(np.array_equal(nat_dist, shf_dist), f"Packed shuffled L={L} drew tokens outside length-L distant prefix!")
    for tl, items in part_a["within_doc"].items():
        for it in items:
            _check(not np.any(it["natural"] == eot) and not np.any(it["unrelated"] == eot), f"Within-doc {tl} contains EOT")
            _check(np.array_equal(it["natural"][-1025:], it["unrelated"][-1025:]), f"Within-doc {tl} unrelated altered local 1K")
            for L, sv in it["shuffled_by_L"].items():
                _check(not np.any(sv == eot) and np.array_equal(it["natural"][-1025:], sv[-1025:]), f"Within-doc {tl} shuffled L={L} invalid")
                _check(np.array_equal(np.sort(it["natural"][-(L + 1) : -1025]), np.sort(sv[:-1025])), f"Within-doc {tl} shuffled L={L} multiset mismatch")

    part_b = _build_part_b_retrieval(arr, n_per_dist=128, needle_len=8)
    ref_targets = [it["primed"][-8:] for it in part_b[512]]
    for D, items in part_b.items():
        _check(len(items) == 128, f"Expected 128 items at D={D}")
        for idx, it in enumerate(items):
            tgt = it["primed"][-8:]
            _check(np.array_equal(tgt, ref_targets[idx]), f"Mismatched target across distances at D={D} idx={idx}")
            _check(np.array_equal(it["primed"][8:], it["unprimed"][8:]), f"Filler+target mismatch at D={D} idx={idx}")
            b0, b1 = int(tgt[0]), int(tgt[1])
            _check(not _has_bigram(it["unprimed"][:-8], b0, b1), f"Unprimed prefix bigram leak at D={D} idx={idx}")
            _check(not _has_bigram(it["primed"][1:-8], b0, b1), f"Primed post-open bigram leak at D={D} idx={idx}")

    torch.manual_seed(0)
    tiny = build_v3_lm("grn_v3", VOCAB_SIZE, d_model=64, n_heads=4, n_layers=2, chunk_size=16).eval()
    seq = np.random.default_rng(7).integers(0, VOCAB_SIZE, size=257, dtype=np.int64)
    nll_stream, acc_stream = _score_suffix_nll(tiny, seq, score_last_k=64, device=torch.device("cpu"), is_transformer=False, stream_chunk=64)
    nll_full, acc_full = _score_suffix_nll(tiny, seq, score_last_k=64, device=torch.device("cpu"), is_transformer=True)
    _check(abs(nll_stream - nll_full) < 1e-5 and acc_stream == acc_full, f"Streaming vs full NLL mismatch: {nll_stream} vs {nll_full}")
    print(
        f"  [PASS Exp4 CPU Verify] within_doc tiers={ {k: len(v) for k, v in part_a['within_doc'].items()} } | "
        f"per-L shuffle multiset exact | matched 128x7 retrieval seam-clean | stream vs full diff={abs(nll_stream - nll_full):.2e}",
        flush=True,
    )


def run_exp4(device: torch.device, model_filter: set[str] | None, n_examples: int) -> None:
    exec_lock = RESULTS_DIR / ".exec_exp4_long_context.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        cache_hash = verify_cache_manifest(CACHE_DIR)
        long_meta = prepare_disjoint_long_val_cache()
        n_toks = int(long_meta["tokens"])
        arr = np.memmap(LONG_VAL_BIN, dtype=np.uint16, mode="r", shape=(n_toks,))
        env = _device_info(device)

        part_a = _build_part_a_windows(arr, long_meta, n_packed=n_examples, suffix_len=512)
        part_b = _build_part_b_retrieval(arr, n_per_dist=n_examples, needle_len=8)

        cands = _discover_checkpoints()
        if model_filter is not None:
            cands = [c for c in cands if c[0] in model_filter]
        _check(len(cands) > 0, "No checkpoints discovered for Experiment 4")

        doc = _read_json_or_empty(OUT_EXP4_PATH)
        doc["meta"] = {
            "suite": "exp4_long_context_eval",
            "last_run": {
                "source_hash": STARTUP_HASH,
                "cache_hash": cache_hash,
                "long_val_sha256": long_meta["sha256"],
                "long_val_hf_revision": long_meta["hf_revision"],
                "long_val_tail_shard": long_meta["tail_shard"],
                "long_val_tile_overlaps": {
                    "val": long_meta["val_64gram_tile_overlaps"],
                    "train_510m": long_meta["train_510m_64gram_tile_overlaps"],
                    "train_1b": long_meta["train_1b_64gram_tile_overlaps"],
                },
                "n_examples": n_examples,
                "env": env,
            },
        }

        for lbl, kind, ck_p in cands:
            t0 = time.perf_counter()
            model, ck_meta = _load_checkpoint_model(kind, ck_p, device)
            is_tr = kind == "mixers_transformer"
            prev = doc.get("models", {}).get(lbl)
            if (
                isinstance(prev, dict)
                and prev.get("checkpoint", {}).get("sha256") == ck_meta["sha256"]
                and prev.get("long_val_sha256") == long_meta["sha256"]
                and prev.get("n_examples") == n_examples
                and prev.get("source_hash") == STARTUP_HASH
                and prev.get("env", {}).get("gpu_uuid") == env.get("gpu_uuid")
            ):
                print(f"[Exp4] Skipping already-evaluated {lbl}", flush=True)
                del model
                torch.cuda.empty_cache()
                continue

            print(f"\n[Exp4] Evaluating {lbl} ({ck_p}, sha={ck_meta['sha256'][:12]})...", flush=True)
            res_a = _eval_part_a_model(model, lbl, is_tr, part_a, device)
            res_b = _eval_part_b_model(model, lbl, is_tr, part_b, needle_len=8, device=device)

            doc.setdefault("models", {})[lbl] = {
                "checkpoint": ck_meta,
                "source_hash": STARTUP_HASH,
                "cache_hash": cache_hash,
                "long_val_sha256": long_meta["sha256"],
                "n_examples": n_examples,
                "env": env,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "part_a_identical_suffix": res_a,
                "part_b_distance_retrieval": res_b,
            }
            _atomic_write_json(OUT_EXP4_PATH, doc)
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: Identical-Suffix Long-Context & Distance-Controlled Retrieval")
    parser.add_argument("--prep-heldout", action="store_true", help="Cache disjoint 12M-token tail-shard held-out split on CPU")
    parser.add_argument("--verify-only", action="store_true", help="Run CPU invariant verification gate")
    parser.add_argument("--models", nargs="+", default=None, help="Optional subset of model labels to evaluate")
    parser.add_argument("--n-examples", type=int, default=128)
    parser.add_argument("--gpu", type=str, default="gpu1", choices=("gpu0", "gpu1"))
    args = parser.parse_args()

    if args.prep_heldout:
        prepare_disjoint_long_val_cache()
        return

    if args.verify_only:
        verify_exp4_cpu()
        return

    device = setup_and_verify_gpu(args.gpu)
    mfilt = set(args.models) if args.models else None
    run_exp4(device, model_filter=mfilt, n_examples=args.n_examples)


if __name__ == "__main__":
    main()

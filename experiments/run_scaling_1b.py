"""Queue #3 — 1B-Token Headline Scaling Run (125M / 87.4M non-emb, 11.43 tok/non-emb-param, ~0.57x non-emb Chinchilla).

Compares the top 3 headline architectures (`grn_v3`, `transformer`, `gdn2`) trained for
1,000,013,824 unique FineWeb-Edu tokens (15,259 steps x 65,536 tok/step, seq_len=1024,
lr_max=6e-4, seed=42) on a strictly disjoint 1.01B-token cache (`data_cache/fineweb_train_1b.bin`)
without modifying the existing 510M-token `data_cache/fineweb_train.bin` or `cache_manifest.json`.

Logs intermediate scaling checkpoints at 300M, 500M, 750M, and 1000M tokens (Val PPL, BigramInd,
LAMBADA) and full Suite 1 evaluations at 1B tokens (Val, BigramInd, Copy 512/1K/2K, Extrapolation
1K..32K + ||S||_F, WikiText-103, LAMBADA, and 4 Zero-Shot benchmarks: PIQA, HellaSwag, WinoGrande,
ARC-Easy) into `results/scaling_1b.json`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_prep import CACHE_DIR, TRAIN_TOKENS, VAL_TOKENS, get_tokenizer, verify_cache_manifest
from evals import (
    eval_copy_probe,
    eval_lambada,
    eval_length_extrapolation,
    eval_val_and_bigram,
    eval_wikitext103,
    eval_zeroshot_benchmarks,
)
from mixers import build_lm
from run_suite import (
    CKPT_DIR,
    RESULTS_DIR,
    VOCAB_SIZE,
    TokenBatchIterator,
    _fmt_opt,
    get_cosine_lr,
    load_cached_tokens,
    make_optimizer,
    seed_everything,
    setup_and_verify_gpu,
)
from v3_ablations import (
    _atomic_write_json,
    _capture_rng,
    _check,
    _device_info,
    _fsync_dir,
    _read_json_or_empty,
    _restore_rng,
    _sha256_file_stream,
    _suite_and_gpu_lock,
    build_v3_lm,
)

REPO_ROOT = Path(__file__).resolve().parent
TRAIN_1B_PATH = CACHE_DIR / "fineweb_train_1b.bin"
TRAIN_1B_META = CACHE_DIR / "fineweb_train_1b_meta.json"
TRAIN_1B_LOCK = CACHE_DIR / ".prep_1b.lock"
TRAIN_1B_TOKENS = 1_010_000_001
RESUME_1B_DIR = RESULTS_DIR / "resume_1b"

SCALING_1B_TOTAL_TOKENS = 1_000_013_824  # 15,259 steps * 65,536 tok/step
SCALING_1B_MODELS = ("grn_v3", "transformer", "gdn2")
TRAJ_STEPS = (4578, 7630, 11444, 15259)  # ~300M, 500M, 750M, 1000M tokens

SOURCE_DEPS = (
    "gated_relaynet.py",
    "gated_relaynet_v3.py",
    "mixers.py",
    "evals.py",
    "run_suite.py",
    "data_prep.py",
    "v3_ablations.py",
    "run_scaling_1b.py",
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


def _mkdir_durable(path: Path) -> None:
    existed = path.exists()
    path.mkdir(parents=True, exist_ok=True)
    if not existed:
        _fsync_dir(path.parent)


def _sha256_prefix(path: Path, nbytes: int, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    rem = nbytes
    with open(path, "rb") as f:
        while rem > 0:
            chunk = f.read(min(chunk_bytes, rem))
            if not chunk:
                break
            h.update(chunk)
            rem -= len(chunk)
    _check(rem == 0, f"Unexpected EOF while hashing {nbytes} prefix bytes of {path}")
    return h.hexdigest()


def _is_hex_sha256(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _verify_1b_cache_locked(*, allow_missing: bool = False) -> str | None:
    """Verify full SHA-256 and exact 510M-token prefix parity against fineweb_train.bin (caller holds lock)."""
    if not (TRAIN_1B_PATH.is_file() and TRAIN_1B_META.is_file()):
        if allow_missing:
            return None
        raise FileNotFoundError(f"1B cache missing: {TRAIN_1B_PATH} or {TRAIN_1B_META}")

    val_bin = CACHE_DIR / "fineweb_val.bin"
    legacy_train = CACHE_DIR / "fineweb_train.bin"
    _check(val_bin.is_file() and legacy_train.is_file(), "Verified Suite 1 FineWeb-Edu cache must exist before 1B verification")

    meta = json.loads(TRAIN_1B_META.read_text(encoding="utf-8"))
    _check(isinstance(meta, dict), f"Malformed metadata in {TRAIN_1B_META}")
    _check(int(meta.get("train_tokens", -1)) == TRAIN_1B_TOKENS, f"Unexpected train_tokens in {TRAIN_1B_META}")
    expected_sha = meta.get("sha256")
    _check(_is_hex_sha256(expected_sha), f"Invalid sha256 in {TRAIN_1B_META}")
    _check(
        TRAIN_1B_PATH.stat().st_size == TRAIN_1B_TOKENS * 2,
        f"1B cache size mismatch: {TRAIN_1B_PATH.stat().st_size} != {TRAIN_1B_TOKENS * 2}",
    )

    actual_sha = _sha256_file_stream(TRAIN_1B_PATH)
    _check(actual_sha == expected_sha, f"1B cache SHA-256 mismatch: disk={actual_sha[:16]} != meta={expected_sha[:16]}")

    # Cryptographically prove the 1B cache begins with the exact byte-for-byte verified 510M fineweb_train.bin
    # (which verify_cache_manifest proves is strictly disjoint from fineweb_val.bin).
    legacy_bytes = legacy_train.stat().st_size
    _check(legacy_bytes == TRAIN_TOKENS * 2, f"Unexpected legacy fineweb_train.bin size: {legacy_bytes}")
    prefix_sha = _sha256_prefix(TRAIN_1B_PATH, legacy_bytes)
    legacy_sha = _sha256_file_stream(legacy_train)
    _check(
        prefix_sha == legacy_sha,
        f"1B cache prefix != verified fineweb_train.bin ({prefix_sha[:16]} != {legacy_sha[:16]}): "
        "stream order diverged from Suite 1 val-disjoint split!",
    )
    meta_prefix_sha = meta.get("legacy_train_prefix_sha256")
    _check(
        _is_hex_sha256(meta_prefix_sha) and meta_prefix_sha == legacy_sha,
        f"1B cache metadata missing or mismatched legacy_train_prefix_sha256 in {TRAIN_1B_META}",
    )
    meta_val_sha = meta.get("val_bin_sha256")
    val_sha = _sha256_file_stream(val_bin)
    _check(
        _is_hex_sha256(meta_val_sha) and meta_val_sha == val_sha,
        f"1B cache metadata missing or mismatched val_bin_sha256 in {TRAIN_1B_META}",
    )
    _check(meta.get("val_prefix_verified") is True, f"1B cache metadata missing val_prefix_verified=True in {TRAIN_1B_META}")
    return actual_sha


def prepare_1b_train_cache() -> str:
    """Stream 1.01B unique FineWeb-Edu tokens strictly disjoint from fineweb_val.bin under an exclusive lock."""
    _mkdir_durable(CACHE_DIR)
    verify_cache_manifest(CACHE_DIR)
    with open(TRAIN_1B_LOCK, "a+") as lock_fd:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        try:
            existing_sha = _verify_1b_cache_locked(allow_missing=True)
            if existing_sha is not None:
                print(
                    f"[1B Cache] Verified on disk ({TRAIN_1B_PATH}, {TRAIN_1B_TOKENS:,} tok, "
                    f"sha={existing_sha[:16]}, 510M prefix==fineweb_train.bin)",
                    flush=True,
                )
                return existing_sha

            from datasets import load_dataset
            from tqdm import tqdm

            val_bin = CACHE_DIR / "fineweb_val.bin"
            legacy_train = CACHE_DIR / "fineweb_train.bin"
            expected_val_bytes = val_bin.read_bytes()
            val_bin_sha = hashlib.sha256(expected_val_bytes).hexdigest()
            legacy_train_sha = _sha256_file_stream(legacy_train)

            enc = get_tokenizer()
            eot = enc.eot_token
            t0 = time.time()
            print(f"[1B Cache] Streaming {TRAIN_1B_TOKENS:,} FineWeb-Edu tokens (sample-10BT) -> {TRAIN_1B_PATH}...", flush=True)
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            it = iter(ds)

            # Reconstruct and verify exact byte-for-byte leading VAL_TOKENS against fineweb_val.bin
            val_buf: list[int] = []
            val_doc_hashes: set[str] = set()
            val_docs = 0
            while len(val_buf) < VAL_TOKENS:
                row = next(it)
                text = row.get("text", "")
                if not text:
                    continue
                val_doc_hashes.add(hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest())
                toks = enc.encode_ordinary(text)
                toks.append(eot)
                val_buf.extend(toks)
                val_docs += 1
            reconstructed_val = np.asarray(val_buf[:VAL_TOKENS], dtype=np.uint16).tobytes()
            _check(
                reconstructed_val == expected_val_bytes,
                "Streamed leading VAL_TOKENS do not match data_cache/fineweb_val.bin byte-for-byte!",
            )
            print(f"  Verified exact {val_docs} leading val docs match fineweb_val.bin byte-for-byte.", flush=True)

            tmp_path = CACHE_DIR / f".fineweb_train_1b.bin.tmp.{os.getpid()}"
            pos = 0
            docs = 0
            skipped = 0
            buf: list[int] = []
            flush_sz = 4_000_000
            mm: np.memmap | None = None
            pbar = tqdm(total=TRAIN_1B_TOKENS, unit="tok", unit_scale=True, desc="FineWeb-Edu 1B")
            try:
                mm = np.memmap(tmp_path, dtype=np.uint16, mode="w+", shape=(TRAIN_1B_TOKENS,))
                for row in it:
                    text = row.get("text", "")
                    if not text:
                        continue
                    if hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest() in val_doc_hashes:
                        skipped += 1
                        continue
                    toks = enc.encode_ordinary(text)
                    toks.append(eot)
                    buf.extend(toks)
                    docs += 1
                    if len(buf) >= flush_sz or pos + len(buf) >= TRAIN_1B_TOKENS:
                        need = min(len(buf), TRAIN_1B_TOKENS - pos)
                        mm[pos : pos + need] = np.asarray(buf[:need], dtype=np.uint16)
                        pos += need
                        pbar.update(need)
                        buf = []
                        if pos >= TRAIN_1B_TOKENS:
                            break
                mm.flush()
                del mm
                mm = None
                pbar.close()

                _check(pos == TRAIN_1B_TOKENS, f"Stream ended early at {pos:,} < {TRAIN_1B_TOKENS:,}")
                with open(tmp_path, "rb") as f:
                    os.fsync(f.fileno())
                sha = _sha256_file_stream(tmp_path)
                prefix_sha = _sha256_prefix(tmp_path, legacy_train.stat().st_size)
                _check(
                    prefix_sha == legacy_train_sha,
                    f"1B temp cache 510M prefix != fineweb_train.bin ({prefix_sha[:16]} != {legacy_train_sha[:16]})",
                )
                # Unlink any stale sidecar before swapping binary so an interrupted commit cannot leave mismatched metadata
                TRAIN_1B_META.unlink(missing_ok=True)
                _fsync_dir(CACHE_DIR)
                os.replace(tmp_path, TRAIN_1B_PATH)
                _fsync_dir(CACHE_DIR)
                _atomic_write_json(
                    TRAIN_1B_META,
                    {
                        "dataset": "HuggingFaceFW/fineweb-edu",
                        "subset": "sample-10BT",
                        "train_tokens": TRAIN_1B_TOKENS,
                        "train_docs": docs,
                        "skipped_val_dups": skipped,
                        "val_docs_skipped": val_docs,
                        "val_prefix_verified": True,
                        "val_bin_sha256": val_bin_sha,
                        "legacy_train_prefix_sha256": prefix_sha,
                        "sha256": sha,
                        "elapsed_s": round(time.time() - t0, 1),
                    },
                )
            except BaseException:
                pbar.close()
                if mm is not None:
                    try:
                        mm.flush()
                    except Exception:
                        pass
                    del mm
                tmp_path.unlink(missing_ok=True)
                raise

            print(
                f"[1B Cache OK] Cached {TRAIN_1B_TOKENS:,} tokens from {docs:,} docs in {time.time() - t0:.1f}s "
                f"(sha={sha[:16]}, val & 510M prefix verified)",
                flush=True,
            )
            return sha
        finally:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)


@contextmanager
def _open_verified_1b_cache() -> Iterator[tuple[str, np.memmap]]:
    """Verify (or build) the 1B cache and hold a shared flock for the entire training run."""
    _mkdir_durable(CACHE_DIR)
    if not (TRAIN_1B_PATH.is_file() and TRAIN_1B_META.is_file()):
        prepare_1b_train_cache()
    with open(TRAIN_1B_LOCK, "a+") as lock_fd:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_SH)
        try:
            sha = _verify_1b_cache_locked(allow_missing=False)
            _check(sha is not None, "Unexpected None SHA after verification")
            mm = np.memmap(TRAIN_1B_PATH, dtype=np.uint16, mode="r", shape=(TRAIN_1B_TOKENS,))
            try:
                yield str(sha), mm
            finally:
                del mm
        finally:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)


def _commit_resume_1b(out_path: Path, key: str, step: int, mhash: str, payload: dict[str, Any]) -> None:
    _mkdir_durable(RESUME_1B_DIR)
    doc = _read_json_or_empty(out_path)
    rmap = doc.setdefault("resume_state", {})
    prev = rmap.get(key)
    gen = (int(prev.get("gen", 0)) if isinstance(prev, dict) else 0) + 1

    ck_p = RESUME_1B_DIR / f".resume_{key}_step{step:06d}_g{gen:04d}.pt"
    tmp_p = RESUME_1B_DIR / f".resume_{key}_step{step:06d}_g{gen:04d}.pt.tmp.{os.getpid()}"
    try:
        torch.save(payload, tmp_p)
        with open(tmp_p, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_p, ck_p)
        _fsync_dir(RESUME_1B_DIR)
    except BaseException:
        tmp_p.unlink(missing_ok=True)
        raise

    sha = _sha256_file_stream(ck_p)
    rmap[key] = {"path": str(ck_p.resolve()), "sha256": sha, "step": int(step), "gen": gen, "manifest_hash": mhash}
    _atomic_write_json(out_path, doc)

    # Clean up both the previous generation and any unreferenced orphaned files for this key
    ck_res = ck_p.resolve()
    removed = False
    for cand in RESUME_1B_DIR.glob(f".resume_{key}_*"):
        if cand.resolve() != ck_res and cand.is_file():
            cand.unlink(missing_ok=True)
            removed = True
    if removed:
        _fsync_dir(RESUME_1B_DIR)


def _load_resume_1b(
    out_path: Path,
    key: str,
    mhash: str,
    total_steps: int,
    grad_accum: int,
    micro_bs: int,
) -> dict[str, Any] | None:
    doc = _read_json_or_empty(out_path)
    entry = doc.get("resume_state", {}).get(key)
    if not isinstance(entry, dict):
        return None
    if entry.get("manifest_hash") != mhash:
        raise RuntimeError(f"Incompatible 1B resume for {key}: {entry.get('manifest_hash')} != {mhash}")
    expected_sha = entry.get("sha256")
    _check(_is_hex_sha256(expected_sha), f"Invalid 1B resume SHA for {key}")
    p = Path(entry["path"])
    _check(p.is_file() and _sha256_file_stream(p) == expected_sha, f"1B resume SHA mismatch: {p}")

    obj = torch.load(p, map_location="cpu", weights_only=True)
    _check(isinstance(obj, dict), f"Malformed 1B resume payload in {p}")
    _check(obj.get("manifest_hash") == mhash, f"1B resume payload manifest_hash mismatch in {p}")

    step = int(obj["step"])
    _check(0 < step <= total_steps and step == int(entry["step"]), f"Invalid 1B step {step}")
    _check(int(obj["cursor"]) == step * grad_accum * micro_bs, "1B cursor mismatch")
    opt_state = obj.get("optimizer", {}).get("state", {})
    _check(isinstance(opt_state, dict) and len(opt_state) > 0, "1B resume optimizer state is empty")
    _check(math.isfinite(float(obj.get("final_train_loss", float("nan")))), "1B resume final_train_loss non-finite")

    traj = obj.get("trajectory")
    _check(isinstance(traj, list), "1B resume trajectory missing or malformed")
    traj_done_steps = [int(pt["step"]) for pt in traj]
    prior_required = [s for s in TRAJ_STEPS if s < step]
    # All strictly earlier milestones must be present; current step's milestone may be pending if crash occurred during eval
    if step in TRAJ_STEPS and (len(traj_done_steps) == len(prior_required) + 1):
        _check(traj_done_steps == prior_required + [step], f"1B trajectory steps mismatch: {traj_done_steps}")
    else:
        _check(traj_done_steps == prior_required, f"1B trajectory steps mismatch: {traj_done_steps} vs {prior_required}")
    return obj


def _build_1b_model(model_name: str) -> nn.Module:
    if model_name == "grn_v3":
        return build_v3_lm("grn_v3", VOCAB_SIZE, d_model=768, n_heads=12, n_layers=12, chunk_size=64, grad_checkpointing=False)
    return build_lm(
        model_name, VOCAB_SIZE, d_model=768, n_heads=12, n_layers=12, chunk_size=64, grad_checkpointing=(model_name == "gdn2")
    )


def _eval_traj_milestone(
    model: nn.Module,
    model_name: str,
    step: int,
    batch_tokens: int,
    val_arr: np.ndarray,
    lambada_items: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    was_train = model.training
    model.eval()
    try:
        vr = eval_val_and_bigram(model, val_arr, seq_len=1024, batch_size=8, device=device)
        lr_ev = eval_lambada(model, lambada_items, max_seq_len=1024, batch_size=16, device=device)
    finally:
        if was_train:
            model.train()
    pt = {
        "step": int(step),
        "tokens": int(step * batch_tokens),
        "val_ppl": vr["val_ppl"],
        "bigram_ind_loss": vr["bigram_ind_loss"],
        "lambada_ppl": lr_ev["ppl"],
        "lambada_acc": lr_ev["acc"],
    }
    print(
        f"    [1B TRAJ {model_name} @ {step*batch_tokens/1e6:.0f}M] val={vr['val_ppl']:.2f} | "
        f"bigram={_fmt_opt(vr['bigram_ind_loss'])} | LAM={lr_ev['ppl']:.1f} ({lr_ev['acc']*100:.1f}%)",
        flush=True,
    )
    return pt


def run_scaling_1b(models: tuple[str, ...], device: torch.device, use_compile: bool) -> None:
    out_path = RESULTS_DIR / "scaling_1b.json"
    exec_lock = RESULTS_DIR / ".exec_scaling_1b.lock"
    with _suite_and_gpu_lock(exec_lock, device):
        eval_cache_hash = verify_cache_manifest(CACHE_DIR)
        with _open_verified_1b_cache() as (train_1b_sha, train_mm):
            _, val_arr, wiki_arr, lambada_items = load_cached_tokens(CACHE_DIR)

            seq_len = 1024
            batch_tokens = 65_536
            micro_bs = 4
            grad_accum = batch_tokens // (micro_bs * seq_len)
            total_steps = math.ceil(SCALING_1B_TOTAL_TOKENS / batch_tokens)  # 15,259
            traj_set = set(TRAJ_STEPS)
            _check(TRAJ_STEPS[-1] == total_steps, f"TRAJ_STEPS[-1]={TRAJ_STEPS[-1]} != total_steps={total_steps}")

            for model_name in models:
                env = _device_info(device)
                cfg = {
                    "suite": "scaling_1b",
                    "model": model_name,
                    "d_model": 768,
                    "n_heads": 12,
                    "n_layers": 12,
                    "seq_len": seq_len,
                    "total_tokens": total_steps * batch_tokens,
                    "batch_tokens": batch_tokens,
                    "micro_bs": micro_bs,
                    "grad_checkpointing": bool(model_name == "gdn2"),
                    "lr_max": 6e-4,
                    "seed": 42,
                    "compile": bool(use_compile),
                    "train_1b_sha256": train_1b_sha,
                    "eval_cache_hash": eval_cache_hash,
                    "source_hash": STARTUP_HASH,
                    "gpu": env.get("device_name", "cpu"),
                    "uuid": env.get("gpu_uuid", ""),
                    "torch": env.get("torch", ""),
                    "cuda": env.get("cuda", ""),
                }
                mhash = hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()[:16]

                doc = _read_json_or_empty(out_path)
                prev = doc.get("runs", {}).get(model_name)
                if isinstance(prev, dict) and prev.get("status") == "done":
                    if prev.get("manifest_hash") != mhash:
                        raise RuntimeError(f"Incompatible completed 1B record for {model_name}: {prev.get('manifest_hash')} != {mhash}")
                    ck_path = Path(str(prev.get("checkpoint", "")))
                    ck_sha_exp = prev.get("checkpoint_sha256")
                    if not (ck_path.is_file() and _is_hex_sha256(ck_sha_exp) and _sha256_file_stream(ck_path) == ck_sha_exp):
                        raise RuntimeError(f"Completed 1B record for {model_name} has missing or corrupted weights: {ck_path}")
                    print(f"[Scaling-1B] Skipping already-completed {model_name} (checkpoint verified)", flush=True)
                    continue

                seed_everything(42)
                model = _build_1b_model(model_name).to(device)
                total_params, non_emb_params = model.count_params()
                optimizer = make_optimizer(model, lr=6e-4, weight_decay=0.1)
                loader = TokenBatchIterator(train_mm, seq_len=seq_len, seed=42)

                rkey = f"s1b_{model_name}"
                ck = _load_resume_1b(out_path, rkey, mhash, total_steps, grad_accum, micro_bs)
                start_step = int(ck["step"]) if ck is not None else 0
                ckpt_compiled = bool(ck["compiled"]) if (ck is not None and "compiled" in ck) else None

                compiled_ok = False
                should_compile = (start_step < total_steps) and use_compile and (device.type == "cuda")
                if ckpt_compiled is False:
                    should_compile = False
                if should_compile:
                    try:
                        with torch.random.fork_rng(devices=[device]):
                            model.compile_blocks()
                            model.train()
                            optimizer.zero_grad(set_to_none=True)
                            xw = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
                            yw = torch.randint(0, VOCAB_SIZE, (micro_bs, seq_len), device=device)
                            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                                lw = F.cross_entropy(model(xw).float().reshape(-1, VOCAB_SIZE), yw.reshape(-1))
                            _check(bool(torch.isfinite(lw).item()), "Non-finite compile warmup")
                            lw.backward()
                            optimizer.zero_grad(set_to_none=True)
                            del xw, yw, lw
                            torch.cuda.synchronize(device)
                        compiled_ok = True
                    except Exception as e:
                        model.clear_compiled_blocks()
                        optimizer.zero_grad(set_to_none=True)
                        if ckpt_compiled is True:
                            raise RuntimeError(
                                f"1B resume for {model_name} requires compiled=True to match checkpoint, but compile failed: {e}"
                            ) from e
                        print(f"[warn] 1B compile failed for {model_name}: {e}", flush=True)
                elif start_step >= total_steps and ckpt_compiled is not None:
                    compiled_ok = ckpt_compiled

                elapsed_prev, st_steps_prev, st_s_prev, peak_prev = 0.0, 0, 0.0, 0.0
                last_loss = float("nan")
                trajectory: list[dict[str, Any]] = []
                if ck is not None:
                    model.load_state_dict(ck["model"])
                    optimizer.load_state_dict(ck["optimizer"])
                    loader.cursor = int(ck["cursor"])
                    elapsed_prev = float(ck.get("elapsed_s", 0.0))
                    st_steps_prev = int(ck.get("steady_steps", 0))
                    st_s_prev = float(ck.get("steady_s", 0.0))
                    peak_prev = float(ck.get("peak_vram_mb", 0.0))
                    last_loss = float(ck["final_train_loss"])
                    trajectory = list(ck["trajectory"])
                    _restore_rng(ck["rng"], device)
                    del ck
                    gc.collect()
                    print(f"[Scaling-1B {model_name}] Resumed from step {start_step}/{total_steps}", flush=True)

                # If a previous run crashed during trajectory eval right after saving start_step, complete that milestone now
                if start_step in traj_set and not any(int(pt["step"]) == start_step for pt in trajectory):
                    trajectory.append(_eval_traj_milestone(model, model_name, start_step, batch_tokens, val_arr, lambada_items, device))
                    _commit_resume_1b(
                        out_path,
                        rkey,
                        start_step,
                        mhash,
                        {
                            "manifest_hash": mhash,
                            "compiled": compiled_ok,
                            "step": start_step,
                            "cursor": loader.cursor,
                            "elapsed_s": elapsed_prev,
                            "steady_steps": st_steps_prev,
                            "steady_s": st_s_prev,
                            "peak_vram_mb": peak_prev,
                            "final_train_loss": last_loss,
                            "trajectory": trajectory,
                            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "optimizer": optimizer.state_dict(),
                            "rng": _capture_rng(device),
                        },
                    )

                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                print(
                    f"[Scaling-1B] START {model_name} | non_emb={non_emb_params/1e6:.2f}M total={total_params/1e6:.2f}M | "
                    f"d_ff={model.d_ff} grad_ckpt={model.grad_checkpointing} | "
                    f"steps={start_step}->{total_steps} ({total_steps*batch_tokens/1e6:.2f}M tok) compiled={compiled_ok}",
                    flush=True,
                )

                train_wall_s = elapsed_prev
                steady_steps = st_steps_prev
                steady_s = st_s_prev
                warm_step = start_step + 5
                peak_mb = peak_prev
                model.train()

                def _save_resume(step_done: int) -> None:
                    nonlocal peak_mb
                    cpeak = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
                    peak_mb = max(peak_mb, cpeak)
                    _commit_resume_1b(
                        out_path,
                        rkey,
                        step_done,
                        mhash,
                        {
                            "manifest_hash": mhash,
                            "compiled": compiled_ok,
                            "step": step_done,
                            "cursor": loader.cursor,
                            "elapsed_s": train_wall_s,
                            "steady_steps": steady_steps,
                            "steady_s": steady_s,
                            "peak_vram_mb": peak_mb,
                            "final_train_loss": last_loss,
                            "trajectory": trajectory,
                            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "optimizer": optimizer.state_dict(),
                            "rng": _capture_rng(device),
                        },
                    )

                for step in range(start_step, total_steps):
                    t_step0 = time.perf_counter()
                    lr = get_cosine_lr(step, total_steps, 6e-4)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr
                    optimizer.zero_grad(set_to_none=True)
                    la = 0.0
                    for _ in range(grad_accum):
                        inp, tgt = loader.next_batch(micro_bs)
                        inp = inp.to(device, non_blocking=True)
                        tgt = tgt.to(device, non_blocking=True)
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            loss = F.cross_entropy(model(inp).float().reshape(-1, VOCAB_SIZE), tgt.reshape(-1))
                        lv = float(loss.item())
                        _check(math.isfinite(lv), f"Non-finite 1B loss {model_name} step {step + 1}")
                        (loss / grad_accum).backward()
                        la += lv / grad_accum
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
                    optimizer.step()
                    torch.cuda.synchronize(device)
                    step_dt = time.perf_counter() - t_step0

                    last_loss = la
                    done = step + 1
                    train_wall_s += step_dt
                    if done > warm_step:
                        steady_steps += 1
                        steady_s += step_dt

                    if done % 500 == 0 or done == total_steps:
                        tps = (steady_steps * batch_tokens) / steady_s if (steady_steps > 0 and steady_s > 0) else (done * batch_tokens) / max(1e-6, train_wall_s)
                        print(
                            f"  [1B {model_name}] step {done:5d}/{total_steps} ({done*batch_tokens/1e6:6.1f}M tok) | "
                            f"loss={la:.4f} | lr={lr:.2e} | gn={gn:.2f} | {tps/1e3:5.1f}k tok/s",
                            flush=True,
                        )

                    if done in traj_set:
                        # Persist optimizer step BEFORE eval so an eval failure never replays training steps
                        _save_resume(done)
                        trajectory.append(_eval_traj_milestone(model, model_name, done, batch_tokens, val_arr, lambada_items, device))
                        _save_resume(done)
                    elif done % 1000 == 0:
                        _save_resume(done)

                torch.cuda.synchronize(device)
                steady_tps = (steady_steps * batch_tokens) / steady_s if (steady_steps > 0 and steady_s > 0) else (total_steps * batch_tokens) / max(1e-6, train_wall_s)
                peak_mb = max(peak_mb, round(torch.cuda.max_memory_allocated(device) / (1024**2), 1))

                del optimizer
                model.clear_compiled_blocks()
                gc.collect()
                torch.cuda.empty_cache()

                # Save final 1B checkpoint durably (include both `mixer` and `model` for full Suite 1 schema parity)
                _mkdir_durable(CKPT_DIR)
                ck_file = CKPT_DIR / f"scaling1b_{model_name}.pt"
                tmp_ck = ck_file.with_name(f".{ck_file.name}.tmp.{os.getpid()}")
                try:
                    torch.save(
                        {
                            "manifest_hash": mhash,
                            "mixer": model_name,
                            "model": model_name,
                            "d_model": 768,
                            "n_heads": 12,
                            "n_layers": 12,
                            "d_ff": model.d_ff,
                            "vocab_size": VOCAB_SIZE,
                            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        },
                        tmp_ck,
                    )
                    with open(tmp_ck, "rb") as f:
                        os.fsync(f.fileno())
                    os.replace(tmp_ck, ck_file)
                    _fsync_dir(CKPT_DIR)
                except BaseException:
                    tmp_ck.unlink(missing_ok=True)
                    raise
                ck_sha = _sha256_file_stream(ck_file)

                # Re-verify eval cache integrity immediately before final evaluation
                _check(
                    verify_cache_manifest(CACHE_DIR) == eval_cache_hash,
                    "Eval cache manifest changed during 1B training run!",
                )
                t_eval0 = time.perf_counter()
                model.eval()
                val_res = eval_val_and_bigram(model, val_arr, seq_len=1024, batch_size=8, device=device)
                copy_res = eval_copy_probe(model, val_arr, lengths=(512, 1024, 2048), n_samples=16, device=device)
                extrap_res = eval_length_extrapolation(model, val_arr, lengths=(1024, 2048, 4096, 8192, 16384, 32768), device=device, max_tokens=262_144)
                wiki_res = eval_wikitext103(model, wiki_arr, seq_len=1024, batch_size=8, device=device)
                lam_res = eval_lambada(model, lambada_items, max_seq_len=1024, batch_size=16, device=device)
                zs_res = eval_zeroshot_benchmarks(model, CACHE_DIR, max_seq_len=1024, batch_size=32, device=device)
                eval_time_s = round(time.perf_counter() - t_eval0, 2)

                doc = _read_json_or_empty(out_path)
                doc["meta"] = {"suite": "scaling_1b", "source_hash": STARTUP_HASH}
                doc.setdefault("runs", {})[model_name] = {
                    "status": "done",
                    "manifest_hash": mhash,
                    "config": cfg,
                    "env": env,
                    "checkpoint": str(ck_file),
                    "checkpoint_sha256": ck_sha,
                    "train": {
                        "model": model_name,
                        "d_ff": model.d_ff,
                        "grad_checkpointing": bool(model.grad_checkpointing),
                        "total_params": total_params,
                        "non_emb_params": non_emb_params,
                        "steps_run": total_steps,
                        "tokens_trained": total_steps * batch_tokens,
                        "compiled": compiled_ok,
                        "final_train_loss": round(last_loss, 5),
                        "wall_time_s": round(train_wall_s, 2),
                        "steady_tok_s": round(steady_tps, 1),
                        "peak_vram_mb": peak_mb,
                        "trajectory": trajectory,
                    },
                    "eval_time_s": eval_time_s,
                    "val": val_res,
                    "copy_probe": copy_res,
                    "extrapolation": extrap_res,
                    "wikitext103": wiki_res,
                    "lambada": lam_res,
                    "zeroshot": zs_res,
                }
                stale = doc.get("resume_state", {}).pop(rkey, None)
                _atomic_write_json(out_path, doc)
                if isinstance(stale, dict) and stale.get("path"):
                    Path(stale["path"]).unlink(missing_ok=True)
                    _fsync_dir(RESUME_1B_DIR)
                s32 = extrap_res.get("32768", {})
                print(
                    f"[Scaling-1B DONE {model_name}] Val={val_res['val_ppl']:.2f} | 32K={_fmt_opt(s32.get('ppl'), '.2f')} | "
                    f"Bigram={_fmt_opt(val_res['bigram_ind_loss'])} | Copy2K={copy_res['2048']['loss']:.3f} | "
                    f"WT103={wiki_res['ppl']:.2f} | LAM={lam_res['ppl']:.1f} ({lam_res['acc']*100:.1f}%) | eval={eval_time_s:.1f}s",
                    flush=True,
                )
                del model
                gc.collect()
                torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Queue #3: 1B-Token Headline Scaling Run")
    parser.add_argument("--prep-1b-cache", action="store_true", help="Stream disjoint 1.01B-token FineWeb-Edu cache on CPU")
    parser.add_argument("--models", nargs="+", choices=SCALING_1B_MODELS, default=list(SCALING_1B_MODELS))
    parser.add_argument("--gpu", type=str, default="gpu1", choices=("gpu1", "gpu0"))
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    if args.prep_1b_cache:
        prepare_1b_train_cache()
        return

    device = setup_and_verify_gpu(args.gpu)
    run_scaling_1b(tuple(args.models), device, use_compile=args.compile)


if __name__ == "__main__":
    main()

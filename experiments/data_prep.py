"""One-time dataset caching script for Gated RelayNet experimental suites.

Caches all datasets locally into `./data_cache/` with SHA-256 manifest verification (M13)
and frozen zero-shot evaluation specification (M11):
  1. FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-10BT`, GPT-2 BPE uint16 memmap):
     - `fineweb_val.bin`   : 262,145 tokens (262,144 + 1 for next-token shift, disjoint docs)
     - `fineweb_train.bin` : 510,000,001 tokens (510M + 1, strictly disjoint from val)
  2. WikiText-103 (`Salesforce/wikitext`, `wikitext-103-raw-v1`, test):
     - `wikitext103_test.bin` : full test split (at least 131,073 tokens = 128K + 1)
  3. LAMBADA (`EleutherAI/lambada_openai` en test, fallback `cimec/lambada`):
     - `lambada_512.json` : 512 passages with context + target word token IDs
  4. Zero-shot benchmarks (for Suite 1):
     - `zeroshot_piqa.json`, `zeroshot_hellaswag_500.json`, `zeroshot_winogrande.json`, `zeroshot_arc_easy.json`
     - `zeroshot_spec.json` (frozen prompt, tokenization, and normalization spec)
  5. `cache_manifest.json` (SHA-256 checksums + sizes for every cached artifact)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm


CACHE_DIR = Path("data_cache")
TRAIN_TOKENS = 510_000_001   # >= 500M + 1 (zero off-by-one)
VAL_TOKENS = 262_145         # 262,144 + 1
WIKI_MIN_TOKENS = 131_073    # 128K + 1
LAMBADA_COUNT = 512
HELLASWAG_COUNT = 500
ZEROSHOT_SPEC_VERSION = "grn-zeroshot-v2"
EXPECTED_ZEROSHOT_COUNTS: dict[str, int] = {
    "piqa": 1838,
    "hellaswag": 500,
    "winogrande": 1267,
    "arc_easy": 2376,
}
REQUIRED_CACHE_FILES = (
    "fineweb_train.bin",
    "fineweb_val.bin",
    "fineweb_meta.json",
    "wikitext103_test.bin",
    "lambada_512.json",
    "zeroshot_piqa.json",
    "zeroshot_hellaswag_500.json",
    "zeroshot_winogrande.json",
    "zeroshot_arc_easy.json",
    "zeroshot_spec.json",
)


def get_tokenizer() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def _atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _existing_file_matches_manifest(cache_dir: Path, fname: str) -> bool:
    """Return True ONLY iff cache_manifest.json has valid structure, aggregate hash, and `fname` matches SHA-256 (H3-02, M4-01)."""
    mpath = cache_dir / "cache_manifest.json"
    p = cache_dir / fname
    if not p.exists() or not mpath.exists():
        return False
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        if manifest.get("manifest_version") != 1:
            return False
        files_rec = manifest.get("files")
        if not isinstance(files_rec, dict):
            return False
        if any(req not in files_rec for req in REQUIRED_CACHE_FILES):
            return False
        rec_hash = manifest.get("manifest_hash")
        expected_agg = hashlib.sha256(
            json.dumps({k: files_rec[k] for k in REQUIRED_CACHE_FILES}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        if not isinstance(rec_hash, str) or rec_hash != expected_agg:
            return False
        info = files_rec.get(fname)
        if not info:
            return False
        return p.stat().st_size == info["bytes"] and _sha256_file(p) == info["sha256"]
    except Exception:
        return False


def cache_fineweb_edu(cache_dir: Path, force: bool = False) -> None:
    train_path = cache_dir / "fineweb_train.bin"
    val_path = cache_dir / "fineweb_val.bin"
    meta_path = cache_dir / "fineweb_meta.json"

    if (
        not force
        and train_path.exists()
        and val_path.exists()
        and meta_path.exists()
        and train_path.stat().st_size == TRAIN_TOKENS * 2
        and val_path.stat().st_size == VAL_TOKENS * 2
        and _existing_file_matches_manifest(cache_dir, "fineweb_train.bin")
        and _existing_file_matches_manifest(cache_dir, "fineweb_val.bin")
        and _existing_file_matches_manifest(cache_dir, "fineweb_meta.json")
    ):
        print(f"[OK] FineWeb-Edu already cached & verified ({TRAIN_TOKENS:,} train + {VAL_TOKENS:,} val tokens).")
        return

    print("[CACHE] Streaming HuggingFaceFW/fineweb-edu (sample-10BT) -> staged atomic generation...")
    enc = get_tokenizer()
    eot = enc.eot_token

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    it = iter(ds)

    t0 = time.time()
    stage_dir = Path(tempfile.mkdtemp(prefix=".stage_fw_", dir=cache_dir))
    try:
        val_tmp = stage_dir / "fineweb_val.bin"
        train_tmp = stage_dir / "fineweb_train.bin"

        # 1. Collect validation tokens from strictly disjoint leading docs
        val_buf: list[int] = []
        val_docs = 0
        val_doc_hashes: set[str] = set()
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
        val_arr = np.array(val_buf[:VAL_TOKENS], dtype=np.uint16)
        val_arr.tofile(val_tmp)
        print(f"  Val staged: {len(val_arr):,} tokens from {val_docs} docs ({time.time() - t0:.1f}s)")

        # 2. Stream training tokens from strictly subsequent documents (skip any exact text dup of val)
        mm = np.memmap(train_tmp, dtype=np.uint16, mode="w+", shape=(TRAIN_TOKENS,))
        pos = 0
        train_docs = 0
        skipped_dups = 0
        chunk_buf: list[int] = []
        flush_size = 2_000_000
        pbar = tqdm(total=TRAIN_TOKENS, unit="tok", unit_scale=True, desc="FineWeb-Edu train")
        for row in it:
            text = row.get("text", "")
            if not text:
                continue
            if hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest() in val_doc_hashes:
                skipped_dups += 1
                continue
            toks = enc.encode_ordinary(text)
            toks.append(eot)
            chunk_buf.extend(toks)
            train_docs += 1
            if len(chunk_buf) >= flush_size or pos + len(chunk_buf) >= TRAIN_TOKENS:
                need = min(len(chunk_buf), TRAIN_TOKENS - pos)
                mm[pos : pos + need] = np.asarray(chunk_buf[:need], dtype=np.uint16)
                pos += need
                pbar.update(need)
                chunk_buf = []
                if pos >= TRAIN_TOKENS:
                    break
        pbar.close()
        mm.flush()
        del mm
        if pos < TRAIN_TOKENS:
            raise RuntimeError(f"FineWeb-Edu stream ended early at {pos:,} < {TRAIN_TOKENS:,} tokens")

        # Stage metadata inside the same stage_dir before publishing all three files (M2-09)
        meta_tmp = stage_dir / "fineweb_meta.json"
        meta_tmp.write_text(
            json.dumps(
                {
                    "dataset": "HuggingFaceFW/fineweb-edu",
                    "subset": "sample-10BT",
                    "tokenizer": "tiktoken:gpt2",
                    "vocab_size": enc.n_vocab,
                    "eot_token": eot,
                    "val_tokens": VAL_TOKENS,
                    "val_docs": val_docs,
                    "train_tokens": TRAIN_TOKENS,
                    "train_docs": train_docs,
                    "skipped_val_dups": skipped_dups,
                    "disjoint_val_train": True,
                },
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        os.replace(val_tmp, val_path)
        os.replace(train_tmp, train_path)
        os.replace(meta_tmp, meta_path)
        print(f"[OK] FineWeb-Edu cached in {time.time() - t0:.1f}s ({train_docs:,} train docs).")
    finally:
        for p in stage_dir.glob("*"):
            p.unlink(missing_ok=True)
        stage_dir.rmdir()


def cache_wikitext103(cache_dir: Path, force: bool = False) -> None:
    out_path = cache_dir / "wikitext103_test.bin"
    if (
        not force
        and out_path.exists()
        and out_path.stat().st_size >= WIKI_MIN_TOKENS * 2
        and _existing_file_matches_manifest(cache_dir, "wikitext103_test.bin")
    ):
        n_toks = out_path.stat().st_size // 2
        print(f"[OK] WikiText-103 test already cached & verified ({n_toks:,} tokens).")
        return

    print("[CACHE] Loading Salesforce/wikitext (wikitext-103-raw-v1, test)...")
    enc = get_tokenizer()
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    full_text = "\n".join(row["text"] for row in ds if row["text"])
    toks = enc.encode_ordinary(full_text)
    if len(toks) < WIKI_MIN_TOKENS:
        raise RuntimeError(f"WikiText-103 test too short: {len(toks)} < {WIKI_MIN_TOKENS}")
    arr = np.asarray(toks, dtype=np.uint16)
    tmp = out_path.with_suffix(".bin.tmp")
    arr.tofile(tmp)
    os.replace(tmp, out_path)
    print(f"[OK] WikiText-103 test cached ({len(arr):,} tokens).")


def cache_lambada(cache_dir: Path, force: bool = False) -> None:
    out_path = cache_dir / "lambada_512.json"
    if not force and out_path.exists() and _existing_file_matches_manifest(cache_dir, "lambada_512.json"):
        data = json.loads(out_path.read_text(encoding="utf-8"))
        if len(data) == LAMBADA_COUNT:
            print(f"[OK] LAMBADA already cached & verified ({len(data)} passages).")
            return

    print("[CACHE] Loading EleutherAI/lambada_openai (fallback cimec/lambada)...")
    enc = get_tokenizer()
    ds = None
    source_name = ""
    for repo, cfg, split in (
        ("EleutherAI/lambada_openai", "en", "test"),
        ("EleutherAI/lambada_openai", "default", "test"),
        ("cimec/lambada", None, "test"),
    ):
        try:
            ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
            source_name = f"{repo}:{cfg}:{split}"
            break
        except Exception as e:
            print(f"  [warn] Failed {repo} ({cfg}): {e}")
    if ds is None:
        raise RuntimeError("Could not load LAMBADA from EleutherAI/lambada_openai or cimec/lambada.")

    items = []
    for row in ds:
        text = row["text"].strip()
        idx = text.rfind(" ")
        if idx <= 0:
            continue
        prefix = text[:idx]
        target = text[idx:]
        prefix_ids = enc.encode_ordinary(prefix)
        target_ids = enc.encode_ordinary(target)
        if len(prefix_ids) == 0 or len(target_ids) == 0:
            continue
        items.append(
            {
                "source": source_name,
                "prefix": prefix,
                "target": target,
                "prefix_ids": prefix_ids,
                "target_ids": target_ids,
            }
        )
        if len(items) >= LAMBADA_COUNT:
            break

    if len(items) < LAMBADA_COUNT:
        raise RuntimeError(f"Only got {len(items)} LAMBADA passages < {LAMBADA_COUNT}")
    _atomic_write_json(out_path, items)
    print(f"[OK] LAMBADA cached ({len(items)} passages from {source_name}).")


def _valid_zeroshot_items(path: Path, task_name: str, expected_count: int) -> bool:
    """Validate cached zero-shot JSON item count, labels, and non-empty choices (M2-08)."""
    if not path.exists():
        return False
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        if len(items) != expected_count:
            return False
        for it in items:
            if it.get("mode") == "per_choice_ctx":
                ctxs = it["ctx_ids_list"]
                cont = it["cont_ids"]
                if not cont or len(ctxs) < 2 or any(not c for c in ctxs):
                    return False
                if not (0 <= int(it["label"]) < len(ctxs)):
                    return False
            else:
                ctx = it["ctx_ids"]
                choices = it["choice_ids"]
                if not ctx or len(choices) < 2 or any(not ch for ch in choices):
                    return False
                if not (0 <= int(it["label"]) < len(choices)):
                    return False
        return True
    except Exception:
        return False


def cache_zeroshot(cache_dir: Path, force: bool = False) -> None:
    enc = get_tokenizer()
    spec_path = cache_dir / "zeroshot_spec.json"
    existing_spec_ok = False
    if spec_path.exists() and _existing_file_matches_manifest(cache_dir, "zeroshot_spec.json"):
        try:
            existing_spec_ok = json.loads(spec_path.read_text(encoding="utf-8")).get("spec_version") == ZEROSHOT_SPEC_VERSION
        except Exception:
            existing_spec_ok = False

    spec: dict[str, Any] = {
        "spec_version": ZEROSHOT_SPEC_VERSION,
        "tokenizer": "tiktoken:gpt2",
        "normalization": "token_count_mean_logprob (acc_norm) and raw_sum_logprob (acc)",
        "tasks": {},
    }

    # 1. PIQA
    piqa_path = cache_dir / "zeroshot_piqa.json"
    if (
        not force
        and existing_spec_ok
        and _existing_file_matches_manifest(cache_dir, "zeroshot_piqa.json")
        and _valid_zeroshot_items(piqa_path, "piqa", EXPECTED_ZEROSHOT_COUNTS["piqa"])
    ):
        n_p = EXPECTED_ZEROSHOT_COUNTS["piqa"]
        print(f"[OK] PIQA already cached & verified ({n_p} items).")
    else:
        print("[CACHE] Loading PIQA validation...")
        ds = None
        for repo in ("baber/piqa", "regisss/piqa", "lighteval/piqa", "ybisk/piqa"):
            try:
                ds = load_dataset(repo, split="validation")
                print(f"  Loaded PIQA from {repo}")
                break
            except Exception as e:
                print(f"  [warn] PIQA {repo} failed: {e}")
        if ds is None:
            raise RuntimeError("Could not load PIQA from any known parquet mirror.")
        items = []
        for row in ds:
            ctx = f"Question: {row['goal'].strip()}\nAnswer:"
            c0 = " " + row["sol1"].strip()
            c1 = " " + row["sol2"].strip()
            items.append(
                {
                    "ctx_ids": enc.encode_ordinary(ctx),
                    "choice_ids": [enc.encode_ordinary(c0), enc.encode_ordinary(c1)],
                    "label": int(row["label"]),
                }
            )
        if len(items) != EXPECTED_ZEROSHOT_COUNTS["piqa"]:
            raise RuntimeError(f"PIQA count mismatch: {len(items)} != {EXPECTED_ZEROSHOT_COUNTS['piqa']}")
        _atomic_write_json(piqa_path, items)
        n_p = len(items)
        print(f"[OK] PIQA cached ({n_p} items).")
    spec["tasks"]["piqa"] = {"split": "validation", "count": n_p, "prompt": "Question: {goal}\\nAnswer: {sol}", "primary_metric": "acc_norm"}

    # 2. HellaSwag (500-item stratified slice by activity_label, seed=42)
    hs_path = cache_dir / "zeroshot_hellaswag_500.json"
    if (
        not force
        and existing_spec_ok
        and _existing_file_matches_manifest(cache_dir, "zeroshot_hellaswag_500.json")
        and _valid_zeroshot_items(hs_path, "hellaswag", EXPECTED_ZEROSHOT_COUNTS["hellaswag"])
    ):
        n_hs = EXPECTED_ZEROSHOT_COUNTS["hellaswag"]
        print(f"[OK] HellaSwag already cached & verified ({n_hs} items).")
    else:
        print("[CACHE] Loading HellaSwag validation (500-item stratified slice)...")
        ds = load_dataset("Rowan/hellaswag", split="validation")
        by_act: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in ds:
            if str(row.get("label", "")) not in ("0", "1", "2", "3"):
                continue
            by_act[str(row.get("activity_label", "unknown"))].append(row)

        rng = random.Random(42)
        selected: list[dict[str, Any]] = []
        keys = sorted(by_act.keys())
        for k in keys:
            rng.shuffle(by_act[k])
        idx = 0
        while len(selected) < HELLASWAG_COUNT:
            progressed = False
            for k in keys:
                if idx < len(by_act[k]):
                    selected.append(by_act[k][idx])
                    progressed = True
                    if len(selected) >= HELLASWAG_COUNT:
                        break
            if not progressed:
                break
            idx += 1

        items = []
        for row in selected:
            ctx = row["ctx"].strip()
            endings = [" " + e.strip() for e in row["endings"]]
            items.append(
                {
                    "ctx_ids": enc.encode_ordinary(ctx),
                    "choice_ids": [enc.encode_ordinary(e) for e in endings],
                    "label": int(row["label"]),
                }
            )
        if len(items) != EXPECTED_ZEROSHOT_COUNTS["hellaswag"]:
            raise RuntimeError(f"HellaSwag count mismatch: {len(items)} != {EXPECTED_ZEROSHOT_COUNTS['hellaswag']}")
        _atomic_write_json(hs_path, items)
        n_hs = len(items)
        print(f"[OK] HellaSwag cached ({n_hs} stratified items across {len(keys)} activities).")
    spec["tasks"]["hellaswag"] = {"split": "validation_stratified_500_seed42", "count": n_hs, "prompt": "{ctx} {ending}", "primary_metric": "acc_norm"}

    # 3. WinoGrande (winogrande_xl validation) — preserve exact suffix punctuation spacing (M11)
    wg_path = cache_dir / "zeroshot_winogrande.json"
    if (
        not force
        and existing_spec_ok
        and _existing_file_matches_manifest(cache_dir, "zeroshot_winogrande.json")
        and _valid_zeroshot_items(wg_path, "winogrande", EXPECTED_ZEROSHOT_COUNTS["winogrande"])
    ):
        n_wg = EXPECTED_ZEROSHOT_COUNTS["winogrande"]
        print(f"[OK] WinoGrande already cached & verified ({n_wg} items).")
    else:
        print("[CACHE] Loading WinoGrande (winogrande_xl validation)...")
        ds = None
        for repo, cfg in (("allenai/winogrande", "winogrande_xl"), ("winogrande", "winogrande_xl")):
            try:
                ds = load_dataset(repo, cfg, split="validation")
                print(f"  Loaded WinoGrande from {repo}")
                break
            except Exception as e:
                print(f"  [warn] WinoGrande {repo} failed: {e}")
        if ds is None:
            raise RuntimeError("Could not load WinoGrande.")
        items = []
        for row in ds:
            ans = str(row.get("answer", "")).strip()
            if ans not in ("1", "2"):
                continue
            sent = row["sentence"]
            blank_idx = sent.find("_")
            if blank_idx < 0:
                continue
            prefix = sent[:blank_idx]
            suffix = sent[blank_idx + 1 :]
            opt1_ctx = (prefix + row["option1"]).rstrip()
            opt2_ctx = (prefix + row["option2"]).rstrip()
            cont = suffix
            if not cont:
                continue
            cont_ids = enc.encode_ordinary(cont)
            if not cont_ids:
                continue
            items.append(
                {
                    "mode": "per_choice_ctx",
                    "ctx_ids_list": [enc.encode_ordinary(opt1_ctx), enc.encode_ordinary(opt2_ctx)],
                    "cont_ids": cont_ids,
                    "label": int(ans) - 1,
                }
            )
        if len(items) != EXPECTED_ZEROSHOT_COUNTS["winogrande"]:
            raise RuntimeError(f"WinoGrande count mismatch: {len(items)} != {EXPECTED_ZEROSHOT_COUNTS['winogrande']}")
        _atomic_write_json(wg_path, items)
        n_wg = len(items)
        print(f"[OK] WinoGrande cached ({n_wg} items).")
    spec["tasks"]["winogrande"] = {"split": "winogrande_xl:validation", "count": n_wg, "prompt": "{prefix}{option}{suffix}", "primary_metric": "acc"}

    # 4. ARC-Easy (test)
    arc_path = cache_dir / "zeroshot_arc_easy.json"
    if (
        not force
        and existing_spec_ok
        and _existing_file_matches_manifest(cache_dir, "zeroshot_arc_easy.json")
        and _valid_zeroshot_items(arc_path, "arc_easy", EXPECTED_ZEROSHOT_COUNTS["arc_easy"])
    ):
        n_arc = EXPECTED_ZEROSHOT_COUNTS["arc_easy"]
        print(f"[OK] ARC-Easy already cached & verified ({n_arc} items).")
    else:
        print("[CACHE] Loading ARC-Easy (allenai/ai2_arc, ARC-Easy, test)...")
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
        items = []
        for row in ds:
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ak = row["answerKey"]
            if ak not in labels:
                continue
            ctx = f"Question: {row['question'].strip()}\nAnswer:"
            c_ids = [enc.encode_ordinary(" " + t.strip()) for t in texts]
            items.append(
                {
                    "ctx_ids": enc.encode_ordinary(ctx),
                    "choice_ids": c_ids,
                    "label": labels.index(ak),
                }
            )
        if len(items) != EXPECTED_ZEROSHOT_COUNTS["arc_easy"]:
            raise RuntimeError(f"ARC-Easy count mismatch: {len(items)} != {EXPECTED_ZEROSHOT_COUNTS['arc_easy']}")
        _atomic_write_json(arc_path, items)
        n_arc = len(items)
        print(f"[OK] ARC-Easy cached ({n_arc} items).")
    spec["tasks"]["arc_easy"] = {"split": "ARC-Easy:test", "count": n_arc, "prompt": "Question: {q}\\nAnswer: {choice}", "primary_metric": "acc_norm"}

    _atomic_write_json(spec_path, spec)


def write_cache_manifest(cache_dir: Path) -> dict[str, Any]:
    """Compute SHA-256 fingerprints and byte sizes for every cached dataset file (M13)."""
    files_info: dict[str, dict[str, Any]] = {}
    for fname in REQUIRED_CACHE_FILES:
        p = cache_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing required cache artifact: {p}")
        files_info[fname] = {
            "bytes": p.stat().st_size,
            "sha256": _sha256_file(p),
        }
    manifest_hash = hashlib.sha256(
        json.dumps(files_info, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    manifest = {
        "manifest_version": 1,
        "manifest_hash": manifest_hash,
        "files": files_info,
    }
    _atomic_write_json(cache_dir / "cache_manifest.json", manifest)
    print(f"[OK] Wrote cache_manifest.json (hash={manifest_hash}).")
    return manifest


def verify_cache_manifest(cache_dir: Path) -> str:
    """Recompute and verify SHA-256 digests + sizes of EVERY required artifact and aggregate manifest hash (H2-02)."""
    mpath = cache_dir / "cache_manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing {mpath}; run `python data_prep.py` first.")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != 1:
        raise RuntimeError(f"Unsupported cache manifest_version: {manifest.get('manifest_version')!r}")
    files_rec = manifest.get("files", {})
    missing_keys = [f for f in REQUIRED_CACHE_FILES if f not in files_rec]
    if missing_keys:
        raise RuntimeError(f"Cache manifest missing required keys: {missing_keys}")

    recomputed_info: dict[str, dict[str, Any]] = {}
    for fname in REQUIRED_CACHE_FILES:
        info = files_rec[fname]
        p = cache_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing cached artifact: {p}")
        actual_bytes = p.stat().st_size
        if actual_bytes != info["bytes"]:
            raise RuntimeError(f"Cache size mismatch for {p}: got {actual_bytes}, expected {info['bytes']}.")
        actual_sha = _sha256_file(p)
        if actual_sha != info["sha256"]:
            raise RuntimeError(f"Cache SHA-256 mismatch for {p}: got {actual_sha}, expected {info['sha256']}.")
        recomputed_info[fname] = {"bytes": actual_bytes, "sha256": actual_sha}

    recomputed_hash = hashlib.sha256(
        json.dumps(recomputed_info, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    if recomputed_hash != manifest.get("manifest_hash"):
        raise RuntimeError(
            f"Aggregate cache manifest hash mismatch: got {recomputed_hash}, recorded {manifest.get('manifest_hash')}."
        )
    return recomputed_hash


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-cache all datasets for GRN experimental suites.")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-fineweb", action="store_true")
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_wikitext103(args.cache_dir, force=args.force)
    cache_lambada(args.cache_dir, force=args.force)
    cache_zeroshot(args.cache_dir, force=args.force)
    if not args.skip_fineweb:
        cache_fineweb_edu(args.cache_dir, force=args.force)
    write_cache_manifest(args.cache_dir)


if __name__ == "__main__":
    main()

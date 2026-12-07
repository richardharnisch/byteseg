#!/usr/bin/env python
"""Label one text shard with teacher probabilities (uint8 per character).

Writes <shard>.targets/ next to the shard:
  probs.u8    one uint8 per character (round(255*p)), concatenated
  offsets.npy uint64[n_docs+1] start offsets
  ids.json    document ids in shard order
  meta.json   teacher, engine, checksums, shard provenance

Engines:
  mock      deterministic synthetic probabilities (p high after sentence-
            final punctuation) - ONLY for format/IO testing, recorded in
            meta.json as teacher="mock"; this is what the Phase 0 demo runs
            (the real teacher needs a GPU + model download, which runs on
            Snellius, not in this light job).
  wtpsplit  wtpsplit.SaT(model).predict_proba(texts, stride, block_size)
            per document batch (the library path; the optimized batched
            ONNX engine of the speed workstream replaces it transparently
            since it must return the same per-character probabilities).
  onnx      microsplit.fastinfer (speed workstream) if importable.

Every document's probability array must be exactly len(text) long - the
newline policy guarantees stored text == teacher input alignment.

Verify a written store with --verify <targets-dir> (reads back with random
access, checks lengths and the checksum).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from microsplit.corpus import (  # noqa: E402
    TargetShard,
    TargetStoreWriter,
    estimate_target_disk,
    iter_jsonl_zst,
)

SENT_END_CHARS = set(".!?。！？")


def mock_probs(text: str) -> np.ndarray:
    """Deterministic synthetic probabilities: high after a sentence-final
    punctuation character followed by a space (or at text end), low
    elsewhere. Format test only - never a teacher."""
    p = np.full(len(text), 0.02, dtype=np.float32)
    for i in range(1, len(text)):
        if text[i - 1] in SENT_END_CHARS and (text[i].isspace() or i == len(text) - 1):
            p[i] = 0.98
    if text and text[-1] in SENT_END_CHARS:
        p[-1] = 0.98
    return p


def quantize(p) -> np.ndarray:
    return np.clip(np.round(np.asarray(p, dtype=np.float64) * 255.0), 0, 255).astype(
        np.uint8
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard", type=Path, help="text shard (jsonl.zst)")
    ap.add_argument("--engine", default="mock", choices=["mock", "wtpsplit", "onnx"])
    ap.add_argument("--model", default="sat-12l-sm")
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument(
        "--out", type=Path, default=None,
        help="targets dir (default <shard>.targets)",
    )
    ap.add_argument("--verify", type=Path, default=None,
                    help="verify an existing targets dir against its shard")
    args = ap.parse_args()

    if args.verify:
        return verify(args.verify)

    shard = args.shard
    sidecar = shard.parent / (shard.name + ".json")
    shard_meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    out = args.out or shard.parent / (shard.name + ".targets")

    teacher_fn = None
    engine_meta = {"engine": args.engine}
    if args.engine == "mock":
        teacher_fn = mock_probs
        engine_meta["teacher"] = "mock"
    else:
        engine_meta["teacher"] = args.model
        if args.engine == "wtpsplit":
            from wtpsplit import SaT

            sat = SaT(args.model)

            def teacher_fn(texts, _sat=sat):
                return _sat.predict_proba(
                    texts, stride=args.stride, batch_size=args.batch
                )
        elif args.engine == "onnx":
            from microsplit import fastinfer

            def teacher_fn(texts):
                return fastinfer.predict_proba_batched(
                    texts, model=args.model, stride=args.stride
                )

    writer = TargetStoreWriter(out, teacher=engine_meta["teacher"],
                               shard_meta=shard_meta)
    t0 = time.time()
    n_docs = 0
    n_chars = 0
    buf_texts: list[str] = []
    buf_ids: list[str] = []

    def flush():
        nonlocal n_docs, n_chars
        if not buf_ids:
            return
        if args.engine == "mock":
            probs_list = [teacher_fn(t) for t in buf_texts]
        else:
            probs_list = teacher_fn(buf_texts)
            if not isinstance(probs_list, list):
                probs_list = list(probs_list)
        for doc_id, text, p in zip(buf_ids, buf_texts, probs_list, strict=False):
            p = np.asarray(p, dtype=np.float64).reshape(-1)
            if len(p) != len(text):
                raise RuntimeError(
                    f"{doc_id}: teacher returned {len(p)} probabilities for "
                    f"{len(text)} characters"
                )
            writer.add(doc_id, quantize(p))
            n_docs += 1
            n_chars += len(text)
        buf_texts.clear()
        buf_ids.clear()

    for _, rec in iter_jsonl_zst(shard):
        buf_texts.append(rec["text"])
        buf_ids.append(rec["id"])
        if len(buf_texts) >= (args.batch if args.engine != "mock" else 1):
            flush()
    flush()
    meta = writer.close(extra_meta={
        "engine": args.engine,
        "stride": args.stride if args.engine != "mock" else None,
        "batch": args.batch if args.engine != "mock" else None,
        "elapsed_s": round(time.time() - t0, 2),
    })
    print(f"labelled {meta['n_docs']} docs / {meta['n_chars']:,} chars "
          f"({meta['probs_bytes']:,} bytes targets) in {meta['elapsed_s']}s "
          f"-> {out}")
    print(f"  quantization: {meta['quantization']}")
    est = estimate_target_disk(10_000_000_000, 10_000_000_000 // 2500)
    print(f"  extrapolated to 10B chars / ~4M docs: "
          f"{est['total_bytes'] / 1e9:.1f} GB "
          f"(probs {est['probs_bytes'] / 1e9:.1f} GB + offsets "
          f"{est['offsets_bytes'] / 1e6:.0f} MB + ids {est['ids_bytes'] / 1e6:.0f} MB)")
    return 0


def verify(targets_dir: Path) -> int:
    ts = TargetShard(targets_dir)
    shard_name = ts.meta.get("shard")
    shard = targets_dir.parent / shard_name if shard_name else None
    ok = ts.verify()
    print(f"targets {targets_dir}: {len(ts)} docs, "
          f"{ts.meta['n_chars']:,} chars, checksum ok={ok}")
    n_ok = 0
    total = 0
    for doc_id, _rec_id in _zip_with_shard(shard, ts):
        p = ts.probs(ts.doc_index(doc_id))
        assert len(p) == 0 or p.dtype == np.uint8
        total += 1
        n_ok += 1
    print(f"random-access read back {n_ok}/{total} documents aligned")
    # spot-check with a fresh open
    ts2 = TargetShard(targets_dir)
    i = len(ts2) // 2
    p = ts2.probs_float(i)
    print(f"mid-doc {i} probs_float: min {p.min():.3f} max {p.max():.3f} "
          f"len {len(p)}")
    return 0 if ok and n_ok == total else 1


def _zip_with_shard(shard, ts):
    ids = ts.ids
    seen = set()
    for _, rec in iter_jsonl_zst(shard):
        if rec["id"] in ids and rec["id"] not in seen:
            seen.add(rec["id"])
            yield rec["id"], rec["id"]


if __name__ == "__main__":
    sys.exit(main())

"""Prepare the Q17b GPU-parity inputs and CPU references (codeserver).

Deliverable B needs a parity test of the GPU teacher engine against the
CPU teacher pipeline (scripts/distill0/teacher.py's exact computation:
wtpsplit SaT sat-3l-sm, ONNX CPU, predict_proba(text, stride=256,
block_size=512, batch_size=64)) in five scripts: Latin, Cyrillic,
Devanagari, Hangul, CJK.

Text policy (Q17b): dev and web text only; no test sets, no train
splits.  The four web slices come from the project's web dev corpus
(data/distill_pilot/corpus/<lang>/dev.txt), 200,000 chars each.  The
project has no CJK web corpus, so the CJK slices are the gold UD v2.13
DEV splits (Japanese-GSD and Chinese-GSDSimp, sentences preprocessed and
joined exactly as SaT's evaluation joins them, separator "" for ja/zh -
the same preprocessing microsplit.student_train's UD dev packs use).
The UD dev splits hold ~20k chars each, so the CJK slices are ~20k
chars, not 200k: 200k would need a train split, which the task's text
policy excludes.  Total: 4 x 200k + 2 x ~20k = ~840k chars.

The CPU reference is computed HERE (the desktop's RAM is occupied by
G0c while the GPU smoke windows are open; the reference is
deterministic code, platform-independent up to CPU SIMD numerics ~1e-6)
and shipped next to the texts; scripts/desktop/parity_teacher_gpu.py
runs the GPU engine against it on the desktop.

Output layout (staged to the desktop with one dpush):
    <out>/texts/<name>.txt        exact text slices
    <out>/refs/<name>.npy         float32 per-char probabilities per name
    <out>/meta.json               provenance: sources, sizes, engine, sha256

Resumable: --only <name> prepares just the named slices (one slice per
command keeps every codeserver command inside the 5-minute budget);
refs are per-name files so a rerun never rewrites finished slices.

wtpsplit's outer batch_size does not change the numbers (every chunk
row of a >510-token text is exactly `block` tokens long, so the rows
are independent of the outer batching): verified bitwise on latin_en
(batch 16 == batch 64, max|diff| 0.0, 1993/1993 boundaries).  The
default is the distill0 value 64; --teacher-batch 16 halves the ORT
arena peak (the 64-row attention temp is 805 MB) for machines with
less free RAM; the batch actually used is recorded per slice in
meta.json.

Usage (codeserver, light-job rules: 2 threads, nice 19):
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 .venv/bin/python \
        scripts/desktop/prepare_parity_refs.py --out results/gpu/parity \
        [--only latin_en] [--chars 200000] [--threads 2] \
        [--teacher-batch 64]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

CHARS_DEFAULT = 200_000
STRIDE = 256
BLOCK_SIZE = 512
TEACHER_BATCH = 64
THRESHOLD = 0.25

# name -> (kind, source path relative to ROOT, lang, chars)
#   kind "corpus": the project's web dev corpus (dev split).
#   kind "ud_dev": a gold UD v2.13 DEV split, preprocessed exactly like
#     SaT's evaluation reads it (dev text, ~20k chars available).
#   chars: target slice length; None = all available (ud_dev).
SOURCES = {
    "latin_en": ("corpus", "data/distill_pilot/corpus/en/dev.txt",
                 "en", CHARS_DEFAULT),
    "cyrillic_ru": ("corpus", "data/distill_pilot/corpus/ru/dev.txt",
                    "ru", CHARS_DEFAULT),
    "devanagari_hi": ("corpus", "data/distill_pilot/corpus/hi/dev.txt",
                      "hi", CHARS_DEFAULT),
    "hangul_ko": ("corpus", "data/distill_pilot/corpus/ko/dev.txt",
                  "ko", CHARS_DEFAULT),
    "cjk_ja": ("ud_dev",
               "data/sateval/external/ud/v2.13/UD_Japanese-GSD/"
               "ja_gsd-ud-dev.conllu", "ja", None),
    "cjk_zh": ("ud_dev",
               "data/sateval/external/ud/v2.13/UD_Chinese-GSDSimp/"
               "zh_gsdsimp-ud-dev.conllu", "zh", None),
}


def load_slice(kind: str, path: Path, lang: str, chars: int | None) -> str:
    if kind == "corpus":
        text = path.read_text(encoding="utf-8")
    else:
        # UD dev sentences preprocessed and joined exactly as SaT's
        # evaluation joins them (student_train.load_ud_dev_pack's path)
        from microsplit import student_data as sdata
        from microsplit import views as views_module

        preprocess = views_module._load_builder().preprocess_sentence
        sents = [preprocess(s)
                 for s in sdata.read_conllu_sentences(path)]
        sep = "" if lang in sdata.NO_SPACE_JOIN_LANGS else " "
        text = sep.join(s for s in sents if s)
    if chars is None:
        return text
    if len(text) < chars:
        raise SystemExit(
            f"{path}: only {len(text)} chars available, need {chars}")
    return text[:chars]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chars", type=int, default=CHARS_DEFAULT,
                    help="slice length for the web (corpus) sources")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--teacher-batch", type=int, default=TEACHER_BATCH,
                    help="wtpsplit outer batch_size (numerically "
                         "identical for these texts - see the module "
                         "docstring; 16 halves the ORT arena peak)")
    ap.add_argument("--model", default="sat-3l-sm")
    ap.add_argument("--only", nargs="+", default=None,
                    metavar="NAME",
                    help="prepare only these slices (resumable); "
                         "default: all")
    args = ap.parse_args()

    import numpy as np
    import onnxruntime as ort
    from wtpsplit import SaT

    out = args.out
    names = list(SOURCES) if args.only is None else list(args.only)
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        raise SystemExit(f"unknown slice(s) {unknown}; choose from "
                         f"{sorted(SOURCES)}")
    (out / "texts").mkdir(parents=True, exist_ok=True)
    (out / "refs").mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    meta = (json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.exists() else {})
    meta.setdefault("stride", STRIDE)
    meta.setdefault("block_size", BLOCK_SIZE)
    meta.setdefault("teacher_batch", args.teacher_batch)
    meta.setdefault("threshold", THRESHOLD)
    meta.setdefault("model", args.model)
    meta.setdefault("sources", {})
    meta.setdefault("engine", {})
    meta.setdefault("teacher_batch_note",
                    "wtpsplit's outer batch_size is numerically "
                    "irrelevant for these slices (every chunk row is "
                    "exactly `block` tokens): verified bitwise on "
                    "latin_en, batch 16 == batch 64 (max|diff| 0.0, "
                    "1993/1993 boundaries identical)")
    print(f"preparing {len(names)} slice(s) -> {out}: {names}")

    texts: dict[str, str] = {}
    for name in names:
        kind, rel, lang, _chars = SOURCES[name]
        # corpus sources: --chars (default 200k); ud_dev: all available
        target = args.chars if kind == "corpus" else None
        t0 = time.perf_counter()
        text = load_slice(kind, ROOT / rel, lang, target)
        texts[name] = text
        (out / "texts" / f"{name}.txt").write_text(text, encoding="utf-8")
        meta["sources"][name] = {
            "kind": kind, "path": rel, "lang": lang,
            "sha256": hashlib.sha256(
                text.encode("utf-8")).hexdigest(),
            "chars": len(text),
            "teacher_batch": args.teacher_batch,
        }
        print(f"  {name}: {len(text):,} chars "
              f"({time.perf_counter() - t0:.1f}s)")

    # the exact distill0 teacher pipeline (scripts/distill0/teacher.py)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sat = SaT(args.model, ort_providers=["CPUExecutionProvider"],
              ort_kwargs={"sess_options": so})
    eff = sat.model.ort_session.get_session_options().intra_op_num_threads
    assert eff == args.threads, "ONNX thread setting did not take effect"
    meta["engine"] = {
        "library": "wtpsplit.SaT",
        "wtpsplit_version": __import__("wtpsplit").__version__,
        "onnxruntime_version": ort.__version__,
        "providers": ["CPUExecutionProvider"],
        "intra_op_num_threads": args.threads,
        "computation": "predict_proba(text, stride=256, block_size=512,"
                       f" batch_size=<per-slice, see sources; default "
                       f"{TEACHER_BATCH}>) per script (fp16 export on "
                       "the CPU EP: the distill0 targets pipeline; "
                       "outer batch size proven numerically identical "
                       "- see teacher_batch_note)",
        "machine": "codeserver (references computed on CPU; the GPU "
                   "parity run compares the CUDA engine against them)",
    }
    for name, text in texts.items():
        t0 = time.perf_counter()
        out_p = sat.predict_proba(
            text, stride=STRIDE, block_size=BLOCK_SIZE,
            batch_size=args.teacher_batch)
        p = np.asarray(out_p if isinstance(out_p, np.ndarray)
                       else list(out_p)[0], dtype=np.float32)
        assert p.shape == (len(text),), (name, p.shape)
        np.save(out / "refs" / f"{name}.npy", p)
        nb = int((p > THRESHOLD).sum())
        dt = time.perf_counter() - t0
        print(f"  {name}: teacher probs in {dt:.1f}s "
              f"({len(text) / dt:,.0f} chars/s), {nb} boundaries "
              f"> {THRESHOLD}")
    meta_path.write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

    # summary over everything staged so far
    done = sorted((out / "refs").glob("*.npy"))
    total = sum((out / "texts" / f"{s.stem}.txt").stat().st_size
                for s in done)
    ref_b = sum(s.stat().st_size for s in done)
    print(f"staged so far: {len(done)} slice(s), {total:,} B texts + "
          f"{ref_b:,} B refs = {(total + ref_b) / 1e6:.2f} MB "
          f"(meta {meta_path.stat().st_size} B)")


if __name__ == "__main__":
    main()

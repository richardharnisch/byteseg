#!/usr/bin/env python
"""Build S1 student training blocks from distill0-format teacher targets.

Turns data/distill_pilot/{corpus,targets}/<lang>/ into view-mixed,
source-labeled token blocks for the S1 student (see
microsplit/student_data.py for the design; this script is the CLI).

Per language, writes <out>/<lang>.npz (atomically):
    ids     int32 [N, block_tokens]
    targets uint8 [N, block_tokens]
    view    uint8 [N]   (index into manifest['view_kinds'])
    source  uint8 [N]   (0 web, 1 gold)
plus <out>/manifest.json (counts per view/source, chars, tokens, seeds,
input file sha256s, the gold decontamination record (per language:
sentences read / dropped exact / dropped n-gram / kept, the index
built_at and sha256 of index.json; task A), the exact command, and per
view kind the implementation that produced the blocks - microsplit.views
and the git commit of views.py, or "uncommitted"; review items 7-9).

Gold decontamination (task A) is ON by default: every gold UD sentence
is measured against the frozen evaluation index
(--decontam-index, data/corpus/decontam) with the index's own rules and
contaminated sentences are dropped before joining. --gold-no-decontam
(ablation only) disables it and is logged in the manifest. The index's
hash backend must match this interpreter's (the check raises
otherwise; run in an env with xxhash, e.g. envs/corpus).

microsplit.views is REQUIRED (review item 9): the distill0 fallback was
removed, so if it cannot be imported the script refuses to run instead
of silently building G0c-corruption blocks.

Example (the pilot mix, task spec):
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 \\
        .venv/bin/python scripts/student/build_blocks.py \\
        --langs en de fr \\
        --views clean:0.34,moses_lower:0.33,nopunct_lower:0.17,lower:0.08,moses_nopunct:0.08 \\
        --piece-chars 3000 --block-tokens 512 \\
        --gold-ud none --seed 0 --out data/student/pilot
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def set_thread_env(threads: int) -> None:
    for v in THREAD_ENV:
        os.environ[v] = str(int(threads))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def import_views_or_exit():
    """microsplit.views, or exit: building without it is refused.

    Review item 9: the corrupted views must come from microsplit.views
    (SaT's Moses corruption); the distill0 fallback (the G0c
    corruption) was removed, so an import failure must stop the build
    rather than silently change what the blocks contain.
    """
    try:
        from microsplit import views
    except Exception as exc:        # ImportError, but also a broken module
        raise SystemExit(
            f"refusing to build: microsplit.views is required (the "
            f"distill0 fallback was removed, review item 9) and could "
            f"not be imported: {exc!r}")
    return views


def views_provenance(kinds) -> dict:
    """{kind: implementation record} for the manifest: the module plus
    the git commit of src/microsplit/views.py (``git log -1 --format=%H
    -- src/microsplit/views.py``), or "uncommitted" when the working
    tree file differs from HEAD, or "unknown (git unavailable)"
    outside a repository."""
    rel = "src/microsplit/views.py"
    try:
        commit = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", rel], cwd=ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip() or "uncommitted"
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", rel], cwd=ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if status:
            commit = "uncommitted"
    except Exception:
        commit = "unknown (git unavailable)"
    return {k: {"module": "microsplit.views", "commit": commit}
            for k in kinds}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build S1 student training blocks from distill0-format "
                    "teacher targets (see module docstring)")
    ap.add_argument("--langs", nargs="+", required=True)
    ap.add_argument("--corpus-root", type=Path,
                    default=ROOT / "data" / "distill_pilot" / "corpus")
    ap.add_argument("--targets-root", type=Path,
                    default=ROOT / "data" / "distill_pilot" / "targets",
                    help="with the defaults, --corpus-root/--targets-root "
                         "combine into the distill_pilot data root")
    ap.add_argument("--views", default="clean:0.34,moses_lower:0.33,"
                    "nopunct_lower:0.17,lower:0.08,moses_nopunct:0.08",
                    help="mixing weights, name:weight comma list, "
                         "normalized to 1")
    ap.add_argument("--piece-chars", type=int, default=3000)
    ap.add_argument("--block-tokens", type=int, default=512)
    ap.add_argument("--chars-per-lang", type=int, default=0,
                    help="cap on train chars per language (prefix; the "
                         "data-size ablation subsets); 0 = no cap")
    ap.add_argument("--gold-ud", default="none",
                    help="directory of UD v2.13 conllu train files "
                         "(layouts: UD_<Language>-<TB>/** or <lang>/**), "
                         "or 'none' to skip gold supervision")
    ap.add_argument("--gold-weight", type=float, default=0.1,
                    help="target gold:web character ratio")
    ap.add_argument("--decontam-index", type=Path,
                    default=ROOT / "data" / "corpus" / "decontam",
                    help="frozen decontamination index for the gold UD "
                         "sentences (data/corpus/decontam; never "
                         "modified, only read)")
    ap.add_argument("--gold-no-decontam", action="store_true",
                    help="ABLATION ONLY: skip the gold decontamination "
                         "(logged in the manifest)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True,
                    help="output directory, e.g. data/student/<name>")
    args = ap.parse_args()

    set_thread_env(args.threads)

    import numpy as np  # noqa: F401

    views = import_views_or_exit()

    from microsplit import student_data as sd

    corpus_root = args.corpus_root
    targets_root = args.targets_root
    views_w = sd.parse_view_weights(args.views)
    kinds = sd.view_kinds_order(views_w)
    unknown = [k for k in kinds if k not in views.VIEW_KINDS]
    if unknown:
        raise SystemExit(
            f"refusing to build: view kinds {unknown} are not provided by "
            f"microsplit.views (available: {list(views.VIEW_KINDS)})")
    view_impl = views_provenance(kinds)

    gold_files: dict[str, list[Path]] = {}
    if args.gold_ud != "none":
        gold_files = sd.find_gold_files(Path(args.gold_ud), args.langs)
        for lang in args.langs:
            if not gold_files.get(lang):
                print(f"WARNING: no gold conllu train files found for "
                      f"{lang} under {args.gold_ud}", file=sys.stderr)

    # ---- gold decontamination index (task A): default on ----------
    decontam_index = None
    gold_decontam = {"enabled": not args.gold_no_decontam,
                     "index_dir": str(args.decontam_index),
                     "index_built_at": None, "index_sha256": None}
    if not args.gold_no_decontam:
        if any(gold_files.get(l) for l in args.langs):
            decontam_index = sd.load_decontam_index(args.decontam_index)
            gold_decontam.update(sd.decontam_provenance(decontam_index))
            print(f"gold decontamination: index {args.decontam_index} "
                  f"(built_at "
                  f"{gold_decontam['index_built_at']}, sha256 "
                  f"{gold_decontam['index_sha256'][:16]}...)",
                  flush=True)
        else:
            print("gold decontamination: enabled, but no gold files "
                  "(index not loaded)", flush=True)
    else:
        print("gold decontamination: DISABLED (--gold-no-decontam, "
              "ablation)", flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cmd = " ".join([sys.executable] + sys.argv[1:])
    manifest = {
        "command": cmd,
        "langs": args.langs,
        "corpus_root": str(corpus_root),
        "targets_root": str(targets_root),
        "views": {k: float(v) for k, v in views_w.items()},
        "view_kinds": kinds,
        "view_impl": view_impl,
        "piece_chars": args.piece_chars,
        "block_tokens": args.block_tokens,
        "chars_per_lang": args.chars_per_lang,
        "gold_ud": args.gold_ud,
        "gold_weight": args.gold_weight,
        "gold_decontam": gold_decontam,
        "seed": args.seed,
        "per_lang": {},
        "inputs_sha256": {},
        "totals": {"blocks": 0, "tokens": 0},
    }

    for lang in args.langs:
        t_lang = time.perf_counter()
        arrays, lang_manifest = sd.build_language(
            lang=lang,
            corpus_root=corpus_root,
            targets_root=targets_root,
            views=views_w,
            piece_chars=args.piece_chars,
            block_tokens=args.block_tokens,
            chars_cap=args.chars_per_lang,
            gold_files=gold_files.get(lang, []),
            gold_weight=args.gold_weight,
            seed=args.seed,
            decontam_index=decontam_index,
        )
        # record input hashes (train.txt + clean_train_targets.u8)
        for rel in (
            f"corpus/{lang}/train.txt",
            f"targets/{lang}/clean_train_targets.u8",
        ):
            key = f"{lang}/{Path(rel).name}"
            if key not in manifest["inputs_sha256"]:
                p = corpus_root.parent / rel
                manifest["inputs_sha256"][key] = sd.sha256_of_file(p)
        for f in (gold_files.get(lang) or []):
            key = f"gold/{lang}/{f.name}"
            manifest["inputs_sha256"][key] = sd.sha256_of_file(f)
        sd.savez_atomic(out / f"{lang}.npz", **arrays)
        lang_manifest["view_impl"] = view_impl
        manifest["per_lang"][lang] = lang_manifest
        manifest["totals"]["blocks"] += int(arrays["ids"].shape[0])
        manifest["totals"]["tokens"] += int(arrays["ids"].size)
        dt = time.perf_counter() - t_lang
        line = (f"{lang}: {arrays['ids'].shape[0]} blocks "
                f"({lang_manifest['totals']['source_block_counts']}), "
                f"{dt:.1f}s")
        dec = lang_manifest.get("gold", {}).get("decontam")
        if dec and dec.get("sentences_read"):
            line += (f"; gold decontam: read {dec['sentences_read']}, "
                     f"dropped {dec['dropped_exact']} exact + "
                     f"{dec['dropped_ngram']} n-gram, "
                     f"kept {dec['kept']}")
        print(line, flush=True)

    tmp = out / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(out / "manifest.json")
    print(f"wrote {out}/manifest.json "
          f"({manifest['totals']['blocks']} blocks total)", flush=True)


if __name__ == "__main__":
    main()

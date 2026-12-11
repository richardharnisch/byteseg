#!/usr/bin/env python
"""Train a byte-level student (ByteFC family) distilled from SaT targets.

CLI over ``microsplit.byte_student`` (STATUS.md D13: the main student is
byte-level; subword students are the ablation).  Data: teacher target shards
(``corpus.TargetShard`` dirs next to jsonl(.zst) text shards) plus gold UD
v2.13 train conllu files, cut into pieces, mixed over corrupted views
(``microsplit.views``, the benchmark's own corruption), clean-view targets
mapped onto the views with the one fixed path.  Per-byte targets: the
teacher's per-character probability on the LAST byte of each character,
gold (and collapsed-paragraph) boundaries as 1.0; the loss pairs the logit
at the readout byte (the byte MicroSplit gathers) with that value.  fp32
everywhere, AdamW with linear warm-up then cosine decay, gradient clipping,
resumable checkpoints (last.pt), dev evaluation every N steps with the
benchmark's scorer logic (non-paragraph boundary F1, macro over dev
languages, clean and corrupted views) on UD dev splits, best checkpoint by
a CLI criterion (default: macro clean dev F1).

Selection sets (D14): every dev sentence passes through
``microsplit.devsets.filter_selection_sentences`` (lazy import; written by
run Q22); the report is logged per dev set.  ``--dev-filter off`` disables
it (ablation only, logged).

Speed before training (task C): ``--speed-check`` exports the UNTRAINED
model to ONNX and times it through the existing student timing path
(StudentS3's predict_proba/boundary_offsets over the 10 frozen clean
benchmark slices that results/speed2/run_timing.py uses - TIMING ONLY, no
accuracy is computed on them) at 1 and 4 threads; the trainer refuses a
configuration whose 1-thread chars/s is below --speed-floor (default
73,000, the 10x bar over int8 sat-3l-sm) unless --speed-force.  This is a
quick check on a busy machine, not the paper's protocol (that is
run_timing.py on an idle machine).  Training also refuses to start when a
recorded speed check for the same configuration is below the floor,
unless --force.

Determinism: the corpus build and the window sampling are pure functions
of --seed; the checkpoint stores model/optimizer/scheduler/RNG states, so
a resumed run continues the exact stream (resume-equals-uninterrupted is
tested).

D40 ablations (Vibe q36/q36b; defaults keep every existing run
bit-identical): ``--target-mode hard`` thresholds every WEB (teacher)
per-byte target to 0/1 at SAMPLING time (probability tbytes/255 >=
--hard-threshold; gold targets are 0/1 already and stay unchanged);
``--data-fraction F`` keeps, per (language, source, view), the first
ceil(F*n) entries for SAMPLING only (D42: per view, so every view keeps
its share); ``--view-filter KIND[,KIND...]``
restricts sampling to the entries of the given view kinds, applied
BEFORE --data-fraction (the view mix --views still describes how the
cache was built); ``--train-seed N`` replaces --seed for model init,
torch/np RNG and window sampling only - the corpus build, the view draw
and the corpus cache identity keep --seed, so seed replicates reuse the
one cache that holds the right teacher targets.  All four are recorded
in config.json / train_summary.json and are part of the resume
identity; none touches the corpus cache (its identity is unchanged, an
existing cache is reused).

D45 dev decontamination: ``--decontam-index`` accepts ONE OR MORE index
directories and ``--web-decontam-index`` adds index(es) the web corpus was
NOT sampled with (the dev index ``data/corpus/decontam_dev``, built by
``scripts/corpus/build_decontam_index.py --sources devsets2`` over the D45
dev cells ``data/sateval/devsets2``).  Every index filters the gold
sentences; the web indices additionally drop flagged WEB documents before
they are cut into pieces (budget filled by the following documents), with
per-index drop counts in the manifests.  Both index sets are part of the
corpus cache identity and the resume identity; defaults (no new flag)
leave the cache identity and the built data bit-identical to before.

Corpus storage (Q29): by default the viewed training corpus is built to a
DISK-BACKED cache (``--corpus-cache DIR``, default ``<run dir>/
corpus_cache``) and sampled through np.load(..., mmap_mode="r") views -
Phase 2 (81 languages, ~8.7 GB of arrays) does not fit in the 7.6 GB
desktop's RAM next to the CUDA context.  The cache holds flat enc/tbytes
uint8 arrays plus an entries table per language, a manifest with the full
data identity (sha256 of the data spec, views, Moses backend, piece size,
gold weight, seed, decontamination provenance, builder version), and it
is written language by language (peak RAM = one language) with the
manifest LAST and atomically: a killed build never looks complete, a
matching complete cache is reused (trainer resume, later runs with the
same data and seed), a mismatching one is refused.  ``--corpus-in-memory``
keeps today's build-everything-in-RAM path (comparison, measurements).

Example (codeserver smoke, CPU):
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 \\
        .venv/bin/python scripts/student/train_byte_student.py \\
        --size pilot --device cpu --name smoke --steps 200 \\
        --data /tmp/smoke_data.json --eval-every 100

Speed check (task C):
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 19 \\
        .venv/bin/python scripts/student/train_byte_student.py \\
        --speed-check --size 4x
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# default thread cap for anything run on codeserver NOW (light job)
os.environ.setdefault("OMP_NUM_THREADS", "2")

SPEED_OUT = ROOT / "results" / "student" / "byte_speedcheck"
UD_ROOT_DEFAULT = ROOT / "data" / "sateval" / "external" / "ud" / "v2.13"
DEFAULT_VIEWS = ("clean:0.34,moses_lower:0.33,nopunct_lower:0.17,"
                "lower:0.08,moses_nopunct:0.08")
SPEED_THREADS_DEFAULT = (1, 4)
SPEED_FLOOR_DEFAULT = 73_000


# ---------------------------------------------------------------------------
def parse_size(args) -> "ByteStudentConfig":
    from dataclasses import replace

    from microsplit.byte_student import (ByteStudentConfig,
                                         dilations_from_rf)

    dilations = None
    if args.dilations:
        dilations = tuple(int(d) for d in args.dilations.split(","))
    elif args.rf:
        dilations = dilations_from_rf(int(args.rf))
    if args.size:
        if args.dim or args.width or dilations:
            sys.exit("error: --size conflicts with --dim/--width/"
                     "--dilations/--rf")
        cfg = size_config(args.size, args.variant)
    else:
        hash_kw = {}
        if args.variant == "hash":
            hash_kw = dict(
                hash_orders=tuple(int(n) for n in
                                  str(args.hash_orders).split(",")),
                hash_buckets=int(args.hash_buckets),
                hash_dim=int(args.hash_dim))
        cfg = ByteStudentConfig(
            name=args.name or "bytefc",
            dim=args.dim or 16, width=args.width or 48,
            dilations=dilations or (1, 2, 4, 8, 16, 32, 64),
            variant=args.variant, **hash_kw)
    if args.name:
        cfg = replace(cfg, name=args.name)
    return cfg


def size_config(size: str, variant: str = "res"):
    """The three speed-check sizes: the pilot ByteFC, ~2x and ~4x its MACs
    (width 48 -> 68 -> 96 at the pilot's RF 255)."""
    from microsplit.byte_student import ByteStudentConfig, per_byte_macs

    table = {
        "pilot": dict(dim=16, width=48),
        "2x": dict(dim=16, width=68),
        "4x": dict(dim=16, width=96),
    }
    if size not in table:
        sys.exit(f"error: unknown --size {size!r} (pilot, 2x, 4x)")
    base = table[size]
    cfg = ByteStudentConfig(name=f"bytefc_{size}", dim=base["dim"],
                            width=base["width"],
                            dilations=(1, 2, 4, 8, 16, 32, 64),
                            variant=variant)
    pilot = ByteStudentConfig(dilations=(1, 2, 4, 8, 16, 32, 64))
    ratio = per_byte_macs(cfg) / per_byte_macs(pilot)
    print(f"size {size}: dim {cfg.dim} width {cfg.width} "
          f"rf {cfg.receptive_field} variant {cfg.variant} "
          f"per-byte MACs {per_byte_macs(cfg):,} "
          f"({ratio:.2f}x the pilot's 49,200)")
    return cfg


def parse_treebank_overrides(specs):
    """['en=UD_English-EWT', ...] -> {'en': 'UD_English-EWT'}."""
    for s in specs or []:
        if "=" not in s:
            sys.exit(f"error: --dev-treebank expects LANG=UD_Treebank, "
                     f"got {s!r}")
        lang, tb = s.split("=", 1)
        yield lang.strip(), tb.strip()


def load_data_spec(spec: str) -> dict:
    p = Path(spec)
    doc = json.loads(p.read_text(encoding="utf-8")) if p.is_file() \
        else json.loads(spec)
    if not isinstance(doc, dict):
        sys.exit("error: --data must be a JSON object with 'web'/'gold'")
    out = {"web": doc.get("web") or [], "gold": doc.get("gold") or []}
    for e in out["web"]:
        if not e.get("shards"):
            sys.exit(f"error: web entry {e} needs 'shards'")
    return out


# ---------------------------------------------------------------------------
# speed check (task C)
# ---------------------------------------------------------------------------
def _load_common2():
    spec = importlib.util.spec_from_file_location(
        "common2", ROOT / "scripts" / "speed2" / "common2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["common2"] = mod
    spec.loader.exec_module(mod)
    return mod


def speed_check(args, cfg) -> int:
    """Export the untrained model to ONNX and time it through the existing
    student timing path (StudentS3 methods over the 10 frozen clean
    benchmark slices, 1 warm-up + --speed-reps repetitions, median
    chars/s), at every thread count of --speed-threads.  Quick check on a
    busy machine, NOT the paper's protocol (run_timing.py, idle machine,
    is).  Returns the process exit code (nonzero below the floor)."""
    import torch

    from microsplit.byte_student import (OnnxByteStudent, build_model,
                                         per_byte_macs)
    from microsplit.model import MicroSplit
    from microsplit.students import export_bytefc_onnx

    c2 = _load_common2()
    SPEED_OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    model = build_model(cfg, seed=int(args.seed))
    ms = MicroSplit(model, threshold=0.5)
    onnx_path = SPEED_OUT / f"{cfg.name}.onnx"
    export_bytefc_onnx(model, onnx_path)
    slices = [(f"{tb}__clean", c2.read_slice(f"{tb}__clean"))
              for tb in c2.TREEBANKS10]
    n_chars = sum(len(t) for _k, t in slices)
    doc = {
        "note": ("quick speed check on a busy machine (codeserver), not "
                 "the paper's protocol; the paper's numbers come from "
                 "scripts/speed2/run_timing.py on an idle machine"),
        "config": cfg.to_dict(),
        "per_byte_macs": per_byte_macs(cfg),
        "params": int(sum(p.numel() for p in model.parameters())),
        "seed": int(args.seed),
        "onnx": str(onnx_path),
        "onnx_size_mb": onnx_path.stat().st_size / 1e6,
        "chars": n_chars,
        "reps": int(args.speed_reps),
        "slices": [k for k, _t in slices],
        "machine": c2.machine_info(),
        "loadavg_at_start": list(os.getloadavg()),
        "floor_chars_per_s_t1": float(args.speed_floor),
        "threads": {},
    }
    for threads in args.speed_threads:
        os.environ["OMP_NUM_THREADS"] = str(int(threads))
        os.environ["MKL_NUM_THREADS"] = str(int(threads))
        torch.set_num_threads(int(threads))
        doc["loadavg_t" + str(int(threads))] = list(os.getloadavg())
        stu = OnnxByteStudent(ms, onnx_path, threads=int(threads))
        for _ in range(1):                      # warm-up pass
            for _k, text in slices:
                stu.boundary_offsets(text)
        times, per_slice = [], {}
        for _r in range(int(args.speed_reps)):
            t0 = time.perf_counter()
            for k, text in slices:
                stu.boundary_offsets(text)
            times.append(time.perf_counter() - t0)
        med = statistics.median(times)
        per_rep_cps = [n_chars / t for t in times]
        for k, text in slices:
            ts = []
            for _r in range(int(args.speed_reps)):
                t0 = time.perf_counter()
                stu.boundary_offsets(text)
                ts.append(time.perf_counter() - t0)
            per_slice[k] = {
                "chars": len(text),
                "median_s": statistics.median(ts),
                "chars_per_s": len(text) / statistics.median(ts)}
        doc["threads"][str(int(threads))] = {
            "median_s": med, "times_s": times,
            "chars_per_s_median": n_chars / med,
            "chars_per_s_min": n_chars / max(times),
            "chars_per_s_max": n_chars / min(times),
            "per_slice": per_slice,
        }
        print(f"threads {threads}: {n_chars / med:,.0f} chars/s "
              f"(min {n_chars / max(times):,.0f}, max "
              f"{n_chars / min(times):,.0f}) over {n_chars:,} chars, "
              f"{len(times)} reps")
    t1 = doc["threads"].get("1")
    t1_cps = t1["chars_per_s_median"] if t1 else None
    if t1_cps is not None:
        ok = t1_cps >= float(args.speed_floor)
        doc["verdict"] = {
            "threads": 1, "chars_per_s": t1_cps,
            "floor": float(args.speed_floor), "pass": bool(ok),
            "forced": bool(args.speed_force)}
        if not ok:
            msg = (f"{'RECORDED (forced)' if args.speed_force else 'REFUSED'}: "
                   f"{cfg.name} runs at {t1_cps:,.0f} chars/s at 1 thread, "
                   f"below the floor {args.speed_floor:,}")
            print(msg)
    out_json = SPEED_OUT / f"{cfg.name}.json"
    tmp = out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    tmp.replace(out_json)
    print(f"wrote {out_json}")
    if doc.get("verdict") and not doc["verdict"]["pass"] \
            and not args.speed_force:
        return 1
    return 0


def check_recorded_speed(cfg, floor: float, force: bool) -> None:
    """Refuse to train a configuration whose recorded speed check is below
    the floor (unless forced); remind when no check exists yet."""
    p = SPEED_OUT / f"{cfg.name}.json"
    if not p.is_file():
        print(f"note: no recorded speed check for {cfg.name}; consider "
              "running --speed-check first (task C)")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    t1 = (d.get("threads") or {}).get("1") or {}
    cps = t1.get("chars_per_s_median")
    if cps is None:
        return
    if cps < floor and not force:
        sys.exit(
            f"error: recorded speed check for {cfg.name} is {cps:,.0f} "
            f"chars/s at 1 thread, below the floor {floor:,.0f}; refusing "
            "to train this configuration (override with --force)")


# ---------------------------------------------------------------------------
# data / dev packs
# ---------------------------------------------------------------------------
def build_corpus(data_spec: dict, views: dict, piece_chars: int,
                 gold_weight: float, seed: int, decontam_index,
                 web_decontam_indices=None):
    """Today's in-RAM build (--corpus-in-memory): every language's entries
    are kept in one list.  The language split is the library's
    split_data_spec - the SAME split the disk-backed cache path uses.
    D45: decontam_index (single index or list) filters the gold
    sentences; web_decontam_indices additionally drop flagged WEB
    documents (byte_student.build_language_windows)."""
    from microsplit import byte_student as bs

    lang_jobs = bs.split_data_spec(data_spec)
    langs = sorted(lang_jobs)
    entries = []
    manifests = {}
    if not langs:
        sys.exit("error: --data has no languages")
    for lang in langs:
        job = lang_jobs[lang]
        t0 = time.perf_counter()
        lang_entries, manifest = bs.build_language_windows(
            lang, job["web"], job["gold"],
            gold_weight=gold_weight, views=views, piece_chars=piece_chars,
            chars_cap=job["chars"], seed=seed,
            decontam_index=decontam_index,
            web_decontam_indices=web_decontam_indices)
        manifest["build_s"] = round(time.perf_counter() - t0, 1)
        manifests[lang] = manifest
        entries.extend(lang_entries)
        print(f"  {lang}: {len(lang_entries)} windows, "
              f"{manifest['total_bytes']:,} bytes, "
              f"web {manifest['web'].get('docs', 0)} docs / "
              f"{manifest['web'].get('chars', 0):,} chars, gold "
              f"{manifest['gold'].get('sentences', 0)} sentences "
              f"({manifest['build_s']}s)")
    return entries, manifests


def keep_data_fraction(docs, fraction: float):
    """D40 ``--data-fraction`` (fixed by D42, 10 Dec): keep, for every
    (language, source, view) triple, the FIRST ceil(fraction * n) entries
    in their existing order (n = the triple's entry count), for SAMPLING
    only - the corpus cache on disk, its identity and the corpus manifests
    are untouched, and a fraction of 1.0 keeps every entry (bit-identical
    sampling).  Sampling weights are recomputed by ByteDistillCorpus over
    the kept entries (by bytes).  The view is part of the key because the
    cache lists a language's entries grouped by view (all clean pieces
    first): the earlier per-(language, source) prefix kept the clean and
    lowercased views only, which removed the corrupted views instead of
    reducing the data (abl-data25, D42).

    Returns (kept_docs, report); report is per language the kept/total
    entries and bytes."""
    docs = list(docs)
    n_pair = Counter((d.lang, int(d.source), d.view) for d in docs)
    limits = {k: math.ceil(float(fraction) * n)
              for k, n in n_pair.items()}
    seen: Counter = Counter()
    kept = []
    for d in docs:
        key = (d.lang, int(d.source), d.view)
        seen[key] += 1
        if seen[key] <= limits[key]:
            kept.append(d)
    report: dict = {}
    for d in docs:
        r = report.setdefault(
            d.lang, {"kept_entries": 0, "total_entries": 0,
                     "kept_bytes": 0, "total_bytes": 0})
        r["total_entries"] += 1
        r["total_bytes"] += int(d.n_bytes)
    for d in kept:
        r = report[d.lang]
        r["kept_entries"] += 1
        r["kept_bytes"] += int(d.n_bytes)
    return kept, report


def filter_views(docs, kinds):
    """D40 ``--view-filter`` (Vibe q36b): keep, for SAMPLING only, the
    entries whose view is in KINDS (None = no filter, every entry kept);
    the corpus cache on disk, its identity and the corpus manifests are
    untouched (``--views`` still describes how the cache was built), and
    sampling weights are recomputed by ByteDistillCorpus over the kept
    entries (by bytes), exactly as for ``--data-fraction`` - which is
    applied AFTER this filter (view filter first, then data fraction).

    Returns (kept_docs, report); report is per language, per view kind
    present in the language, the kept/total entries and bytes."""
    wanted = frozenset(kinds) if kinds is not None else None
    kept = [d for d in docs if wanted is None or d.view in wanted]
    report: dict = {}
    for d in docs:
        r = report.setdefault(d.lang, {}).setdefault(
            d.view, {"kept_entries": 0, "total_entries": 0,
                     "kept_bytes": 0, "total_bytes": 0})
        r["total_entries"] += 1
        r["total_bytes"] += int(d.n_bytes)
    for d in kept:
        r = report[d.lang][d.view]
        r["kept_entries"] += 1
        r["kept_bytes"] += int(d.n_bytes)
    return kept, report


def print_view_filter_report(report: dict, kinds) -> None:
    """Print, per language, the kept/total entries and bytes per view
    (the report of :func:`filter_views`), and a WARNING naming every
    language the filter leaves with no entries (it is dropped from
    sampling; gold-only languages may hold only some view kinds)."""
    label = ",".join(kinds) if kinds else "none (all views)"
    for lang in sorted(report):
        per = report[lang]
        kept_e = sum(r["kept_entries"] for r in per.values())
        total_e = sum(r["total_entries"] for r in per.values())
        kept_b = sum(r["kept_bytes"] for r in per.values())
        total_b = sum(r["total_bytes"] for r in per.values())
        print(f"  view filter {label}: {lang} entries {kept_e}/{total_e}, "
              f"bytes {kept_b:,}/{total_b:,}"
              + "".join(f"; {view} {r['kept_entries']}/"
                        f"{r['total_entries']} entries "
                        f"{r['kept_bytes']:,}/{r['total_bytes']:,} bytes"
                        for view, r in sorted(per.items())))
        if not kept_e:
            print(f"WARNING: view filter {label} leaves {lang} with no "
                  f"training entries (views present: "
                  f"{', '.join(sorted(per))}); dropping {lang} from "
                  f"sampling")


def build_dev_packs(dev_langs, ud_root: Path, dev_views, filter_mode: str,
                    treebanks: dict | None = None):
    from microsplit import byte_student as bs

    treebanks = treebanks or {}
    if filter_mode == "require":
        filter_fn = bs.load_selection_filter(strict=True)
    else:
        # ablation only, logged: keep every sentence, mark the report
        filter_fn = lambda sents, lang: (sents, {"filter": "disabled"}) \
            # noqa: E731
        print("WARNING: --dev-filter off is an ablation; the D14 selection "
              "filter is NOT applied to the dev sentences")
    packs = {}
    provenance = {}
    for lang in dev_langs:
        t0 = time.perf_counter()
        got = bs.load_dev_pack(lang, ud_root, views=dev_views,
                               filter_fn=filter_fn,
                               treebank=treebanks.get(lang))
        if got is None:
            print(f"  dev {lang}: no usable dev split under {ud_root}; "
                  "skipped")
            continue
        pack, prov = got
        packs[lang] = pack
        provenance[lang] = prov
        rep = prov["filter"]
        dropped = (prov["sentences_read"] - prov["sentences_kept"]) \
            if isinstance(rep, dict) else "n/a"
        print(f"  dev {lang}: {prov['sentences_read']} sentences read, "
              f"{prov['sentences_kept']} kept (filter dropped {dropped}), "
              f"{prov['chars']:,} chars, views {prov['views']} "
              f"({time.perf_counter() - t0:.1f}s)")
    return packs, provenance


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def run_training(args, cfg, out: Path) -> int:
    import torch
    import numpy as np

    from microsplit import byte_student as bs
    from microsplit.byte_student import (ByteDistillCorpus, build_model,
                                         evaluate_dev, soft_bce)
    from microsplit.model import MicroSplit, min_chunk, safe_margin
    from microsplit.student_data import parse_view_weights
    from microsplit.student_train import make_lr_lambda

    # the Moses view kinds' backend (Q26b): recorded in config.json and
    # run_spec; microsplit.views.MOSES_BACKEND is what make_views
    # dispatches on (the module default stays "perl"; the lead decides)
    import microsplit.views as views_module
    views_module.MOSES_BACKEND = args.moses_backend
    print(f"moses backend: {views_module.MOSES_BACKEND}")

    threads = int(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            sys.exit("error: --device cuda but torch.cuda.is_available() "
                     "is False")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    seed = int(args.seed)
    # ---- q36b --train-seed: replaces --seed for everything EXCEPT the
    # corpus - model init, torch/np RNG and the window-sampling RNG.  The
    # corpus build, the view draw and the corpus cache identity keep
    # --seed, so a run with --seed 0 --train-seed 1 reuses the seed-0
    # cache (seed replicates of the Phase-1 students share the one cache
    # that holds the right teacher targets).  Default None = --seed.
    train_seed = int(args.train_seed) if args.train_seed is not None else seed
    if args.train_seed is not None:
        print(f"train seed {train_seed} (model init, torch/np RNG, window "
              f"sampling); the corpus keeps seed {seed}")
    views = parse_view_weights(args.views)

    # ---- data (pure functions of the seed; the disk-backed cache is
    # reused on resume and by later runs with the same data and seed;
    # --corpus-in-memory keeps today's build-everything-in-RAM path)
    print(f"building training corpus (seed {seed}) ...")
    data_spec = load_data_spec(args.data)
    if not data_spec["web"] and not data_spec["gold"]:
        sys.exit("error: --data has no languages")
    decontam_index = None
    web_decontam_indices = None
    if args.decontam_index or args.web_decontam_index:
        # D45: --decontam-index = the index(es) the gold sentences are
        # filtered with (the MAIN index, data/corpus/decontam, is the one
        # the web corpus was filtered against at SAMPLING time, so it is
        # NOT re-applied to web documents).  --web-decontam-index = the
        # index(es) the web corpus was NOT sampled with (the dev index,
        # data/corpus/decontam_dev): applied to every WEB DOCUMENT (a
        # flagged document is skipped; the char budget fills from the
        # following documents) AND, like --decontam-index, to the gold
        # sentences.  Every index is recorded in the per-language
        # manifests and is part of the corpus cache identity and the
        # resume identity.
        from microsplit.student_data import load_decontam_index

        # decontam_index carries ONLY the --decontam-index entries: the
        # library (build_language_windows, corpus_cache_identity) adds
        # the web indices to the GOLD set itself, so no index is applied
        # twice.  Do not pass one directory to both flags - the web one
        # already filters gold.
        gold_only = [load_decontam_index(Path(p))
                     for p in (args.decontam_index or [])]
        web_decontam_indices = [load_decontam_index(Path(p))
                               for p in (args.web_decontam_index or [])]
        decontam_index = gold_only[0] if len(gold_only) == 1 \
            else (gold_only or None)
        web_decontam_indices = web_decontam_indices or None
    data_sha256 = bs.data_spec_sha256(args.data)
    window = (int(args.window) if args.window
              else max(2048, min_chunk(safe_margin(cfg.receptive_field))))
    if args.corpus_in_memory:
        docs, manifests = build_corpus(data_spec, views,
                                       int(args.piece_chars),
                                       float(args.gold_weight), seed,
                                       decontam_index,
                                       web_decontam_indices)
    else:
        cache_dir = Path(args.corpus_cache) if args.corpus_cache \
            else out / "corpus_cache"
        print(f"corpus cache: {cache_dir} (memmap views; "
              "--corpus-in-memory builds in RAM instead)")
        try:
            docs, cache_manifest = bs.build_or_load_byte_corpus_cache(
                cache_dir, data_spec=data_spec, views=views,
                piece_chars=int(args.piece_chars),
                gold_weight=float(args.gold_weight), seed=seed,
                decontam_index=decontam_index,
                web_decontam_indices=web_decontam_indices,
                moses_backend=str(args.moses_backend),
                data_sha256=data_sha256, log=print)
        except bs.ByteCorpusCacheMismatch as e:
            sys.exit(str(e))
        manifests = {rec["lang"]: rec["manifest"]
                     for rec in cache_manifest["langs"]}

    # ---- D40 ablations: --view-filter keeps, for SAMPLING only, the
    # entries of the given view kinds (the cache on disk and its identity
    # are untouched; --views still describes how the cache was built),
    # then --data-fraction keeps the first ceil(F*n) entries per
    # (language, source, view) of the VIEW-FILTERED list (view filter
    # first, then data fraction); --target-mode thresholds the teacher
    # targets at sampling time (inside ByteDistillCorpus).  All default
    # to today's behaviour (all entries, soft targets).
    docs, view_filter_report = filter_views(docs, args.view_filter)
    print_view_filter_report(view_filter_report, args.view_filter)
    if args.view_filter and not docs:
        sys.exit(f"error: --view-filter "
                 f"{','.join(args.view_filter)} leaves the corpus with "
                 f"no training entries")
    docs, data_fraction_report = keep_data_fraction(
        docs, float(args.data_fraction))
    for lang in sorted(data_fraction_report):
        r = data_fraction_report[lang]
        print(f"  data fraction {float(args.data_fraction):g}: {lang} "
              f"entries {r['kept_entries']}/{r['total_entries']}, "
              f"bytes {r['kept_bytes']:,}/{r['total_bytes']:,}")
    corpus = ByteDistillCorpus(docs, cfg.receptive_field,
                               window=window,
                               edge_frac=float(args.edge_frac),
                               target_mode=str(args.target_mode),
                               hard_threshold=float(args.hard_threshold))
    (out / "corpus_manifest.json").write_text(
        json.dumps({"langs": manifests,
                    "total_bytes": corpus.total_bytes}, indent=1),
        encoding="utf-8")
    rf = cfg.receptive_field
    safe = safe_margin(rf)
    print(f"corpus: {len(corpus.entries)} entries, "
          f"{corpus.total_bytes:,} bytes; "
          f"rf {rf} safe {safe} window {corpus.window} "
          f"(>= 8*safe {min_chunk(safe)})")

    # ---- dev packs (selection sets, D14-filtered)
    dev_langs = args.dev_langs or sorted({e["lang"] for e in data_spec["web"]}
                                          | {e["lang"] for e in
                                             data_spec["gold"]})
    print(f"dev languages: {dev_langs} (filter {args.dev_filter})")
    treebanks = dict(parse_treebank_overrides(args.dev_treebank))
    packs, provenance = build_dev_packs(dev_langs, Path(args.ud_root),
                                        args.dev_views, args.dev_filter,
                                        treebanks)
    if not packs:
        sys.exit("error: no usable dev packs; training without a selection "
                 "set is refused (the criterion picks best.pt)")
    (out / "dev_packs.json").write_text(json.dumps(provenance, indent=1),
                                        encoding="utf-8")
    criterion_views = [v.strip() for v in args.dev_criterion.split(",")
                       if v.strip()]

    # ---- model / optimizer / schedule
    model = build_model(cfg, seed=train_seed).to(device)
    ms = MicroSplit(model, threshold=float(cfg.threshold))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params:,} params, {bs.per_byte_macs(cfg):,} "
          f"per-byte MACs, variant {cfg.variant}")

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr),
                            weight_decay=float(args.weight_decay))
    total_steps = int(args.steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, make_lr_lambda(int(args.warmup), total_steps, "cosine"))
    params = list(model.parameters())

    train_log = out / "train_log.jsonl"
    dev_log = out / "dev_log.jsonl"

    def append_log(path: Path, rec: dict) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---- checkpoint state (resume: model/opt/sched/RNG + step cursor)
    rng = np.random.default_rng(train_seed)

    # what a resumed run must share with the run that wrote last.pt (R3
    # issue 2): a reused run name with other hyperparameters or other data
    # refuses instead of silently continuing the old run.  data_sha256 is
    # the sha256 of --data as given (file bytes or inline string) - the
    # SAME value the corpus cache identity uses.  The decontamination
    # index set (D45: --decontam-index plus --web-decontam-index) is part
    # of it: a resume with a changed index set is refused, like other knob
    # changes.  A single index is recorded as the bare path string (the
    # pre-D45 record), several as a list, so an existing single-index run
    # resumes unchanged.
    def _index_paths_arg(paths):
        if not paths:
            return None
        strs = [str(p) for p in paths]
        return strs[0] if len(strs) == 1 else strs

    run_spec = {
        "cfg": cfg.to_dict(),
        "lr": float(args.lr), "steps": int(args.steps),
        "warmup": int(args.warmup), "batch": int(args.batch),
        "window": (int(args.window) if args.window else None),
        "seed": seed, "weight_decay": float(args.weight_decay),
        "views": str(args.views), "gold_weight": float(args.gold_weight),
        "piece_chars": int(args.piece_chars),
        "moses_backend": str(args.moses_backend),
        "data_sha256": data_sha256,
        "decontam_index": _index_paths_arg(args.decontam_index),
        "web_decontam_index": _index_paths_arg(args.web_decontam_index),
        "target_mode": str(args.target_mode),
        "hard_threshold": float(args.hard_threshold),
        "data_fraction": float(args.data_fraction),
        "view_filter": args.view_filter,
        "train_seed": train_seed,
    }

    def save_last(step: int) -> None:
        doc = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "step": int(step),
            "torch_rng": torch.get_rng_state(),
            "samp_rng": rng.bit_generator.state,
            "cfg": cfg.to_dict(),
            "run_spec": run_spec,
        }
        if device.type == "cuda":
            doc["cuda_rng"] = torch.cuda.get_rng_state(device)
        tmp = out / "last.pt.tmp"
        torch.save(doc, tmp)
        tmp.replace(out / "last.pt")

    best = {"criterion": -1.0, "step": -1, "threshold": None}
    if (out / "best.json").is_file():
        try:
            best = json.loads((out / "best.json").read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    snapshot_steps = {int(x) for x in (args.snapshot_steps or [])}
    last_res: dict = {}

    def save_snapshot(step: int) -> None:
        """D45 lead 3: the model at a fixed step (step_<n>.pt, the same
        checkpoint format as best.pt, threshold of the dev evaluation at
        that step), so a long run can be scored at several lengths."""
        if step not in snapshot_steps:
            return
        bs.save_checkpoint(
            model, cfg, out / f"step_{step}.pt",
            threshold=last_res.get("threshold", 0.5),
            state_dict={k: v.detach().clone() for k, v in
                        model.state_dict().items()},
            criterion=float(last_res.get("criterion", float("nan"))),
            step=int(step), dev_views_summary=last_res.get("views_summary"))
        print(f"  saved step_{step}.pt")

    def run_eval(step: int) -> dict:
        nonlocal best, last_res
        was_training = model.training
        res = evaluate_dev(ms, packs, criterion_views)
        last_res = res
        model.train(was_training)
        append_log(dev_log, {"step": int(step), **res})
        print(f"dev @ step {step}: criterion {res['criterion']:.5f} "
              f"threshold {res['threshold']} "
              f"(best {best['criterion']:.5f} @ {best['step']})")
        if res["criterion"] > best["criterion"]:
            best = {"criterion": float(res["criterion"]),
                    "threshold": res["threshold"], "step": int(step)}
            bs.save_checkpoint(
                model, cfg, out / "best.pt", threshold=res["threshold"],
                state_dict={k: v.detach().clone() for k, v in
                            model.state_dict().items()},
                criterion=float(res["criterion"]), step=int(step),
                dev_views_summary=res["views_summary"])
            (out / "best.json").write_text(json.dumps(best, indent=1),
                                           encoding="utf-8")
            print(f"  saved best.pt (criterion {best['criterion']:.5f})")
        return res

    torch.manual_seed(train_seed)
    np.random.seed(train_seed % (2 ** 32))
    model.train()
    start = 0
    if args.resume and (out / "last.pt").is_file():
        st = torch.load(out / "last.pt", map_location="cpu",
                        weights_only=False)
        old_spec = st.get("run_spec") or {"cfg": st.get("cfg")}
        diff = sorted(k for k in old_spec
                      if old_spec.get(k) != run_spec.get(k))
        if diff:
            sys.exit(f"REFUSING to resume {out / 'last.pt'}: it was written "
                     f"with different {', '.join(diff)} "
                     + "; ".join(f"{k}: {old_spec.get(k)!r} -> "
                                 f"{run_spec.get(k)!r}" for k in diff[:4])
                     + " (use a new run name, or delete last.pt on purpose)")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        torch.set_rng_state(st["torch_rng"])
        if st.get("samp_rng") is not None:
            rng.bit_generator.state = st["samp_rng"]
        if device.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"], device)
        start = int(st["step"])
        print(f"resumed from step {start}")
    # --stop-after ends the run early WITHOUT changing the schedule: the
    # lr curve always belongs to --steps, so a leg stopped at N and later
    # resumed to --steps continues the uninterrupted stream exactly
    # (resume-equals-uninterrupted is tested); use the SAME --steps for
    # every leg of a run.
    stop_after = int(args.stop_after or total_steps)

    if start == 0 and not dev_log.exists():
        run_eval(0)

    batch = int(args.batch)
    n_sup = 0
    loss = None
    t0 = time.perf_counter()
    step = start
    done = start
    for step in range(start, total_steps):
        if step >= stop_after:
            break
        xs, rows, pos, vals = corpus.batch(rng, batch)
        opt.zero_grad(set_to_none=True)
        if len(vals):
            logits = model(torch.from_numpy(xs).to(device))
            sel = logits[torch.from_numpy(rows).to(device),
                         torch.from_numpy(pos).to(device)]
            loss = soft_bce(sel, vals)
            loss.backward()
            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(params, float(args.clip))
            opt.step()
            n_sup += int(len(vals))
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        if (step + 1) % max(1, args.log_every) == 0 or step == total_steps - 1:
            append_log(train_log, {
                "step": step + 1,
                "loss": (float(loss) if loss is not None else None),
                "lr": float(sched.get_last_lr()[0]),
                "supervised": int(len(vals)),
                "supervised_per_s": n_sup / dt if dt > 0 else 0.0,
                "elapsed_s": dt})
            print(f"step {step + 1}/{total_steps} "
                  f"loss {float(loss) if loss is not None else 0:.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} ({dt:.0f}s)")
        if args.eval_every > 0 and (step + 1) % args.eval_every == 0 \
                and step != total_steps - 1:
            run_eval(step + 1)
        if step != total_steps - 1:
            save_snapshot(step + 1)
        if args.save_every > 0 and (step + 1) % args.save_every == 0:
            save_last(step + 1)
        done = step + 1
    save_last(done)
    run_eval(done)
    save_snapshot(done)
    summary = {
        "steps": total_steps, "steps_run": done, "stop_after": stop_after,
        "batch": batch, "seed": seed, "device": str(device),
        "threads": threads, "window": corpus.window, "best": best,
        "criterion_views": criterion_views,
        "target_mode": str(args.target_mode),
        "hard_threshold": float(args.hard_threshold),
        "data_fraction": float(args.data_fraction),
        "data_fraction_by_lang": data_fraction_report,
        "view_filter": args.view_filter,
        "view_filter_by_lang": view_filter_report,
        "train_seed": train_seed,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=1),
                                            encoding="utf-8")
    print(f"done: best criterion {best['criterion']:.5f} at step "
          f"{best['step']} (threshold {best['threshold']}); "
          f"artifacts in {out}")
    return 0


# ---------------------------------------------------------------------------
def _fraction_in_open0_closed1(s: str) -> float:
    """argparse type for --data-fraction: float in (0, 1]."""
    try:
        f = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float: {s!r}")
    if not 0.0 < f <= 1.0:
        raise argparse.ArgumentTypeError(
            f"must be in (0, 1], got {s!r}")
    return f


def _view_filter_kinds(s: str):
    """argparse type for --view-filter: comma-separated view kinds
    (microsplit.views.VIEW_KINDS, the entries table's view field); an
    unknown kind is an error, an empty value means no filter.  Returns a
    tuple of kinds (duplicates dropped, order kept) or None."""
    from microsplit.views import VIEW_KINDS

    kinds: list[str] = []
    for part in s.split(","):
        k = part.strip()
        if not k:
            continue
        if k not in VIEW_KINDS:
            raise argparse.ArgumentTypeError(
                f"unknown view kind {k!r}; expected one of "
                + ", ".join(repr(v) for v in VIEW_KINDS))
        if k not in kinds:
            kinds.append(k)
    return tuple(kinds) if kinds else None


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", choices=["pilot", "2x", "4x"],
                    help="preset: the pilot ByteFC, ~2x, ~4x its MACs")
    ap.add_argument("--name", help="run/checkpoint name")
    ap.add_argument("--dim", type=int)
    ap.add_argument("--width", type=int)
    ap.add_argument("--dilations", help="comma-separated, e.g. 1,2,4,...,64")
    ap.add_argument("--rf", type=int,
                    help="receptive field 2^k-1 (255 -> 1..64 doubling)")
    ap.add_argument("--variant", choices=["res", "gate", "hash"],
                    default="res",
                    help="res = the pilot ByteFC (default); gate = the "
                    "two-sided gated residual variant; hash = res plus "
                    "hashed byte n-gram embeddings (D34; --hash-*)")
    ap.add_argument("--hash-orders", default="3,4,6,8",
                    help="variant hash: byte n-gram orders, comma-separated")
    ap.add_argument("--hash-buckets", type=int, default=1 << 20,
                    help="variant hash: rows of the shared n-gram table")
    ap.add_argument("--hash-dim", type=int, default=16,
                    help="variant hash: width of the n-gram embeddings")
    ap.add_argument("--moses-backend", choices=["perl", "sacre"],
                    default="perl",
                    help="backend of the Moses view kinds (moses_lower / "
                         "moses_nopunct): perl = the mosesne build "
                         "(mosestokenizer Perl wrapper; default, D16), "
                         "sacre = the sacrene build (sacremoses 0.1.0, no "
                         "escaping; Q26b); recorded in config.json and "
                         "run_spec; the module default in microsplit.views "
                         "stays 'perl'")
    ap.add_argument("--data", help="JSON file or string: "
                    '{"web": [{"lang", "shards": [{"targets_dir", '
                    '"text_shard"}], "chars"}], "gold": [{"lang", '
                    '"files": [conllu]}]}')
    ap.add_argument("--views", default=DEFAULT_VIEWS,
                    help="view mix, 'kind:weight' comma-separated (weights "
                         "normalized); the Moses kinds follow --moses-backend")
    ap.add_argument("--target-mode", choices=["soft", "hard"],
                    default="soft",
                    help="D40 ablation: 'soft' (default) trains on the "
                         "teacher's per-byte probabilities (tbytes/255); "
                         "'hard' replaces every WEB (teacher) target at "
                         "SAMPLING time by 1.0 if its probability >= "
                         "--hard-threshold, else 0.0 - gold targets are "
                         "0/1 already and stay unchanged; the corpus "
                         "cache is not touched")
    ap.add_argument("--hard-threshold", type=float, default=0.25,
                    help="threshold of --target-mode hard (default 0.25, "
                         "the -sm library threshold)")
    ap.add_argument("--data-fraction", type=_fraction_in_open0_closed1,
                    default=1.0,
                    help="D40 ablation: keep, per (language, source) pair, "
                         "the first ceil(F*n) entries in their existing "
                         "order for SAMPLING only (default 1.0 = all; the "
                         "corpus cache on disk and its identity are "
                         "untouched; weights recomputed over the kept "
                         "entries)")
    ap.add_argument("--view-filter", type=_view_filter_kinds, default=None,
                    metavar="KIND[,KIND...]",
                    help="D40 ablation: restrict SAMPLING to the entries "
                         "whose view kind is listed (comma-separated; "
                         "microsplit.views.VIEW_KINDS; default: no filter "
                         "= all views); applied BEFORE --data-fraction, "
                         "which then cuts the view-filtered entries; the "
                         "corpus cache on disk and its identity are "
                         "untouched (--views still describes how the "
                         "cache was built); weights recomputed over the "
                         "kept entries; a language left with no entries "
                         "is named in a WARNING and dropped from sampling")
    ap.add_argument("--train-seed", type=int, default=None,
                    help="D40 seed replicates: replaces --seed for model "
                         "initialization, torch/np RNG and window "
                         "sampling; the corpus build, the view draw and "
                         "the corpus cache identity keep --seed (default: "
                         "None = use --seed, bit-identical to today)")
    ap.add_argument("--piece-chars", type=int, default=3000)
    ap.add_argument("--gold-weight", type=float, default=0.1,
                    help="target gold:web char ratio per language")
    ap.add_argument("--decontam-index", type=Path, nargs="+", default=None,
                    metavar="INDEX",
                    help="decontamination index(es) for GOLD sentences "
                    "(student_data.load_decontam_index); every listed index "
                    "is applied to the gold UD sentences. The MAIN index "
                    "(data/corpus/decontam) is the one the web corpus was "
                    "filtered against at SAMPLING time, so it is NOT "
                    "re-applied to web documents. Part of the corpus cache "
                    "identity and the resume identity")
    ap.add_argument("--web-decontam-index", type=Path, nargs="+",
                    default=None, metavar="INDEX",
                    help="D45: index(es) the web corpus was NOT sampled "
                    "with (the dev index, data/corpus/decontam_dev, built "
                    "over data/sateval/devsets2): applied to every WEB "
                    "DOCUMENT in build_language_windows BEFORE it is cut "
                    "into pieces (the same DecontamIndex.measure check the "
                    "sampler uses; a flagged document is skipped and the "
                    "language's char budget is filled by the following "
                    "documents) AND, like --decontam-index, to the gold "
                    "sentences - so a directory given here must NOT also "
                    "be given to --decontam-index (it would be applied "
                    "twice). Per-language drop counts (documents, chars, "
                    "gold sentences) go to the per-language manifests and "
                    "the cache manifest; the index set is part of the "
                    "corpus cache identity and the resume identity")
    ap.add_argument("--corpus-cache", type=Path, default=None,
                    help="directory of the disk-backed training corpus "
                    "cache (default: <run dir>/corpus_cache); holds the "
                    "manifest that gates reuse (same data + seed = reuse, "
                    "different = refused)")
    ap.add_argument("--corpus-in-memory", action="store_true",
                    help="build the corpus in RAM (today's pre-Q29 path; "
                    "for comparison, measurements and tests)")
    ap.add_argument("--window", type=int, default=None,
                    help="training window bytes (default max(2048, 8*safe))")
    ap.add_argument("--edge-frac", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=2000,
                    help="TOTAL schedule steps (the cosine belongs to this; "
                    "keep it constant across the legs of one run)")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="end this leg after N optimizer steps without "
                    "changing the --steps schedule (resume later)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--snapshot-steps", type=int, nargs="*", default=None,
                    help="D45: also save the model at these steps as "
                         "step_<n>.pt (best.pt format); put them on the "
                         "--eval-every grid so each carries that step's "
                         "dev threshold")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--resume", dest="resume", action="store_true",
                    default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--dev-langs", nargs="+", default=None,
                    help="default: the data spec's languages")
    ap.add_argument("--ud-root", type=Path, default=UD_ROOT_DEFAULT)
    ap.add_argument("--dev-treebank", nargs="+", default=None,
                    metavar="LANG=UD_Treebank",
                    help="override the benchmark's treebank for a dev "
                    "language (ud_treebank_for_lang is the default)")
    ap.add_argument("--dev-views", nargs="+",
                    default=["clean", "nopunct_lower", "moses_lower"])
    ap.add_argument("--dev-criterion", default="clean",
                    help="comma-separated views averaged into the "
                    "criterion (default: clean = macro clean dev F1)")
    ap.add_argument("--dev-filter", choices=["require", "off"],
                    default="require",
                    help="D14 selection filter (microsplit.devsets); "
                    "'off' is an ablation and is logged")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "student" / "byte_runs")
    ap.add_argument("--force", action="store_true",
                    help="train even when the recorded speed check is "
                    "below the floor")
    # ---- speed check (task C)
    ap.add_argument("--speed-check", action="store_true",
                    help="export the untrained model to ONNX and time it "
                    "through the existing student timing path; no training")
    ap.add_argument("--speed-threads", nargs="+", type=int,
                    default=list(SPEED_THREADS_DEFAULT))
    ap.add_argument("--speed-reps", type=int, default=3)
    ap.add_argument("--speed-floor", type=float,
                    default=SPEED_FLOOR_DEFAULT,
                    help="chars/s floor at 1 thread (default 73,000 = the "
                    "10x bar over int8 sat-3l-sm)")
    ap.add_argument("--speed-force", action="store_true",
                    help="record a below-floor speed check anyway")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = parse_size(args)
    if not args.name and cfg.name == "bytefc":
        sys.exit("error: --name is required without --size")
    if args.speed_check:
        return speed_check(args, cfg)

    if not args.data:
        sys.exit("error: --data is required for training (teacher target "
                 "shards + gold UD paths; see --help)")
    check_recorded_speed(cfg, float(args.speed_floor), args.force)
    out = Path(args.out) / args.name
    if out.exists() and not args.resume:
        sys.exit(f"error: run dir {out} exists (use --resume or a new name)")
    out.mkdir(parents=True, exist_ok=True)
    if args.corpus_cache is None and not args.corpus_in_memory:
        args.corpus_cache = out / "corpus_cache"   # recorded in config.json
    resolved = {k: v for k, v in vars(args).items()}
    resolved["size_cfg"] = cfg.to_dict()
    resolved["cwd"] = str(Path.cwd())
    if not (out / "config.json").is_file():
        (out / "config.json").write_text(json.dumps(resolved, indent=1,
                                                   default=str),
                                        encoding="utf-8")
    return run_training(args, cfg, out)


if __name__ == "__main__":
    sys.exit(main())

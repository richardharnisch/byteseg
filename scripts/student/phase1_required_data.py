#!/usr/bin/env python
"""Every input the Phase-1 driver needs on the desktop (Q24 deliverable D),
with paths RELATIVE TO THE CLONE and sizes, and --check to verify their
presence, so the lead can push exactly what is missing.

Inputs listed:
  - the Phase-1 prefix view (p1_view.json) and the corpus directory it
    points at (the label phase reads the shards through it);
  - per Phase-1 language: the benchmark treebank's UD v2.13 train conllu
    (gold supervision; Thai-PUD has none - the language trains web-only)
    and dev conllu (the trainer's dev packs; Thai-PUD has none - its dev
    evaluation uses the opus100 dev cells only).  A language with NO
    treebank at all (D26: about 27 benchmark languages, e.g. am/eo/zu)
    is reported as "no UD treebank (web-only)" and never fails --check;
  - the devsets tree cells the dev phase reads (ud/opus100/ersatz, clean +
    the corrupted builds; data/sateval/devsets, built by run Q25);
  - the D14 selection filter's benchmark input: every *.jsonl under
    data/sateval/evalsets/<lang> (+ code-switching dirs holding the
    language) - read ONLY through microsplit.devsets (the hash-level
    filter), never directly;
  - the teacher HF snapshots (sat-3l-sm / sat-12l-sm) in the local HF
    cache, resolved the way microsplit.fastinfer resolves them;
  - the byte-student checkpoints' environment (torch python) is NOT listed:
    the driver finds it (PHASE1_PY / <clone>/.venv).

--check prints present/missing per item and exits non-zero when anything
the driver strictly needs is missing (warning-only items never fail the
check; the summary names them).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from microsplit.student_train import ud_treebank_for_lang  # noqa: E402

P1_LANGS = ("en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta"
            ).split()
DEV_DATASETS = ("ud", "opus100", "ersatz")
DEV_VARIANTS = ("clean", "mosesne", "moses", "sacrene")


def rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def dir_size(path: Path) -> tuple[int, int]:
    total = 0
    n = 0
    for f in Path(path).rglob("*"):
        if f.is_file():
            total += f.stat().st_size
            n += 1
    return total, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", default=P1_LANGS)
    ap.add_argument("--p1-view", type=Path,
                    default=ROOT / "data" / "corpus" / "p1_view"
                    / "p1_view.json")
    ap.add_argument("--ud-root", type=Path,
                    default=ROOT / "data" / "sateval" / "external" / "ud"
                    / "v2.13")
    ap.add_argument("--devsets-root", type=Path,
                    default=ROOT / "data" / "sateval" / "devsets")
    ap.add_argument("--evalsets-root", type=Path,
                    default=ROOT / "data" / "sateval" / "evalsets")
    ap.add_argument("--teachers", nargs="+", default=["sat-3l-sm"])
    ap.add_argument("--check", action="store_true",
                    help="verify presence (default: only list)")
    ap.add_argument("--json", type=Path, default=None,
                    help="write the report as JSON to this path")
    args = ap.parse_args(argv)

    items = []   # {kind, path, bytes, files, present, required, note}

    def add(kind: str, path: Path, *, required: bool = True,
            note: str = "", size_from: Path | None = None) -> dict:
        p = Path(size_from or path)
        present = p.is_file() if kind.endswith("file") else p.is_dir()
        nbytes = p.stat().st_size if (present and p.is_file()) else None
        if present and p.is_dir():
            nbytes, nfiles = dir_size(p)
        else:
            nfiles = 1 if present else 0
        item = {"kind": kind, "path": rel(path), "present": bool(present),
                "required": required, "note": note,
                "bytes": nbytes, "files": nfiles}
        items.append(item)
        return item

    # ---- prefix view + corpus -------------------------------------------
    view = args.p1_view
    view_item = add("file", view, note="the Phase-1 prefix view "
                    "(build_p1_corpus.sh --p1-view DIR writes it)")
    if view.is_file():
        try:
            doc = json.loads(view.read_text(encoding="utf-8"))
            corpus_dir = Path(doc.get("corpus_dir", ""))
            add("dir", corpus_dir, note="the corpus the view points at")
            for lang in args.langs:
                entry = doc.get("languages", {}).get(lang)
                if entry and entry.get("shards"):
                    for s in entry["shards"]:
                        add("file", corpus_dir / s["file"], required=False,
                            note=f"{lang} prefix-view shard")
        except (json.JSONDecodeError, OSError) as e:
            view_item["note"] += f" (unreadable: {e})"
            view_item["present"] = False

    # ---- UD conllu per language ------------------------------------------
    # D26: about 27 benchmark languages have NO UD treebank at all
    # (language_info.csv 'ud' empty).  They are web-only (no gold
    # supervision, no trainer dev pack) and never fail the check; the
    # report names them so the lead can see why they train on web only.
    seen_langs = set()
    for lang in args.langs:
        try:
            tb = ud_treebank_for_lang(lang)
        except KeyError:
            add("dir", args.ud_root / f"?? ({lang})", required=False,
                note=f"{lang}: no UD treebank (web-only; D26: trains on "
                     "web targets only, no gold supervision, no dev pack)")
            continue
        seen_langs.add(lang)
        # Czech PDT: split train files (cs_pdt-ud-train-ca.conllu, ...)
        train = sorted((args.ud_root / tb).glob("*-ud-train*.conllu"))
        dev = sorted((args.ud_root / tb).glob("*-ud-dev.conllu"))
        if train:
            for t in train:
                add("file", t, note=f"{lang} gold train "
                    f"({tb})")
        else:
            add("file", args.ud_root / tb / "*-ud-train*.conllu",
                required=False,
                note=f"{lang}: NO train conllu in {tb} "
                     "(web-only supervision; not an error)")
        if dev:
            for d in dev:
                add("file", d, note=f"{lang} trainer dev pack ({tb})")
        else:
            add("file", args.ud_root / tb / "*-ud-dev.conllu",
                required=False,
                note=f"{lang}: NO dev conllu in {tb} (dev pack skipped; "
                     "dev evaluation uses the devsets cells)")

    # ---- devsets cells -----------------------------------------------------
    # cells the Q25 build records as missing by design (no validation split,
    # no dev conllu, no Ersatz dev file) are never required: they cannot
    # exist, and the dev phase scores the language on its other cells
    dev_missing = {}
    manifest = args.devsets_root / "MANIFEST.json"
    if manifest.exists():
        for ds_name, entries in json.loads(manifest.read_text())\
                .get("dev_missing", {}).items():
            for e in entries:
                dev_missing[(ds_name, e["lang"])] = e.get("reason", "")
    for lang in args.langs:
        has_dev = bool(sorted((args.ud_root / ud_treebank_for_lang(lang))
                              .glob("*-ud-dev.conllu"))) \
            if lang in seen_langs else False
        for ds in DEV_DATASETS:
            for var in DEV_VARIANTS:
                suffix = "" if var == "clean" else f"-corrupted-asr-{var}"
                name = f"{ds}{suffix}.jsonl"
                p = args.devsets_root / lang / name
                # the driver reads clean + --corrupt-variant (mosesne by
                # default) of every dataset; the moses and sacrene builds
                # and ersatz are extra (measured by the candidate-recall
                # step / optional; sacrene exists wherever mosesne does,
                # Q26b)
                required = (var in ("clean", "mosesne") and ds != "ersatz")
                if ds == "ud" and not has_dev:
                    required = False   # no UD dev conllu -> no ud cells exist
                note = f"{lang} dev cell {ds}/{var}"
                if ds == "ud" and not has_dev:
                    note += " (no UD dev conllu for the language)"
                if (ds, lang) in dev_missing:
                    required = False
                    note += f" (missing by design: {dev_missing[(ds, lang)]})"
                add("file", p, required=required, note=note)

    # ---- D14 filter inputs (evalsets, read only through microsplit.devsets)
    for lang in args.langs:
        d = args.evalsets_root / lang
        add("dir", d, required=True,
            note=f"{lang} benchmark files for the D14 selection filter "
                 "(microsplit.devsets, the hash-level filter; never read "
                 "directly)")
        for cs in sorted(args.evalsets_root.glob(f"*{lang}*")):
            if cs.is_dir() and lang in cs.name.split("-") \
                    and cs.name != lang:
                add("dir", cs, required=False,
                    note=f"code-switching dir of {lang} (D14 filter)")

    # ---- decontamination index for the gold UD sentences (R3 issue 1) ------
    dx = ROOT / "data" / "corpus" / "decontam"
    for name in ("index.json", "merged.ngrams.npy", "merged.sent.npy",
                 "merged.doc.npy", "PINS.sha256"):
        add("file", dx / name, required=True,
            note="decontamination index (phase1.sh --decontam-index; gold "
                 "UD sentences are checked against the benchmark)")

    # ---- teacher HF snapshots ---------------------------------------------
    for teacher in args.teachers:
        found = None
        try:
            from microsplit.fastinfer import resolve_onnx
            found = resolve_onnx(teacher)
        except Exception as e:                     # no cache / no network
            add("file", Path(f"<hf cache>/{teacher}/model_optimized.onnx"),
                required=True,
                note=f"teacher {teacher} ONNX not resolvable here: {e}; "
                     "fetch on the desktop (scripts/desktop/fetch_models.sh)")
        if found is not None:
            item = add("file", found, note=f"teacher {teacher} ONNX "
                        "(HF snapshot)")
            item["path"] = rel(found)
        try:
            from microsplit.fastinfer_gpu import fp32_model_path
            fp32 = fp32_model_path(teacher, None, None)
            add("file", fp32, required=False,
                note=f"teacher {teacher} fp32-converted ONNX (the GPU "
                     "engine builds it on first use and caches it; "
                     "~1-2 GB per model)")
        except Exception:
            pass

    # ---- report -------------------------------------------------------------
    width = max(len(i["path"]) for i in items) + 2
    print(f"{'input':{width}} {'state':9} {'MB':>9}  kind/note")
    missing_required = []
    missing_optional = 0
    for i in items:
        if not i["present"]:
            if i["required"]:
                missing_required.append(i)
            else:
                missing_optional += 1
        state = "present" if i["present"] else (
            "MISSING" if i["required"] else "absent")
        mb = f"{i['bytes'] / 1e6:,.1f}" if i.get("bytes") else "-"
        print(f"{i['path']:{width}} {state:9} {mb:>9}  {i['kind']}"
              f"{' - ' + i['note'] if i['note'] else ''}")
    print(f"\n{len(items)} inputs: "
          f"{sum(1 for i in items if i['present'])} present, "
          f"{len(missing_required)} MISSING (required), "
          f"{missing_optional} absent (optional)")
    if args.check:
        if missing_required:
            print("\nMISSING inputs the driver needs (push these):")
            for i in missing_required:
                print(f"  - {i['path']}  ({i['note']})")
        else:
            print("check OK: every required input is present")
    if args.json:
        Path(args.json).write_text(json.dumps(items, indent=1),
                                   encoding="utf-8")
        print(f"wrote {args.json}")
    return 1 if (args.check and missing_required) else 0


if __name__ == "__main__":
    sys.exit(main())

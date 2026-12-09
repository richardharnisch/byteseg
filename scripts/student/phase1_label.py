#!/usr/bin/env python
"""Phase-1 label phase: plan + run the GPU teacher labelling of the
Phase-1 prefix view (Q24 deliverable C, step 1).

For every teacher in --teachers and every language, the prefix view's
documents are labelled up to the language's budget - --label-chars, or
its entry in --label-chars-file (D26: Phase 2 caps the per-language
budget by corpus availability; languages not in the file keep
--label-chars) - characters per language
(one process per (teacher, shard): the ONNX Runtime CUDA session does NOT
release its GPU memory between sessions inside one process, so each unit
is a fresh `label_shard.py` subprocess - the task rule and D11's lesson).
The phase labels min(cap, available corpus chars) and records what it
got per unit: a language with less text than its cap is not an error, an
empty one (0 chars to label) is.

Document-aligned cuts: the prefix view lists, per language, shard files
plus a per-shard `docs_view` cut; the label budget cuts that view further
(the shards hold ~100M chars, the budget defaults to 20M).  The exact set
of documents to label - the first docs of the view, in view order, whole
documents, never splitting one, stopping after the document that crosses
the budget - is written as a NEW shard next to where the labels go
(<work>/cuts/<lang>/<original stem>.p1<NNN>.jsonl + a .json sidecar),
and that cut is what label_shard labels.  The corpus shards themselves
are never modified.

A unit's done marker (<work>/state/label/<teacher>/<lang>/<unit>.done) is
written ONLY after the written target store passes label_shard.py
--verify; on resume a unit with a marker and an intact targets dir is
skipped (resumable mid-language).  --dry-run prints every command and
writes the plan without running anything.

Smoke: --engine mock (the deterministic synthetic teacher; no model, no
GPU) or --engine onnx (the real teacher on CPU) both work end to end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from microsplit.corpus import iter_jsonl_zst  # noqa: E402

LABEL_SHARD = ROOT / "scripts" / "corpus" / "label_shard.py"


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ort_batches(spec: str, teachers: list[str]) -> dict[str, int]:
    """'sat-3l-sm=64,sat-12l-sm=16' -> {'sat-3l-sm': 64, ...}; every
    teacher must have an entry (a wrong ort batch can OOM the GPU)."""
    out = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            sys.exit(f"error: --ort-batch expects teacher=N entries, "
                     f"got {part!r}")
        name, n = part.split("=", 1)
        out[name.strip()] = int(n)
    for t in teachers:
        if t not in out:
            sys.exit(f"error: --ort-batch has no entry for teacher {t!r} "
                     f"(got {sorted(out)}; a wrong ort batch can OOM the "
                     "GPU, so it must be explicit)")
    return out


def parse_label_chars_file(path: Path) -> dict[str, int]:
    """--label-chars-file: 'lang<TAB>chars' lines -> {lang: chars}.
    Every cap must be a positive integer; '#' and blank lines are
    skipped.  A language not in the file keeps --label-chars."""
    caps: dict[str, int] = {}
    for ln, line in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            sys.exit(f"error: {path}:{ln}: expected 'lang<TAB>chars', "
                     f"got {line!r}")
        lang, chars = parts
        if lang in caps:
            sys.exit(f"error: {path}:{ln}: duplicate cap for {lang!r}")
        try:
            n = int(chars)
        except ValueError:
            sys.exit(f"error: {path}:{ln}: cap for {lang!r} is not an "
                     f"integer: {chars!r}")
        if n <= 0:
            sys.exit(f"error: {path}:{ln}: cap for {lang!r} must be "
                     f"positive, got {n}")
        caps[lang] = n
    return caps


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_cut(src_shard: Path, out_shard: Path, docs: int) -> dict:
    """Write the first `docs` documents of `src_shard` as a new plain
    jsonl shard (atomic: tmp + rename), plus the .json sidecar label_shard
    reads for its shard_meta.  Returns the sidecar dict."""
    out_shard.parent.mkdir(parents=True, exist_ok=True)
    n_docs = 0
    n_chars = 0
    first = None
    tmp = out_shard.with_suffix(out_shard.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for _i, rec in iter_jsonl_zst(src_shard):
            if n_docs >= docs:
                break
            if first is None:
                first = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_docs += 1
            n_chars += int(rec.get("n", len(str(rec.get("text", "")))))
    tmp.replace(out_shard)
    side = {
        "shard": out_shard.name,     # the cut IS the labelled shard
        "n_docs": n_docs,
        "n_chars": n_chars,
        "source_shard": src_shard.name,
        "phase1_cut": True,
        "written_at_utc": utc(),
    }
    if first is not None and "cfg" in first:
        side["cfg"] = first["cfg"]
    if first is not None and "rev" in first:
        side["rev"] = first["rev"]
    side_tmp = out_shard.with_name(out_shard.name + ".json.tmp")
    side_tmp.write_text(json.dumps(side, indent=1), encoding="utf-8")
    side_tmp.replace(out_shard.with_name(out_shard.name + ".json"))
    return side


def plan_units(view_path: Path, work: Path, teachers: list[str],
               langs: list[str], label_chars: int,
               caps: dict[str, int] | None = None) -> tuple[list, dict]:
    """The label units: (teacher, lang, shard index) -> a cut shard holding
    exactly the documents to label.  Deterministic in the view + budget,
    so re-running the plan reproduces the same cut paths (resume-safe).

    Per language the budget is its --label-chars-file cap when it has
    one, else --label-chars; the document-aligned cut stops after the
    doc that crosses it, so a language with less available text is
    labelled in full and records fewer chars than its cap (min(cap,
    available); D26)."""
    view = json.loads(Path(view_path).read_text(encoding="utf-8"))
    corpus_dir = Path(view["corpus_dir"])
    units = []
    missing = []
    chars_by_lang: dict[str, int] = {}
    caps_by_lang: dict[str, int] = {}
    for lang in langs:
        entry = view.get("languages", {}).get(lang)
        if not entry or not entry.get("shards"):
            missing.append(lang)
            continue
        budget = int(caps.get(lang, label_chars)) if caps \
            else int(label_chars)
        caps_by_lang[lang] = budget
        chars_by_lang[lang] = 0
        for si, shard in enumerate(entry["shards"]):
            if budget <= 0:
                break
            src = corpus_dir / shard["file"]
            docs_view = int(shard["docs_view"])
            take = docs_view
            # walk the view's docs of THIS shard, stopping after the doc
            # that crosses the remaining budget (document-aligned cut)
            seen = 0
            chars = 0
            for _i, rec in iter_jsonl_zst(src):
                if seen >= docs_view:
                    break
                seen += 1
                chars += int(rec.get("n", len(str(rec.get("text", "")))))
                if chars >= budget:
                    break
            if seen == 0:
                continue      # nothing in this shard's view to label
            cut_name = f"{Path(shard['file']).stem}.p1-{si:03d}.jsonl"
            cut_path = work / "cuts" / lang / cut_name
            units.append({
                "lang": lang, "unit": si, "source_shard": str(src),
                "docs_view": docs_view, "docs": seen, "chars": chars,
                "label_chars_cap": budget,
                "cut": str(cut_path),
                "targets": str(cut_path) + ".targets",
                "shard_chars_total": shard.get("chars_total"),
            })
            budget -= chars
            chars_by_lang[lang] += chars
    return units, {"missing_langs": missing, "view": str(view_path),
                   "corpus_dir": str(corpus_dir),
                   "requested_chars": view.get("requested_chars"),
                   "label_chars_per_lang": caps_by_lang,
                   "chars_per_lang": chars_by_lang}


def unit_cmd(teacher: str, unit: dict, engine: str, ort_batch: int,
             tok_workers: int, batch: int,
             stride: int | None = None) -> list[str]:
    cmd = [sys.executable, str(LABEL_SHARD), "--shard", unit["cut"],
           "--engine", engine, "--model", teacher, "--batch", str(batch)]
    if stride is not None and engine != "mock":
        # D21: the teacher labels at the accuracy reference's stride
        cmd += ["--stride", str(stride)]
    if engine in ("onnx", "onnxgpu"):
        cmd += ["--ort-batch", str(ort_batch)]
    if engine == "onnxgpu":
        cmd += ["--tok-workers", str(tok_workers)]
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p1-view", type=Path, required=True,
                    help="p1_view.json (the Phase-1 prefix view)")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--teachers", nargs="+", default=["sat-3l-sm"])
    ap.add_argument("--langs", nargs="+", default=None,
                    help="default: the view's Phase-1 order")
    ap.add_argument("--label-chars", type=int, default=20_000_000)
    ap.add_argument("--label-chars-file", type=Path, default=None,
                    help="tsv 'lang<TAB>chars': per-language label budget "
                         "overriding --label-chars (D26: Phase 2 caps by "
                         "corpus availability; languages not in the file "
                         "keep --label-chars)")
    ap.add_argument("--engine", default="onnxgpu",
                    choices=["mock", "onnx", "onnxgpu"])
    ap.add_argument("--ort-batch", default="sat-3l-sm=64",
                    help="per-teacher ort batch, teacher=N,... (every "
                         "teacher needs an entry; default 64 for "
                         "sat-3l-sm)")
    ap.add_argument("--tok-workers", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--stride", type=int, default=256,
                    help="teacher stride in tokens (D21: 256, the "
                         "configuration of the accuracy reference fastsat "
                         "sat-3l-sm s256; label_shard's own default is 128)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="label the languages the view has even when "
                         "requested ones are missing (default: refuse)")
    ap.add_argument("--dry-run", action="store_true",
                    help="write the plan and print every command, run "
                         "nothing")
    args = ap.parse_args(argv)

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    ort_batches = parse_ort_batches(args.ort_batch, args.teachers)
    view = json.loads(Path(args.p1_view).read_text(encoding="utf-8"))
    langs = args.langs or list(view.get("p1_languages", []))
    caps = None
    if args.label_chars_file is not None:
        caps = parse_label_chars_file(args.label_chars_file)
    units, meta = plan_units(Path(args.p1_view), work, args.teachers,
                             langs, args.label_chars, caps)
    meta.update({"teachers": list(args.teachers), "langs": list(langs),
                 "label_chars": int(args.label_chars),
                 "label_chars_file": (str(args.label_chars_file)
                                      if args.label_chars_file else None),
                 "engine": args.engine, "ort_batch": ort_batches,
                 "units": [{k: u[k] for k in
                            ("lang", "unit", "docs", "chars",
                             "label_chars_cap", "cut", "targets")}
                           for u in units]})
    plan_path = work / "label_plan.json"
    tmp = plan_path.with_suffix(plan_path.suffix + ".tmp")
    tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    tmp.replace(plan_path)
    print(f"plan: {len(units)} label units -> {plan_path}")
    if meta["missing_langs"]:
        msg = (f"the prefix view has no shards for "
               f"{meta['missing_langs']} (the corpus build has not "
               "reached them)")
        if args.allow_missing:
            print(f"WARNING: {msg}; labelling the languages the view has",
                  flush=True)
        else:
            print(f"REFUSING: {msg}; re-run when it has, or pass "
                  "--allow-missing", flush=True)
            return 1
    # D26: less text than the cap is fine (min(cap, available) was
    # labelled); a language the view holds but with NO text is not
    empty_langs = [l for l in langs if l not in meta["missing_langs"]
                   and meta["chars_per_lang"].get(l, 0) <= 0]
    if empty_langs:
        print(f"REFUSING: the prefix view holds no text to label for "
              f"{empty_langs} (0 chars; the corpus build must be fixed)",
              flush=True)
        return 1

    state = work / "state" / "label"
    n_done = n_run = 0
    t_all = time.time()
    for teacher in args.teachers:
        for u in units:
            marker = state / teacher / u["lang"] / f"{u['unit']:03d}.done"
            targets = Path(u["targets"])
            if marker.is_file() and (targets / "meta.json").is_file():
                done_stride = json.loads(
                    (targets / "meta.json").read_text(encoding="utf-8")
                ).get("stride")
                if args.engine != "mock" and done_stride is not None and \
                        int(done_stride) != args.stride:
                    sys.exit(f"error: {targets} was labelled at stride "
                             f"{done_stride}, this run asks for "
                             f"{args.stride}; use another --work")
                n_done += 1
                print(f"[skip] {teacher} {u['lang']} unit {u['unit']} "
                      "(done marker + targets present)")
                continue
            if args.dry_run:
                print("[dry-run] cut:", u["source_shard"], "->",
                      u["cut"], f"({u['docs']} docs, {u['chars']:,} chars)")
                print("[dry-run] label:",
                      " ".join(unit_cmd(teacher, u, args.engine,
                                        ort_batches[teacher],
                                        args.tok_workers, args.batch,
                                        args.stride)))
                continue
            # 1. the cut (idempotent: an existing complete cut is kept)
            cut = Path(u["cut"])
            if not (cut.is_file() and cut.with_name(
                    cut.name + ".json").is_file()):
                t0 = time.time()
                side = write_cut(Path(u["source_shard"]), cut, u["docs"])
                if side["n_docs"] != u["docs"] or side["n_chars"] != \
                        u["chars"]:
                    sys.exit(
                        f"error: cut {cut} wrote {side['n_docs']} docs / "
                        f"{side['n_chars']} chars, planned "
                        f"{u['docs']} / {u['chars']}; the corpus shard "
                        "changed under the view - re-run the plan")
                print(f"[cut] {u['lang']} unit {u['unit']}: "
                      f"{side['n_docs']} docs / {side['n_chars']:,} chars "
                      f"from {Path(u['source_shard']).name} "
                      f"({time.time() - t0:.1f}s)", flush=True)
            # 2. label: ONE subprocess per (teacher, shard)
            cmd = unit_cmd(teacher, u, args.engine, ort_batches[teacher],
                           args.tok_workers, args.batch, args.stride)
            print(f"[label] {teacher} {u['lang']} unit {u['unit']}: "
                  + " ".join(cmd[1:]), flush=True)
            t0 = time.time()
            r = subprocess.run(cmd, cwd=str(ROOT))
            if r.returncode != 0:
                print(f"FAILED: label unit {teacher}/{u['lang']}/"
                      f"{u['unit']} rc={r.returncode}", flush=True)
                return r.returncode
            # 3. verify the written store, THEN mark done
            v = subprocess.run([sys.executable, str(LABEL_SHARD),
                                "--verify", str(targets)], cwd=str(ROOT))
            if v.returncode != 0:
                print(f"FAILED: verify {targets} rc={v.returncode}",
                      flush=True)
                return v.returncode
            probs = targets / "probs.u8"
            marker.parent.mkdir(parents=True, exist_ok=True)
            doc = {
                "teacher": teacher, "lang": u["lang"], "unit": u["unit"],
                "cut": str(cut), "targets": str(targets),
                "docs": u["docs"], "chars": u["chars"],
                "label_chars_cap": u["label_chars_cap"],
                "engine": args.engine,
                "ort_batch": ort_batches[teacher] if args.engine in
                ("onnx", "onnxgpu") else None,
                "stride": args.stride if args.engine != "mock" else None,
                "probs_sha256": (sha256_of_file(probs)
                                if probs.is_file() else None),
                "elapsed_s": round(time.time() - t0, 1),
                "finished_utc": utc(),
            }
            tmp = marker.with_suffix(marker.suffix + ".tmp")
            tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            tmp.replace(marker)
            n_run += 1
            print(f"[done] {teacher} {u['lang']} unit {u['unit']}: "
                  f"{u['docs']} docs / {u['chars']:,} chars in "
                  f"{time.time() - t0:.0f}s -> {targets}", flush=True)
    print(f"label phase: {n_run} labelled, {n_done} skipped (done), "
          f"{time.time() - t_all:.0f}s total")
    return 0


if __name__ == "__main__":
    sys.exit(main())

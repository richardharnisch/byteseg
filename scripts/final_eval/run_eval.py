#!/usr/bin/env python3
"""Final evaluation driver: evaluate any segmenter on SaT's benchmark per
(language, dataset, variant) cell with the official scorer, storing per-block
counts for the paired-bootstrap non-inferiority analysis.

Systems (see microsplit.final_eval.SystemSpec):
  fastsat:<model>:s<stride>:<fp32|int8pc|int8pt>  optimized SaT pipeline
                                          (int8 = alias of int8pt for old
                                          specs, resolved at parse time; the
                                          resolved variant and file are
                                          recorded in each cell JSON)
  wtpsplit:<model>                        library SaT.split defaults
  student:<dir>                           trained StudentS1 (model.onnx +
                                          student.json with config+threshold)
  tool:<adapter>:<variant>                common-tool baseline
                                          (scripts/baselines/adapter_<adapter>
                                          .py, run in the environment AUDIT.md
                                          assigns to the tool, one worker
                                          subprocess per (tool, language)
                                          batch, e.g. tool:pysbd:default,
                                          tool:spacy:senter,
                                          tool:punkt:pretrained).  A tool is
                                          evaluated only on the (language,
                                          dataset) cells it supports;
                                          unsupported languages are listed as
                                          "not supported" and never scored.

Cells: <out-root>/<system_id>/<lang>/<dataset>__<variant>.json, ONE JSON per
cell written atomically; existing cell JSONs are skipped (resumable).  A PID
file and a run log guard concurrent runs; every --split test run appends one
JSON line per cell to the test-set access log (results/final/TEST_LOG.jsonl
by default, or <out-root>/../TEST_LOG.jsonl when --out-root is overridden so
validation runs never touch the real log).  A system/cell pair already logged
for split test is refused unless --rerun-reason is given (logged too).

Example (validation-grade, light CPU):
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 .venv/bin/python \\
      scripts/final_eval/run_eval.py --system wtpsplit:sat-1l-sm \\
      --langs en tr --datasets ud --variants clean corrupted --split test \\
      --out-root results/final/validation/

Example (tool baseline on a synthetic/dev evalsets tree in $TMPDIR; never
on data/sateval/evalsets, whose files are the benchmark test sets):
  TMP=$(mktemp -d) && ... build $TMP/evalsets/<lang>/ud.jsonl ...
  ... run_eval.py --system tool:pysbd:default --langs en de --datasets ud \\
      --variants clean --split test --evalsets-root $TMP/evalsets \\
      --out-root $TMP/out
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ["SAT_CASCADE_ROOT"] = ROOT

from microsplit import final_eval as fe  # noqa: E402
from microsplit import sateval  # noqa: E402
from microsplit.sateval import LANGS_85  # noqa: E402

EVALSETS_ROOT = Path(ROOT) / "data" / "sateval" / "evalsets"
DEVSETS_ROOT = Path(ROOT) / "data" / "sateval" / "devsets"


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def resolve_langs(langs: list[str]) -> list[str]:
    """--langs: ISO codes, or 'all' for the language set of SaT's main-table
    macro (fe.MAIN_TABLE_LANGS: the 81 train+test languages, sateval's
    LANGS_85 minus MACRO81_EXCLUDED, per SATEVAL.md)."""
    if langs == ["all"]:
        return list(fe.MAIN_TABLE_LANGS)
    for l in langs:
        if l not in LANGS_85:
            raise SystemExit(f"unknown language code {l!r} (not in the 85 SaT languages)")
    return list(langs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True,
                    help="fastsat:<model>:s<stride>:<fp32|int8pc|int8pt> "
                         "(int8 = alias of int8pt) | wtpsplit:<model> | "
                         "student:<dir> | tool:<adapter>:<variant>")
    ap.add_argument("--langs", nargs="+", required=True,
                    help="ISO codes or 'all' (= the 81 main-table macro "
                         "languages: LANGS_85 minus ceb/jv/mn/yo)")
    ap.add_argument("--datasets", nargs="+", default=fe.DEFAULT_DATASETS,
                    help="default: ud opus100 ersatz")
    ap.add_argument("--variants", nargs="+", default=fe.DEFAULT_VARIANTS,
                    choices=["clean", "corrupted"],
                    help="corrupted = the -corrupted-asr-mosesne files")
    ap.add_argument("--split", choices=["test", "dev"], default="test",
                    help="dev reads data/sateval/devsets/ (does not exist yet)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-root", default=None,
                    help="default results/final/<split>/")
    ap.add_argument("--evalsets-root", default=None,
                    help="override the evalsets tree (default: data/sateval/"
                         "evalsets for --split test).  Validation/synthetic "
                         "runs point this at their own tree in $TMPDIR "
                         "instead of reading the benchmark test files; the "
                         "test-access log still follows --out-root")
    ap.add_argument("--rerun-reason", default=None,
                    help="required to re-evaluate an already-logged test cell")
    ap.add_argument("--test-log", default=None,
                    help="override the test-set access log path")
    args = ap.parse_args()

    # ---- split root (dev must fail clearly) ----------------------------
    if args.evalsets_root:
        evalsets_root = Path(args.evalsets_root)
    elif args.split == "dev":
        if not DEVSETS_ROOT.is_dir():
            raise SystemExit(
                f"--split dev needs the devsets directory {DEVSETS_ROOT}, "
                "which does NOT exist yet (only test evalsets are built). "
                "Use --split test.")
        evalsets_root = DEVSETS_ROOT
    else:
        evalsets_root = EVALSETS_ROOT

    # ---- resolve system and cells --------------------------------------
    spec = fe.parse_system(args.system)
    system_id = spec.system_id
    langs = resolve_langs(args.langs)

    out_root = Path(args.out_root) if args.out_root else \
        Path(ROOT) / "results" / "final" / args.split
    out_root = out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # test-set access log follows --out-root's parent so a validation run
    # (e.g. --out-root results/final/validation/) never touches the real
    # results/final/TEST_LOG.jsonl
    if args.test_log:
        test_log = Path(args.test_log).resolve()
    elif args.split == "test":
        test_log = out_root.parent / "TEST_LOG.jsonl"
        if out_root == (Path(ROOT) / "results" / "final" / "test").resolve():
            test_log = Path(ROOT) / "results" / "final" / "TEST_LOG.jsonl"
    else:
        test_log = None

    # ---- PID file + run log --------------------------------------------
    pid_path = out_root / f"{system_id.replace(':', '_')}.pid"
    if pid_path.is_file():
        old = pid_path.read_text().strip()
        if old and Path("/proc", old).exists():
            raise SystemExit(f"another run appears active (pid {old}); refusing to start")
    pid_path.write_text(str(os.getpid()))
    run_log = out_root / f"{system_id.replace(':', '_')}.run.log"

    def runlog(msg: str):
        with open(run_log, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}\n")

    command_line = " ".join([sys.argv[0]] + sys.argv[1:])
    commit = git_commit()
    runlog(f"start pid={os.getpid()} commit={commit}")
    runlog(f"command: {command_line}")

    # ---- stop signal ---------------------------------------------------
    stop = {"now": False}

    def on_term(signum, frame):
        stop["now"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    # ---- evaluate cells -------------------------------------------------
    try:
        # tool systems: resolve the supported languages once (the adapter
        # probes its own registry/model cache inside the tool's env) and
        # record the per-tool coverage; a tool is never scored as zero on a
        # language it does not support - the cells are listed and skipped
        supported_set = None
        if spec.kind == "tool":
            all_supported = fe.tool_supported_langs(
                spec.model, spec.variant, sateval.LANGS_85)
            supported_set = set(all_supported)
            coverage = {
                "system_id": system_id, "spec": args.system,
                "tool": spec.model, "variant": spec.variant,
                "tool_version": spec.extra["version"],
                "tool_versions": spec.extra["versions"],
                "venv": spec.extra["venv"],
                "interpreter": spec.extra["interpreter"],
                "benchmark_langs": list(sateval.LANGS_85),
                "supported": all_supported,
                "not_supported": [l for l in sateval.LANGS_85
                                  if l not in supported_set],
                "requested": langs,
            }
            cpath_cov = out_root / f"{system_id.replace(':', '_')}.coverage.json"
            fe.atomic_write_json(cpath_cov, coverage)
            runlog(f"tool coverage: {len(all_supported)}/85 benchmark "
                   f"languages supported -> {cpath_cov.name}")
            print(f"tool {spec.model}/{spec.variant}: {len(all_supported)}/85 "
                  f"benchmark languages supported", flush=True)

        segmenter = None
        done, skipped, missing, unsupported = 0, 0, 0, 0
        for lang in langs:
            if supported_set is not None and lang not in supported_set:
                cells = ", ".join(f"{d}/{v}" for d in args.datasets
                                  for v in args.variants)
                msg = (f"[not supported] {system_id} {lang}: {cells} - "
                       f"{spec.model}/{spec.variant} does not support this "
                       f"language (supported: "
                       f"{len(supported_set)}/85 benchmark languages)")
                print(msg, flush=True)
                runlog(msg)
                unsupported += len(args.datasets) * len(args.variants)
                continue
            for dataset in args.datasets:
                for variant in args.variants:
                    key = fe.CellKey(lang, dataset, variant)
                    cpath = fe.cell_path(out_root, system_id, key)
                    if cpath.is_file():
                        skipped += 1
                        continue
                    path = fe.evalset_path(evalsets_root, lang, dataset, variant)
                    if not path.is_file():
                        runlog(f"MISSING evalset {path}")
                        missing += 1
                        continue
                    if stop["now"]:
                        runlog("stopped by signal; resume by re-running")
                        return
                    if test_log is not None:
                        # refuse re-evaluation of a logged test cell
                        fe.check_test_log(test_log, system_id, key,
                                          args.rerun_reason)
                    if segmenter is None:
                        runlog(f"loading system {args.system} "
                               f"(threads={args.threads}, lang={lang})")
                        segmenter = fe.system_boundary_segmenter(
                            spec, threads=args.threads,
                            lang=lang if spec.kind == "tool" else None)

                    runlog(f"cell {key.lang}/{key.name} evalset={path}")
                    sentences = fe.load_sentences(path)
                    result = fe.evaluate_cell(
                        lang, sentences, segmenter,
                        threshold=spec.threshold)
                    extra = {"split": args.split, "git_commit": commit,
                             "command_line": command_line}
                    if spec.kind == "tool":
                        tool_files = {}
                        for f in segmenter.model_files:
                            try:
                                tool_files[str(f)] = {
                                    "sha256": fe.sha256_file(f),
                                    "bytes": os.stat(f).st_size}
                            except OSError as e:
                                tool_files[str(f)] = {"error": str(e)}
                        extra.update({
                            "tool": spec.model,
                            "tool_variant": spec.variant,
                            "tool_version": spec.extra["version"],
                            "tool_versions": spec.extra["versions"],
                            "tool_env": spec.extra["venv"],
                            "tool_interpreter": spec.extra["interpreter"],
                            "tool_model_files": tool_files,
                            "contamination": fe.tool_contamination(
                                spec.model, spec.variant, lang),
                        })
                    fe.write_cell_json(
                        cpath, spec_str=args.system, system=spec, key=key,
                        result=result, evalset=path, extra=extra)
                    if test_log is not None:
                        fe.log_test_access(
                            test_log, system_id=system_id, spec=args.system,
                            key=key, git_commit=commit,
                            command_line=command_line,
                            rerun_reason=args.rerun_reason)
                    done += 1
                    print(f"[done] {system_id} {key.lang}/{key.name}: "
                          f"f1={result['f1']:.4f} "
                          f"({result['seconds']:.1f}s, {result['n_chars']} chars)",
                          flush=True)
            # one worker subprocess per (tool, language) batch: close it
            # before the next language starts
            if spec.kind == "tool" and segmenter is not None:
                segmenter.close()
                segmenter = None
        runlog(f"finished: {done} done, {skipped} skipped (existing), "
               f"{missing} missing evalsets, {unsupported} unsupported")
        print(f"cells: {done} evaluated, {skipped} skipped, {missing} missing"
              f"{', ' + str(unsupported) + ' unsupported' if unsupported else ''}")
        if test_log is not None:
            print(f"test-set access log: {test_log}")
    finally:
        try:
            pid_path.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()

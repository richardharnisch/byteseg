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
  bytestudent:<dir>                      trained byte student (model.onnx +
                                          student.json with arch, receptive
                                          field, threshold; the same ONNX
                                          path as the timing harness)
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
cell written atomically.  An existing cell JSON is reused (skipped) only if
its provenance matches the current run exactly -- system_id, cell
(lang/dataset/variant), the evalset file's sha256, exclude_every_k and
block_size -- and, on the real test tree, only if the real test log holds a
completed (done) entry for it; any mismatch stops with an error naming the
field (pass --rerun-reason to re-evaluate instead).  A PID file and a run
log guard concurrent runs.

Test-set access log (one logged test evaluation per final configuration):
the real test tree (data/sateval/evalsets, the default for --split test)
always logs to the ONE real log results/final/TEST_LOG.jsonl -- an
"event": "start" line before evaluating a cell and an "event": "done" line
(with the F1 and the cell JSON's path) after writing it; every line records
the evalset file's sha256 and the git commit.  A (system, cell) pair
already in the log -- finished or not -- is refused unless --rerun-reason
is given (logged too).  --test-log is refused on the real tree: it only
exists for synthetic evalsets trees (validation runs, tests), whose
default log is <out-root>/../TEST_LOG.jsonl and never the real one.
--split dev never reads the real test tree.

Example (real run over the benchmark test tree; the log is the real one):
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 .venv/bin/python \\
      scripts/final_eval/run_eval.py --system wtpsplit:sat-1l-sm \\
      --langs all --split test

Example (tool baseline on a synthetic evalsets tree in $TMPDIR; never on
data/sateval/evalsets, whose files are the benchmark test sets):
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
REAL_TEST_LOG = Path(ROOT) / "results" / "final" / "TEST_LOG.jsonl"


def _is_in_tree(path: Path, tree: Path) -> bool:
    """True if `path` resolves to `tree` or somewhere inside it (symlinks
    are followed, so an alias of the real test tree is still the real
    tree)."""
    path = Path(path).resolve()
    tree = Path(tree).resolve()
    return path == tree or tree in path.parents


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


def _acquire_pid_file(pid_path: Path, runlog) -> None:
    """Create the PID file atomically (os.open with O_CREAT|O_EXCL), so two
    simultaneous starts cannot both win.  An existing file whose process is
    ALIVE refuses to start; a stale file (dead process) is replaced, with a
    line in the run log."""
    while True:
        try:
            fd = os.open(str(pid_path),
                         os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            old = ""
            try:
                old = pid_path.read_text().strip()
            except OSError:
                pass
            if old and Path("/proc", old).exists():
                raise SystemExit(
                    f"another run appears active (pid {old}); refusing to "
                    "start")
            runlog(f"replacing stale PID file {pid_path.name} (pid "
                   f"{old or 'unknown'} is not alive)")
            try:
                pid_path.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        return


def _verify_existing_cell(cpath: Path, system_id: str, key: "fe.CellKey",
                          evalset_sha: str) -> None:
    """An existing cell JSON is reused (skipped) only if its provenance
    matches the current run exactly; any mismatch is an error naming the
    field (never a silent mix of old and new results)."""
    doc = fe.load_cell_json(cpath)
    expected = {
        "system_id": system_id,
        "lang": key.lang,
        "dataset": key.dataset,
        "variant": key.variant,
        "evalset_sha256": evalset_sha,
        "exclude_every_k": fe.EXCLUDE_K,
        "block_size": fe.BLOCK_SIZE,
    }
    for field, want in expected.items():
        got = doc.get(field)
        if got != want:
            raise SystemExit(
                f"REFUSING to reuse the existing cell JSON {cpath}: field "
                f"'{field}' is {got!r}, expected {want!r} (the current "
                "run's evaluation). The file comes from another system, "
                "cell, evalset build or protocol version; delete it or "
                "re-evaluate with '--rerun-reason \"...\"' (the reason is "
                "logged).")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True,
                    help="fastsat:<model>:s<stride>:<fp32|int8pc|int8pt> "
                         "(int8 = alias of int8pt) | wtpsplit:<model> | "
                         "student:<dir> | bytestudent:<dir> | "
                         "tool:<adapter>:<variant>")
    ap.add_argument("--langs", nargs="+", required=True,
                    help="ISO codes or 'all' (= the 81 main-table macro "
                         "languages: LANGS_85 minus ceb/jv/mn/yo)")
    ap.add_argument("--datasets", nargs="+", default=fe.DEFAULT_DATASETS,
                    help="default: ud opus100 ersatz")
    ap.add_argument("--variants", nargs="+", default=fe.DEFAULT_VARIANTS,
                    choices=["clean", "corrupted", "mosesne", "moses",
                             "sacrene"],
                    help="corrupted = the adopted corrupted build, the "
                         "-corrupted-asr-sacrene files since D19 (the "
                         "test-tree default with clean); mosesne / moses / "
                         "sacrene name a build explicitly "
                         "(-corrupted-asr-mosesne / -corrupted-asr-moses / "
                         "-corrupted-asr-sacrene files)")
    ap.add_argument("--split", choices=["test", "dev"], default="test",
                    help="test reads data/sateval/evalsets (the real test "
                         "tree: always logged to the real log); dev reads "
                         "data/sateval/devsets (does not exist yet) and "
                         "refuses --evalsets-root inside the real test tree")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--worker-tag", default=None,
                    help="parallel workers of ONE system over DISJOINT "
                         "--langs sets: each worker holds its own PID file "
                         "<system>.<tag>.pid (cells, the run log and the "
                         "test log are shared; every cell is written "
                         "atomically and every log line in one write)")
    ap.add_argument("--out-root", default=None,
                    help="default results/final/<split>/")
    ap.add_argument("--evalsets-root", default=None,
                    help="override the evalsets tree.  A tree at or inside "
                         "data/sateval/evalsets IS the real test tree: it "
                         "requires --split test and always logs to the real "
                         "test log.  Anything else is a synthetic tree "
                         "(validation runs, tests) with its own log")
    ap.add_argument("--rerun-reason", default=None,
                    help="required to re-evaluate an already-logged test "
                         "cell, or to replace an existing cell JSON whose "
                         "provenance does not match; the reason is logged")
    ap.add_argument("--test-log", default=None,
                    help="override the test-set access log path; refused "
                         "for the real test tree (its log is the real one, "
                         "results/final/TEST_LOG.jsonl); allowed only with "
                         "an --evalsets-root outside it")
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
    evalsets_root = evalsets_root.resolve()

    # the real test tree: only --split test, always the one real log
    real_tree = _is_in_tree(evalsets_root, EVALSETS_ROOT)
    if real_tree and args.split != "test":
        raise SystemExit(
            f"--split {args.split} refuses --evalsets-root inside the real "
            f"test tree {EVALSETS_ROOT.resolve()}: those files are the "
            "benchmark test sets (research standard: one logged test "
            "evaluation per final configuration). Use --split test, or "
            "point --evalsets-root at a synthetic tree in $TMPDIR.")

    # ---- resolve system and cells --------------------------------------
    spec = fe.parse_system(args.system)
    system_id = spec.system_id
    langs = resolve_langs(args.langs)

    out_root = Path(args.out_root) if args.out_root else \
        Path(ROOT) / "results" / "final" / args.split
    out_root = out_root.resolve()

    # ---- test-set access log --------------------------------------------
    # The real test tree always logs to the ONE real log (REAL_TEST_LOG);
    # nothing can move or rename it.  --test-log exists only for synthetic
    # trees (tests, validation runs); a synthetic run's default log follows
    # --out-root's parent but must never be the real log.
    if real_tree:
        if args.test_log:
            raise SystemExit(
                f"--test-log is refused for the real test tree "
                f"({evalsets_root}): its access log is the real one at "
                f"{REAL_TEST_LOG} and cannot be moved or renamed.")
        test_log = REAL_TEST_LOG
    elif args.test_log:
        test_log = Path(args.test_log).resolve()
    elif args.split == "test":
        test_log = (out_root.parent / "TEST_LOG.jsonl").resolve()
        if test_log == Path(REAL_TEST_LOG).resolve():
            raise SystemExit(
                f"the default test log of --out-root {out_root} is the real "
                f"test log {REAL_TEST_LOG}: a synthetic-tree run must not "
                "write into it. Pass --test-log, or choose an --out-root "
                "elsewhere.")
    else:
        test_log = None

    out_root.mkdir(parents=True, exist_ok=True)

    # ---- PID file + run log --------------------------------------------
    # The file NAME must be flat: a system id holds the model dir (e.g.
    # bytestudent:results/phase1/runs/x/export), whose separators would
    # turn the pid path into a non-existent subdirectory.  The CELL tree
    # keeps the raw system id as its path convention (compare.py resolves
    # cells at <results-root>/<system id>/...).
    flat_id = system_id.replace(":", "_").replace(os.sep, "_")
    run_log = out_root / f"{flat_id}.run.log"

    def runlog(msg: str):
        with open(run_log, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}\n")

    tag = getattr(args, "worker_tag", None)
    if tag is not None and not all(c.isalnum() or c in "-_" for c in tag):
        raise SystemExit(f"--worker-tag {tag!r}: letters, digits, - and _ only")
    pid_path = out_root / (f"{flat_id}.{tag}.pid" if tag else f"{flat_id}.pid")
    _acquire_pid_file(pid_path, runlog)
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
                    path = fe.evalset_path(evalsets_root, lang, dataset, variant)
                    if not path.is_file():
                        runlog(f"MISSING evalset {path}")
                        missing += 1
                        continue
                    evalset_sha = fe.sha256_file(path)
                    if cpath.is_file() and not args.rerun_reason:
                        # reuse an existing cell JSON only if its
                        # provenance matches this run exactly
                        _verify_existing_cell(cpath, system_id, key,
                                              evalset_sha)
                        if real_tree and not fe.log_has_event(
                                test_log, system_id, key, "done"):
                            raise SystemExit(
                                f"REFUSING to reuse the existing cell JSON "
                                f"{cpath}: the real test log {test_log} "
                                "holds no completed (done) entry for this "
                                "(system, cell) -- the file was written "
                                "but its evaluation was never logged "
                                "(interrupted run?). Pass '--rerun-reason "
                                "\"...\"' to re-evaluate it (logged).")
                        skipped += 1
                        continue
                    if stop["now"]:
                        runlog("stopped by signal; resume by re-running")
                        return
                    if test_log is not None:
                        # refuse a second evaluation of a logged cell
                        # (finished or not), then log the intent to
                        # evaluate before touching the test data
                        fe.check_test_log(test_log, system_id, key,
                                          args.rerun_reason,
                                          evalset_sha256=evalset_sha)
                        fe.log_test_access(
                            test_log, system_id=system_id, spec=args.system,
                            key=key, git_commit=commit,
                            command_line=command_line, event="start",
                            evalset_sha256=evalset_sha,
                            rerun_reason=args.rerun_reason)
                    if cpath.is_file():
                        # reachable only with --rerun-reason: earlier results
                        # are never deleted, so the old cell JSON is kept
                        # under a name that no '*.json' reader picks up
                        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
                        kept = cpath.with_name(
                            f"{cpath.name}.superseded-{stamp}")
                        n = 1
                        while kept.exists():
                            n += 1
                            kept = cpath.with_name(
                                f"{cpath.name}.superseded-{stamp}-{n}")
                        os.replace(cpath, kept)
                        runlog(f"kept the earlier result of "
                               f"{key.lang}/{key.name} as {kept.name} "
                               f"(rerun reason: {args.rerun_reason})")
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
                        # the evaluation is complete only once its result
                        # is on disk: log it with F1 and the output path
                        fe.log_test_access(
                            test_log, system_id=system_id, spec=args.system,
                            key=key, git_commit=commit,
                            command_line=command_line, event="done",
                            evalset_sha256=evalset_sha, f1=result["f1"],
                            output_path=str(cpath),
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

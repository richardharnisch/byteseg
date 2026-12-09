#!/usr/bin/env python3
"""Secondary evaluation driver: the paper's three side protocols for ANY
run_eval.py system spec -- sentence pairs (SaT's short-sequence protocol),
tweets (the document-mode short-sequences files of sr/sl) and SEPP-NLG 2021
subtask 1 (en/de/fr/it, split surprise_test or dev with the official
scorer) -- through exactly the segmenter run_eval.py uses
(final_eval.parse_system + final_eval.system_boundary_segmenter, same
thresholds), with the same test-log discipline.

Cells: <out-root>/<system id>/<task>/<lang>/<dataset>__<variant>.json
(SEPP: <out-root>/<system id>/sepp/<lang>/<split>.json), one JSON per cell,
written atomically.  The cell name in the test log is TASK-PREFIXED
(en/pairs/ud__clean, sr/tweets/short-sequences__corrupted,
en/sepp/surprise_test), so a secondary cell can never collide with a
main-protocol cell of run_eval.py.

Test-set access log: a --split test run on the real test trees
(data/sateval/evalsets for pairs/tweets, data/sepp/<lang>/surprise_test for
sepp) always logs to the ONE real log results/final/TEST_LOG.jsonl -- a
"event": "start" line before evaluating a cell and an "event": "done" line
(with the cell's headline F1: pairs -> the mean pair F1 "u", tweets ->
score_documents' mean F1, sepp -> the official scorer's F1) after the cell
JSON is written.  A (system, cell) pair already in the log -- finished or
not -- is refused unless --rerun-reason is given (logged too).  --test-log
is refused on the real tree; it only exists for synthetic roots (tests,
validation), whose default log is <out-root>/../TEST_LOG.jsonl and never
the real one.  --split dev never touches the real log; --task tweets has
no dev split (the short-sequences files exist only in the test tree) and
refuses it.  SEPP --split dev reads data/sepp/<lang>/dev (dev data).

Resume: an existing cell JSON is skipped only if its system id, cell and
evalset sha256 match (and, on the real test tree, only if the log holds
its done line); anything else stops with an error naming the field.
--rerun-reason re-evaluates and keeps the earlier file as
<cell>.json.superseded-<UTC time>.  --dry-run prints the cells and the
files they would read and runs nothing.

Example (dev smoke, synthetic-free, reads only dev data):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 .venv/bin/python \\
      scripts/final_eval/run_secondary.py --system tool:pysbd:default \\
      --task pairs --split dev --langs en --datasets ud --variants clean

Example (SEPP dev smoke):
  ... run_secondary.py --system tool:pysbd:default --task sepp \\
      --split dev --langs en --out-root $TMPDIR/q33_smoke

Example (the real test trees; the log is the real one):
  ... run_secondary.py --system fastsat:sat-3l-sm:s256:fp32 \\
      --task pairs --split test --langs all
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ["SAT_CASCADE_ROOT"] = ROOT

from microsplit import final_eval as fe  # noqa: E402
from microsplit import sateval  # noqa: E402
from microsplit import secondary_eval as se  # noqa: E402
import run_eval  # noqa: E402  (scripts/final_eval/run_eval.py; helpers)

SEPP_ROOT = Path(ROOT) / "data" / "sepp"
SEPP_ZIP = SEPP_ROOT / "raw" / "sepp_nlg_2021_data_v5.zip"


def _refuse(msg: str):
    raise SystemExit(msg)


def headline(task: str, metrics: dict):
    """The cell's headline F1 for the test log's done line and the [done]
    print (pairs: the u-style mean pair F1; tweets: score_documents' mean
    F1; sepp: the official scorer's F1)."""
    if task == "pairs":
        return metrics.get("u")
    if task == "tweets":
        return metrics.get("f1")
    return metrics.get("official_f1")


def _fmt4(x) -> str:
    """Format a metric that may be None (an empty pair sample yields
    u=None; the official scorer's values are never None)."""
    return "n/a" if x is None else f"{x:.4f}"


def _done_line(task: str, key: "se.SecondaryCellKey", metrics: dict,
               seconds: float) -> str:
    if task == "pairs":
        return (f"u={_fmt4(metrics['u'])} u_acc={_fmt4(metrics['u_acc'])} "
                f"({metrics['n_pairs']} pairs, {seconds:.1f}s)")
    if task == "tweets":
        return (f"f1={_fmt4(metrics['f1'])} acc={_fmt4(metrics['acc'])} "
                f"({metrics['n_documents']} docs, {seconds:.1f}s)")
    return (f"official_f1={_fmt4(metrics['official_f1'])} "
            f"exact_f1={metrics['exact_f1']:.6f} "
            f"({metrics['n_docs']} docs, {seconds:.1f}s)")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True,
                    help="any run_eval.py spec: fastsat:... | wtpsplit:... | "
                         "student:... | bytestudent:... | tool:<adapter>:<variant>")
    ap.add_argument("--task", required=True, choices=list(se.TASKS),
                    help="pairs = SaT's short-sequence protocol (sentence "
                         "pairs); tweets = the document-mode short-sequences "
                         "files of sr/sl; sepp = SEPP-NLG 2021 subtask 1 "
                         "with the official scorer")
    ap.add_argument("--split", choices=["test", "dev"], default="test",
                    help="test reads the real test trees (data/sateval/"
                         "evalsets; data/sepp/<lang>/surprise_test: always "
                         "logged to the real log); dev reads the dev trees "
                         "(data/sateval/devsets; data/sepp/<lang>/dev) and "
                         "never logs (tweets has no dev split)")
    ap.add_argument("--langs", nargs="*", default=None,
                    help="pairs: ISO codes or 'all' (= the 81 main-table "
                         "languages), required; tweets: default 'sr sl'; "
                         "sepp: default 'en de fr it'")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="pairs only: default ud opus100 ersatz")
    ap.add_argument("--variants", nargs="*", default=fe.DEFAULT_VARIANTS,
                    choices=["clean", "corrupted", "mosesne", "moses",
                             "sacrene"],
                    help="pairs/tweets only: default clean corrupted "
                         "(final_eval's variant-to-file mapping)")
    ap.add_argument("--threads", type=int, default=1,
                    help="inference threads of the system (default 1: heavy "
                         "jobs run on this machine)")
    ap.add_argument("--out-root", default=None,
                    help="default results/final/secondary/<split>/")
    ap.add_argument("--evalsets-root", default=None,
                    help="pairs/tweets: override the evalsets tree.  A tree "
                         "at or inside data/sateval/evalsets IS the real "
                         "test tree: it requires --split test and always "
                         "logs to the real test log")
    ap.add_argument("--sepp-root", default=None,
                    help="sepp: override the SEPP data root (default "
                         "data/sepp, layout <root>/<lang>/<split>)")
    ap.add_argument("--sepp-zip", default=None,
                    help="sepp: override the official data zip (default "
                         "data/sepp/raw/sepp_nlg_2021_data_v5.zip; the "
                         "official scorer reads the gold TSVs from it)")
    ap.add_argument("--rerun-reason", default=None,
                    help="required to re-evaluate an already-logged test "
                         "cell, or to replace an existing cell JSON whose "
                         "provenance does not match; the reason is logged")
    ap.add_argument("--test-log", default=None,
                    help="override the test-set access log path; refused "
                         "for the real test tree (allowed only with a "
                         "root outside it)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the cells and the files they would read, "
                         "run nothing")
    args = ap.parse_args()

    # ---- system (fail fast on a bad spec) ------------------------------
    spec = fe.parse_system(args.system)
    system_id = spec.system_id
    split = args.split

    # ---- task-specific roots, datasets, variants -----------------------
    if args.task == "sepp":
        split_name = se.SEPP_SPLITS[split]
        if args.datasets:
            _refuse("--datasets applies to --task pairs; the sepp task is "
                    "the SEPP-NLG 2021 subtask-1 set itself")
        if args.variants != fe.DEFAULT_VARIANTS:
            _refuse("--variants applies to --task pairs/tweets; a sepp cell "
                    "is named by its split (" + split_name + ")")
        datasets, variants = ["sepp"], [split_name]
        sepp_root = Path(args.sepp_root) if args.sepp_root else SEPP_ROOT
        sepp_root = sepp_root.resolve()
        official_zip = Path(args.sepp_zip) if args.sepp_zip else SEPP_ZIP
        official_zip = official_zip.resolve()
        if not official_zip.is_file():
            _refuse(f"--task sepp needs the official data zip {official_zip},"
                    " which does not exist")
        evalsets_root = None
        # the real test tree of the sepp task: a --split test run whose root
        # is (inside) the real data/sepp reads the protected surprise_test
        # split and is therefore logged to the real log
        real_tree = (split == "test"
                     and run_eval._is_in_tree(sepp_root, SEPP_ROOT))
    else:
        split_name = None
        if args.task == "tweets" and split == "dev":
            _refuse("--task tweets has no dev split: the short-sequences "
                    "document files exist only in the test tree "
                    "(data/sateval/evalsets/<lang>/short-sequences*.jsonl)")
        if args.datasets and args.task != "pairs":
            _refuse("--datasets applies to --task pairs only; tweets is the "
                    "fixed short-sequences dataset")
        if args.task == "pairs":
            datasets = (list(args.datasets) if args.datasets
                        else list(fe.DEFAULT_DATASETS))
        elif args.task == "tweets":
            datasets = [se.TWEETS_DATASET]
        else:
            datasets = ["sepp"]
        variants = list(args.variants)
        if args.evalsets_root:
            evalsets_root = Path(args.evalsets_root)
        elif split == "dev":
            if not run_eval.DEVSETS_ROOT.is_dir():
                _refuse(
                    f"--split dev needs the devsets directory "
                    f"{run_eval.DEVSETS_ROOT}, which does NOT exist. Use "
                    "--split test, or pass --evalsets-root at a synthetic "
                    "tree.")
            evalsets_root = run_eval.DEVSETS_ROOT
        else:
            evalsets_root = run_eval.EVALSETS_ROOT
        evalsets_root = evalsets_root.resolve()
        real_tree = run_eval._is_in_tree(evalsets_root, run_eval.EVALSETS_ROOT)
        if real_tree and split != "test":
            _refuse(
                f"--split {split} refuses --evalsets-root inside the real "
                f"test tree {run_eval.EVALSETS_ROOT.resolve()}: those files "
                "are the benchmark test sets (research standard: one logged "
                "test evaluation per final configuration). Use --split "
                "test, or point --evalsets-root at a synthetic tree.")

    # ---- languages ------------------------------------------------------
    if args.task == "pairs":
        if not args.langs:
            _refuse("--langs is required for --task pairs (ISO codes or "
                    "'all' = the 81 main-table languages)")
        langs = run_eval.resolve_langs(args.langs)
    elif args.task == "tweets":
        langs = list(args.langs) if args.langs else list(se.TWEETS_LANGS)
        bad = [l for l in langs if l not in se.TWEETS_LANGS]
        if bad:
            _refuse(f"tweets cells exist only for {list(se.TWEETS_LANGS)} "
                    f"(the short-sequences languages), got {bad}")
    else:
        langs = list(args.langs) if args.langs else list(se.SEPP_LANGS)
        bad = [l for l in langs if l not in se.SEPP_LANGS]
        if bad:
            _refuse(f"SEPP-NLG 2021 covers {list(se.SEPP_LANGS)}, got {bad}")

    out_root = (Path(args.out_root) if args.out_root else
                Path(ROOT) / "results" / "final" / "secondary" / split)
    out_root = out_root.resolve()

    # ---- test-set access log (run_eval.py's rules) ----------------------
    if real_tree:
        if args.test_log:
            _refuse(
                f"--test-log is refused for the real test tree: its access "
                f"log is the real one at {run_eval.REAL_TEST_LOG} and "
                "cannot be moved or renamed.")
        test_log = run_eval.REAL_TEST_LOG
    elif args.test_log:
        test_log = Path(args.test_log).resolve()
    elif split == "test":
        test_log = (out_root.parent / "TEST_LOG.jsonl").resolve()
        if test_log == Path(run_eval.REAL_TEST_LOG).resolve():
            _refuse(
                f"the default test log of --out-root {out_root} is the real "
                f"test log {run_eval.REAL_TEST_LOG}: a synthetic-tree run "
                "must not write into it. Pass --test-log, or choose an "
                "--out-root elsewhere.")
    else:
        test_log = None

    # ---- dry run: list cells and inputs, touch nothing ------------------
    if args.dry_run:
        n_cells = len(langs) * len(datasets) * len(variants)
        print(f"dry run: task={args.task} split={split} "
              f"({split_name if split_name else 'evalsets root ' + str(evalsets_root)}), "
              f"system={system_id}, {n_cells} cell(s); nothing is read, "
              "segmented, scored or logged")
        for lang in langs:
            for dataset in datasets:
                for variant in variants:
                    key = se.SecondaryCellKey(lang, dataset, variant,
                                              args.task)
                    print(f"[cell] {key.lang}/{key.name}")
                    if args.task == "sepp":
                        sdir = sepp_root / lang / split_name
                        for f in (sdir / "text.txt", sdir / "docs.json",
                                  official_zip):
                            print(f"  read: {f}")
                    else:
                        print(f"  read: "
                              f"{fe.evalset_path(evalsets_root, lang, dataset, variant)}")
                    print(f"  output: {se.cell_path(out_root, system_id, key)}")
        print(f"test-set access log: "
              f"{test_log if test_log is not None else '(none: dev runs are never logged)'}")
        return

    out_root.mkdir(parents=True, exist_ok=True)

    # ---- PID file + run log (run_eval.py's guards) -----------------------
    flat_id = system_id.replace(":", "_").replace(os.sep, "_")
    run_log = out_root / f"{flat_id}.run.log"

    def runlog(msg: str):
        with open(run_log, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}\n")

    pid_path = out_root / f"{flat_id}.pid"
    run_eval._acquire_pid_file(pid_path, runlog)
    command_line = " ".join([sys.argv[0]] + sys.argv[1:])
    commit = run_eval.git_commit()
    runlog(f"start pid={os.getpid()} commit={commit}")
    runlog(f"command: {command_line}")

    stop = {"now": False}

    def on_term(signum, frame):
        stop["now"] = True

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    # ---- evaluate cells ---------------------------------------------------
    try:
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

        segmenter = None
        done, skipped, missing, unsupported = 0, 0, 0, 0
        for lang in langs:
            if supported_set is not None and lang not in supported_set:
                cells = ", ".join(f"{d}/{v}" for d in datasets
                                  for v in variants)
                msg = (f"[not supported] {system_id} {lang}: {cells} - "
                       f"{spec.model}/{spec.variant} does not support this "
                       "language")
                print(msg, flush=True)
                runlog(msg)
                unsupported += len(datasets) * len(variants)
                continue
            for dataset in datasets:
                for variant in variants:
                    key = se.SecondaryCellKey(lang, dataset, variant,
                                              args.task)
                    cpath = se.cell_path(out_root, system_id, key)
                    if args.task == "sepp":
                        sdir = sepp_root / lang / split_name
                        epath = sdir / "text.txt"
                        if not (epath.is_file()
                                and (sdir / "docs.json").is_file()):
                            runlog(f"MISSING evalset {epath}")
                            missing += 1
                            continue
                    else:
                        epath = fe.evalset_path(evalsets_root, lang,
                                                dataset, variant)
                        if not epath.is_file():
                            runlog(f"MISSING evalset {epath}")
                            missing += 1
                            continue
                    evalset_sha = fe.sha256_file(epath)
                    if cpath.is_file() and not args.rerun_reason:
                        se.verify_existing_cell(cpath, system_id, key,
                                                evalset_sha)
                        if real_tree and not fe.log_has_event(
                                test_log, system_id, key, "done"):
                            raise SystemExit(
                                f"REFUSING to reuse the existing cell JSON "
                                f"{cpath}: the real test log {test_log} "
                                "holds no completed (done) entry for this "
                                "(system, cell) -- the file was written but "
                                "its evaluation was never logged "
                                "(interrupted run?). Pass '--rerun-reason "
                                "\"...\"' to re-evaluate it (logged).")
                        skipped += 1
                        continue
                    if stop["now"]:
                        runlog("stopped by signal; resume by re-running")
                        return
                    if test_log is not None:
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
                        # are never deleted (run_eval.py's rule)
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

                    runlog(f"cell {key.lang}/{key.name} evalset={epath}")
                    adapter, conv = se.make_adapter(segmenter,
                                                    name=system_id)
                    if args.task == "pairs":
                        sentences = fe.load_sentences(epath)
                        metrics = se.eval_pairs(lang, sentences, adapter)
                    elif args.task == "tweets":
                        documents = se.load_documents(epath)
                        metrics = se.eval_documents(lang, documents, adapter)
                    else:
                        metrics = se.eval_sepp(lang, split_name, sdir,
                                               adapter, official_zip)
                    extra = {"split": split, "git_commit": commit,
                             "command_line": command_line,
                             "seconds": conv.seconds,
                             "segmenter_calls": conv.calls,
                             "segmenter_chars": conv.chars}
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
                    if args.task == "sepp":
                        extra.update({
                            "sepp_split_dir": str(sdir),
                            "official_zip": str(official_zip),
                            "official_zip_sha256": fe.sha256_file(
                                official_zip),
                        })
                    se.write_cell_json(
                        cpath, spec_str=args.system, spec=spec, key=key,
                        split=split, metrics=metrics, evalset=epath,
                        evalset_sha256=evalset_sha, extra=extra)
                    if test_log is not None:
                        fe.log_test_access(
                            test_log, system_id=system_id, spec=args.system,
                            key=key, git_commit=commit,
                            command_line=command_line, event="done",
                            evalset_sha256=evalset_sha,
                            f1=headline(args.task, metrics),
                            output_path=str(cpath),
                            rerun_reason=args.rerun_reason)
                    done += 1
                    print(f"[done] {system_id} {key.lang}/{key.name}: "
                          f"{_done_line(args.task, key, metrics, conv.seconds)}",
                          flush=True)
            # one worker subprocess per (tool, language) batch (run_eval.py)
            if spec.kind == "tool" and segmenter is not None:
                segmenter.close()
                segmenter = None
        runlog(f"finished: {done} done, {skipped} skipped (existing), "
               f"{missing} missing evalsets, {unsupported} unsupported")
        print(f"cells: {done} evaluated, {skipped} skipped, {missing} "
              f"missing{', ' + str(unsupported) + ' unsupported' if unsupported else ''}")
        if test_log is not None:
            print(f"test-set access log: {test_log}")
    finally:
        try:
            pid_path.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()

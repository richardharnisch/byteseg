#!/usr/bin/env python3
"""Worker subprocess for `tool:<adapter>:<variant>` systems (final_eval).

The common-tool baselines (results/baselines/AUDIT.md) run through their
adapters in scripts/baselines/adapter_<name>.py, but three of them live in
their own virtual environments (ersatz: torch 1.7.1 pin, py3.9; nnsplit:
wheels stop at py3.10; trankit: transformers/adapters pin dance) and the
rest must not load their models into the driver process either.  The
driver (microsplit.final_eval) therefore starts ONE instance of this
worker per (tool, language) batch with the tool's own interpreter:

    <env-python> tool_worker.py --adapter adapter_pysbd \
        --variant default --lang en --threads 1

Protocol (JSON lines; texts travel through the pipe, never the command
line; every other byte the tool writes to fd 1 is redirected to stderr so
it cannot corrupt the channel):

    request  {"text": "<the joined cell text>"}
    response {"offsets": [<smoke-protocol offsets: position after the last
                           non-whitespace character of each segment>],
              "adapter_s": <seconds spent in the adapter call alone>}

`adapter_s` (time.perf_counter around the adapter call, excluding the
pipe and JSON) is what scripts/speed2/run_timing.py's `tool` kind times,
so a tool is timed as if called in-process; the evaluation driver
ignores it.

Startup line before the first request:

    {"ready": true, "versions": {...}, "model_files": [...]}

Two one-shot modes print one JSON line and exit:

    --info   {"name", "versions", "version", "variants"}
             (the driver builds the system id from `version`: the tool
             version read HERE, in the tool's environment)
    --langs  {"langs": [...]}  (the benchmark languages the tool supports,
             probed by the adapter inside this environment)

Thread caps are passed explicitly (--threads) and pinned in the
environment BEFORE any native library loads; NLTK_DATA / ERSATZ defaults
follow SETUP.md "Home-directory caches on restricted machines" and only
matter for the punkt / ersatz adapters.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import sys
import time
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASELINES = os.path.join(ROOT, "scripts", "baselines")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--adapter", required=True,
                    help="adapter module under scripts/baselines "
                         "(e.g. adapter_pysbd)")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--lang", default=None)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--info", action="store_true",
                    help="print name/versions/variants and exit")
    ap.add_argument("--langs", action="store_true",
                    help="print the supported benchmark languages and exit")
    ap.add_argument("--bench-langs", default=None,
                    help="comma-separated benchmark language codes "
                         "(--langs mode)")
    args = ap.parse_args()

    # Thread caps BEFORE any native library loads (machine rule; the driver
    # passes the cap explicitly).  common.py only setdefault()s these, so
    # an explicit --threads wins.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = str(args.threads)
    # Model-cache locations (SETUP.md): only read by the punkt / ersatz
    # adapters; never download anything (offline).
    os.environ.setdefault(
        "NLTK_DATA", os.path.expanduser("~/.cache/nltk_data"))
    os.environ.setdefault(
        "ERSATZ", os.path.expanduser("~/.cache/sat-cascade-home/.ersatz"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    sys.path.insert(0, BASELINES)
    # --adapter carries the adapter MODULE name under scripts/baselines
    # (the driver resolves the spec name, e.g. tool:punkt:... ->
    # adapter_nltk_punkt)
    mod = importlib.import_module(args.adapter)

    def versions():
        pkgs = list(getattr(mod, "TOOL_VERSION_PACKAGES", []))
        return {p: importlib.metadata.version(p) for p in pkgs}

    # ---- one-shot modes -------------------------------------------------
    if args.info:
        vers = versions()
        primary = getattr(mod, "TOOL_VERSION_PACKAGES", [mod.NAME])[0]
        print(json.dumps({
            "adapter": args.adapter,
            "name": mod.NAME,
            "versions": vers,
            "version": f"{primary}-{vers[primary]}",
            "variants": list(mod.variants()),
        }))
        return

    if args.langs:
        if not args.variant:
            raise SystemExit("--langs needs --variant")
        bench = (args.bench_langs.split(",") if args.bench_langs
                 else None)
        langs = mod.bench_langs(args.variant, bench)
        print(json.dumps({"langs": list(langs)}))
        return

    # ---- serve mode ------------------------------------------------------
    if not (args.variant and args.lang):
        raise SystemExit("serve mode needs --variant and --lang")

    # Every tool/library print (Python or C level) must not corrupt the
    # response channel: move fd 1 to stderr and keep a private handle for
    # responses.
    out_fd = os.dup(1)
    os.dup2(2, 1)
    out = os.fdopen(out_fd, "w", encoding="utf-8")

    def send(obj):
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        out.flush()

    try:
        seg, model_files = mod.bench_load(args.variant, args.lang,
                                          threads=args.threads)
    except Exception:
        send({"error": traceback.format_exc(limit=12)})
        sys.exit(1)

    send({"ready": True, "name": mod.NAME, "versions": versions(),
          "model_files": [str(p) for p in model_files], "pid": os.getpid()})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            text = json.loads(line)["text"]
            t0 = time.perf_counter()
            offsets = seg(text)
            dt = time.perf_counter() - t0
            send({"offsets": sorted(int(o) for o in offsets),
                  "adapter_s": dt})
        except Exception:
            send({"error": traceback.format_exc(limit=12)})


if __name__ == "__main__":
    main()

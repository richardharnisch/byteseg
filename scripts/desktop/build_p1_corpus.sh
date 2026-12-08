#!/usr/bin/env bash
# Phase-1 corpus build on the desktop (Q20b, decision D10 in docs/STATUS.md).
#
# Streams 20 languages x 100M characters through scripts/corpus/sample.py
# (FineWeb sample-10BT for en, FineWeb-2 for the rest), decontaminated with
# data/corpus/decontam and --on-contaminated drop, dataset revisions pinned
# to the values recorded in results/corpus/config_sizes.json. The sampling
# pipeline itself is NOT modified: this driver only invokes it, one
# language at a time, and observes it.
#
# Counting proxy around DecontamIndex.measure (why it exists and why it is
# safe): the sampler's own stats record a single skipped_contaminated
# counter, not the drop reason per rule, but the manifest must report
# "documents dropped by each decontamination rule". The driver therefore
# runs the sampler through tools/sample_wrapped.py, which monkeypatches
# microsplit.corpus.DecontamIndex.__init__ so that every index instance
# created afterwards carries a measure() that (1) calls the ORIGINAL bound
# measure() for the same (text, lang, check_sentences) arguments, (2)
# returns its result object unchanged, and only (3) observes when that
# result says contaminated, appending the reason string to
# decontam.<lang>.reasons (flushed + fsynced per line). The proxy sits at
# the observation point only: normalization, hashing, drop decisions, the
# dedup log, shard bytes and state files are byte-identical to a plain
# sample.py run - proven by tests/test_build_p1_corpus.py, which samples
# the same synthetic stream twice (with and without the proxy) and
# compares every written file byte for byte. Because the reason log is
# appended per contaminated document, it is also exact across resumes
# (the sampler's own counters are per invocation; a resumed run counts
# the re-streamed prefix as duplicates, not as re-measured documents).
#
# Light-job rules (the G0c training run shares this machine):
# - ONE sampler process at a time, languages strictly in sequence;
# - OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1, nice -n 19;
# - memory guard: before each language, and every 60 s while a sampler
#   runs, MemAvailable is read from /proc/meminfo; while it is below 2 GB
#   the sampler is SIGSTOPped (SIGCONT when memory recovers, checked every
#   15 s). Only the driver's own child is ever signalled; no pkill/killall.
#
# Usage:
#   bash build_p1_corpus.sh [--root DIR] [--out DIR] [--langs L,...]
#                           [--chars N] [--write-tools-only]
#
# Options (defaults in parentheses):
#   --root DIR    clone to run against ($P1_ROOT, else the clone containing
#                 this script, else /home/richard/sat-cascade-src)
#   --out DIR     output directory (<root>/data/corpus/p1; relative paths
#                 resolve against the clone root)
#   --langs LIST  languages, comma- or space-separated
#                 (en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta)
#   --chars N     characters per language (100000000)
#   --write-tools-only   (tests only) write tools/ into --out and exit
#
# Full build (desktop, after G0c finishes; launched by the lead):
#   tmux new-session -d -s p1corpus \
#     'bash /home/richard/p1_driver/build_p1_corpus.sh \
#      --root /home/richard/sat-cascade-src'
#
# Check build (small run next to G0c):
#   bash /home/richard/p1_driver/build_p1_corpus.sh \
#     --root /home/richard/sat-cascade-src \
#     --out /home/richard/sat-cascade-src/data/corpus/p1_check \
#     --langs en,ru --chars 3000000
#
# Resumable: re-running continues where it stopped, relying on the
# sampler's own resume (state files, shard sidecars, dedup log). A lock
# file prevents two drivers at once. A language whose sampler fails three
# times, or whose source stream ends before the budget, is stopped with
# the evidence logged and the build continues with the next language
# (D10's "stop that language, continue with the others" policy); whether
# the failure can affect other languages is judged from the logs.
#
# Outputs under the output directory:
#   build.log                UTC-timestamped driver log (also on stdout)
#   MANIFEST.json            per-language manifest, rebuilt after each language
#   <lang>.<src>-*.jsonl.zst shard files + .json sidecars (the corpus)
#   state.<lang>.<src>.json  sampler state (chars, docs, revision, skips)
#   <lang>.<src>.dedup.bin   append-only dedup hash log
#   decontam.<lang>.reasons  one drop reason per contaminated document
#   logs/<lang>.log          sampler stdout/stderr per invocation
#   logs/<lang>.invocations  one line per invocation (rc, wall, paused s)
#   logs/<lang>.status       set when a language is given up
#   tools/                   helper scripts written by this driver
set -uo pipefail

# ---------------------------------------------------------------- options --
usage() {
  cat <<'EOF'
usage: build_p1_corpus.sh [--root DIR] [--out DIR] [--langs L1,L2,...]
                          [--chars N] [--write-tools-only]

  --root DIR          clone to run against (default: $P1_ROOT, else the
                      clone containing this script, else
                      /home/richard/sat-cascade-src)
  --out DIR           output directory (default: <root>/data/corpus/p1;
                      relative paths resolve against the clone root)
  --langs LIST        languages, comma- or space-separated (default: the
                      20 Phase-1 languages of decision D10)
  --chars N           characters per language (default: 100000000)
  --write-tools-only  (tests only) write tools/ into --out and exit
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPT_ROOT="${P1_ROOT:-}"
OPT_OUT=""
OPT_LANGS="en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta"
OPT_CHARS=100000000
WRITE_TOOLS_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --root)   [ $# -ge 2 ] || { echo "--root needs a value" >&2; exit 2; }
              OPT_ROOT="$2"; shift 2 ;;
    --out)    [ $# -ge 2 ] || { echo "--out needs a value" >&2; exit 2; }
              OPT_OUT="$2"; shift 2 ;;
    --langs)  [ $# -ge 2 ] || { echo "--langs needs a value" >&2; exit 2; }
              OPT_LANGS="$(printf '%s\n' "$2" | tr ',' ' ')"; shift 2 ;;
    --chars)  [ $# -ge 2 ] || { echo "--chars needs a value" >&2; exit 2; }
              OPT_CHARS="$2"; shift 2 ;;
    --write-tools-only) WRITE_TOOLS_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done
case "$OPT_CHARS" in
  ''|*[!0-9]*) printf 'invalid --chars: %s\n' "$OPT_CHARS" >&2; exit 2 ;;
esac
LANGS="$OPT_LANGS"
CHARS="$OPT_CHARS"

# Resolve the clone to run against: --root / $P1_ROOT win; otherwise walk
# up from this script (the in-repo case: scripts/desktop/..); otherwise the
# desktop clone (this driver is staged outside it, in /home/richard/p1_driver).
find_root() {
  local d="$SCRIPT_DIR"
  while [ "$d" != "/" ]; do
    if [ -f "$d/scripts/corpus/sample.py" ] && [ -d "$d/src/microsplit" ]; then
      printf '%s\n' "$d"
      return 0
    fi
    d="$(dirname "$d")"
  done
  return 1
}
if [ -n "$OPT_ROOT" ]; then
  ROOT="$OPT_ROOT"
elif R="$(find_root)"; then
  ROOT="$R"
elif [ -f /home/richard/sat-cascade-src/scripts/corpus/sample.py ] \
     && [ -d /home/richard/sat-cascade-src/src/microsplit ]; then
  ROOT="/home/richard/sat-cascade-src"
else
  echo "FATAL: clone not found; pass --root DIR (or set P1_ROOT)" >&2
  exit 1
fi
[ -d "$ROOT/src/microsplit" ] && [ -f "$ROOT/scripts/corpus/sample.py" ] \
  || { echo "FATAL: $ROOT is not a sat-cascade clone" >&2; exit 1; }
export P1_ROOT="$ROOT"   # helper tools locate the clone through this

case "$OPT_OUT" in
  "")       OUT="$ROOT/data/corpus/p1" ;;
  /*)       OUT="$OPT_OUT" ;;
  *)        OUT="$ROOT/$OPT_OUT" ;;
esac
INDEX="$ROOT/data/corpus/decontam"
LOG="$OUT/build.log"
TOOLS="$OUT/tools"
ENVDIR="$ROOT/envs/corpus"
PY="$ENVDIR/bin/python"
UV="$HOME/.local/bin/uv"

# Hugging Face cache on the desktop (sample.py would default it into the
# project data dir; the task pins it to the user cache).
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER=0 UV_HTTP_TIMEOUT=600

# Phase-1 languages and per-language budget: --langs / --chars (defaults
# above: the 20 languages fixed by D10, 100M characters each).

# Dataset revisions, pinned to results/corpus/config_sizes.json
# (fw2_revision / fineweb_revision). The sampler accepts --revision.
FW2_REV="af9c13333eb981300149d5ca60a8e9d659b276b9"
FINEWEB_REV="9bb295ddab0e05d785b879661af7260fed5140fc"

# Decontamination index reference (codeserver values, 2026-12-08): the
# copy on this machine must match before sampling starts. If the index is
# ever rebuilt, refresh these (du -sb, sha256sum merged.{sent,doc}.npy,
# file count) from the machine that builds it.
INDEX_BYTES=2209022671
INDEX_FILES=14
INDEX_SENT_SHA="c91ac0787e12f8f9da07ecc7f20566abf0a0f590301b4306575237509d10323d"
INDEX_DOC_SHA="b6442582adc2962cf3107fae1b8b61f17b3c616aa07c136d179632ecaeb17a0c"

MEM_MIN_KB=$((2 * 1024 * 1024))          # guard threshold: 2 GB
MEMINFO_SRC="${MEMINFO_SRC:-/proc/meminfo}"  # overridable for tests only

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }

mem_kb() { awk '/^MemAvailable:/{print $2}' "$MEMINFO_SRC" 2>/dev/null; }
mem_gb() { awk '/^MemAvailable:/{printf "%.1f", $2/1048576}' "$MEMINFO_SRC" 2>/dev/null; }

mkdir -p "$OUT" "$OUT/logs" "$TOOLS"
if command -v flock >/dev/null 2>&1; then
  exec 9>"$OUT/build.lock"
  flock -n 9 || die "another build_p1_corpus.sh holds $OUT/build.lock"
fi

# ---------------------------------------------------------------- tools --
# Helper scripts are rewritten on every driver start (idempotent), so a
# fixed driver propagates to an existing data directory.
write_tools() {
cat > "$TOOLS/read_state.py" <<'PYEOF'
import json
import sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
print(f"state_done={str(d.get('done')).lower()}")
print(f"state_chars={d.get('chars', 0)}")
print(f"state_docs={d.get('n_docs_out', 0)}")
print(f"state_rev={d.get('revision', '')}")
print(f"state_cfg={d.get('config', '')}")
print(f"state_src={d.get('source', '')}")
print(f"state_budget={d.get('budget_chars', 0)}")
print(f"state_elapsed={d.get('elapsed_s', 0)}")
PYEOF

cat > "$TOOLS/check_index.py" <<'PYEOF'
"""Load the decontamination index and print its totals (memmap only)."""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("P1_ROOT",
                           Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(ROOT / "src"))
from microsplit import corpus  # noqa: E402

idx = corpus.DecontamIndex(Path(sys.argv[1]), load=False)
assert idx._merged_fresh(), (
    "merged cache is not fresh (parts are newer); refusing to load because "
    "load() would rebuild and rewrite the index"
)
idx.load()
t = idx.meta.get("totals", {})
print(
    f"index loaded: {t.get('n_docs')} docs, {t.get('n_sentences')} sentences, "
    f"{t.get('n_ngrams')} 13-gram hashes (merged memmap)"
)
assert int(t.get("n_ngrams", 0)) > 90_000_000, "index implausibly small"
PYEOF

cat > "$TOOLS/sample_wrapped.py" <<'PYEOF'
"""Run scripts/corpus/sample.py, counting decontamination drop reasons.

A counting proxy wraps DecontamIndex.measure and appends the reason of
every contaminated document to $DECONTAM_REASON_LOG (fsynced per line).
The proxy delegates to the original measure() and returns its result
unchanged: sampling behaviour, drop decisions and stored bytes are
identical to a plain sample.py invocation (proven byte-for-byte by
tests/test_build_p1_corpus.py, which imports this module and calls
install_proxy directly). The reason log is the only exact per-rule source
across resumes: the sampler's own skipped_contaminated counter is per
invocation, and on a resume the re-streamed prefix is counted as
duplicates, not re-measured.

As a module: install_proxy(reason_log) patches
microsplit.corpus.DecontamIndex.__init__ and returns a restore() callable.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(os.environ.get("P1_ROOT",
                           Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(ROOT / "src"))
from microsplit import corpus  # noqa: E402


def install_proxy(reason_log):
    """Patch DecontamIndex so new instances count drop reasons.

    Every index instance created after this call gets a per-instance
    measure() that calls the original bound method and appends the reason
    string to reason_log when (and only when) the original result says
    contaminated. Returns a restore() callable that undoes the patch.
    """
    orig_init = corpus.DecontamIndex.__init__

    def _counting_init(self, index_dir, load=True):
        orig_init(self, index_dir, load)
        orig_measure = self.measure

        def measure(text, lang, check_sentences=True):
            m = orig_measure(text, lang, check_sentences)
            if m["contaminated"]:
                with open(reason_log, "a", encoding="utf-8") as fh:
                    fh.write(m["reason"] + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            return m

        self.measure = measure

    corpus.DecontamIndex.__init__ = _counting_init

    def restore():
        corpus.DecontamIndex.__init__ = orig_init

    return restore


if __name__ == "__main__":
    reason_log = os.environ["DECONTAM_REASON_LOG"]
    open(reason_log, "a", encoding="utf-8").close()  # exists at zero drops
    install_proxy(reason_log)
    sample = ROOT / "scripts" / "corpus" / "sample.py"
    sys.argv = [str(sample), *sys.argv[1:]]
    runpy.run_path(str(sample), run_name="__main__")
PYEOF

cat > "$TOOLS/update_manifest.py" <<'PYEOF'
"""Rebuild MANIFEST.json for the Phase-1 corpus (idempotent, resumable).

Per language, from on-disk facts only:
- status (done / in_progress / error / pending),
- source, config, revision (the sampler state file, cross-checked against
  the first record of every shard),
- characters and documents (state file, cross-checked against the shard
  sidecars),
- shards: file name, bytes, sha256, sidecar counts, full-decode check
  (cached by size+mtime so finished shards are not re-read),
- documents dropped per decontamination rule (the driver's reason log:
  exact across resumes),
- skip counters of the final sampler invocation (short/junk/dup/seen),
- invocations, elapsed seconds (wall, pauses included) and paused seconds.

Usage: update_manifest.py [--out DIR] [--budget N] [--langs a,b,c]
"""
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("P1_ROOT",
                           Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(ROOT / "src"))
from microsplit import corpus  # noqa: E402

LANGS = "en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta".split()
FW2_REV = "af9c13333eb981300149d5ca60a8e9d659b276b9"
FINEWEB_REV = "9bb295ddab0e05d785b879661af7260fed5140fc"
INDEX_BYTES = 2209022671
INDEX_SENT_SHA = "c91ac0787e12f8f9da07ecc7f20566abf0a0f590301b4306575237509d10323d"
INDEX_DOC_SHA = "b6442582adc2962cf3107fae1b8b61f17b3c616aa07c136d179632ecaeb17a0c"

OUT = ROOT / "data" / "corpus" / "p1"
BUDGET = 100_000_000
args = sys.argv[1:]
while args:
    a = args.pop(0)
    if a == "--out":
        OUT = Path(args.pop(0))
    elif a == "--budget":
        BUDGET = int(args.pop(0))
    elif a == "--langs":
        LANGS = [x for x in re.split(r"[ ,]+", args.pop(0).strip()) if x]
    else:
        sys.exit(f"unknown argument {a}")


def utc(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def src_of(lang):
    return "fineweb" if lang == "en" else "fw2"


def cfg_of(lang):
    return "sample-10BT" if lang == "en" else corpus.FW2_CONFIG[lang]


def rev_of(lang):
    return FINEWEB_REV if lang == "en" else FW2_REV


def reasons_of(lang):
    counts = {"exact_doc": 0, "exact_sentence": 0, "ngram13": 0}
    p = OUT / f"decontam.{lang}.reasons"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[line.strip()] = counts.get(line.strip(), 0) + 1
    counts["total"] = sum(counts.values())
    return counts


def invocations_of(lang):
    p = OUT / "logs" / f"{lang}.invocations"
    n, wall, paused, first_ts, last_ts = 0, 0.0, 0.0, None, None
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            kv = dict(x.split("=", 1) for x in line.split() if "=" in x)
            n += 1
            wall += float(kv.get("wall", 0))
            paused += float(kv.get("paused", 0))
            last_ts = kv.get("ts")
            if first_ts is None:
                first_ts = last_ts
    sampler_elapsed = None
    se = OUT / "logs" / f"{lang}.sampler_elapsed"
    if se.exists():
        vals = [float(x) for x in se.read_text(encoding="utf-8").split() if x]
        if vals:
            sampler_elapsed = round(sum(vals), 2)
    return {"n": n, "wall_s": wall, "paused_s": paused,
            "first_ts": first_ts, "last_ts": last_ts,
            "sampler_elapsed_s": sampler_elapsed}


def old_shard_cache(manifest_path):
    cache = {}
    if manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            for e in old.get("languages", []):
                for s in e.get("shards", []):
                    cache[s["file"]] = s
        except Exception:
            pass
    return cache


def shard_entry(path, side, cached, lang, src, cfg, rev):
    prev = cached.get(path.name)
    st = path.stat()
    if prev and prev.get("bytes") == st.st_size and prev.get("mtime_ns") == st.st_mtime_ns:
        zst_ok = prev.get("zst_ok")
        sha = prev.get("sha256")
    else:
        zst_ok = corpus.ShardWriter.shard_ok(path)
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
    rec_ok, rec_note = True, ""
    try:
        first = next(corpus.iter_jsonl_zst(path), None)
        if first is None:
            rec_ok = False
            rec_note = "shard has no records"
        else:
            rec = first[1]
            for k, want in (("lang", lang), ("src", src),
                            ("cfg", cfg), ("rev", rev)):
                if rec.get(k) != want:
                    rec_ok = False
                    rec_note = f"first record {k}={rec.get(k)!r} != {want!r}"
            if "\n" in rec.get("text", ""):
                rec_ok = False
                rec_note = "first record text contains a newline"
    except Exception as exc:  # unreadable shard
        rec_ok = False
        rec_note = f"first record unreadable: {exc}"
    return {
        "file": path.name,
        "bytes": st.st_size,
        "sha256": sha,
        "n_docs": side["n_docs"],
        "n_chars": side["n_chars"],
        "zst_ok": bool(zst_ok),
        "first_record_ok": rec_ok,
        "first_record_note": rec_note,
        "mtime_ns": st.st_mtime_ns,
    }


manifest_path = OUT / "MANIFEST.json"
cached = old_shard_cache(manifest_path)
languages = []
for lang in LANGS:
    e_src, e_cfg, e_rev = src_of(lang), cfg_of(lang), rev_of(lang)
    state_path = OUT / f"state.{lang}.{e_src}.json"
    entry = {
        "lang": lang,
        "status": "pending",
        "source": e_src,
        "config": e_cfg,
        "revision": e_rev,
        "budget_chars": BUDGET,
        "chars": None,
        "documents": None,
        "shards": [],
        "decontam_dropped": reasons_of(lang),
        "skips_final_invocation": None,
        "invocations": None,
        "elapsed_s": None,
        "paused_s": None,
        "started_utc": None,
        "updated_utc": None,
        "consistent": None,
        "error": None,
    }
    inv = invocations_of(lang)
    entry["invocations"] = inv["n"] or None
    entry["elapsed_s"] = round(inv["wall_s"], 1) if inv["n"] else None
    entry["paused_s"] = round(inv["paused_s"], 1) if inv["n"] else None
    entry["sampler_elapsed_s"] = inv["sampler_elapsed_s"]
    if inv["first_ts"]:
        entry["started_utc"] = inv["first_ts"]
    if inv["last_ts"]:
        entry["updated_utc"] = inv["last_ts"]
    status_file = OUT / "logs" / f"{lang}.status"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        prefix = f"{lang}.{e_src}"
        shards = []
        for p in corpus.closed_shards(OUT, prefix):
            side = json.loads((p.parent / (p.name + ".json")).read_text())
            shards.append(shard_entry(p, side, cached,
                                      lang, e_src, e_cfg, e_rev))
        entry["chars"] = state.get("chars")
        entry["documents"] = state.get("n_docs_out")
        entry["shards"] = shards
        entry["skips_final_invocation"] = {
            "seen": state.get("seen"),
            "short": state.get("skipped_short"),
            "junk": state.get("skipped_junk"),
            "dup": state.get("skipped_dup"),
            "contaminated": state.get("skipped_contaminated"),
        }
        side_chars = sum(s["n_chars"] for s in shards)
        side_docs = sum(s["n_docs"] for s in shards)
        consistent = (
            side_chars == state.get("chars")
            and side_docs == state.get("n_docs_out")
            and all(s["zst_ok"] and s["first_record_ok"] for s in shards)
            and state.get("revision") == e_rev
            and state.get("config") == e_cfg
            and state.get("budget_chars") == BUDGET
        )
        entry["consistent"] = consistent
        done = (
            state.get("done")
            and state.get("chars", 0) >= BUDGET
            and consistent
        )
        if done:
            entry["status"] = "done"
        elif status_file.exists():
            entry["status"] = "error"
            entry["error"] = status_file.read_text(encoding="utf-8").strip()
        else:
            entry["status"] = "in_progress"
    elif status_file.exists():
        entry["status"] = "error"
        entry["error"] = status_file.read_text(encoding="utf-8").strip()
    languages.append(entry)

done_langs = [e for e in languages if e["status"] == "done"]
totals = {
    "languages_done": len(done_langs),
    "languages_total": len(LANGS),
    "chars": sum(e["chars"] or 0 for e in done_langs),
    "documents": sum(e["documents"] or 0 for e in done_langs),
    "elapsed_s": round(sum(e["elapsed_s"] or 0 for e in done_langs), 1),
    "paused_s": round(sum(e["paused_s"] or 0 for e in done_langs), 1),
    "sampler_elapsed_s": round(
        sum(e["sampler_elapsed_s"] or 0 for e in done_langs), 2
    ),
    "decontam_dropped": sum(
        e["decontam_dropped"]["total"] for e in done_langs
    ),
}
se_total = totals["sampler_elapsed_s"]
if se_total:
    totals["chars_per_s_sampler"] = round(totals["chars"] / se_total, 1)
if totals["elapsed_s"] and totals["elapsed_s"] > totals["paused_s"]:
    active_s = max(totals["elapsed_s"] - totals["paused_s"], 1e-9)
    totals["chars_per_s_active"] = round(totals["chars"] / active_s, 1)
manifest = {
    "written_at_utc": utc(time.time()),
    "driver": "scripts/desktop/build_p1_corpus.sh",
    "budget_chars_per_language": BUDGET,
    "sources": {
        "en": "HuggingFaceFW/fineweb (sample-10BT)",
        "other": "HuggingFaceFW/fineweb-2",
    },
    "revisions": {"fineweb": FINEWEB_REV, "fw2": FW2_REV},
    "decontam_index": {
        "bytes": INDEX_BYTES,
        "merged_sent_sha256": INDEX_SENT_SHA,
        "merged_doc_sha256": INDEX_DOC_SHA,
        "policy": "drop on exact doc, exact sentence or any 13-gram overlap "
                  "(results/corpus/CORPUS.md section 3)",
    },
    "policies": {
        "newline": "paragraph break -> one space (ja/zh: removed); stored "
                   "text contains no newline characters",
        "filters": "min 500 chars, non-letter fraction <= 0.25",
        "dedup": "xxh3_64 over stored text, per language and source",
        "shard_chars": 100_000_000,
    },
    "totals": totals,
    "languages": languages,
}
tmp = manifest_path.with_suffix(".json.tmp")
tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
tmp.replace(manifest_path)
for e in languages:
    print(
        f"{e['lang']}: {e['status']}"
        + (f" chars={e['chars']} docs={e['documents']}"
           f" inv={e['invocations']} elapsed_s={e['elapsed_s']}"
           f" dropped={e['decontam_dropped']['total']}"
           f" shards={len(e['shards'])} consistent={e['consistent']}"
           if e["chars"] is not None else "")
        + (f" error={e['error']}" if e["error"] else "")
    )
print(
    f"totals: {totals['languages_done']}/{totals['languages_total']} done, "
    f"{totals['chars']} chars, {totals['documents']} docs"
)
PYEOF
}

# Tests only: write the helper tools and exit (no venv, no index, no loop).
if [ "$WRITE_TOOLS_ONLY" = "1" ]; then
  write_tools
  echo "tools written to $TOOLS (--write-tools-only)"
  exit 0
fi

# --------------------------------------------------------------- checks --
check_env() {
  log "environment check (host $(hostname), ROOT=$ROOT)"
  [ -d "$ROOT/src/microsplit" ] || die "no $ROOT/src/microsplit (run inside the clone)"
  [ -f "$ROOT/scripts/corpus/sample.py" ] || die "no $ROOT/scripts/corpus/sample.py"
  [ -f "$ROOT/requirements/corpus.txt" ] || die "no $ROOT/requirements/corpus.txt"
  [ -x "$UV" ] || die "uv not found at $UV"
  if [ -x "$PY" ] && "$PY" -c "import datasets, zstandard, xxhash, numpy" 2>/dev/null; then
    log "venv ok: $("$PY" -c 'import datasets, numpy; print("datasets", datasets.__version__, "numpy", numpy.__version__)' 2>/dev/null)"
  else
    log "creating venv $ENVDIR with uv (Python 3.12, requirements/corpus.txt)"
    nice -n 19 "$UV" venv "$ENVDIR" --python 3.12 >>"$LOG" 2>&1 \
      || die "uv venv failed (see $LOG)"
    nice -n 19 "$UV" pip install --python "$PY" \
      -r "$ROOT/requirements/corpus.txt" >>"$LOG" 2>&1 \
      || die "uv pip install failed (see $LOG)"
    "$PY" -c "import datasets, zstandard, xxhash, numpy" 2>/dev/null \
      || die "venv import check failed"
    log "venv ready: $("$PY" -c 'import datasets, numpy; print("datasets", datasets.__version__, "numpy", numpy.__version__)' 2>/dev/null)"
  fi
  free_kb=$(df --output=avail -k "$ROOT" 2>/dev/null | tail -1 | tr -d ' ')
  [ -n "$free_kb" ] || free_kb=0
  log "disk: ${free_kb} kB free under $ROOT; MemAvailable now $(mem_gb) GB"
  [ "$free_kb" -ge 20000000 ] || die "only ${free_kb} kB free under $ROOT (need >= 20 GB)"
  log "clone HEAD: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
}

check_index() {
  log "index check: $INDEX must match the codeserver copy ($INDEX_BYTES bytes, $INDEX_FILES files)"
  try=0
  while :; do
    bytes=$(du -sb "$INDEX" 2>/dev/null | awk '{print $1}')
    bytes=${bytes:-0}
    if [ "$bytes" = "$INDEX_BYTES" ]; then
      nfiles=$(find "$INDEX" -type f 2>/dev/null | wc -l)
      ssha=$(sha256sum "$INDEX/merged.sent.npy" 2>/dev/null | awk '{print $1}')
      dsha=$(sha256sum "$INDEX/merged.doc.npy" 2>/dev/null | awk '{print $1}')
      if [ "$nfiles" = "$INDEX_FILES" ] \
         && [ "$ssha" = "$INDEX_SENT_SHA" ] && [ "$dsha" = "$INDEX_DOC_SHA" ]; then
        log "index copy complete and verified: $bytes bytes, $nfiles files, both merged npy sha256 match"
        break
      fi
      log "index size matches but content does not (files=$nfiles sent=$ssha doc=$dsha); retrying"
    else
      log "index copy at $bytes / $INDEX_BYTES bytes ($(awk -v b="$bytes" -v t="$INDEX_BYTES" 'BEGIN{printf "%.1f", 100*b/t}')%); waiting 300 s"
    fi
    try=$((try + 1))
    [ "$try" -ge 12 ] && die "index copy not complete/equal after 60 min ($bytes bytes)"
    sleep 300
  done
  nice -n 19 "$PY" "$TOOLS/check_index.py" "$INDEX" >>"$LOG" 2>&1 \
    || die "DecontamIndex failed to load from $INDEX (see $LOG)"
}

# ------------------------------------------------------------ memory guard --
wait_for_mem() {  # $1 = language (log tag)
  local m
  m=$(mem_kb)
  while [ -z "$m" ] || [ "$m" -lt "$MEM_MIN_KB" ]; do
    log "$1: MemAvailable ${m:-?} kB < $MEM_MIN_KB kB; not starting the sampler yet"
    sleep 60
    m=$(mem_kb)
  done
}

proc_state() { ps -o stat= -p "$1" 2>/dev/null | tr -d ' '; }

# Run one sampler invocation under the memory guard.
# $1 lang, $2 src, $3 revision; sets RC (exit code), WALL_S, PAUSED_S,
# STATE_MTIME (state file mtime after the invocation, 0 if absent).
run_sampler() {
  local lang="$1" src="$2" rev="$3"
  local langlog="$OUT/logs/$lang.log" reasonlog="$OUT/decontam.$lang.reasons"
  local spid paused=0 paused_total=0 pause_started=0 now m state
  local state_file="$OUT/state.$lang.$src.json"
  wait_for_mem "$lang"
  local t0
  t0=$(date +%s)
  printf '\n===== %s invocation %d %s =====\n' "$lang" "$attempt" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$langlog"
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    DECONTAM_REASON_LOG="$reasonlog" \
    nice -n 19 "$PY" "$TOOLS/sample_wrapped.py" \
      --lang "$lang" --out "$OUT" --chars "$CHARS" \
      --shard-chars 100000000 \
      --decontam-index "$INDEX" --on-contaminated drop --revision "$rev" \
      >>"$langlog" 2>&1 &
  spid=$!
  log "$lang: sampler pid $spid (nice 19, 1 thread, budget $CHARS chars)"
  while state=$(proc_state "$spid"); [ -n "$state" ] && [[ "$state" != Z* ]]; do
    if [ "$paused" -eq 0 ]; then sleep 60; else sleep 15; fi
    m=$(mem_kb)
    [ -n "$m" ] || m=0
    if [ "$m" -lt "$MEM_MIN_KB" ] && [ "$paused" -eq 0 ]; then
      pause_started=$(date +%s)
      if kill -STOP "$spid" 2>/dev/null; then
        paused=1
        log "$lang: MemAvailable ${m} kB < $MEM_MIN_KB kB -> SIGSTOP sampler $spid"
      fi
    elif [ "$m" -ge "$MEM_MIN_KB" ] && [ "$paused" -eq 1 ]; then
      now=$(date +%s)
      if kill -CONT "$spid" 2>/dev/null; then
        paused=0
        paused_total=$((paused_total + now - pause_started))
        log "$lang: MemAvailable ${m} kB >= $MEM_MIN_KB kB -> SIGCONT sampler $spid (was paused $((now - pause_started)) s)"
      fi
    fi
  done
  wait "$spid"
  RC=$?
  now=$(date +%s)
  WALL_S=$((now - t0))
  PAUSED_S=$paused_total
  STATE_MTIME=$(stat -c %Y "$state_file" 2>/dev/null || echo 0)
  printf 'ts=%s rc=%s wall=%s paused=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$RC" "$WALL_S" "$PAUSED_S" \
    >> "$OUT/logs/$lang.invocations"
}

build_manifest() {
  nice -n 19 "$PY" "$TOOLS/update_manifest.py" --out "$OUT" \
    --budget "$CHARS" --langs "$LANGS" 2>&1 \
    | tee -a "$LOG" || log "WARN: manifest update failed"
}

# ------------------------------------------------------------------ main --
log "=== Phase-1 corpus build starting (pid $$) ==="
log "languages: $LANGS"
log "budget: $CHARS chars/language; HF_HOME=$HF_HOME"
write_tools
check_env
check_index

for lang in $LANGS; do
  if [ "$lang" = "en" ]; then src="fineweb"; rev="$FINEWEB_REV"
  else src="fw2"; rev="$FW2_REV"; fi
  state="$OUT/state.$lang.$src.json"
  if [ -f "$state" ]; then
    eval "$("$PY" "$TOOLS/read_state.py" "$state")"
    if [ "$state_done" = "true" ] && [ "${state_chars:-0}" -ge "$CHARS" ] \
       && [ "$state_src" = "$src" ] && [ "${state_budget:-0}" = "$CHARS" ]; then
      log "$lang: already complete (${state_chars} chars, ${state_docs} docs); skipping"
      continue
    fi
    log "$lang: resuming (state: ${state_chars:-0} chars, done=$state_done)"
  fi
  if [ -f "$OUT/logs/$lang.status" ]; then
    log "$lang: clearing stale status file: $(cat "$OUT/logs/$lang.status")"
    rm -f "$OUT/logs/$lang.status"
  fi

  attempt=0; got=0; exhausted=0; mismatch=0; rc=""
  while [ "$attempt" -lt 3 ]; do
    attempt=$((attempt + 1))
    pre_mtime=$(stat -c %Y "$state" 2>/dev/null || echo 0)
    run_sampler "$lang" "$src" "$rev"
    rc="$RC"
    log "$lang: invocation $attempt rc=$rc wall=${WALL_S}s paused=${PAUSED_S}s"
    if [ ! -f "$state" ]; then
      log "$lang: no state file after invocation; sampler output tail:"
      tail -n 15 "$OUT/logs/$lang.log" | tee -a "$LOG"
      continue
    fi
    eval "$("$PY" "$TOOLS/read_state.py" "$state")"
    # sampler's own elapsed_s for this invocation; the state file is
    # rewritten by every invocation that actually samples (an early
    # return for a done state leaves it untouched), so append only then
    if [ "$rc" -eq 0 ] && [ "$STATE_MTIME" != "$pre_mtime" ]; then
      printf '%s\n' "${state_elapsed:-0}" >> "$OUT/logs/$lang.sampler_elapsed"
    fi
    if [ "$state_done" = "true" ] && [ "${state_chars:-0}" -ge "$CHARS" ]; then
      got=1
      break
    fi
    if [ "$rc" -eq 0 ]; then
      if [ "$state_done" = "true" ]; then
        # sample_documents short-circuits on state.done regardless of the
        # requested budget: this state was marked done below $CHARS
        mismatch=1
      else
        exhausted=1
      fi
      break
    fi
    log "$lang: sampler failed (rc=$rc); tail of logs/$lang.log:"
    tail -n 15 "$OUT/logs/$lang.log" | tee -a "$LOG"
  done

  if [ "$got" = "1" ]; then
    log "$lang: complete (${state_chars} chars, ${state_docs} docs, $attempt invocation(s))"
  elif [ "$mismatch" = "1" ]; then
    echo "state marked done at ${state_chars:-0} chars < requested $CHARS budget; sample_documents treats state.done as final - remove this language's state/shards/dedup files to resample" \
      > "$OUT/logs/$lang.status"
    log "$lang: STOPPED - state marked done at ${state_chars:-0} chars < requested $CHARS budget (sampler early-returns on done states); evidence in logs/$lang.log"
  elif [ "$exhausted" = "1" ]; then
    echo "source stream exhausted at ${state_chars:-0} chars < $CHARS budget (rc=0)" \
      > "$OUT/logs/$lang.status"
    log "$lang: STOPPED - stream exhausted at ${state_chars:-0} chars < $CHARS budget; evidence in logs/$lang.log; continuing with the next language"
  else
    echo "sampler failed after $attempt attempts (last rc=$rc)" \
      > "$OUT/logs/$lang.status"
    log "$lang: STOPPED - sampler failed after $attempt attempts (last rc=$rc); evidence in logs/$lang.log; continuing with the next language"
  fi
  build_manifest
done

build_manifest
log "=== build loop finished; MANIFEST.json at $OUT/MANIFEST.json ==="

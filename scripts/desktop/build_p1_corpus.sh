#!/usr/bin/env bash
# Corpus build driver for the desktop (Q20b, extended in Q21; decisions
# D10/D11 in docs/STATUS.md).
#
# Streams languages through scripts/corpus/sample.py (FineWeb sample-10BT
# for en, FineWeb-2 for the rest, HPLT v3 for --hplt languages),
# decontaminated with data/corpus/decontam and --on-contaminated drop,
# dataset revisions pinned (tools/plan.py, from
# results/corpus/config_sizes.json). The sampling pipeline itself is NOT
# modified: this driver only invokes it and observes it.
#
# Q21: ONE build for all 85 languages, several samplers in parallel.
#
#   --plan p1|full  p1 (default, the committed command): decision D10's
#                  20 Phase-1 languages, 100M characters each. full:
#                  all 85 languages of microsplit.corpus, each at its
#                  tier_budget() (200M high / 100M mid / 50M low; 9.6B
#                  characters). --langs/--chars still override the
#                  language list and the budgets.
#   --jobs N       up to N samplers at once (default 1), one language
#                  each, one thread each, longest budgets first (ties in
#                  plan order).
#   --mem-start-gb G  memory guard for STARTING: a new sampler starts
#                  only while MemAvailable is above G (default 1.5 GB)
#                  plus the largest sampler RSS seen so far (so a new
#                  sampler cannot eat the reserve even if it grows to
#                  the size of the biggest one already seen). Running
#                  samplers are NEVER signalled: Q20b's SIGSTOP guard
#                  is DROPPED (D11: a stopped process keeps its memory),
#                  so under memory pressure the driver only delays new
#                  starts. Every start/finish is logged with UTC time;
#                  each sampler's exit line carries its kernel-tracked
#                  peak RSS.
#   --shard-chars N  shard size passed to the sampler (default 100M).
#   --hplt LIST    languages to sample from HPLT v3 (WDS) instead of
#                  FineWeb-2: source/config/revision from
#                  microsplit.corpus.HPLT_CODES and sample.py's pinned
#                  manifest tag.
#   --p1-view DIR  also write DIR/p1_view.json, the Phase-1 prefix view:
#                  for the Phase-1 languages (D10's 20), a manifest of
#                  shard files plus a per-shard document-count CUT that
#                  selects the first 100M characters of each language's
#                  stream - whole documents, never splitting a
#                  document, no text copied - which the Phase-1
#                  training reads (tools/p1_view.py).
#
# Concurrency safety:
#   - one sampler per language at a time: tools/sample_wrapped.py flocks
#     locks/<lang>.lock for the sampler's whole lifetime. An orphaned
#     sampler of a killed driver keeps its lock, and a restarted driver
#     DEFERS that language (wrapper exit code 98 is a defer, not a
#     failed attempt) until the orphan exits; the language is then
#     found complete or resumed, never double-sampled.
#   - the manifest is rebuilt by one process at a time: flock on
#     manifest.lock, taken inside tools/update_manifest.py (and by
#     tools/p1_view.py), and it stays consistent after any
#     interleaving: state-file and sidecar reads retry briefly against
#     a concurrent writer, and MANIFEST.json is replaced atomically.
#     (sample.py's own run_manifest.json is NOT lock-protected - with
#     --jobs > 1 it may miss languages or interleave; MANIFEST.json is
#     the authoritative manifest.)
#   - resume after a kill: re-run the same command. Done languages are
#     skipped (state files); an interrupted language resumes mid-stream
#     (the sampler discards a torn trailing shard and rewinds the
#     dedup log); a language whose sampler fails 3 times, or whose
#     stream ends before the budget, gets logs/<lang>.status and the
#     build continues with the other languages (D10 policy).
#
# Counting proxy around DecontamIndex.measure (why it exists and why it
# is safe): the sampler's own stats record a single
# skipped_contaminated counter, not the drop reason per rule, but the
# manifest must report "documents dropped by each decontamination
# rule". The driver therefore runs the sampler through
# tools/sample_wrapped.py, which monkeypatches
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
# compares every written file byte for byte.
#
# Light-job rules: every sampler runs with OMP_NUM_THREADS=1
# MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1, nice -n 19. The driver never
# signals or kills anything (the SIGSTOP guard is gone; only flock and
# wait are used, on its own children).
#
# Tests-only environment hooks (never set for a real build):
#   MEMINFO_SRC        meminfo source for the guard (default /proc/meminfo)
#   P1_POLL_S          scheduler poll interval in seconds (default 15)
#   P1_INDEX           decontamination index path override
#   P1_SKIP_INDEX_CHECK=1  skip the PINS.sha256 verification
#   P1_PIN_RETRY_S     seconds between pin retries (default 300)
#   P1_PIN_MAX_TRIES   give up refusing to sample after N pin checks
#                      (default 12, i.e. 60 min at the default retry)
#   P1_MIN_NGRAMS      check_index.py's plausibility floor on the
#                      n-gram total (default 90,000,000)
#   P1_SAMPLER_CMD     sampler backend for tools/sample_wrapped.py
#                      (tests/fixtures/fake_sampler.py)
#
# Usage:
#   bash build_p1_corpus.sh [--root DIR] [--out DIR] [--plan p1|full]
#                           [--langs L1,L2,...] [--chars N] [--jobs N]
#                           [--mem-start-gb G] [--shard-chars N]
#                           [--hplt L1,L2,...] [--p1-view DIR]
#                           [--index DIR] [--write-tools-only]
#
# Full build, all 85 languages (desktop, after G0c finishes; launched by
# the lead; see results/corpus/FULL_CORPUS.md):
#   tmux new-session -d -s corpus \
#     'bash /home/richard/p1_driver/build_p1_corpus.sh \
#      --root /home/richard/sat-cascade-src --plan full --jobs 4 \
#      --out /home/richard/sat-cascade-src/data/corpus/full \
#      --p1-view /home/richard/sat-cascade-src/data/corpus/p1_view'
#
# Check build (small, codeserver):
#   bash scripts/desktop/build_p1_corpus.sh --root /home/richard/sat-cascade \
#     --out data/corpus/q21_check --plan full --langs en,ta,yo --hplt yo \
#     --chars 1000000 --jobs 2 --shard-chars 500000
#
# Outputs under the output directory:
#   build.log                UTC-timestamped driver log (also on stdout)
#   MANIFEST.json            per-language manifest, rebuilt after each language
#   <lang>.<src>-*.jsonl.zst shard files + .json sidecars (the corpus)
#   state.<lang>.<src>.json  sampler state (chars, docs, revision, skips)
#   <lang>.<src>.dedup.bin   append-only dedup hash log
#   decontam.<lang>.reasons  one drop reason per contaminated document
#   logs/<lang>.log          sampler stdout/stderr per invocation
#   logs/<lang>.invocations  one line per reaped invocation
#                            (ts, rc, wall, peak_rss_kb)
#   logs/<lang>.sampler_elapsed  sampler-internal seconds, one per line
#   logs/<lang>.status       set when a language is given up
#   locks/<lang>.lock        per-language sampler lock (flock)
#   locks/<lang>.pid         pid of the running sampler child
#   manifest.lock            serializes manifest rebuilds / view writes
#   build.lock               only one driver per output directory
#   tools/                   helper scripts written by this driver
set -uo pipefail

# ---------------------------------------------------------------- options --
usage() {
  cat <<'EOF'
usage: build_p1_corpus.sh [--root DIR] [--out DIR] [--plan p1|full]
                          [--langs L1,L2,...] [--chars N] [--jobs N]
                          [--mem-start-gb G] [--shard-chars N]
                          [--hplt L1,L2,...] [--p1-view DIR]
                          [--index DIR] [--write-tools-only]

  --root DIR          clone to run against (default: $P1_ROOT, else the
                      clone containing this script, else
                      /home/richard/sat-cascade-src)
  --out DIR           output directory (default: <root>/data/corpus/p1;
                      relative paths resolve against the clone root)
  --plan p1|full      p1 (default): decision D10's 20 Phase-1 languages,
                      100,000,000 chars each. full: all 85 languages, each
                      at its microsplit corpus tier budget (200M/100M/50M)
  --langs LIST        languages, comma- or space-separated (default: the
                      plan's languages, in the plan's order)
  --chars N           characters per language (default: the plan's
                      per-language budget)
  --jobs N            samplers running at once, one language each
                      (default 1), longest budgets first
  --mem-start-gb G    a new sampler starts only while MemAvailable is
                      above G plus the largest sampler RSS seen so far
                      (default 1.5; running samplers are never signalled)
  --shard-chars N     output shard size (default 100000000)
  --hplt LIST         languages to sample from HPLT v3 instead of
                      FineWeb-2
  --p1-view DIR       also write the Phase-1 prefix view (first 100M
                      chars per Phase-1 language, cut at a document
                      boundary) as DIR/p1_view.json
  --index DIR         decontamination index directory (default:
                      <root>/data/corpus/decontam). Whichever index is
                      used, its directory must contain PINS.sha256
                      (see below); an index without pins is refused.
                      --index only changes WHICH pinned index is used.
  --write-tools-only  (tests only) write tools/ into --out and exit
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPT_ROOT="${P1_ROOT:-}"
OPT_OUT=""
OPT_LANGS=""
OPT_CHARS=""
OPT_PLAN="p1"
OPT_JOBS=1
OPT_MEM_START_GB=1.5
OPT_SHARD_CHARS=100000000
OPT_HPLT=""
OPT_P1VIEW=""
OPT_INDEX=""
WRITE_TOOLS_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --root)   [ $# -ge 2 ] || { echo "--root needs a value" >&2; exit 2; }
              OPT_ROOT="$2"; shift 2 ;;
    --out)    [ $# -ge 2 ] || { echo "--out needs a value" >&2; exit 2; }
              OPT_OUT="$2"; shift 2 ;;
    --index)  [ $# -ge 2 ] || { echo "--index needs a value" >&2; exit 2; }
              OPT_INDEX="$2"; shift 2 ;;
    --langs)  [ $# -ge 2 ] || { echo "--langs needs a value" >&2; exit 2; }
              OPT_LANGS="$(printf '%s\n' "$2" | tr ',' ' ')"; shift 2 ;;
    --chars)  [ $# -ge 2 ] || { echo "--chars needs a value" >&2; exit 2; }
              OPT_CHARS="$2"; shift 2 ;;
    --plan)   [ $# -ge 2 ] || { echo "--plan needs a value" >&2; exit 2; }
              OPT_PLAN="$2"; shift 2 ;;
    --jobs)   [ $# -ge 2 ] || { echo "--jobs needs a value" >&2; exit 2; }
              OPT_JOBS="$2"; shift 2 ;;
    --mem-start-gb)
              [ $# -ge 2 ] || { echo "--mem-start-gb needs a value" >&2; exit 2; }
              OPT_MEM_START_GB="$2"; shift 2 ;;
    --shard-chars)
              [ $# -ge 2 ] || { echo "--shard-chars needs a value" >&2; exit 2; }
              OPT_SHARD_CHARS="$2"; shift 2 ;;
    --hplt)   [ $# -ge 2 ] || { echo "--hplt needs a value" >&2; exit 2; }
              OPT_HPLT="$(printf '%s\n' "$2" | tr ',' ' ')"; shift 2 ;;
    --p1-view)
              [ $# -ge 2 ] || { echo "--p1-view needs a value" >&2; exit 2; }
              OPT_P1VIEW="$2"; shift 2 ;;
    --write-tools-only) WRITE_TOOLS_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done
case "$OPT_PLAN" in
  p1|full) : ;;
  *) printf 'invalid --plan: %s (p1 or full)\n' "$OPT_PLAN" >&2; exit 2 ;;
esac
case "$OPT_CHARS" in
  '') : ;;
  ''|*[!0-9]*) printf 'invalid --chars: %s\n' "$OPT_CHARS" >&2; exit 2 ;;
esac
case "$OPT_JOBS" in
  ''|*[!0-9]*|0) printf 'invalid --jobs: %s\n' "$OPT_JOBS" >&2; exit 2 ;;
esac
case "$OPT_SHARD_CHARS" in
  ''|*[!0-9]*|0) printf 'invalid --shard-chars: %s\n' "$OPT_SHARD_CHARS" >&2; exit 2 ;;
esac
case "$OPT_MEM_START_GB" in
  ''|*[!0-9.]*|.*|*.) printf 'invalid --mem-start-gb: %s\n' "$OPT_MEM_START_GB" >&2; exit 2 ;;
esac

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
if [ -n "$OPT_INDEX" ]; then
  case "$OPT_INDEX" in
    /*) INDEX="$OPT_INDEX" ;;
    *)  INDEX="$ROOT/$OPT_INDEX" ;;
  esac
else
  INDEX="${P1_INDEX:-$ROOT/data/corpus/decontam}"
fi
LOG="$OUT/build.log"
TOOLS="$OUT/tools"
ENVDIR="$ROOT/envs/corpus"
PY="$ENVDIR/bin/python"
UV="$HOME/.local/bin/uv"
MEMINFO_SRC="${MEMINFO_SRC:-/proc/meminfo}"   # overridable for tests only
POLL_S="${P1_POLL_S:-15}"                     # scheduler poll interval
MEM_START_KB=$(awk -v g="$OPT_MEM_START_GB" 'BEGIN{printf "%d", g*1048576}')

# Hugging Face cache on the desktop (sample.py would default it into the
# project data dir; the task pins it to the user cache).
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER=0 UV_HTTP_TIMEOUT=600

# Decontamination index integrity (R2 minor 6): the sha256 of ALL THREE
# merged arrays (merged.ngrams.npy, merged.sent.npy, merged.doc.npy)
# must match the pin file $INDEX/PINS.sha256 - written by the lead after
# every index rebuild, in sha256sum format, from the machine that builds
# it:
#   cd <index dir> && sha256sum merged.ngrams.npy merged.sent.npy \
#       merged.doc.npy > PINS.sha256
# The driver refuses to sample if the pin file is missing (the index
# was not rebuilt through the pinning step, or the copy is incomplete)
# or if any of the three arrays mismatches its pin (the n-gram array is
# the main protection; before Q22 it was covered only by a total-bytes
# check). The pin file travels with the index, so the check applies to
# --index copies exactly like the default one; a copy still being
# transferred is retried (P1_PIN_MAX_TRIES x P1_PIN_RETRY_S, defaults
# 12 x 300 s).
PINS_NAME="PINS.sha256"

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }
die() { log "FATAL: $*"; exit 1; }

mem_kb() { awk '/^MemAvailable:/{print $2}' "$MEMINFO_SRC" 2>/dev/null; }
mem_gb() { awk '/^MemAvailable:/{printf "%.1f", $2/1048576}' "$MEMINFO_SRC" 2>/dev/null; }

mkdir -p "$OUT" "$OUT/logs" "$OUT/locks" "$TOOLS"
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
import time

# A build lock may be held by an orphaned sampler that is rewriting the
# state file exactly now; retry instead of reading a torn file.
d = {}
for attempt in range(4):
    try:
        d = json.loads(open(sys.argv[1], encoding="utf-8").read())
        break
    except Exception:
        if attempt < 3:
            time.sleep(0.2)
print(f"state_done={str(d.get('done')).lower()}")
print(f"state_chars={d.get('chars', 0)}")
print(f"state_docs={d.get('n_docs_out', 0)}")
print(f"state_rev={d.get('revision', '')}")
print(f"state_cfg={d.get('config', '')}")
print(f"state_src={d.get('source', '')}")
print(f"state_budget={d.get('budget_chars', 0)}")
print(f"state_elapsed={d.get('elapsed_s', 0)}")
PYEOF

cat > "$TOOLS/check_pins.py" <<'PYEOF'
"""Verify the index's three merged arrays against PINS.sha256 (R2 minor 6).

Usage: check_pins.py <index dir> <pins file>
Exit 0 iff the pin file parses and merged.ngrams.npy, merged.sent.npy
and merged.doc.npy each have an entry whose sha256 matches. Any missing
entry, unparsable line, unreadable file or mismatch -> exit 1 with one
line per problem on stdout.
"""
import hashlib
import sys
from pathlib import Path

WANTED = ("merged.ngrams.npy", "merged.sent.npy", "merged.doc.npy")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    index_dir, pins_file = Path(sys.argv[1]), Path(sys.argv[2])
    pins: dict[str, str] = {}
    problems: list[str] = []
    for line in pins_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            problems.append(f"unparsable pin line: {line!r}")
            continue
        digest, name = parts[0].lower(), parts[1].strip().lstrip("*")
        pins[Path(name).name] = digest
    for name in WANTED:
        if name not in pins:
            problems.append(f"{name}: no entry in {pins_file.name}")
            continue
        path = index_dir / name
        if not path.is_file():
            problems.append(f"{name}: missing from {index_dir}")
            continue
        actual = sha256_of(path)
        if actual != pins[name]:
            problems.append(
                f"{name}: sha256 {actual} != pin {pins[name]}")
    if problems:
        print(f"{pins_file}: {len(problems)} problem(s)")
        for p in problems:
            print(f"  {p}")
        return 1
    print(f"{pins_file}: all three merged arrays match their pins")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PYEOF

cat > "$TOOLS/check_index.py" <<'PYEOF'
"""Load the decontamination index and print its totals (memmap only)."""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("P1_ROOT") or next(
    (p for p in Path(__file__).resolve().parents
     if (p / "src" / "microsplit").is_dir()), "/nonexistent"))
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
# real builds hold > 90M n-gram hashes; tests lower the bar with
# P1_MIN_NGRAMS (their synthetic indexes are tiny)
min_ngrams = int(os.environ.get("P1_MIN_NGRAMS", "90000000"))
assert int(t.get("n_ngrams", 0)) > min_ngrams, (
    f"index implausibly small ({t.get('n_ngrams')} n-gram hashes "
    f"<= {min_ngrams})"
)
PYEOF

cat > "$TOOLS/plan.py" <<'PYEOF'
"""Resolve the build plan for build_p1_corpus.sh.

One source of truth for the language list, the per-language character
budget, the source, the config and the pinned dataset revision - used by
the driver (its work list), the sampler invocation and the manifest
(tools/update_manifest.py imports this module; tools/p1_view.py uses the
source map and the Phase-1 list).

  --plan p1   (default) decision D10's 20 Phase-1 languages, 100,000,000
              characters each (the committed Phase-1 build).
  --plan full all 85 SAT languages, each at microsplit.corpus.tier_budget()
              (high 200M / mid 100M / low 50M; 9.6B characters in total).
  --langs L   restrict/override the list (any SAT codes, order kept).
              Budgets still come from the plan.
  --hplt L    languages (non-en) to sample from HPLT v3 instead of
              FineWeb-2: source hplt, config from HPLT_CODES, revision
              the pinned manifest tag (as in scripts/corpus/sample.py).

Prints one line per language:
  <lang> <budget> <source> <config> <revision>
--print-p1-langs prints the Phase-1 language list (one line) instead.
Exits 2 on unknown languages or invalid combinations.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("P1_ROOT") or next(
    (p for p in Path(__file__).resolve().parents
     if (p / "src" / "microsplit").is_dir()), "/nonexistent"))
sys.path.insert(0, str(ROOT / "src"))
from microsplit import corpus  # noqa: E402

P1_LANGS = ("en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi"
            " ta").split()
P1_BUDGET = 100_000_000
# Dataset revisions, pinned to results/corpus/config_sizes.json
# (fw2_revision / fineweb_revision).
FW2_REV = "af9c13333eb981300149d5ca60a8e9d659b276b9"
FINEWEB_REV = "9bb295ddab0e05d785b879661af7260fed5140fc"
HPLT_REV = "v3.0-manifest"   # sample.py's pinned tag for --source hplt


def resolve(plan, langs, hplt):
    """Ordered [(lang, budget, source, config, revision), ...]."""
    base = list(P1_LANGS) if plan == "p1" else list(corpus.SAT_LANGUAGES)
    order = list(langs) if langs else base
    hplt = set(hplt or [])
    out = []
    for lang in order:
        if lang not in corpus.SAT_LANGUAGES:
            raise SystemExit(f"unknown SaT language {lang}")
        budget = P1_BUDGET if plan == "p1" else corpus.tier_budget(lang)
        if lang == "en":
            if lang in hplt:
                raise SystemExit("en has no HPLT source (use FineWeb)")
            out.append((lang, budget, "fineweb", "sample-10BT",
                        FINEWEB_REV))
        elif lang in hplt:
            out.append((lang, budget, "hplt",
                        "+".join(corpus.HPLT_CODES[lang]), HPLT_REV))
        else:
            out.append((lang, budget, "fw2", corpus.FW2_CONFIG[lang],
                        FW2_REV))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", choices=["p1", "full"], default="p1")
    ap.add_argument("--langs", default="")
    ap.add_argument("--hplt", default="")
    ap.add_argument("--print-p1-langs", action="store_true")
    args = ap.parse_args()
    if args.print_p1_langs:
        print(" ".join(P1_LANGS))
        return
    langs = [x for x in args.langs.replace(",", " ").split() if x]
    hplt = [x for x in args.hplt.replace(",", " ").split() if x]
    for lang, budget, source, config, rev in resolve(args.plan, langs, hplt):
        print(f"{lang} {budget} {source} {config} {rev}")


if __name__ == "__main__":
    sys.exit(main())
PYEOF

cat > "$TOOLS/sample_wrapped.py" <<'PYEOF'
"""Run ONE sampler invocation under the per-language lock, with the
decontamination counting proxy, and report the sampler's exit code and
kernel-tracked peak RSS.

Order of operations (all before any sampling happens):
1. Parse --lang/--out from argv.
2. flock(LOCK_EX|LOCK_NB) $out/locks/<lang>.lock and hold it for the
   whole run: the forked sampler inherits the same open file
   description, so the lock lives exactly as long as the sampler
   process - an orphaned sampler of a killed driver keeps it. If the
   lock is held, exit 98 WITHOUT touching the corpus, so the driver
   defers the language instead of counting a failed attempt.
3. Install the counting proxy around DecontamIndex.measure (unchanged
   from Q20b: sampling behaviour, drop decisions and stored bytes are
   byte-identical to a plain sample.py invocation; the reason log is
   exact across resumes).
4. fork(); the child runs the sampler backend (scripts/corpus/sample.py,
   or $P1_SAMPLER_CMD - tests only, the synthetic fixture) and ends in
   os._exit(); the parent waitpid()s it and prints
       SAMPLER_EXIT rc=<rc> peak_rss_kb=<ru_maxrss>
   from resource.getrusage(RUSAGE_CHILDREN): the kernel's exact peak RSS
   of the sampler, immune to sample.py's os._exit(0).
5. The child's pid is written to $out/locks/<lang>.pid (the driver's
   RSS polling reads /proc/<pid>/status of the actual sampler).

As a module: install_proxy(reason_log) patches
microsplit.corpus.DecontamIndex.__init__ and returns a restore() callable.
"""
import fcntl
import os
import resource
import runpy
import sys
from pathlib import Path

ROOT = Path(os.environ.get("P1_ROOT") or next(
    (p for p in Path(__file__).resolve().parents
     if (p / "src" / "microsplit").is_dir()), "/nonexistent"))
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


def _argv_value(flag):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


if __name__ == "__main__":
    lang = _argv_value("--lang")
    out = _argv_value("--out")
    if not lang or not out:
        sys.exit("sample_wrapped.py: --lang and --out are required")
    out = Path(out)
    lock_dir = out / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{lang}.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"P1_LOCK_HELD {lang}: another sampler holds {lock_path}; "
              "not touching the corpus")
        sys.exit(98)
    reason_log = os.environ.get("DECONTAM_REASON_LOG")
    if reason_log:
        open(reason_log, "a", encoding="utf-8").close()  # exists at 0 drops
        install_proxy(reason_log)
    backend = os.environ.get("P1_SAMPLER_CMD") or str(
        ROOT / "scripts" / "corpus" / "sample.py")
    sys.argv = [backend, *sys.argv[1:]]
    pid = os.fork()
    if pid == 0:
        # the sampler child; sample.py ends in os._exit(0), so nothing
        # here may run after the backend
        try:
            runpy.run_path(backend, run_name="__main__")
            os._exit(0)
        except SystemExit as exc:
            os._exit(exc.code if isinstance(exc.code, int)
                     else (0 if exc.code is None else 1))
        except BaseException:
            os._exit(1)
    pid_path = lock_dir / f"{lang}.pid"
    pid_path.write_text(f"{pid}\n", encoding="utf-8")
    print(f"SAMPLER_START pid={pid} backend={Path(backend).name}")
    _, status = os.waitpid(pid, 0)
    rc = os.waitstatus_to_exitcode(status)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss  # kB
    pid_path.unlink(missing_ok=True)
    print(f"SAMPLER_EXIT rc={rc} peak_rss_kb={peak}")
    sys.exit(rc)
PYEOF

cat > "$TOOLS/update_manifest.py" <<'PYEOF'
"""Rebuild MANIFEST.json for the corpus (idempotent, resumable).

Q20b semantics, plus the Q21 changes:
- per-language budgets (--budgets lang=chars,...; --budget N is still
  accepted as the uniform shorthand),
- the source map (en -> fineweb, --hplt languages -> hplt/HPLT_CODES,
  everything else fw2) comes from tools/plan.py - the same map the
  driver planned with; a language's state file overrides the expected
  source/config/revision and any mismatch is reported,
- the rebuild holds flock on manifest.lock, so concurrent rebuilds
  (this driver, a manual rebuild, the p1-view tool) are serialized and
  the manifest stays consistent after any interleaving,
- reads of state files and shard sidecars retry briefly: a rebuild may
  race a sampler's writes and must never act on a torn file,
- per-language peak RSS (max over invocations) and chars/s,
- the decontam_index block records the lead's PINS.sha256 (the three
  merged-array sha256 pins and the index size) when --index is given
  (the driver passes it; R2 minor 6 - the driver itself refuses to
  sample unless the pins match).

Usage: update_manifest.py --out DIR [--budget N | --budgets l=N,...]
                          [--langs a,b,c] [--hplt a,b] [--index DIR]
"""
import fcntl
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("P1_ROOT") or next(
    (p for p in Path(__file__).resolve().parents
     if (p / "src" / "microsplit").is_dir()), "/nonexistent"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from microsplit import corpus  # noqa: E402
import plan  # noqa: E402

OUT = None
BUDGETS = {}
UNIFORM_BUDGET = None
LANGS = []
HPLT = set()
INDEX = None
args = sys.argv[1:]
while args:
    a = args.pop(0)
    if a == "--out":
        OUT = Path(args.pop(0))
    elif a == "--budget":
        UNIFORM_BUDGET = int(args.pop(0))
    elif a == "--budgets":
        for kv in args.pop(0).split(","):
            if kv:
                k, v = kv.split("=")
                BUDGETS[k] = int(v)
    elif a == "--langs":
        LANGS = [x for x in re.split(r"[ ,]+", args.pop(0).strip()) if x]
    elif a == "--hplt":
        HPLT = {x for x in re.split(r"[ ,]+", args.pop(0).strip()) if x}
    elif a == "--index":
        INDEX = Path(args.pop(0))
    else:
        sys.exit(f"unknown argument {a}")
if OUT is None:
    sys.exit("--out is required")
if UNIFORM_BUDGET is not None and not BUDGETS:
    BUDGETS = {lang: UNIFORM_BUDGET for lang in LANGS}
if not LANGS:
    sys.exit("--langs is required")


def utc(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def read_json_retry(path, tries=5, delay=0.15):
    """Read JSON, retrying against a concurrent writer (torn read)."""
    for i in range(tries):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(delay)


# the source map from the plan (budgets here are the tier budgets; the
# manifest's expected budget comes from --budgets/--budget)
SRC_MAP = {}
for _lang, _b, _src, _cfg, _rev in plan.resolve("full", LANGS, HPLT):
    SRC_MAP[_lang] = (_src, _cfg, _rev)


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
    n, wall, paused, peak, first_ts, last_ts = 0, 0.0, 0.0, 0, None, None
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            kv = dict(x.split("=", 1) for x in line.split() if "=" in x)
            n += 1
            wall += float(kv.get("wall", 0))
            paused += float(kv.get("paused", 0))
            peak = max(peak, int(kv.get("peak_rss_kb", 0) or 0))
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
            "peak_rss_kb": peak or None,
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
    if prev and prev.get("bytes") == st.st_size \
            and prev.get("mtime_ns") == st.st_mtime_ns:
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


def read_pins(index_dir):
    """PINS.sha256 (sha256sum format) -> the three merged-array pins and
    the index size; {} with a note when the pin file is unreadable (the
    driver already refused to sample in that case; the manifest only
    reports)."""
    block = {}
    pins = Path(index_dir) / "PINS.sha256"
    try:
        lines = pins.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        return {"pins_error": f"unreadable: {exc}"}
    for line in lines:
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            block[Path(parts[1].strip().lstrip("*")).stem.replace(".", "_")
                  + "_sha256"] = parts[0].lower()
    total = 0
    for p in Path(index_dir).rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    block["index_bytes"] = total
    return block


def decontam_index_block():
    """The manifest's record of the index the driver verified (R2 minor
    6): the pin file path, the three merged-array sha256 pins and the
    index size, plus the drop policy."""
    block = {
        "policy": "drop on exact doc, exact sentence or any 13-gram "
                  "overlap (results/corpus/CORPUS.md section 3)",
        "pins": None,
        "note": "--index was not given to update_manifest.py; the driver "
                "passes it and itself refuses to sample unless "
                "PINS.sha256 matches all three merged arrays",
    }
    if INDEX:
        block["pins"] = str((INDEX / "PINS.sha256").resolve())
        block.pop("note", None)
        block.update(read_pins(INDEX))
    return block


manifest_path = OUT / "MANIFEST.json"
lock_fh = open(OUT / "manifest.lock", "a")
fcntl.flock(lock_fh, fcntl.LOCK_EX)   # one rebuild at a time
cached = old_shard_cache(manifest_path)
languages = []
for lang in LANGS:
    e_src, e_cfg, e_rev = SRC_MAP[lang]
    budget = BUDGETS.get(lang)
    state_path = OUT / f"state.{lang}.{e_src}.json"
    entry = {
        "lang": lang,
        "status": "pending",
        "source": e_src,
        "config": e_cfg,
        "revision": e_rev,
        "budget_chars": budget,
        "chars": None,
        "documents": None,
        "shards": [],
        "decontam_dropped": reasons_of(lang),
        "skips_final_invocation": None,
        "invocations": None,
        "elapsed_s": None,
        "paused_s": None,
        "peak_rss_kb": None,
        "sampler_elapsed_s": None,
        "chars_per_s": None,
        "started_utc": None,
        "updated_utc": None,
        "consistent": None,
        "error": None,
    }
    inv = invocations_of(lang)
    entry["invocations"] = inv["n"] or None
    entry["elapsed_s"] = round(inv["wall_s"], 1) if inv["n"] else None
    entry["paused_s"] = round(inv["paused_s"], 1) if inv["n"] else None
    entry["peak_rss_kb"] = inv["peak_rss_kb"]
    entry["sampler_elapsed_s"] = inv["sampler_elapsed_s"]
    if inv["first_ts"]:
        entry["started_utc"] = inv["first_ts"]
    if inv["last_ts"]:
        entry["updated_utc"] = inv["last_ts"]
    status_file = OUT / "logs" / f"{lang}.status"
    if state_path.exists():
        try:
            state = read_json_retry(state_path)
        except Exception as exc:
            entry["status"] = "in_progress"
            entry["error"] = f"state file unreadable: {exc}"
            entry["consistent"] = False
            languages.append(entry)
            continue
        # the state file is the on-disk truth for this language
        if state.get("source"):
            entry["source"] = state["source"]
        if state.get("config"):
            entry["config"] = state["config"]
        if state.get("revision"):
            entry["revision"] = state["revision"]
        prefix = f"{lang}.{entry['source']}"
        shards = []
        for p in corpus.closed_shards(OUT, prefix):
            try:
                side = read_json_retry(p.parent / (p.name + ".json"))
                shards.append(shard_entry(p, side, cached, lang,
                                          entry["source"], entry["config"],
                                          entry["revision"]))
            except Exception as exc:
                shards.append({
                    "file": p.name, "bytes": -1, "sha256": None,
                    "n_docs": 0, "n_chars": 0, "zst_ok": False,
                    "first_record_ok": False,
                    "first_record_note": f"sidecar unreadable: {exc}",
                    "mtime_ns": 0,
                })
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
            and state.get("source") == e_src
            and state.get("budget_chars") == budget
        )
        entry["consistent"] = consistent
        done = (
            state.get("done")
            and state.get("chars", 0) >= (budget or 0)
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
    if entry["status"] == "done" and entry["sampler_elapsed_s"]:
        entry["chars_per_s"] = round(
            entry["chars"] / entry["sampler_elapsed_s"], 1)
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
    "budgets": dict(BUDGETS),
    "sources": {
        "en": "HuggingFaceFW/fineweb (sample-10BT)",
        "fw2": "HuggingFaceFW/fineweb-2",
        "hplt": "HPLT v3.0 sorted WDS (data.hplt-project.org)",
    },
    "revisions": {"fineweb": plan.FINEWEB_REV, "fw2": plan.FW2_REV,
                  "hplt": plan.HPLT_REV},
    "decontam_index": decontam_index_block(),
    "policies": {
        "newline": "paragraph break -> one space (ja/zh: removed); stored "
                   "text contains no newline characters",
        "filters": "min 500 chars, non-letter fraction <= 0.25",
        "dedup": "xxh3_64 over stored text, per language and source",
        "shard_chars": 100_000_000,
        "memory_guard": "start-only: new samplers wait while MemAvailable "
                        "< mem_start_gb + max sampler RSS; running "
                        "samplers are never signalled",
    },
    "totals": totals,
    "languages": languages,
}
vals = set(BUDGETS.values())
if len(vals) == 1 and None not in vals:
    manifest["budget_chars_per_language"] = next(iter(vals))
tmp = manifest_path.with_suffix(".json.tmp")
tmp.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
tmp.replace(manifest_path)
for e in languages:
    print(
        f"{e['lang']}: {e['status']}"
        + (f" chars={e['chars']} docs={e['documents']}"
           f" inv={e['invocations']} elapsed_s={e['elapsed_s']}"
           f" peak_rss_kb={e['peak_rss_kb']}"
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

cat > "$TOOLS/p1_view.py" <<'PYEOF'
"""Write the Phase-1 prefix view of a corpus (no text is copied).

Phase 1 trains on the first --chars (default 100,000,000) characters of
each Phase-1 language's stream (decision D10's 20 languages). This tool
selects that prefix as a JSON manifest of shard FILES plus a per-shard
document-count CUT that the Phase-1 reader applies while reading the
same corpus directory:

  for each entry in languages[lang]["shards"] (in order):
      read corpus_dir / entry["file"] and take the first
      entry["docs_view"] documents (microsplit.corpus.iter_jsonl_zst)

The cut is defined on WHOLE DOCUMENTS: the smallest prefix of documents
whose cumulative character count reaches the request; the document that
crosses the boundary is included in full (a document is never split), so
the view holds between --chars and --chars + max_document_chars
characters ("within one document"). Only closed shards (with a sidecar)
are referenced, so a shard being written right now is never included; if
a language's corpus is shorter than the request, all of its closed
shards are included and the entry is marked complete=false.

Holds the same manifest.lock as tools/update_manifest.py, so a rebuild
and a view write cannot interleave.

Usage: p1_view.py --corpus DIR --out FILE [--chars N] [--langs a,b,c]
"""
import argparse
import fcntl
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("P1_ROOT") or next(
    (p for p in Path(__file__).resolve().parents
     if (p / "src" / "microsplit").is_dir()), "/nonexistent"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from microsplit import corpus  # noqa: E402
import plan  # noqa: E402


def read_json_retry(path, tries=5, delay=0.15):
    for i in range(tries):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(delay)


def view_language(corpus_dir, lang, chars):
    src, cfg, rev = plan.resolve("full", [lang], [])[0][2:]
    state_path = corpus_dir / f"state.{lang}.{src}.json"
    state = None
    if state_path.exists():
        try:
            state = read_json_retry(state_path)
        except Exception:
            state = None
    if state and state.get("source"):
        src = state["source"]   # the corpus's actual source
    entry = {
        "lang": lang,
        "source": src,
        "requested_chars": chars,
        "chars_view": 0,
        "docs_view": 0,
        "complete": False,
        "corpus_chars": state.get("chars") if state else None,
        "state_done": bool(state.get("done")) if state else None,
        "shards": [],
    }
    shards = corpus.closed_shards(corpus_dir, f"{lang}.{src}")
    if not shards:
        entry["note"] = "no closed shards"
        return entry
    total = 0
    first_record = None
    for path in shards:
        side = read_json_retry(path.parent / (path.name + ".json"))
        docs_view, chars_view = 0, 0
        cut = False
        for _, rec in corpus.iter_jsonl_zst(path):
            if first_record is None:
                first_record = rec
            docs_view += 1
            chars_view += rec["n"]
            total += rec["n"]
            if total >= chars:
                cut = True
                break
        entry["shards"].append({
            "file": path.name,
            "docs_total": side["n_docs"],
            "chars_total": side["n_chars"],
            "docs_view": docs_view,
            "chars_view": chars_view,
        })
        if cut:
            break
    entry["chars_view"] = total
    entry["docs_view"] = sum(s["docs_view"] for s in entry["shards"])
    entry["complete"] = total >= chars
    if first_record is not None:
        entry["config"] = first_record.get("cfg")
        entry["revision"] = first_record.get("rev")
    if state and state.get("config"):
        entry["config"] = state["config"]
        entry["revision"] = state["revision"]
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path,
                    help="output JSON file (written atomically)")
    ap.add_argument("--chars", type=int, default=100_000_000)
    ap.add_argument("--langs", default="",
                    help="restrict to these Phase-1 languages")
    args = ap.parse_args()
    if args.chars <= 0:
        sys.exit("--chars must be positive")
    wanted = [x for x in args.langs.replace(",", " ").split() if x]
    langs = wanted or plan.P1_LANGS
    for lang in langs:
        if lang not in plan.P1_LANGS:
            sys.exit(f"{lang} is not a Phase-1 language")
    lock_fh = open(args.corpus / "manifest.lock", "a")
    fcntl.flock(lock_fh, fcntl.LOCK_EX)
    entries = {}
    for lang in langs:
        entries[lang] = view_language(args.corpus, lang, args.chars)
    out = {
        "written_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "corpus_dir": str(args.corpus.resolve()),
        "requested_chars": args.chars,
        "cut_definition": (
            "per language, the smallest prefix of WHOLE documents whose "
            "cumulative characters reach requested_chars (the crossing "
            "document is included in full; a document is never split). "
            "Reader: for each shard in order, take its first docs_view "
            "documents. Sum of document 'n' equals chars_view, which is "
            "within one document of requested_chars."
        ),
        "p1_languages": plan.P1_LANGS,
        "totals": {
            "languages_present": sum(
                1 for e in entries.values() if e["shards"]),
            "languages_complete": sum(
                1 for e in entries.values() if e["complete"]),
            "chars_view": sum(e["chars_view"] for e in entries.values()),
            "docs_view": sum(e["docs_view"] for e in entries.values()),
        },
        "languages": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    tmp.replace(args.out)
    print(f"wrote {args.out}: "
          f"{out['totals']['languages_present']} present, "
          f"{out['totals']['languages_complete']} complete, "
          f"{out['totals']['chars_view']} chars in view")


if __name__ == "__main__":
    sys.exit(main())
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
  if [ -x "$PY" ] && "$PY" -c "import datasets, zstandard, xxhash, numpy" 2>/dev/null; then
    log "venv ok: $(""$PY"" -c 'import datasets, numpy; print("datasets", datasets.__version__, "numpy", numpy.__version__)' 2>/dev/null)"
  else
    [ -x "$UV" ] || die "uv not found at $UV (needed to create $ENVDIR)"
    log "creating venv $ENVDIR with uv (Python 3.12, requirements/corpus.txt)"
    nice -n 19 "$UV" venv "$ENVDIR" --python 3.12 >>"$LOG" 2>&1 \
      || die "uv venv failed (see $LOG)"
    nice -n 19 "$UV" pip install --python "$PY" \
      -r "$ROOT/requirements/corpus.txt" >>"$LOG" 2>&1 \
      || die "uv pip install failed (see $LOG)"
    "$PY" -c "import datasets, zstandard, xxhash, numpy" 2>/dev/null \
      || die "venv import check failed"
    log "venv ready: $(""$PY"" -c 'import datasets, numpy; print("datasets", datasets.__version__, "numpy", numpy.__version__)' 2>/dev/null)"
  fi
  free_kb=$(df --output=avail -k "$ROOT" 2>/dev/null | tail -1 | tr -d ' ')
  [ -n "$free_kb" ] || free_kb=0
  log "disk: ${free_kb} kB free under $ROOT; MemAvailable now $(mem_gb) GB"
  [ "$free_kb" -ge 20000000 ] || die "only ${free_kb} kB free under $ROOT (need >= 20 GB)"
  log "clone HEAD: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
}

check_index() {
  if [ "${P1_SKIP_INDEX_CHECK:-0}" = "1" ]; then
    log "index check SKIPPED (P1_SKIP_INDEX_CHECK=1; tests only); using $INDEX"
    return 0
  fi
  # R2 minor 6: refuse to sample unless all three merged arrays match
  # the lead's pin file. A missing pin file is fatal immediately; a
  # mismatch is retried (an index copy may still be transferring).
  pins="$INDEX/$PINS_NAME"
  if [ ! -f "$pins" ]; then
    die "$pins is missing - the lead writes it after every index rebuild (cd $INDEX && sha256sum merged.ngrams.npy merged.sent.npy merged.doc.npy > $PINS_NAME); refusing to sample against an unpinned index"
  fi
  try=0
  while :; do
    if nice -n 19 "$PY" "$TOOLS/check_pins.py" "$INDEX" "$pins" >>"$LOG" 2>&1; then
      log "index verified against $PINS_NAME: all three merged arrays (ngrams, sent, doc) match their pinned sha256"
      break
    fi
    try=$((try + 1))
    if [ "$try" -ge "${P1_PIN_MAX_TRIES:-12}" ]; then
      die "index at $INDEX does not match $pins after $try checks; refusing to sample (see $LOG)"
    fi
    log "index does not match $PINS_NAME (copy in progress?); retrying in ${P1_PIN_RETRY_S:-300} s"
    sleep "${P1_PIN_RETRY_S:-300}"
  done
  nice -n 19 "$PY" "$TOOLS/check_index.py" "$INDEX" >>"$LOG" 2>&1 \
    || die "DecontamIndex failed to load from $INDEX (see $LOG)"
}

# ------------------------------------------------------------- scheduler --
proc_state() { ps -o stat= -p "$1" 2>/dev/null | tr -d ' '; }
child_pid() { cat "$OUT/locks/$1.pid" 2>/dev/null; }
vm_hwm_kb() { awk '/^VmHWM:/{print $2}' "/proc/$1/status" 2>/dev/null; }

num_running() {
  local n=0 l
  for l in "${ORDER[@]}"; do
    [ "${LSTATE[$l]:-pending}" = "running" ] && n=$((n + 1))
  done
  printf '%s\n' "$n"
}

# Memory guard for STARTING a sampler (running samplers are never
# signalled): ok while MemAvailable > mem_start_gb + largest sampler RSS
# seen so far (finished peaks + live VmHWM of running samplers).
MAX_RSS_KB=0
MAX_RSS_SRC=""
GUARD_MEM_KB=0
GUARD_THR_KB=0
LAST_GUARD_LOG=0
guard_ok() {
  local m
  m=$(mem_kb)
  [ -n "$m" ] || m=0
  GUARD_MEM_KB=$m
  GUARD_THR_KB=$(( MEM_START_KB + MAX_RSS_KB ))
  [ "$m" -gt "$GUARD_THR_KB" ]
}
guard_wait_log() {  # $1 = language being deferred
  local now
  now=$(date +%s)
  if [ $((now - LAST_GUARD_LOG)) -ge 30 ]; then
    LAST_GUARD_LOG=$now
    log "$1: DEFERRED start (memory): MemAvailable ${GUARD_MEM_KB} kB <= guard ${GUARD_THR_KB} kB (mem-start ${OPT_MEM_START_GB} GB + max sampler RSS ${MAX_RSS_KB} kB${MAX_RSS_SRC:+, from ${MAX_RSS_SRC}}); waiting"
  fi
}

lock_free() {  # $1 = language; probe only, no lock is kept
  ( exec 8>>"$OUT/locks/$1.lock" && flock -n 8 ) 2>/dev/null
}

# Start the sampler for one language (its per-language lock is taken by
# tools/sample_wrapped.py, which also reports the sampler's peak RSS).
start_sampler() {  # $1 = language
  local lang="$1"
  local bud="${BUDGET[$lang]}" src="${SRC[$lang]}" cfg="${CFG[$lang]}" rev="${REV[$lang]}"
  local att=$(( ${ATTEMPT[$lang]:-0} + 1 ))
  ATTEMPT[$lang]=$att
  LSTATE[$lang]="running"
  local langlog="$OUT/logs/$lang.log" reasonlog="$OUT/decontam.$lang.reasons"
  PRE_MTIME[$lang]=$(stat -c %Y "$OUT/state.$lang.$src.json" 2>/dev/null || echo 0)
  printf '\n===== %s invocation %d %s =====\n' "$lang" "$att" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$langlog"
  local sam_args=(--lang "$lang" --out "$OUT" --chars "$bud"
                   --shard-chars "$OPT_SHARD_CHARS")
  [ "$src" = "hplt" ] && sam_args+=(--source hplt)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    DECONTAM_REASON_LOG="$reasonlog" \
    nice -n 19 "$PY" "$TOOLS/sample_wrapped.py" "${sam_args[@]}" \
      --decontam-index "$INDEX" --on-contaminated drop --revision "$rev" \
      >>"$langlog" 2>&1 &
  SPID[$lang]=$!
  STARTED_AT[$lang]=$(date +%s)
  log "$lang: START sampler wrapper_pid=${SPID[$lang]} attempt=$att budget=$bud chars src=$src cfg=$cfg rev=$rev mem_avail_kb=$GUARD_MEM_KB guard_kb=$GUARD_THR_KB"
}

# Called when a sampler process is gone; books the result. rc=98 means
# the per-language lock was held (an orphaned sampler): a defer, not an
# attempt.
finish_sampler() {  # $1 = language
  local lang="$1" pid="${SPID[$lang]}"
  wait "$pid"
  local rc=$?
  local now wall peak state
  now=$(date +%s)
  wall=$(( now - ${STARTED_AT[$lang]} ))
  peak=$(grep -o 'peak_rss_kb=[0-9]*' "$OUT/logs/$lang.log" 2>/dev/null | tail -1 | cut -d= -f2)
  peak=${peak:-0}
  LSTATE[$lang]="pending"
  if [ "$rc" = "98" ]; then
    log "$lang: DEFERRED start (lock): wrapper reports the per-language lock is held (an orphaned sampler from a killed driver?); not counted as an attempt"
    return 0
  fi
  if [ "$peak" -gt "$MAX_RSS_KB" ]; then
    MAX_RSS_KB=$peak
    MAX_RSS_SRC="$lang"
  fi
  printf 'ts=%s rc=%s wall=%s paused=0 peak_rss_kb=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" "$wall" "$peak" \
    >> "$OUT/logs/$lang.invocations"
  log "$lang: FINISH sampler wrapper_pid=$pid rc=$rc wall=${wall}s peak_rss_kb=$peak attempt=${ATTEMPT[$lang]}"
  NEED_MANIFEST=1
  state="$OUT/state.$lang.${SRC[$lang]}.json"
  if [ ! -f "$state" ]; then
    log "$lang: no state file after invocation; sampler output tail:"
    tail -n 15 "$OUT/logs/$lang.log" | tee -a "$LOG"
    note_failed "$lang" "$rc" "no state file"
    return 0
  fi
  eval "$("$PY" "$TOOLS/read_state.py" "$state")"
  # sampler's own elapsed_s for this invocation; the state file is
  # rewritten by every invocation that actually samples, so append only
  # when it was touched
  if [ "$rc" -eq 0 ] && [ "${STATE_MTIME[$lang]}" != "${PRE_MTIME[$lang]}" ]; then
    printf '%s\n' "${state_elapsed:-0}" >> "$OUT/logs/$lang.sampler_elapsed"
  fi
  if [ "$state_done" = "true" ] && [ "${state_chars:-0}" -ge "${BUDGET[$lang]}" ] \
     && [ "${state_src:-}" = "${SRC[$lang]}" ] \
     && [ "${state_budget:-0}" = "${BUDGET[$lang]}" ]; then
    LSTATE[$lang]="done"
    log "$lang: complete (${state_chars} chars, ${state_docs} docs, ${ATTEMPT[$lang]} invocation(s))"
    if is_p1_lang "$lang"; then NEED_VIEW=1; fi
    return 0
  fi
  if [ "$rc" -eq 0 ]; then
    if [ "$state_done" = "true" ]; then
      # sample_documents short-circuits on state.done regardless of the
      # requested budget: this state was marked done below the budget
      echo "state marked done at ${state_chars:-0} chars < requested ${BUDGET[$lang]} budget; sample_documents treats state.done as final - remove this language's state/shards/dedup files to resample" \
        > "$OUT/logs/$lang.status"
      log "$lang: STOPPED - state marked done at ${state_chars:-0} chars < requested ${BUDGET[$lang]} budget (sampler early-returns on done states); evidence in logs/$lang.log"
    else
      echo "source stream exhausted at ${state_chars:-0} chars < ${BUDGET[$lang]} budget (rc=0)" \
        > "$OUT/logs/$lang.status"
      log "$lang: STOPPED - stream exhausted at ${state_chars:-0} chars < ${BUDGET[$lang]} budget; evidence in logs/$lang.log; continuing with the other languages"
    fi
    LSTATE[$lang]="stopped"
    return 0
  fi
  log "$lang: sampler failed (rc=$rc); tail of logs/$lang.log:"
  tail -n 15 "$OUT/logs/$lang.log" | tee -a "$LOG"
  note_failed "$lang" "$rc" "sampler failed"
}

note_failed() {  # $1 lang, $2 rc, $3 note: retry or give up after 3 attempts
  local lang="$1" rc="$2" note="$3"
  if [ "${ATTEMPT[$lang]:-0}" -ge 3 ]; then
    echo "sampler failed after ${ATTEMPT[$lang]} attempts (last rc=$rc; $note)" \
      > "$OUT/logs/$lang.status"
    log "$lang: STOPPED - sampler failed after ${ATTEMPT[$lang]} attempts (last rc=$rc); evidence in logs/$lang.log; continuing with the other languages"
    LSTATE[$lang]="stopped"
  else
    LSTATE[$lang]="pending"   # retry (attempt counter already spent)
  fi
}

is_p1_lang() {
  case " $P1_LANGS " in *" $1 "*) return 0 ;; esac
  return 1
}

build_manifest() {
  local langs_arg="${ORDER[*]}"
  local bud_arg="" l
  for l in "${ORDER[@]}"; do bud_arg+="${l}=${BUDGET[$l]},"; done
  bud_arg="${bud_arg%,}"
  local margs=(--out "$OUT" --budgets "$bud_arg" --langs "$langs_arg"
               --index "$INDEX")
  [ -n "$OPT_HPLT" ] && margs+=(--hplt "$OPT_HPLT")
  nice -n 19 "$PY" "$TOOLS/update_manifest.py" "${margs[@]}" 2>&1 \
    | tee -a "$LOG" || log "WARN: manifest update failed"
}

write_p1_view() {
  mkdir -p "$OPT_P1VIEW"
  if nice -n 19 "$PY" "$TOOLS/p1_view.py" --corpus "$OUT" \
       --out "$OPT_P1VIEW/p1_view.json" >>"$LOG" 2>&1; then
    log "p1 view written to $OPT_P1VIEW/p1_view.json"
  else
    log "WARN: p1 view write failed (see $LOG)"
  fi
}

# ------------------------------------------------------------------ main --
log "=== corpus build starting (pid $$) ==="
log "plan=$OPT_PLAN jobs=$OPT_JOBS mem_start_gb=$OPT_MEM_START_GB shard_chars=$OPT_SHARD_CHARS chars=${OPT_CHARS:-<plan budgets>} hplt=${OPT_HPLT:-none} p1_view=${OPT_P1VIEW:-none}"
log "budget: per language; HF_HOME=$HF_HOME"
write_tools
check_env
check_index

# Resolve the plan (languages, budgets, sources, configs, revisions)
# through tools/plan.py, then order longest budgets first (ties in plan
# order).
plan_args=(--plan "$OPT_PLAN")
[ -n "$OPT_LANGS" ] && plan_args+=(--langs "$OPT_LANGS")
[ -n "$OPT_HPLT" ] && plan_args+=(--hplt "$OPT_HPLT")
if ! PLAN=$("$PY" "$TOOLS/plan.py" "${plan_args[@]}" 2>&1); then
  printf '%s\n' "$PLAN" | tee -a "$LOG"
  die "plan resolution failed"
fi
# budget override: --chars replaces every plan budget
if [ -n "$OPT_CHARS" ]; then
  PLAN=$(printf '%s\n' "$PLAN" | awk -v c="$OPT_CHARS" -v OFS=' ' \
    '{ $2 = c; print }')
fi
SORTED=$(printf '%s\n' "$PLAN" \
  | awk '{ print NR, $0 }' \
  | sort -s -k3,3nr -k1,1n \
  | cut -d' ' -f2-)
ORDER=()
declare -A BUDGET SRC CFG REV
declare -A LSTATE ATTEMPT SPID STARTED_AT PRE_MTIME STATE_MTIME
while read -r l b s c r; do
  [ -n "$l" ] || continue
  ORDER+=("$l"); BUDGET[$l]="$b"; SRC[$l]="$s"; CFG[$l]="$c"; REV[$l]="$r"
done <<< "$SORTED"
[ "${#ORDER[@]}" -gt 0 ] || die "empty plan"
P1_LANGS=$("$PY" "$TOOLS/plan.py" --print-p1-langs)
BUDGET_SUMMARY=""
declare -A BCOUNT
for l in "${ORDER[@]}"; do
  BCOUNT["${BUDGET[$l]}"]=$(( ${BCOUNT["${BUDGET[$l]}"]:-0} + 1 ))
done
for b in "${!BCOUNT[@]}"; do BUDGET_SUMMARY+="${BCOUNT[$b]}x${b} "; done
TOTAL_CHARS=$(for l in "${ORDER[@]}"; do printf '%s\n' "${BUDGET[$l]}"; done \
  | awk '{s+=$1} END{printf "%.0f", s}')
log "languages (${#ORDER[@]}, longest budget first): ${ORDER[*]}"
log "budgets: ${BUDGET_SUMMARY}(total ${TOTAL_CHARS} chars)"

NEED_MANIFEST=0
NEED_VIEW=0
# Initial pass: skip languages already complete, note the ones resuming,
# clear stale status files (a fresh attempt is being made).
for lang in "${ORDER[@]}"; do
  LSTATE[$lang]="pending"
  ATTEMPT[$lang]=0
  STATE_MTIME[$lang]=0
  state="$OUT/state.$lang.${SRC[$lang]}.json"
  if [ -f "$state" ]; then
    eval "$("$PY" "$TOOLS/read_state.py" "$state")"
    if [ "$state_done" = "true" ] && [ "${state_chars:-0}" -ge "${BUDGET[$lang]}" ] \
       && [ "${state_src:-}" = "${SRC[$lang]}" ] \
       && [ "${state_budget:-0}" = "${BUDGET[$lang]}" ]; then
      LSTATE[$lang]="done"
      log "$lang: already complete (${state_chars} chars, ${state_docs} docs); skipping"
    else
      log "$lang: resuming (state: ${state_chars:-0} chars, done=${state_done:-})"
    fi
  fi
  if [ -f "$OUT/logs/$lang.status" ]; then
    log "$lang: clearing stale status file: $(cat "$OUT/logs/$lang.status")"
    rm -f "$OUT/logs/$lang.status"
  fi
done

# The scheduling loop: reap finished samplers, update the RSS watermark,
# start new samplers while the guard and the job slots allow, then flush
# the manifest (and the p1 view when a Phase-1 language progressed).
while :; do
  for lang in "${ORDER[@]}"; do
    [ "${LSTATE[$lang]:-pending}" = "running" ] || continue
    st=$(proc_state "${SPID[$lang]}")
    if [ -z "$st" ] || [[ "$st" == Z* ]]; then
      STATE_MTIME[$lang]=$(stat -c %Y "$OUT/state.$lang.${SRC[$lang]}.json" 2>/dev/null || echo 0)
      finish_sampler "$lang"
    fi
  done
  # live RSS watermark of running samplers (VmHWM of the actual child)
  for lang in "${ORDER[@]}"; do
    [ "${LSTATE[$lang]:-pending}" = "running" ] || continue
    cpid=$(child_pid "$lang")
    [ -n "$cpid" ] || continue
    hwm=$(vm_hwm_kb "$cpid")
    if [ -n "$hwm" ] && [ "$hwm" -gt "$MAX_RSS_KB" ]; then
      MAX_RSS_KB=$hwm
      MAX_RSS_SRC="$lang (running)"
    fi
  done
  # start pass: fill the job slots in order (longest budget first)
  while [ "$(num_running)" -lt "$OPT_JOBS" ]; do
    next=""
    for lang in "${ORDER[@]}"; do
      if [ "${LSTATE[$lang]:-pending}" = "pending" ]; then
        next="$lang"
        break
      fi
    done
    [ -n "$next" ] || break
    if ! guard_ok; then
      guard_wait_log "$next"
      break   # memory defers every start in this pass
    fi
    if ! lock_free "$next"; then
      log "$next: DEFERRED start (lock): another sampler holds locks/$next.lock; will retry"
      LSTATE[$next]="lockwait"
      continue  # try the next pending language
    fi
    start_sampler "$next"
  done
  for lang in "${ORDER[@]}"; do
    [ "${LSTATE[$lang]:-}" = "lockwait" ] && LSTATE[$lang]="pending"
  done
  if [ "$NEED_MANIFEST" = "1" ]; then
    NEED_MANIFEST=0
    build_manifest
  fi
  if [ "$NEED_VIEW" = "1" ] && [ -n "$OPT_P1VIEW" ]; then
    NEED_VIEW=0
    write_p1_view
  fi
  busy=0
  for lang in "${ORDER[@]}"; do
    case "${LSTATE[$lang]:-pending}" in
      pending|running|lockwait) busy=1; break ;;
    esac
  done
  [ "$busy" = "0" ] && break
  sleep "$POLL_S"
done

build_manifest
if [ -n "$OPT_P1VIEW" ]; then
  write_p1_view
fi
stopped=""
for lang in "${ORDER[@]}"; do
  [ "${LSTATE[$lang]:-pending}" = "stopped" ] && stopped+="$lang "
done
if [ -n "$stopped" ]; then
  log "=== build loop finished with stopped languages: ${stopped}(details in their logs/<lang>.status and MANIFEST.json) ==="
else
  log "=== build loop finished; MANIFEST.json at $OUT/MANIFEST.json ==="
fi

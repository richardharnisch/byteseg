#!/usr/bin/env bash
# Evaluate segmenters on SaT's benchmark (ud, opus100, ersatz; clean and
# corrupted text) with the official scorer.
#
# One model:
#   bash scripts/5_evaluate/run.sh MODEL_DIR [--split test|dev]
#       [--langs all | L ...] [--out DIR] [--threads N] [--jobs N]
#
#   MODEL_DIR is a routed pair (routed.json + two model directories, e.g.
#   the unpacked release or results/punct/final_models/<name>/routed) or a
#   single byte model (model.onnx + student.json, e.g.
#   results/phase2/exports/p2-hash-t3l-s0).  Writes the cells under
#   OUT/cells (default OUT: ${TMPDIR:-/tmp}/byteseg-eval/<name>-<split>)
#   and OUT/summary.json, and prints the macro F1 on clean and corrupted
#   text over the evaluated languages (per-language mean over the
#   datasets, then the mean over languages).  On the test split it also
#   - looks the model up among the committed systems of results/final/test
#     by the sha256 of its ONNX file(s); for a match it compares every cell
#     with the committed one (identical predicted offsets and F1 expected);
#   - runs the paired bootstrap comparison (compare.py, margins -0.5 clean
#     / -1.0 corrupted) against the committed fastsat:sat-3l-sm:s256:fp32
#     cells, into OUT/compare_vs_sat-3l-sm_fp32.json (+ .md).
#   The test split is read through OUT/evalsets, a tree of per-file
#   symlinks to data/sateval/evalsets, so the run keeps its own test-access
#   log OUT/TEST_LOG.jsonl and never writes to results/final/TEST_LOG.jsonl.
#   The dev split reads data/sateval/devsets.  Exit status 0 only if every
#   step ran and every compared cell is identical.
#
# Every result the paper reads from results/final:
#   bash scripts/5_evaluate/run.sh all [--out DIR] [--jobs N]
#       [--steps "main dev secondary compare"] [--langs all | L ...]
#       [--systems "SPEC ..."]
#
#   main: run_eval.py on the test split, 81 languages, for the SaT
#     configurations (fastsat sat-3l-sm s256 fp32 and int8pc, sat-1l-sm and
#     sat-3l s256 int8pc), the 14 tools, the general students
#     p2-hash-t3l-s{0,1,2} and the routed pairs final-cleanonly48k-s{0,1,2};
#   dev: the stride comparison's dev cells (fastsat sat-3l-sm s64 and s256
#     int8pc, 20 dev languages, clean and sacrene);
#   secondary: run_secondary.py (sepp, tweets, pairs) for sat-3l-sm fp32,
#     the students and the routed pairs;
#   compare: compare.py for each student and routed pair against the four
#     SaT configurations, each routed pair against the student of the same
#     seed, tools_gate.py against every tool, and the dev stride comparison.
#   With the default --out results/final the run fills in what is missing
#   and logs to results/final/TEST_LOG.jsonl: cells and comparisons that
#   exist are kept (run_eval refuses to re-evaluate a logged test cell).
#   With --out DIR outside results/final everything is recomputed into DIR
#   (DIR/test, DIR/dev, DIR/secondary/test, DIR/compare) through symlink
#   aliases of the test data, with its own log DIR/TEST_LOG.jsonl, and a
#   last step compares every recomputed cell (predicted offsets and F1;
#   secondary metrics) and comparison (point estimate and CI) with the
#   committed one.  --langs and --systems (specs as listed above, e.g.
#   "tool:pysbd:default routed:results/punct/final_models/final-cleanonly48k-s0/routed")
#   restrict the run, e.g. for a quick check; comparisons then cover the
#   selected systems and languages only.  Systems whose model files are
#   missing (the students and routed pairs come from scripts/3_train and
#   scripts/4_export) are skipped with a message; the exit status is
#   nonzero if anything failed, was skipped or differs.
#
# Options: --threads N  inference threads per process (default 1; the
#          committed cells were computed with 1); --jobs N  parallel
#          run_eval processes per system over disjoint language shards
#          (default 1).  HF_HUB_OFFLINE defaults to 1 (assets come from
#          scripts/0_setup/fetch_assets.sh).
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
PY=${PYTHON:-$ROOT/.venv/bin/python}
EVAL=scripts/5_evaluate
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

SAT_REF=fastsat:sat-3l-sm:s256:fp32
SAT_SYSTEMS="fastsat:sat-3l-sm:s256:fp32 fastsat:sat-3l-sm:s256:int8pc fastsat:sat-1l-sm:s256:int8pc fastsat:sat-3l:s256:int8pc"
TOOL_SYSTEMS="tool:anyseg:default tool:blingfire:default tool:ersatz:default tool:nnsplit:default tool:punkt:pretrained tool:pysbd:default tool:razdel:default tool:segtok:default tool:spacy:sentencizer tool:spacy:senter tool:spacy:xx_sent_ud tool:stanza:tokenize tool:syntok:default tool:udpipe:tokenize"
SEEDS="0 1 2"
student_dir() { echo "results/phase2/exports/p2-hash-t3l-s$1"; }
routed_dir() { echo "results/punct/final_models/final-cleanonly48k-s$1/routed"; }
# the dev languages and variants of the stride comparison
STRIDE_LANGS="en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta"

MODE=""; SPLIT=test; LANGS=all; OUT=""; THREADS=1; JOBS=1; SYSTEMS=""
STEPS="main dev secondary compare"
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --split) SPLIT=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --threads) THREADS=$2; shift 2 ;;
        --jobs) JOBS=$2; shift 2 ;;
        --steps) STEPS=$2; shift 2 ;;
        --systems) SYSTEMS=$2; shift 2 ;;
        --langs) shift; LANGS=""
                 while [ $# -gt 0 ] && [ "${1:0:2}" != "--" ]; do
                     LANGS="$LANGS${LANGS:+ }$1"; shift
                 done
                 [ -n "$LANGS" ] || { echo "run.sh: --langs needs a value" >&2; exit 2; } ;;
        --*) echo "run.sh: unknown option $1" >&2; exit 2 ;;
        *) [ -z "$MODE" ] || { echo "run.sh: unexpected argument $1" >&2; exit 2; }
           MODE=$1; shift ;;
    esac
done
[ -n "$MODE" ] || { usage >&2; exit 2; }
case "$SPLIT" in test|dev) ;; *) echo "run.sh: --split test|dev" >&2; exit 2 ;; esac
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS

FAILED=()
fail() { echo "FAILED: $*" >&2; FAILED+=("$*"); }

# repo-relative path for anything inside the repository (the committed
# system ids use repo-relative model paths), absolute otherwise
relpath() { "$PY" -c 'import os,sys; p=os.path.realpath(sys.argv[1]); r=os.path.realpath(sys.argv[2]); print(os.path.relpath(p, r) if p == r or p.startswith(r + os.sep) else p)' "$1" "$ROOT"; }
inside() { case "$(realpath -m "$1")/" in "$(realpath -m "$2")"/*) return 0 ;; *) return 1 ;; esac; }

# make_alias SRC DST: DST mirrors SRC's files as symlinks (same bytes and
# sha256, but a root outside SRC, so run_eval/run_secondary treat it as a
# separate tree with its own test log)
make_alias() {
    "$PY" - "$1" "$2" <<'EOF'
import os, sys
src, dst = (os.path.realpath(p) for p in sys.argv[1:3])
n = 0
for d, _sub, files in os.walk(src):
    for f in files:
        s = os.path.join(d, f)
        t = os.path.join(dst, os.path.relpath(s, src))
        os.makedirs(os.path.dirname(t), exist_ok=True)
        if os.path.lexists(t):
            os.unlink(t)
        os.symlink(os.path.realpath(s), t)
        n += 1
print(f"alias {dst}: {n} files -> {src}")
EOF
}

resolve_langs() {  # "all" -> the 81 main-table languages
    if [ "$1" = all ]; then
        "$PY" -c "from byteseg.research import final_eval as fe; print(' '.join(fe.MAIN_TABLE_LANGS))"
    else
        echo "$1"
    fi
}

# eval_system SPEC SPLIT EVALSETS OUTROOT "VARIANTS" LANG... : run_eval.py
# in $JOBS processes over disjoint language shards
eval_system() {
    local spec=$1 split=$2 evalsets=$3 outroot=$4 variants=$5; shift 5
    local langs=("$@") pids=() k i rc=0
    for ((k = 0; k < JOBS; k++)); do
        local sub=()
        for i in "${!langs[@]}"; do
            (( i % JOBS == k )) && sub+=("${langs[i]}")
        done
        [ ${#sub[@]} -gt 0 ] || continue
        "$PY" $EVAL/run_eval.py --system "$spec" --langs "${sub[@]}" \
            --datasets ud opus100 ersatz --variants $variants \
            --split "$split" --evalsets-root "$evalsets" \
            --out-root "$outroot" --threads "$THREADS" --worker-tag "w$k" \
            "${LOG_ARGS[@]}" &
        pids+=($!)
    done
    for i in "${pids[@]}"; do wait "$i" || rc=1; done
    return $rc
}

# =========================================================================
# one model
# =========================================================================
if [ "$MODE" != all ]; then
    MODEL_DIR=$MODE
    [ -d "$MODEL_DIR" ] || { echo "run.sh: no directory $MODEL_DIR" >&2; exit 2; }
    MODEL_DIR=$(relpath "$MODEL_DIR")
    if [ -f "$MODEL_DIR/routed.json" ]; then
        SPEC="routed:$MODEL_DIR"
    elif [ -f "$MODEL_DIR/model.onnx" ] && [ -f "$MODEL_DIR/student.json" ]; then
        SPEC="bytestudent:$MODEL_DIR"
    else
        echo "run.sh: $MODEL_DIR has neither routed.json nor model.onnx + student.json" >&2
        exit 2
    fi
    NAME=$(basename "$MODEL_DIR")
    [ "$NAME" = routed ] && NAME=$(basename "$(dirname "$MODEL_DIR")")
    OUT=${OUT:-${TMPDIR:-/tmp}/byteseg-eval/$NAME-$SPLIT}
    if inside "$OUT" "$ROOT/results/final" || inside "$OUT" "$ROOT/data/sateval"; then
        echo "run.sh: --out $OUT must be outside results/final and data/sateval" >&2
        exit 2
    fi
    mkdir -p "$OUT/cells"
    OUT=$(realpath "$OUT")
    LANG_LIST=$(resolve_langs "$LANGS")
    if [ "$SPLIT" = test ]; then
        make_alias data/sateval/evalsets "$OUT/evalsets" || exit 1
        EVALSETS=$OUT/evalsets
        LOG_ARGS=(--test-log "$OUT/TEST_LOG.jsonl")
    else
        EVALSETS=data/sateval/devsets
        LOG_ARGS=()
    fi
    echo "== evaluating $SPEC on the $SPLIT split -> $OUT"
    eval_system "$SPEC" "$SPLIT" "$EVALSETS" "$OUT/cells" "clean corrupted" \
        $LANG_LIST || fail "run_eval.py"

    echo "== summary"
    "$PY" - "$OUT" "$SPEC" "$SPLIT" $LANG_LIST <<'EOF' || fail "committed-cell comparison"
import hashlib, json, os, sys
from pathlib import Path

out, spec, split, langs = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
DATASETS, VARIANTS = ("ud", "opus100", "ersatz"), ("clean", "corrupted")

def cells_of(root, sid):
    got = {}
    for lang in langs:
        for ds in DATASETS:
            for var in VARIANTS:
                p = Path(root) / sid / lang / f"{ds}__{var}.json"
                if p.is_file():
                    got[(lang, ds, var)] = json.loads(p.read_text(encoding="utf-8"))
    return got

def macro(cells, var):
    per_lang = []
    for lang in langs:
        f1s = [cells[(lang, ds, var)]["f1"] for ds in DATASETS
               if (lang, ds, var) in cells]
        if f1s:
            per_lang.append(sum(f1s) / len(f1s))
    return (sum(per_lang) / len(per_lang), len(per_lang)) if per_lang else (None, 0)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

mine = cells_of(out / "cells", spec)
summary = {"system": spec, "split": split, "langs": langs, "n_cells": len(mine),
           "macro_f1": {}}
for var in VARIANTS:
    m, n = macro(mine, var)
    summary["macro_f1"][var] = {"macro_f1": m, "n_langs": n}
    print(f"{var:10s} macro F1 {'-' if m is None else f'{100 * m:.2f}'} "
          f"over {n} language(s)")

ok = True
if split == "test":
    # the model's ONNX files, then the committed system with the same ones
    model_dir = Path(spec.split(":", 1)[1])
    if spec.startswith("routed:"):
        doc = json.loads((model_dir / "routed.json").read_text(encoding="utf-8"))
        onnx = [model_dir / m["dir"] / "model.onnx" for m in doc["models"].values()]
    else:
        onnx = [model_dir / "model.onnx"]
    kind = spec.split(":", 1)[0]
    want = sorted(sha256(p) for p in onnx)
    test_root = Path("results/final/test")
    match = None
    for d, subdirs, files in os.walk(test_root):
        cell = next((f for f in files if f.endswith("__clean.json")), None)
        if cell is None:
            continue
        sid = os.path.relpath(os.path.dirname(d), test_root)
        subdirs[:] = []
        if not sid.startswith(kind + ":"):
            continue
        mf = json.loads((Path(d) / cell).read_text(encoding="utf-8")).get("model_files", {})
        have = sorted(v["sha256"] for k, v in mf.items() if k.endswith("model.onnx"))
        if have == want:
            match = sid
            break
    summary["committed_system"] = match
    if match is None:
        print("no committed system has these ONNX files (sha256 "
              + ", ".join(s[:12] for s in want) + "); nothing to compare with")
    else:
        theirs = cells_of(test_root, match)
        rows, same = [], 0
        for key in sorted(mine):
            c = theirs.get(key)
            r = mine[key]
            if c is None:
                rows.append({"cell": "/".join(key), "status": "no committed cell"})
                continue
            eq = (r["predicted_offsets"] == c["predicted_offsets"]
                  and r["f1"] == c["f1"]
                  and r["evalset_sha256"] == c["evalset_sha256"])
            same += eq
            rows.append({"cell": "/".join(key), "status": "identical" if eq else "DIFFERENT",
                         "f1": r["f1"], "committed_f1": c["f1"]})
        summary["committed_comparison"] = {"n_compared": len(mine), "n_identical": same,
                                           "cells": rows}
        ok = same == len(mine) and len(mine) > 0
        print(f"committed system {match}: {same}/{len(mine)} cells identical "
              "(predicted offsets, F1 and evalset sha256)")
        for r in rows:
            if r["status"] != "identical":
                print(f"  {r['cell']}: {r['status']}")
(out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
print(f"wrote {out / 'summary.json'}")
sys.exit(0 if ok else 1)
EOF

    if [ "$SPLIT" = test ]; then
        echo "== paired comparison against the committed $SAT_REF cells"
        ln -sfn "$ROOT/results/final/test/$SAT_REF" "$OUT/cells/$SAT_REF"
        "$PY" $EVAL/compare.py --a "$SPEC" --b "$SAT_REF" --split test \
            --results-root "$OUT/cells" --langs $LANG_LIST \
            --datasets ud opus100 ersatz --variants clean corrupted \
            --margin-clean -0.5 --margin-corrupted -1.0 \
            --out "$OUT/compare_vs_sat-3l-sm_fp32.json" || fail "compare.py"
    fi
    [ ${#FAILED[@]} -eq 0 ] || { echo "run.sh: failed steps: ${FAILED[*]}" >&2; exit 1; }
    echo "run.sh: done ($OUT)"
    exit 0
fi

# =========================================================================
# all: every result the paper reads
# =========================================================================
OUT=${OUT:-results/final}
mkdir -p "$OUT"
if [ "$(realpath "$OUT")" = "$(realpath results/final)" ]; then
    OUT=results/final
    EVALSETS=data/sateval/evalsets
    SEPP_ARGS=()
    LOG_ARGS=()
    KEEP=1     # keep existing comparisons (the committed ones)
else
    if inside "$OUT" "$ROOT/results/final" || inside "$OUT" "$ROOT/data"; then
        echo "run.sh: --out must be results/final itself or outside results/final and data" >&2
        exit 2
    fi
    OUT=$(realpath "$OUT")
    make_alias data/sateval/evalsets "$OUT/evalsets" || exit 1
    for l in en de fr it; do
        make_alias "data/sepp/$l/surprise_test" "$OUT/sepp/$l/surprise_test" || exit 1
    done
    EVALSETS=$OUT/evalsets
    SEPP_ARGS=(--sepp-root "$OUT/sepp")
    LOG_ARGS=(--test-log "$OUT/TEST_LOG.jsonl")
    KEEP=0
fi
ALL_LANGS=$(resolve_langs "$LANGS")
want() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
selected() { [ -z "$SYSTEMS" ] && return 0; case " $SYSTEMS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
pick() { local x out=""; for x in "$@"; do selected "$x" && out="$out $x"; done; echo $out; }
SAT_SYSTEMS=$(pick $SAT_SYSTEMS)
TOOL_SYSTEMS=$(pick $TOOL_SYSTEMS)
DEV_SYSTEMS=$(pick fastsat:sat-3l-sm:s64:int8pc fastsat:sat-3l-sm:s256:int8pc)

# systems whose model files exist
have_model() {
    local spec=$1 d=${1#*:}
    case "$spec" in
        bytestudent:*) [ -f "$d/model.onnx" ] ;;
        routed:*) "$PY" - "$d" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
doc = json.loads((d / "routed.json").read_text(encoding="utf-8"))
sys.exit(0 if all((d / m["dir"] / "model.onnx").is_file() for m in doc["models"].values()) else 1)
EOF
        ;;
        *) return 0 ;;
    esac
}
OUR_SYSTEMS=""
for s in $SEEDS; do OUR_SYSTEMS="$OUR_SYSTEMS bytestudent:$(student_dir $s)"; done
for s in $SEEDS; do OUR_SYSTEMS="$OUR_SYSTEMS routed:$(routed_dir $s)"; done
OURS=""
for spec in $(pick $OUR_SYSTEMS); do
    if have_model "$spec"; then OURS="$OURS $spec"
    else fail "skipped $spec: model files missing (train and export it first)"; fi
done

if want main || want dev; then
    for m in sat-3l-sm sat-1l-sm sat-3l; do
        [ -f "results/speed2/int8/$m.perchannel.onnx" ] && continue
        "$PY" $EVAL/timing/quantize_sat.py || fail "quantize_sat.py"
        break
    done
fi

if want main; then
    for spec in $SAT_SYSTEMS $TOOL_SYSTEMS $OURS; do
        echo "== main cells: $spec"
        eval_system "$spec" test "$EVALSETS" "$OUT/test" "clean corrupted" \
            $ALL_LANGS || fail "run_eval $spec"
    done
fi

if want dev; then
    for spec in $DEV_SYSTEMS; do
        echo "== dev cells: $spec"
        LOG_ARGS_SAVED=("${LOG_ARGS[@]}"); LOG_ARGS=()
        eval_system "$spec" dev data/sateval/devsets "$OUT/dev" "clean sacrene" \
            $STRIDE_LANGS || fail "run_eval $spec (dev)"
        LOG_ARGS=("${LOG_ARGS_SAVED[@]}")
    done
fi

if want secondary; then
    for spec in $(pick $SAT_REF) $OURS; do
        for task in sepp tweets pairs; do
            echo "== secondary $task: $spec"
            extra=()
            [ "$task" = pairs ] && extra=(--langs $ALL_LANGS)
            [ "$task" = sepp ] && extra=("${SEPP_ARGS[@]}")
            [ "$task" != sepp ] && extra+=(--evalsets-root "$EVALSETS")
            "$PY" $EVAL/run_secondary.py --system "$spec" --task $task \
                --split test --threads "$THREADS" \
                --out-root "$OUT/secondary/test" "${extra[@]}" \
                "${LOG_ARGS[@]}" || fail "run_secondary $task $spec"
        done
    done
fi

# compare_one A B OUTFILE (only when both systems are selected)
compare_one() {
    local a=$1 b=$2 dest=$3
    selected "$a" && selected "$b" || return 0
    if [ "$KEEP" = 1 ] && [ -f "$dest" ]; then echo "[keep] $dest"; return 0; fi
    "$PY" $EVAL/compare.py --a "$a" --b "$b" --split test \
        --results-root "$OUT/test" --langs $ALL_LANGS \
        --datasets ud opus100 ersatz --variants clean corrupted \
        --margin-clean -0.5 --margin-corrupted -1.0 --out "$dest" \
        || fail "compare $a vs $b"
}
sat_label() { local x=${1#fastsat:}; echo "${x%%:*}_${x##*:}"; }   # sat-3l-sm_fp32

if want compare; then
    mkdir -p "$OUT/compare/tools" "$OUT/compare/dev"
    for spec in $OURS; do
        case "$spec" in
            bytestudent:*) tag=$(basename "${spec#*:}") ;;
            routed:*) tag=$(basename "$(dirname "${spec#*:}")") ;;
        esac
        for sat in $SAT_SYSTEMS; do
            compare_one "$spec" "$sat" "$OUT/compare/${tag}__vs__$(sat_label "$sat").json"
        done
        if [[ "$spec" == routed:* ]]; then
            seed=${tag##*-s}
            student="bytestudent:$(student_dir "$seed")"
            case " $OURS " in
                *" $student "*) compare_one "$spec" "$student" "$OUT/compare/${tag}__vs__current_student.json" ;;
                *) fail "skipped ${tag}__vs__current_student: no $student cells" ;;
            esac
        fi
        if [ -z "$TOOL_SYSTEMS" ]; then
            :
        elif [ "$KEEP" = 1 ] && [ -f "$OUT/compare/tools/${tag}__tools_gate.json" ]; then
            echo "[keep] $OUT/compare/tools/${tag}__tools_gate.json"
        else
            "$PY" $EVAL/tools_gate.py --student "$spec" --tag "$tag" --split test \
                --results-root "$OUT/test" --tools-root "$OUT/test" \
                --langs $ALL_LANGS --variants clean corrupted \
                --out-dir "$OUT/compare/tools" || fail "tools_gate $spec"
        fi
    done
    dest=$OUT/compare/dev/sat-3l-sm_s64_int8pc__vs__s256_int8pc.json
    if [ "$(echo $DEV_SYSTEMS | wc -w)" != 2 ]; then
        :
    elif [ "$KEEP" = 1 ] && [ -f "$dest" ]; then
        echo "[keep] $dest"
    else
        "$PY" $EVAL/compare.py --a fastsat:sat-3l-sm:s64:int8pc \
            --b fastsat:sat-3l-sm:s256:int8pc --split dev \
            --results-root "$OUT/dev" --langs $STRIDE_LANGS \
            --datasets ud opus100 ersatz --variants clean sacrene \
            --out "$dest" || fail "dev stride compare"
    fi
fi

if [ "$KEEP" = 0 ]; then
    echo "== recomputed results vs the committed ones"
    "$PY" - "$OUT" <<'EOF' || fail "recomputed results differ from the committed ones"
import json, os, sys
from pathlib import Path

out, ref = Path(sys.argv[1]), Path("results/final")
same, diff, missing = 0, [], 0

def load(p):
    return json.loads(p.read_text(encoding="utf-8"))

def numbers(d):
    return {k: v for k, v in d.items() if isinstance(v, (int, float))
            and not isinstance(v, bool) and not k.endswith("seconds")}

for sub in ("test", "dev", "secondary/test"):
    for d, _dirs, files in os.walk(out / sub):
        for f in files:
            if "__" not in f and sub != "secondary/test" or not f.endswith(".json"):
                continue
            p = Path(d) / f
            rel = p.relative_to(out)
            q = ref / rel
            if not q.is_file():
                missing += 1
                continue
            a, b = load(p), load(q)
            if sub == "secondary/test":
                ok = numbers(a) == numbers(b)
            else:
                ok = (a["predicted_offsets"] == b["predicted_offsets"]
                      and a["f1"] == b["f1"])
            same += ok
            if not ok:
                diff.append(str(rel))
for p in sorted((out / "compare").rglob("*.json")):
    q = ref / p.relative_to(out)
    if not q.is_file() or "tools_gate" in p.name:
        continue
    a, b = load(p), load(q)
    if a.get("langs") != b.get("langs"):
        continue            # a restricted run: other languages
    key = ("macro_a", "macro_b", "point", "ci_low", "ci_high")
    ok = all({k: a["variants"][v][k] for k in key}
             == {k: b["variants"][v][k] for k in key} for v in b["variants"])
    same += ok
    if not ok:
        diff.append(str(p.relative_to(out)))
print(f"{same} identical to the committed results, {len(diff)} different, "
      f"{missing} without a committed counterpart")
for r in diff:
    print(f"  DIFFERENT: {r}")
sys.exit(1 if diff else 0)
EOF
fi

if [ ${#FAILED[@]} -gt 0 ]; then
    echo "run.sh all: ${#FAILED[@]} problem(s):" >&2
    printf '  %s\n' "${FAILED[@]}" >&2
    exit 1
fi
echo "run.sh all: done ($OUT)"

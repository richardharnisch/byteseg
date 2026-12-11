#!/usr/bin/env bash
# Rebuild every regenerable cache / bulk output that is excluded from git.
# Commands are the exact ones that produced the on-disk artifacts; measured
# or reported wall times are cited per item. Sections are independent and
# idempotent where the underlying scripts support resume; run in this order
# when rebuilding from scratch (later sections read earlier outputs).
#
# Prerequisites: scripts/setup/make_envs.sh (environments) and, where
# noted, scripts/setup/fetch_assets.sh (third-party sources).
#
# Usage: bash scripts/setup/rebuild_caches.sh            # run all sections
#        bash scripts/setup/rebuild_caches.sh <section>  # run one section
#        Unknown arguments are rejected with a usage message and exit 2.
# Sections: built corr-maps lexical-cache sepp-convert sepp-roundtrip
#           decontam speed2-onnx distill0-smoke probes
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"

CACHE_SECTIONS="built corr-maps lexical-cache sepp-convert sepp-roundtrip decontam speed2-onnx distill0-smoke probes"

usage () {
  cat <<'USAGE'
Usage: bash scripts/setup/rebuild_caches.sh [section ...]
Sections: built corr-maps lexical-cache sepp-convert sepp-roundtrip decontam
          speed2-onnx distill0-smoke probes
No argument: ALL sections, in dependency order (heavy). A leading '--' is
accepted (e.g. --decontam == decontam); unknown arguments are rejected
with this message and exit 2; -h/--help prints this help.
USAGE
}

WANT=""
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
    --*) arg="${arg#--}" ;;
  esac
  case " $CACHE_SECTIONS " in
    *" $arg "*) WANT="$WANT${WANT:+ }$arg" ;;
    *) echo "rebuild_caches.sh: unknown argument '$arg'" >&2
       echo >&2
       usage
       exit 2 ;;
  esac
done
want () { [ "$WANT" = "" ] || case " $WANT " in *" $1 "*) return 0;; *) return 1;; esac; }
hdr () { echo; echo "=== $1 ==="; }

# 1. UD-derived data. Already IN GIT (data/built 99 MB, data/v219 1.2 GB);
#    rebuild from scratch only after fetch_assets.sh 'git'. Minutes each
#    (per-treebank conversion; logs in results/data_v219/).
if want built; then hdr "data/built + data/v219 (in git; rebuild from UD clones; minutes)";
  [ -d data/ud ]     || { echo "data/ud missing - run fetch_assets.sh git"; exit 1; }
  [ -d data/ud219 ]  || { echo "data/ud219 missing - run fetch_assets.sh git"; exit 1; }
  $PY scripts/build_ud.py          # raw text + gold + candidate ceiling
  $PY scripts/build_v219.py       # v219 variants (needs data/ud219)
  $PY scripts/build_v219_pud.py    # PUD treebank additions
fi

# 2. distill0 clean->corrupted index maps (excluded from git: 61-63 MB
#    each). Deterministic from the corpus text alone; verified
#    element-identical on 2026-12-07 for all 6 maps (de/en/fr x train/dev).
#    Seconds per map.
if want corr-maps; then hdr "distill0 index maps (seconds per map)";
  $PY scripts/distill0/rebuild_corr_maps.py --langs en de fr
fi

# 3. Lexical-baseline feature cache (results/lexical/cache/, 4.6 GB).
#    ~1 s per (treebank, split, condition) in the logged pass
#    (results/lexical/featurize.log); --all does every combination.
if want lexical-cache; then hdr "results/lexical/cache (minutes; ~1 s per set-condition)";
  nice -n 10 $PY scripts/lexical/featurize.py --all
fi

# 4. SEPP converted splits (data/sepp/{en,de,fr,it}, excluded). ~12 min
#    total, single-threaded (results/sepp/SEPP.md section 8). Needs the
#    official zip (fetch_assets.sh sepp).
if want sepp-convert; then hdr "data/sepp/{en,de,fr,it} (~12 min)";
  [ -e data/sepp/raw/sepp_nlg_2021_data_v5.zip ] || \
    { echo "SEPP zip missing - run fetch_assets.sh sepp"; exit 1; }
  $PY -I scripts/sepp/convert.py \
    --indir data/sepp/extracted/sepp_nlg_2021_data_v5/sepp_nlg_2021_data \
    --outdir data/sepp --statsdir results/sepp/stats
fi

# 5. SEPP round-trip prediction TSVs (results/sepp/roundtrip/preds/,
#    1.6 GB bulk; the official_*.txt scorer outputs and summary JSONs are
#    in git). TSV regen 1-36 s per split + official scorer 11-380 s per
#    split (SEPP.md section 5).
if want sepp-roundtrip; then hdr "results/sepp/roundtrip/preds (minutes per split)";
  $PY -I scripts/sepp/roundtrip.py \
    --data-root data/sepp --official-zip data/sepp/raw/sepp_nlg_2021_data_v5.zip \
    --log-dir results/sepp/roundtrip
fi

# 6. Decontamination index arrays (data/corpus/decontam/*.npy + parts/,
#    ~1.3 GB). Current build ~2 min per rebuild (results/corpus/CORPUS.md,
#    'index rebuilds' row). Light job, corpus env.
if want decontam; then hdr "data/corpus/decontam/*.npy + decontam_dev (~3 min)";
  # --verify is load-only since p5-devdecontam (D45): build, then verify;
  # the dev index (devsets2, D45) is a separate source set
  nice -n 10 envs/corpus/bin/python scripts/corpus/build_decontam_index.py && \
  nice -n 10 envs/corpus/bin/python scripts/corpus/build_decontam_index.py --verify && \
  nice -n 10 envs/corpus/bin/python scripts/corpus/build_decontam_index.py --sources devsets2 --out data/corpus/decontam_dev && \
  nice -n 10 envs/corpus/bin/python scripts/corpus/build_decontam_index.py --sources devsets2 --verify
fi

# 7. int8-quantized SaT ONNX (results/speed2/int8/, 3.8 GB) and student
#    ONNX exports (results/speed2/students/, 1.9 GB). Both re-write the
#    small JSON summaries that ARE in git. quantize_sat.py: minutes per
#    model (needs the sat-1l-sm / sat-3l-sm HF snapshots); students_prep.py
#    builds, exports and parity-checks every student (minutes per config;
#    results/speed2/quantize.log, students_prep.log).
if want speed2-onnx; then hdr "results/speed2/{int8,students}/*.onnx (minutes each)";
  $PY scripts/speed2/quantize_sat.py
  $PY scripts/speed2/students_prep.py
fi

# 8. distill0 smoke checkpoints and ONNX exports (best.pt / last.pt
#    ~819 MB and A1/onnx ~762 MB each - excluded; JSON summaries in git).
#    Whole smoke pipeline incl. training: ~20-30 min on 10 threads
#    (results/distill0/SMOKE.md, 'Measured rates'); resumable at every
#    phase boundary. Needs sat-3l-sm + sat-1l-sm HF snapshots.
if want distill0-smoke; then hdr "results/distill0/smoke/{*.pt,onnx/} (~20-30 min, resumable)";
  bash scripts/distill0/run_smoke.sh
fi

# 9. Probe-ladder stride-64 caches (results/probes/stride64/, 101 MB, all
#    from the smoke pass). scripts/probes/run_full.sh is resumable, one
#    process at a time; extraction rates in stride64/extraction_log.
if want probes; then hdr "results/probes/stride64 (smoke: minutes; full ladder: hours)";
  bash scripts/probes/run_full.sh
fi

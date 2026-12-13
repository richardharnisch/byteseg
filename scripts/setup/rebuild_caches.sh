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
# Sections: sepp-convert decontam speed2-onnx
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"

CACHE_SECTIONS="sepp-convert decontam speed2-onnx"

usage () {
  cat <<'USAGE'
Usage: bash scripts/setup/rebuild_caches.sh [section ...]
Sections: sepp-convert decontam speed2-onnx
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

# 1. SEPP converted splits (data/sepp/{en,de,fr,it}, excluded). Needs the
#    official zip (fetch_assets.sh sepp).
if want sepp-convert; then hdr "data/sepp/{en,de,fr,it} (~12 min)";
  [ -e data/sepp/raw/sepp_nlg_2021_data_v5.zip ] || \
    { echo "SEPP zip missing - run fetch_assets.sh sepp"; exit 1; }
  $PY -I scripts/sepp/convert.py \
    --indir data/sepp/extracted/sepp_nlg_2021_data_v5/sepp_nlg_2021_data \
    --outdir data/sepp --statsdir results/sepp/stats
fi

# 2. Decontamination index arrays (data/corpus/decontam/*.npy + parts/,
#    ~1.3 GB) and dev decontamination index (data/corpus/decontam_dev).
if want decontam; then hdr "data/corpus/decontam/*.npy + decontam_dev (~3 min)";
  nice -n 10 envs/corpus/bin/python scripts/corpus/build_decontam_index.py && \
  nice -n 10 envs/corpus/bin/python scripts/corpus/build_decontam_index.py --verify && \
  nice -n 10 envs/corpus/bin/python scripts/corpus/build_decontam_index.py --sources devsets2 --out data/corpus/decontam_dev && \
  nice -n 10 envs/corpus/bin/python scripts/corpus/build_decontam_index.py --sources devsets2 --verify
fi

# 3. int8-quantized SaT ONNX (results/speed2/int8/) and student ONNX exports
#    (results/speed2/students/).
if want speed2-onnx; then hdr "results/speed2/{int8,students}/*.onnx (minutes each)";
  $PY scripts/speed2/quantize_sat.py
  $PY scripts/speed2/students_prep.py
fi

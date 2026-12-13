#!/usr/bin/env bash
# Step 1: build every data artefact of the pipeline from public downloads.
#
#   (a) the SaT evaluation sets (test): <out>/sateval/evalsets - UD v2.13,
#       OPUS100 (hub revision pinned in build_evalsets.py), Ersatz, TED2020,
#       tweets (sl, sr) and code-switching (es-en, tr-de), clean and the
#       corrupted-asr variants char/moses/mosesne/sacrene, exactly as
#       committed (TED2020 cells have no clean file and no sacrene variant,
#       and lt/pl/ru/tr have no TED2020 mosesne variant);
#   (b) the dev sets: <out>/sateval/devsets (dev mirror), devsets_sib (extra
#       dev cells) and devsets2 (their union, symlinks), filtered against
#       the test tree of (a). (a) and (b) end with `sha256sum -c` against
#       data/sateval/SHA256SUMS (only the built languages with --langs);
#   (c) the decontamination indices: <out>/corpus/decontam (main: the
#       evaluation sets of (a) plus the SEPP-NLG dev/test splits) and
#       <out>/corpus/decontam_dev (dev: devsets2). The dev index rebuilds
#       byte-identically. The original main index additionally covered an
#       earlier evaluation set (UD 2.19 dev/test sentences) that is no
#       longer part of the repository, and predates the sacrene files, so a
#       rebuilt main index matches it in method, not byte for byte - and so
#       does a web sample filtered with it. A full main build takes about
#       10 minutes and 8 GB of memory;
#   (d) the web-corpus sample: <out>/corpus/full, one sampler run per
#       language (FineWeb sample-10BT for en, FineWeb-2 otherwise, at the
#       pinned revisions of results/corpus/config_sizes.json), tier budgets
#       (200M/100M/50M characters; byteseg.research.corpus.TIERS), 100M-char
#       shards, documents overlapping the main index dropped. For cs, de
#       and el the original samplers lost the start of their stream to a
#       resume bug (fixed since): their corpora begin after the first
#       23,153 / 24,673 / 24,132 accepted documents of an uninterrupted
#       run, which sample.py --skip-docs reproduces (SKIP_DOCS below).
#       Sampled with the original index, the first 20M characters of all 81
#       training languages (the part the labelling step reads) then match
#       the original build's labelled cut in document count and character
#       total. With the index step (c) builds, which lacks the UD 2.19
#       part, a few documents only that part flagged are kept: checked on
#       cs, de, el, fr, the 20M cut gains 1 (cs) and 4 (de) of about 6,000
#       documents; el and fr are identical;
#   (e) the prefix view the labelling step reads:
#       <out>/corpus/p2_view/p2_view.json - the first --view-chars
#       characters (whole documents) of every training language (the
#       benchmark languages of the dev tree without the code-switching
#       pairs: 81 for a full build).
#
# Environments: .venv (requirements/research.txt) runs every step except two
# that need the corpus environment (envs/corpus, requirements/corpus.txt;
# make it with `bash scripts/0_setup/make_envs.sh corpus`):
#   - reading the OPUS100 parquet files needs pyarrow, which only
#     envs/corpus has: the builders pass each parquet's rows through it
#     (--pyarrow-python);
#   - the web sampler streams with `datasets`, whose huggingface-hub
#     requirement conflicts with the one transformers needs in .venv.
# Inputs are fetched into data/sateval/{wtpsplit_repo,external,hf_home}
# (pinned commits, tags and revisions; existing files are kept). The main
# index also needs the SEPP-NLG data (bash scripts/5_evaluate/sepp/download.sh);
# step (c) converts the dev/test/surprise_test splits it indexes when they
# are missing from data/sepp/{en,de,fr,it}.
#
# Usage:
#   bash scripts/1_data/run.sh [--langs "de fr"] [--out DIR] [--steps abcde]
#                              [--chars N] [--view-chars N] [--jobs N]
#   --langs "L ..."  SaT languages (default: all 85). Code-switching pairs
#                    are built when one of their languages is included
#                    (the dev filter of a language reads them).
#   --out DIR        output root (default: data); outputs keep the layout
#                    above under it.
#   --steps S        any of a b c d e, in order (default: abcde).
#   --chars N        web characters per language (default: tier budget).
#   --view-chars N   characters per language in the view (default 100000000).
#   --jobs N         samplers running at once in (d) (default 1). Each
#                    language's record is its state.<lang>.<source>.json;
#                    the shared run_manifest.json is not written under a
#                    lock, so with N > 1 it can miss languages. A failed or
#                    interrupted sampler resumes where it stopped when the
#                    same command is run again.
#
# Full build: bash scripts/1_data/run.sh
# Smoke test: bash scripts/1_data/run.sh --langs "de fr" --out /tmp/smoke \
#                 --chars 3000000 --view-chars 1000000 --jobs 2
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
CORPUS_PY="$ROOT/envs/corpus/bin/python"
FW2_REV=af9c13333eb981300149d5ca60a8e9d659b276b9       # config_sizes.json fw2_revision
FINEWEB_REV=9bb295ddab0e05d785b879661af7260fed5140fc   # config_sizes.json fineweb_revision
TED_NO_MOSESNE="lt pl ru tr"
SKIP_DOCS="cs=23153 de=24673 el=24132"   # sample.py --skip-docs, see (d)
SEPP_LANGS="en de fr it"

LANGS=all OUT=data STEPS=abcde CHARS="" VIEW_CHARS=100000000 JOBS=1
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --langs) LANGS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --steps) STEPS=$2; shift 2 ;;
    --chars) CHARS=$2; shift 2 ;;
    --view-chars) VIEW_CHARS=$2; shift 2 ;;
    --jobs) JOBS=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "run.sh: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
done
want() { case "$STEPS" in *"$1"*) return 0 ;; *) return 1 ;; esac; }
log() { echo "== $(date -u +%H:%M:%S) $*"; }

case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT" ;; esac
EV=$OUT/sateval/evalsets DV=$OUT/sateval/devsets SIB=$OUT/sateval/devsets_sib
DV2=$OUT/sateval/devsets2 IDX=$OUT/corpus/decontam IDX_DEV=$OUT/corpus/decontam_dev
WEB=$OUT/corpus/full VIEW=$OUT/corpus/p2_view/p2_view.json

[ -x "$PY" ] || { echo "missing $PY: bash scripts/0_setup/make_envs.sh research" >&2; exit 1; }
if want a || want b || want d; then
  [ -x "$CORPUS_PY" ] || { echo "missing $CORPUS_PY: bash scripts/0_setup/make_envs.sh corpus" >&2; exit 1; }
fi

clone_at() {  # clone_at <dest> <url> <commit>
  [ -e "$1" ] && return 0
  mkdir -p "$(dirname "$1")"
  git clone --quiet "$2" "$1" && git -C "$1" checkout --quiet --detach "$3"
}
fetch_url() {  # fetch_url <url> <dest>
  [ -e "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  curl -fsSL --retry 3 --retry-delay 5 -o "$2.part" "$1" && mv "$2.part" "$2"
}
in_list() { case " $2 " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

# language list (wtpsplit's language_info.csv = the 85 SaT languages)
clone_at data/sateval/wtpsplit_repo https://github.com/segment-any-text/wtpsplit \
  3ef928c8e163d11dc6f6336ad610bff2ffe0bda4
ALL=$(tail -n +2 data/sateval/wtpsplit_repo/wtpsplit/data/language_info.csv | cut -d, -f1 | tr '\n' ' ')
if [ "$LANGS" = all ]; then L="$ALL" LARG=all; else
  L=""; for l in $LANGS; do in_list "$l" "$ALL" || { echo "unknown language $l" >&2; exit 2; }; L="$L $l"; done
  LARG=$L
fi
PAIRS=""
for p in es-en tr-de; do
  for l in ${p/-/ }; do in_list "$l" "$L" && { PAIRS="$PAIRS $p"; break; }; done
done
TWEETS=""; for l in sl sr; do in_list "$l" "$L" && TWEETS="$TWEETS $l"; done
TED=""; TED_NM=""
for l in $L; do if in_list "$l" "$TED_NO_MOSESNE"; then TED_NM="$TED_NM $l"; else TED="$TED $l"; fi; done
log "languages:$( [ "$LANGS" = all ] && echo " all 85" || echo "$L"); pairs:${PAIRS:- none}; out $OUT"

if want a; then
  log "(a) inputs"
  clone_at data/sateval/external/ersatz-test-suite https://github.com/rewicks/ersatz-test-suite \
    062b4dc8881f9d3fafde8c71e0157474404ff486
  "$PY" -I scripts/1_data/fetch_ud.py --version 2.13 --langs $LARG \
    $(in_list tr-de "$PAIRS" && echo --code-switching)
  if in_list es-en "$PAIRS"; then  # not in any UD release: the annotating-branch file
    fetch_url https://raw.githubusercontent.com/UniversalDependencies/UD_Spanish_English-Miami/53954c50558b701bbbebf81ea09d3144ca1361ff/not-to-release/en-spa_codeswitched_sentences.conllu \
      data/sateval/external/code-switching/UD_Spanish_English-Miami/en-spa_codeswitched_sentences.conllu
  fi
  SS=data/sateval/external/short-sequences
  if in_list sr "$TWEETS"; then
    fetch_url "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1794/reldi-normtagner-sr-train.conllu.gz?sequence=3&isAllowed=y" \
      $SS/serbian/reldi-normtagner-sr-train.conllu.gz
    fetch_url "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1794/reldi-normtagner-sr-test.conllu.gz?sequence=5&isAllowed=y" \
      $SS/serbian/reldi-normtagner-sr-test.conllu.gz
  fi
  if in_list sl "$TWEETS" && [ ! -e $SS/slovenian/Janes-Tag.3.0.CoNLL-U ]; then
    T=$(mktemp -d)
    fetch_url "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1732/Janes-Tag.3.0.CoNLL-U.zip?sequence=2&isAllowed=y" "$T/janes.zip"
    mkdir "$T/x" && unzip -q "$T/janes.zip" -d "$T/x"  # untrusted archive: its own empty dir
    mkdir -p $SS/slovenian && mv "$T/x/Janes-Tag.3.0.CoNLL-U" $SS/slovenian/
    rm -rf "$T"
  fi

  log "(a) evaluation sets -> $EV"
  B=("$PY" -I scripts/1_data/build_evalsets.py --out-root "$EV" --pyarrow-python "$CORPUS_PY")
  "${B[@]}" --langs $LARG --datasets ud opus100 ersatz --corruptions char moses mosesne sacrene
  [ -z "$TED" ] || "${B[@]}" --langs $TED --datasets ted2020 --corruptions char moses mosesne
  [ -z "$TED_NM" ] || "${B[@]}" --langs $TED_NM --datasets ted2020 --corruptions char moses
  if [ -n "$TWEETS$PAIRS" ]; then
    D=(); [ -n "$TWEETS" ] && D+=(tweets); [ -n "$PAIRS" ] && D+=(code-switching)
    "${B[@]}" --langs ${TWEETS:-en} --datasets "${D[@]}" \
      $( [ -n "$PAIRS" ] && echo --code-switching-pairs $PAIRS)
  fi
fi

if want b; then
  log "(b) dev sets -> $DV, $SIB, $DV2"
  "$PY" -I scripts/1_data/build_evalsets.py --split dev --langs $LARG \
    --out-root "$DV" --evalsets-root "$EV" --pyarrow-python "$CORPUS_PY"
  "$PY" -I scripts/1_data/build_devsets_sib.py --out-root "$SIB" --evalsets-root "$EV" \
    --pyarrow-python "$CORPUS_PY" $( [ "$LANGS" = all ] || echo --langs $L)
  "$PY" -I scripts/1_data/build_devsets_sib.py --out-root "$SIB" --devsets-root "$DV" --make-union "$DV2"
fi

if want a || want b; then
  log "checksums against data/sateval/SHA256SUMS"
  TREES=""; want a && TREES="evalsets"; want b && TREES="$TREES devsets devsets_sib devsets2"
  DIRS=$(echo $L $PAIRS | tr ' ' '|')
  EXPECT=$(mktemp) BUILT=$(mktemp)
  for t in $TREES; do
    grep -E "  data/sateval/$t/($DIRS)/[^/]+\$" data/sateval/SHA256SUMS || true
  done | sed "s#  data/#  $OUT/#" > "$EXPECT"
  for t in $TREES; do
    ( cd "$OUT/sateval" && find "$t" \( -type f -o -type l \) -name '*.jsonl' ) \
      | { grep -E "^$t/($DIRS)/" || true; }
  done | sed 's#^#data/sateval/#' | sort > "$BUILT"
  # every expected file must match, and no file may be built that the
  # committed trees do not have
  sha256sum -c --quiet "$EXPECT"
  echo "$(wc -l < "$EXPECT") files match data/sateval/SHA256SUMS"
  EXTRA=$(sed "s#  $OUT/#  data/#" "$EXPECT" | cut -c67- | sort | comm -13 - "$BUILT")
  rm -f "$EXPECT" "$BUILT"
  [ -z "$EXTRA" ] || { echo "built files not in data/sateval/SHA256SUMS:"; echo "$EXTRA"; exit 1; }
fi

if want c; then
  S=""; for l in $SEPP_LANGS; do in_list "$l" "$L" && S="$S $l"; done
  SEPP_RAW=data/sepp/extracted/sepp_nlg_2021_data_v5/sepp_nlg_2021_data
  for l in $S; do for split in dev test surprise_test; do
    [ -d data/sepp/$l/$split ] && continue
    [ -d $SEPP_RAW ] || { echo "SEPP-NLG data missing: bash scripts/5_evaluate/sepp/download.sh" >&2; exit 1; }
    "$PY" -I scripts/5_evaluate/sepp/convert.py --indir $SEPP_RAW --outdir data/sepp \
      --statsdir data/sepp/extracted/stats --langs $l --splits $split
  done; done
  log "(c) decontamination indices -> $IDX, $IDX_DEV"
  "$PY" scripts/1_data/build_decontam_index.py --evalsets "$EV" --sepp-langs $S --out "$IDX"
  "$PY" scripts/1_data/build_decontam_index.py --sources devsets2 --devsets2 "$DV2" --out "$IDX_DEV"
fi

if want d; then
  log "(d) web sample -> $WEB ($JOBS at once)"
  sha256sum -c --quiet "$IDX/PINS.sha256"
  mkdir -p "$WEB/logs"
  sample_one() {  # sample_one <lang>: up to 3 attempts; sample.py resumes from its state
    local rev=$FW2_REV; [ "$1" = en ] && rev=$FINEWEB_REV
    local skip=0 kv; for kv in $SKIP_DOCS; do [ "${kv%%=*}" = "$1" ] && skip=${kv#*=}; done
    for attempt in 1 2 3; do
      if "$CORPUS_PY" -I scripts/1_data/sample.py --lang "$1" --out "$WEB" \
           --shard-chars 100000000 --decontam-index "$IDX" --on-contaminated drop \
           --revision "$rev" --skip-docs "$skip" ${CHARS:+--chars $CHARS} \
           >> "$WEB/logs/$1.log" 2>&1; then
        tail -n 2 "$WEB/logs/$1.log" | head -n 1; return 0
      fi
      echo "[$1] attempt $attempt failed (see $WEB/logs/$1.log)"
    done
    return 1
  }
  export -f sample_one; export CORPUS_PY WEB IDX CHARS FW2_REV FINEWEB_REV SKIP_DOCS
  echo $L | tr ' ' '\n' | xargs -P "$JOBS" -I{} bash -c 'sample_one {}'
fi

if want e; then
  log "(e) prefix view -> $VIEW"
  TRAIN=$("$PY" -I scripts/3_train/benchmark_langs.py --what train --devsets-root "$DV")
  "$PY" -I scripts/1_data/make_view.py --corpus "$WEB" --out "$VIEW" --chars "$VIEW_CHARS" --langs $TRAIN
fi
log "done"

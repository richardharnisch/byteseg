#!/usr/bin/env bash
# Download the third-party models and data that evaluation and timing need
# and that are not in git, at pinned versions (commit / hub revision /
# URL + SHA-256), into the paths the code expects.  Idempotent: an
# existing target is skipped.
#
#   bash scripts/0_setup/fetch_assets.sh [SECTION ...]   (default: all sections)
#   bash scripts/0_setup/fetch_assets.sh verify          (sha256sum -c of the downloads)
#   bash scripts/0_setup/fetch_assets.sh check           (every pinned source resolves; no downloads)
#
# Sections:
#   hf           SaT models segment-any-text/sat-{1l-sm,3l-sm,3l,12l-sm} and
#                the XLM-R tokenizer (facebookAI/xlm-roberta-base) into the
#                Hugging Face cache ($HF_HOME if set); also what the label
#                and data steps load
#   stanza       stanfordnlp/stanza-{en,de,es,fr,it,pl,ru,tr} (tool baseline)
#   udpipe       the 8 UDPipe 1 UD 2.5 models of the benchmark treebanks,
#                into results/baselines/udpipe_models/
#   nltk         NLTK's pretrained Punkt (punkt_tab) into $NLTK_DATA
#                (default ~/.cache/nltk_data)
#   home-models  Ersatz models into $ERSATZ (default
#                ~/.cache/byteseg-home/.ersatz) and NNSplit models for
#                de en fr no ru sv tr uk zh into $NNSPLIT_CACHE (default
#                ~/.cache/nnsplit); the tool worker uses the same defaults
#   git          the wtpsplit repository at the pinned commit
#                (data/sateval/wtpsplit_repo; the SaT reproduction compares
#                with the authors' released numbers in it)
#   sepp         SEPP-NLG 2021 data (scripts/5_evaluate/sepp/download.sh)
#
# Checksums: scripts/0_setup/assets.sha256 (repo-relative files) and
# scripts/0_setup/assets_home.sha256 (paths relative to $HOME, at the
# default cache locations).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"

SECTIONS="hf stanza udpipe nltk home-models git sepp"
ERSATZ_DIR="${ERSATZ:-$HOME/.cache/byteseg-home/.ersatz}"
NNSPLIT_DIR="${NNSPLIT_CACHE:-$HOME/.cache/nnsplit}"
NLTK_DIR="${NLTK_DATA:-$HOME/.cache/nltk_data}"

HF_MODELS="
segment-any-text/sat-1l-sm 00a783439c201b20ee91ee1624dc817f1bf0e578
segment-any-text/sat-3l-sm 137da054051ad9f1eac42025f758db4ac9f22535
segment-any-text/sat-3l a3b7ba6b61881d619989757aea971cde7d3d6a98
segment-any-text/sat-12l-sm d70c72a9331b2d5a9e82baad00c64964a23a09bb
facebookAI/xlm-roberta-base e73636d4f797dec63c3081bb6ed5c7b0bb3f2089
"
STANZA_MODELS="
stanfordnlp/stanza-en 03960e981a2e7e86151a898a8e675d2026cecc73
stanfordnlp/stanza-de e7acb8e5f0ff683032c9c60fe95c2a003c672a16
stanfordnlp/stanza-es d14af22f10ba89693231cacf1cbc073b5e56fe89
stanfordnlp/stanza-fr caeb7742148cb0368e4a0f2c68a0f7b09bc22880
stanfordnlp/stanza-it 56584df8218c8db87a8941383cd3ab9741bc28d2
stanfordnlp/stanza-pl 1930012370854bb19fb29e33e86203fef47c7941
stanfordnlp/stanza-ru 5cb6d5c9240c721af08c9a66edefdc9ea8dc4c0b
stanfordnlp/stanza-tr 3d689197d175200faaa98110542e2b507ccc3db1
"
# UD 2.5 bundle 191206 (LINDAT handle 11234/1-3131): file name and
# bitstream id; one model per benchmark treebank of the 8 languages
UDPIPE_MODELS="
english-gum-ud-2.5-191206.udpipe ecd50243-9b53-4254-b4b7-3e8480a060aa
french-gsd-ud-2.5-191206.udpipe 75091a21-f175-4a57-8bbd-8f9a12a7d417
german-gsd-ud-2.5-191206.udpipe 9aacee5d-a347-42ac-89cf-f509511f8592
italian-isdt-ud-2.5-191206.udpipe ee10c62a-01c5-42cb-a8b6-b7751c5da12c
polish-pdb-ud-2.5-191206.udpipe 3da49192-d502-483b-8592-66eb503b8e60
russian-taiga-ud-2.5-191206.udpipe 6a63cf59-05ee-4f51-a26a-12b32e1b152b
spanish-ancora-ud-2.5-191206.udpipe 52474ca8-939b-4fcf-80b0-228679464582
turkish-imst-ud-2.5-191206.udpipe 9308edfd-6a11-4774-8dac-c64f13778d2a
"
LINDAT=https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams
ERSATZ_URL=https://github.com/rewicks/ersatz-models/raw/main
ERSATZ_LANGS="en de es fr pl ru tr"
NNSPLIT_URL=https://raw.githubusercontent.com/bminixhofer/nnsplit/0.5.9/models
NNSPLIT_LANGS="de en fr no ru sv tr uk zh"
WTPSPLIT_COMMIT=3ef928c8e163d11dc6f6336ad610bff2ffe0bda4

usage () { sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'; }

WANT=""
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
  esac
  case " $SECTIONS check verify " in
    *" $arg "*) WANT="$WANT $arg" ;;
    *) echo "fetch_assets.sh: unknown argument '$arg'" >&2; usage >&2; exit 2 ;;
  esac
done
[ -n "$WANT" ] || WANT="$SECTIONS"
want () { case " $WANT " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

hf_snapshot () {  # hf_snapshot <repo id> <revision>
  "$PY" - "$@" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1], sys.argv[2]
print(f"[hf] {repo}@{rev[:12]} -> {snapshot_download(repo_id=repo, revision=rev)}")
PYEOF
}

hf_refs_main () {  # hf_refs_main <repo id> <pinned sha>
  # A snapshot downloaded at a pinned commit leaves no refs/main in the HF
  # cache, so a later HF_HUB_OFFLINE=1 load (which resolves 'main') fails.
  # Write refs/main = the pin, but only while the Hub's main IS the pin.
  "$PY" - "$@" <<'PYEOF'
import os
import sys
from huggingface_hub import HfApi, constants

repo, pinned = sys.argv[1], sys.argv[2]
ref = os.path.join(constants.HF_HUB_CACHE,
                   "models--" + repo.replace("/", "--"), "refs", "main")
try:
    main_sha = HfApi().model_info(repo_id=repo, revision="main").sha
except Exception as e:  # noqa: BLE001
    sys.exit(print(f"[hf-refs] WARNING {repo}: Hub unreachable ({e}); refs/main not written"))
if main_sha != pinned:
    sys.exit(print(f"[hf-refs] WARNING {repo}: Hub main is {main_sha}, pinned "
                   f"{pinned}; refs/main not written (offline loads of 'main' will fail)"))
os.makedirs(os.path.dirname(ref), exist_ok=True)
with open(ref, "w") as f:
    f.write(pinned)
print(f"[hf-refs] {repo}: refs/main -> {pinned}")
PYEOF
}

fetch_url () {  # fetch_url <url> <dest>
  local url="$1" dest="$2"
  if [ -e "$dest" ]; then echo "[skip] $dest"; return 0; fi
  mkdir -p "$(dirname "$dest")"
  echo "[get] $url"
  curl -fsSL --retry 3 --retry-delay 5 -o "$dest" "$url"
}

if want hf; then
  echo "== Hugging Face models =="
  echo "$HF_MODELS" | while read -r repo rev; do
    [ -n "$repo" ] || continue
    hf_snapshot "$repo" "$rev"
    hf_refs_main "$repo" "$rev"
  done
fi

if want stanza; then
  echo "== Stanza tokenize models =="
  echo "$STANZA_MODELS" | while read -r repo rev; do
    if [ -n "$repo" ]; then hf_snapshot "$repo" "$rev"; fi
  done
fi

if want udpipe; then
  echo "== UDPipe 1 models =="
  echo "$UDPIPE_MODELS" | while read -r fname uuid; do
    if [ -n "$fname" ]; then
      fetch_url "$LINDAT/$uuid/content" "results/baselines/udpipe_models/$fname"
    fi
  done
fi

if want nltk; then
  echo "== NLTK punkt_tab -> $NLTK_DIR =="
  # nltk only downloads into a NLTK_DATA directory that exists and is not
  # group/world-writable
  mkdir -p "$NLTK_DIR" && chmod go-w "$NLTK_DIR"
  NLTK_DATA="$NLTK_DIR" "$PY" -c "import nltk; nltk.download('punkt_tab', download_dir='$NLTK_DIR')"
fi

if want home-models; then
  echo "== Ersatz -> $ERSATZ_DIR, NNSplit -> $NNSPLIT_DIR =="
  for lang in $ERSATZ_LANGS; do
    fetch_url "$ERSATZ_URL/monolingual/$lang/01.Jun.21.$lang.gz" "$ERSATZ_DIR/01.Jun.21.$lang.gz"
  done
  fetch_url "$ERSATZ_URL/multilingual/wmtlangs/01.Jun.21.multilingual.gz" \
    "$ERSATZ_DIR/01.Jun.21.multilingual.gz"
  for lang in $NNSPLIT_LANGS; do
    fetch_url "$NNSPLIT_URL/$lang/model.onnx" "$NNSPLIT_DIR/$lang/model.onnx"
  done
fi

if want git; then
  echo "== wtpsplit repository =="
  dest=data/sateval/wtpsplit_repo
  if [ -e "$dest" ]; then
    echo "[skip] $dest"
  else
    git clone --quiet https://github.com/segment-any-text/wtpsplit "$dest"
    git -C "$dest" checkout --quiet --detach "$WTPSPLIT_COMMIT"
  fi
fi

if want sepp; then
  bash scripts/5_evaluate/sepp/download.sh
fi

if want verify; then
  echo "== checksums (repository) =="
  sha256sum -c scripts/0_setup/assets.sha256
  echo "== checksums (home caches) =="
  # assets_home.sha256 lists the default locations; check the overrides
  # instead when ERSATZ / NNSPLIT_CACHE are set
  sed -e "s#^\([0-9a-f]\{64\}  \)\.cache/byteseg-home/\.ersatz/#\1$ERSATZ_DIR/#" \
      -e "s#^\([0-9a-f]\{64\}  \)\.cache/nnsplit/#\1$NNSPLIT_DIR/#" \
      scripts/0_setup/assets_home.sha256 | (cd "$HOME" && sha256sum -c -)
fi

if want check; then
  echo "== pinned sources (no downloads) =="
  fail=0
  ck () { if "${@:2}" >/dev/null 2>&1; then echo "[ok]   $1"; else echo "[FAIL] $1"; fail=1; fi; }
  url_ok () { curl -sfIL -o /dev/null -m 30 "$1"; }
  hf_ok () { curl -sf -o /dev/null -m 30 "https://huggingface.co/api/models/$1/revision/$2"; }
  while read -r repo rev; do
    if [ -n "$repo" ]; then ck "HF $repo@${rev:0:12}" hf_ok "$repo" "$rev"; fi
  done <<< "$HF_MODELS$STANZA_MODELS"
  while read -r fname uuid; do
    if [ -n "$fname" ]; then ck "LINDAT $fname" url_ok "$LINDAT/$uuid/content"; fi
  done <<< "$UDPIPE_MODELS"
  for lang in $ERSATZ_LANGS; do ck "ersatz $lang" url_ok "$ERSATZ_URL/monolingual/$lang/01.Jun.21.$lang.gz"; done
  ck "ersatz multilingual" url_ok "$ERSATZ_URL/multilingual/wmtlangs/01.Jun.21.multilingual.gz"
  for lang in $NNSPLIT_LANGS; do ck "nnsplit $lang" url_ok "$NNSPLIT_URL/$lang/model.onnx"; done
  ck "wtpsplit@${WTPSPLIT_COMMIT:0:12}" curl -sf -o /dev/null -m 30 \
    "https://api.github.com/repos/segment-any-text/wtpsplit/commits/$WTPSPLIT_COMMIT"
  ck "SEPP-NLG 2021 data" curl -sfIL -o /dev/null -m 30 -u "g3fMhMZU2uo32mf:" \
    "https://drive.switch.ch/public.php/webdav/sepp_nlg_2021_data_v5.zip"
  [ "$fail" = 0 ]
fi

#!/usr/bin/env bash
# Re-download every third-party asset that is excluded from git, at the
# exact pinned version (commit / tag / hub revision / URL+SHA-256), into the
# paths the code expects. Idempotent: an existing target is skipped, so the
# script can be re-run after a partial download.
#
# Checksums: ASSETS.sha256 (repo-relative files) and ASSETS.home.sha256
# (runtime model caches under $HOME).
#
# Sections (default: all download sections):
#   git ud-tarballs eval-ud sepp hf hf-sateval trankit udpipe tweets
#   stanza nltk home-models misc
# Special modes:
#   check     verify every source resolves (no full downloads):
#             GitHub commit existence via gh api, HTTP HEAD for URLs,
#             HF API revision lookup, gh release view for release assets
#   verify    sha256sum -c over everything downloaded
#
# Usage: bash scripts/setup/fetch_assets.sh [section ...] | check | verify
#   Unknown arguments are rejected with a usage message and exit 2;
#   --check is accepted as an alias of check; no argument = all download
#   sections (check and verify are never run implicitly).
#
# HF_HOME: the 'hf' section downloads into the DEFAULT HF cache unless
# HF_HOME is set (then into $HF_HOME) - a cluster can pre-download with
#   HF_HOME=/path/to/hf_home bash scripts/setup/fetch_assets.sh hf
#
# ERSATZ / NNSPLIT_CACHE / NLTK_DATA: machine-specific locations for the
# three runtime model caches that live under $HOME by default (ersatz
# models in $HOME/.ersatz, nnsplit models in $HOME/.cache/nnsplit, NLTK
# punkt_tab in $HOME/nltk_data). On a machine where $HOME must stay
# read-only except for ~/.cache, export
#   ERSATZ=~/.cache/sat-cascade-home/.ersatz
#   NNSPLIT_CACHE=~/.cache/nnsplit        (already the default)
#   NLTK_DATA=~/.cache/nltk_data
# before running the 'nltk' / 'home-models' sections (and 'verify');
# baseline runs must export the same variables. Defaults with the
# variables unset are unchanged ($HOME locations). See SETUP.md, section
# "Home-directory caches on restricted machines".
#
# Sizes (on-disk, measured 2026-12-07): data/ud 0.7 GB, data/ud219 0.9 GB,
# data/ud-tools 6 MB, wtpsplit_repo 92 MB, sateval/external 2.8 GB,
# sateval/hf_home 2.3 GB, SEPP raw+extracted 2.5 GB, trankit_models 2.5 GB,
# udpipe_models 0.2 GB, default-cache HF models ~10 GB, stanza ~8 GB,
# $HOME ersatz+nnsplit models 0.1 GB.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
PY_SATEVAL="$ROOT/envs/sateval/bin/python"
GH_REPO="richardharnisch/sat-cascade"
RELEASE_TAG="artifacts-2026-12"

DOWNLOAD_SECTIONS="git ud-tarballs eval-ud sepp hf hf-sateval trankit udpipe tweets stanza nltk home-models misc"
SPECIAL_SECTIONS="check verify"

usage () {
  cat <<'USAGE'
Usage: bash scripts/setup/fetch_assets.sh [section ...] | check | verify

Sections (default when no argument is given: all download sections):
  git ud-tarballs eval-ud sepp hf hf-sateval trankit udpipe tweets
  stanza nltk home-models misc
Special modes:
  check    verify every pinned source resolves, no downloads (GitHub
           commits/tags via gh api / git ls-remote, HTTP HEAD for URLs,
           HF API revision lookup, gh release view for release assets)
  verify   sha256sum -c over everything downloaded
A leading '--' is accepted as an alias prefix (e.g. --check == check);
unknown arguments are rejected. -h / --help prints this help.
USAGE
}

WANT=""
for arg in "$@"; do
  case "$arg" in
    -h|--help) usage; exit 0 ;;
    --*) arg="${arg#--}" ;;
  esac
  case " $DOWNLOAD_SECTIONS $SPECIAL_SECTIONS " in
    *" $arg "*) WANT="$WANT${WANT:+ }$arg" ;;
    *) echo "fetch_assets.sh: unknown argument '$arg'" >&2
       echo >&2
       usage
       exit 2 ;;
  esac
done
[ -n "$WANT" ] || WANT="$DOWNLOAD_SECTIONS"
want () { case " $WANT " in *" $1 "*) return 0;; *) return 1;; esac; }

hf_snapshot () {  # hf_snapshot <repo id> <revision> [allow_patterns...]
  "$PY" - "$@" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1], sys.argv[2]
allow = sys.argv[3:] or None
print(f"[hf] {repo}@{rev[:12]} -> {snapshot_download(repo_id=repo, revision=rev, allow_patterns=allow)}")
PYEOF
}

hf_refs_main () {  # hf_refs_main <repo id> <pinned sha>
  # A snapshot downloaded at a pinned commit sha leaves no refs/main in the
  # HF cache, so a later load with HF_HUB_OFFLINE=1 (which resolves the
  # revision 'main') fails with "couldn't find them in the cached files".
  # Write refs/main containing the pinned sha ONLY when the Hub's current
  # main commit IS the pinned sha; otherwise warn with both shas and write
  # nothing. If the Hub cannot be reached, warn and continue.
  "$PY" - "$@" <<'PYEOF'
import os
import sys
from huggingface_hub import HfApi, constants

repo, pinned = sys.argv[1], sys.argv[2]
ref_path = os.path.join(
    constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "refs", "main"
)
try:
    main_sha = HfApi().model_info(repo_id=repo, revision="main").sha
except Exception as e:  # noqa: BLE001
    print(f"[hf-refs] WARNING {repo}: cannot reach the Hub to look up 'main' "
          f"({type(e).__name__}: {e}); refs/main not written")
    sys.exit(0)
if main_sha != pinned:
    print(f"[hf-refs] WARNING {repo}: Hub main is {main_sha} but the pinned "
          f"snapshot is {pinned}; refs/main NOT written (offline loads that "
          f"resolve 'main' will not find this snapshot)")
    sys.exit(0)
if os.path.exists(ref_path) and open(ref_path).read() == pinned:
    print(f"[hf-refs] {repo}: refs/main already -> {pinned}")
    sys.exit(0)
os.makedirs(os.path.dirname(ref_path), exist_ok=True)
with open(ref_path, "w") as f:
    f.write(pinned)
print(f"[hf-refs] {repo}: wrote refs/main -> {pinned} (Hub main == pinned)")
PYEOF
}

clone_at () {  # clone_at <dest> <url> <commit>
  local dest="$1" url="$2" commit="$3"
  if [ -e "$dest" ]; then echo "[skip] $dest"; return 0; fi
  echo "[clone] $dest @ $commit"
  mkdir -p "$(dirname "$dest")"
  git clone --quiet "$url" "$dest"
  git -C "$dest" checkout --quiet --detach "$commit"
}

clone_at_tag () {  # clone_at_tag <dest> <url> <tag> <expected sha>
  local dest="$1" url="$2" tag="$3" sha="$4"
  if [ -e "$dest" ]; then echo "[skip] $dest"; return 0; fi
  echo "[clone] $dest @ $tag ($sha)"
  mkdir -p "$(dirname "$dest")"
  git clone --quiet --branch "$tag" "$url" "$dest"
  local got
  got="$(git -C "$dest" rev-parse HEAD)"
  if [ "$got" != "$sha" ]; then
    echo "[FAIL] $dest: tag $tag moved: got $got, expected $sha" >&2
    exit 1
  fi
}

fetch_url () {  # fetch_url <url> <dest>
  local url="$1" dest="$2"
  if [ -e "$dest" ]; then echo "[skip] $dest"; return 0; fi
  mkdir -p "$(dirname "$dest")"
  echo "[get] $url"
  curl -fsSL --retry 3 --retry-delay 5 -o "$dest" "$url"
}

# =========================================================================
if want git; then
echo "== git-cloned sources (pinned commits) =="
clone_at data/ud-tools https://github.com/UniversalDependencies/tools 41e70016dd96b88b9a6c3b78b9df4e93624ea024
# --- data/ud: UD master clones (as of 2026-11-10; per-repo recorded commit) ---
clone_at data/ud/UD_English-EWT https://github.com/UniversalDependencies/UD_English-EWT 491be069d36e378f67c29f183699eea88308ea42
clone_at data/ud/UD_English-GUM https://github.com/UniversalDependencies/UD_English-GUM 8e168382a25686ca6253deb7c4ef839494ddb154
clone_at data/ud/UD_English-PUD https://github.com/UniversalDependencies/UD_English-PUD a697bab43d4111073356de0df5802488bca3de7e
clone_at data/ud/UD_French-GSD https://github.com/UniversalDependencies/UD_French-GSD 7110d4660ba088b630eb5928a6a1d35523898e05
clone_at data/ud/UD_German-GSD https://github.com/UniversalDependencies/UD_German-GSD f223fbc336bcbf445ccc3a9c05d5833023cb6148
clone_at data/ud/UD_Italian-ISDT https://github.com/UniversalDependencies/UD_Italian-ISDT 155bd688b87b02a0df4dfc36908546a3cf274688
clone_at data/ud/UD_Polish-PDB https://github.com/UniversalDependencies/UD_Polish-PDB d5c68e37e7c927028907b5a8b7bbc6e77a0f393c
clone_at data/ud/UD_Russian-PUD https://github.com/UniversalDependencies/UD_Russian-PUD 0e7758a9bb7f85c51c9aaef64a707df7ae321bdc
clone_at data/ud/UD_Russian-SynTagRus https://github.com/UniversalDependencies/UD_Russian-SynTagRus 8b32a94d090be3f023c0c7bbd30804c84efe5f96
clone_at data/ud/UD_Russian-Taiga https://github.com/UniversalDependencies/UD_Russian-Taiga 445ea57e47a3adae3146d0a42d2a8876214f2d20
clone_at data/ud/UD_Spanish-AnCora https://github.com/UniversalDependencies/UD_Spanish-AnCora 3ea1f747220979d91787a6d04b85734a42bf22a4
clone_at data/ud/UD_Spanish-GSD https://github.com/UniversalDependencies/UD_Spanish-GSD 1b694f5c6bbeed3b130c6eeae75d70836a360832
clone_at data/ud/UD_Spanish-PUD https://github.com/UniversalDependencies/UD_Spanish-PUD 60d321d863e5863d3b3ef31766cdcdd0fb4ebddc
clone_at data/ud/UD_Turkish-IMST https://github.com/UniversalDependencies/UD_Turkish-IMST 2301d245401cc5f90ee5491c9396ba6e451a146a
# --- data/ud219: UD r2.19 clones (exact recorded commit per repo; some
#     treebanks have no r2.19 tag and sit at their newest tag <= r2.19) ---
clone_at_tag data/ud219/UD_English-EWT https://github.com/UniversalDependencies/UD_English-EWT.git r2.19 6b021622f3ab7902730f313fa5955a8b8cdd52b8
clone_at_tag data/ud219/UD_English-GUM https://github.com/UniversalDependencies/UD_English-GUM.git r2.19 e92f501b037ebd38387d7479b99aa2a0c45b779e
clone_at_tag data/ud219/UD_English-PUD https://github.com/UniversalDependencies/UD_English-PUD.git r2.19 b476442618b0bd52c973bbc0235205397f765f03
clone_at_tag data/ud219/UD_French-GSD https://github.com/UniversalDependencies/UD_French-GSD.git r2.19 8759a998981de2e5e144d92c4fcdcee143ce99b2
clone_at_tag data/ud219/UD_French-PUD https://github.com/UniversalDependencies/UD_French-PUD.git r2.19 39795fdf1dfbe2c51a8a77256c41cd97c8107b01
clone_at_tag data/ud219/UD_German-GSD https://github.com/UniversalDependencies/UD_German-GSD.git r2.18 81d8c3612a88f5867fd089e9c0a5466ef230078b
clone_at_tag data/ud219/UD_German-PUD https://github.com/UniversalDependencies/UD_German-PUD.git r2.19 7240e319b194315c513aa922f1792d7338e1bee7
clone_at_tag data/ud219/UD_Hindi-HDTB https://github.com/UniversalDependencies/UD_Hindi-HDTB.git r2.19 54967649fa207179d8a2ff9a3c6acaa201445766
clone_at_tag data/ud219/UD_Hindi-PUD https://github.com/UniversalDependencies/UD_Hindi-PUD.git r2.19 7359d835b662849e1091007c8d57a81f2bb359eb
clone_at_tag data/ud219/UD_Italian-ISDT https://github.com/UniversalDependencies/UD_Italian-ISDT.git r2.17 4852011b996b9ec30d884a7a48e1118d0ce928f6
clone_at_tag data/ud219/UD_Italian-PUD https://github.com/UniversalDependencies/UD_Italian-PUD.git r2.19 85b341bc75e399cdaf278168fe5a9467ce8f7328
clone_at_tag data/ud219/UD_Korean-Kaist https://github.com/UniversalDependencies/UD_Korean-Kaist.git r2.19 1fbabb639c195dc246cecf436fffc96c49f3ec90
clone_at_tag data/ud219/UD_Korean-PUD https://github.com/UniversalDependencies/UD_Korean-PUD.git r2.19 ff0088129730dde47c0b36004c64ac173df782f5
clone_at_tag data/ud219/UD_Polish-PDB https://github.com/UniversalDependencies/UD_Polish-PDB.git r2.19 52f3630b7a72d0ded5aa9be6b0d3263e6c6cf775
clone_at_tag data/ud219/UD_Polish-PUD https://github.com/UniversalDependencies/UD_Polish-PUD.git r2.19 4ef4759414902ce01a5c44de5cc94ecf02cd4bf7
clone_at_tag data/ud219/UD_Russian-PUD https://github.com/UniversalDependencies/UD_Russian-PUD.git r2.19 878b61922328a8cecdec890a4352de981fcae5da
clone_at_tag data/ud219/UD_Russian-SynTagRus https://github.com/UniversalDependencies/UD_Russian-SynTagRus.git r2.19 26a8054a4ec7262af0d962534ee69e3c47218419
clone_at_tag data/ud219/UD_Russian-Taiga https://github.com/UniversalDependencies/UD_Russian-Taiga.git r2.19 25ec1a29bedcb51b8ca48f31b26f2cd8818739db
clone_at_tag data/ud219/UD_Spanish-AnCora https://github.com/UniversalDependencies/UD_Spanish-AnCora.git r2.19 bdb41b5f95db8e0a64217fcb8d15cd3ad38c34db
clone_at_tag data/ud219/UD_Spanish-GSD https://github.com/UniversalDependencies/UD_Spanish-GSD.git r2.19 c262f3ca7897ea3b7719731d5958948614e3a214
clone_at_tag data/ud219/UD_Spanish-PUD https://github.com/UniversalDependencies/UD_Spanish-PUD.git r2.19 e7ae2691ecf36988467016f57647dffb43d047bd
clone_at_tag data/ud219/UD_Turkish-BOUN https://github.com/UniversalDependencies/UD_Turkish-BOUN.git r2.18 0def94a229dcbc28d32192b0138b560c075c6d87
clone_at_tag data/ud219/UD_Turkish-IMST https://github.com/UniversalDependencies/UD_Turkish-IMST.git r2.18 64da444f835fdb32630ebd9c3f1f00760dbf3c53
clone_at_tag data/ud219/UD_Turkish-PUD https://github.com/UniversalDependencies/UD_Turkish-PUD.git r2.19 c1eaa2fabb3c615451cd3f12b35390f45aefaa7f
clone_at data/sateval/wtpsplit_repo https://github.com/segment-any-text/wtpsplit 3ef928c8e163d11dc6f6336ad610bff2ffe0bda4
clone_at data/sateval/external/ersatz-test-suite https://github.com/rewicks/ersatz-test-suite 062b4dc8881f9d3fafde8c71e0157474404ff486
clone_at data/sateval/external/MultiLegalSBD https://github.com/tobiasbrugger/MultiLegalSBD cd96f9790462e301d0eedf3f48a050c5f5319827
clone_at data/sateval/external/code-switching/CanVEC https://github.com/Bak3rLi/CanVEC 7059d2a83622088ed9a607e52f636e26ca2a922f
clone_at data/sateval/external/code-switching/Denglisch https://github.com/HaifaCLG/Denglisch 091013054fc4c5d40ede8c9692df572459a70832
# es-en code-switching file (not in any UD tarball; SATEVAL.md section 1):
fetch_url "https://raw.githubusercontent.com/UniversalDependencies/UD_Spanish_English-Miami/annotating/not-to-release/en-spa_codeswitched_sentences.conllu" \
  data/sateval/external/code-switching/UD_Spanish_English-Miami/en-spa_codeswitched_sentences.conllu
fi

# =========================================================================
if want ud-tarballs; then
echo "== official UD tarballs (sha256 in ASSETS.sha256) =="
# LINDAT moved to DSpace 7: the old .../repository/xmlui/bitstream/handle/...
# URLs now answer with the repository web app (HTTP 200, text/html) instead
# of the file, and the v2.10 tarball sits under a different handle than the
# one previously pinned (11234/1-4611 is "Universal Dependencies 2.9").
# Fetch each tarball from its bitstream content URL instead, found via the
# handle pages: v2.10 = hdl.handle.net/11234/1-4758 ("Universal Dependencies
# 2.10"), v2.13 = hdl.handle.net/11234/1-5287 ("Universal Dependencies 2.13").
fetch_url "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/446344b2-9352-4807-9099-6612418521fb/content" \
  data/sateval/external/ud_official/ud-treebanks-v2.10.tgz
fetch_url "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/b1705579-4ecd-4a7a-854b-438227bc9c67/content" \
  data/sateval/external/ud_official/ud-treebanks-v2.13.tgz
fi

# =========================================================================
if want eval-ud; then
echo "== per-treebank eval UD (v2.13 all languages + SAGT; v2.10 10-language subset) =="
# Reuses the repo's own fetcher (GitHub release tarballs per treebank; reads
# the treebank list from the pinned wtpsplit clone). Run 'git' section first.
"$PY_SATEVAL" -I scripts/sateval/fetch_ud.py --version 2.13 --langs all
"$PY_SATEVAL" -I scripts/sateval/fetch_ud.py --version 2.13 --test-only
"$PY_SATEVAL" -I scripts/sateval/fetch_ud.py --version 2.10 --langs en de fr es ru pl it tr hi ko
fi

# =========================================================================
if want sepp; then
echo "== SEPP-NLG 2021 official data =="
mkdir -p data/sepp/raw
# Preferred: preserved release asset of THIS private repo (the SWITCHdrive
# share is anonymous and public but under no availability guarantee).
if [ ! -e data/sepp/raw/sepp_nlg_2021_data_v5.zip ]; then
  echo "[release] downloading sepp_nlg_2021_data_v5.zip from $RELEASE_TAG"
  gh release download "$RELEASE_TAG" --repo "$GH_REPO" \
    --pattern "sepp_nlg_2021_data_v5.zip" --dir data/sepp/raw
fi
# The official SWITCHdrive share fills in everything else (scorer scripts,
# results spreadsheet, classification reports) and extracts:
#   scripts/sepp/download.sh   (skips files that already exist)
bash scripts/sepp/download.sh
fi

# =========================================================================
if want hf; then
echo "== HF model snapshots (revisions pinned; respects \$HF_HOME) =="
# Each hf_snapshot is followed by hf_refs_main: pinned-sha snapshots get no
# refs/main from the Hub, which breaks later HF_HUB_OFFLINE=1 loads that
# resolve 'main' (hf_refs_main writes it only while main == the pin).
hf_snapshot segment-any-text/sat-1l     9a19799b04da9d9aea976d857da9d5ec97cf71a2
hf_refs_main segment-any-text/sat-1l    9a19799b04da9d9aea976d857da9d5ec97cf71a2
hf_snapshot segment-any-text/sat-1l-sm  00a783439c201b20ee91ee1624dc817f1bf0e578
hf_refs_main segment-any-text/sat-1l-sm 00a783439c201b20ee91ee1624dc817f1bf0e578
hf_snapshot segment-any-text/sat-3l     a3b7ba6b61881d619989757aea971cde7d3d6a98
hf_refs_main segment-any-text/sat-3l    a3b7ba6b61881d619989757aea971cde7d3d6a98
hf_snapshot segment-any-text/sat-3l-sm  137da054051ad9f1eac42025f758db4ac9f22535
hf_refs_main segment-any-text/sat-3l-sm 137da054051ad9f1eac42025f758db4ac9f22535
hf_snapshot segment-any-text/sat-12l    ec70032f27b87a26e1ce2907a97eb9c9cf53eab1
hf_refs_main segment-any-text/sat-12l   ec70032f27b87a26e1ce2907a97eb9c9cf53eab1
hf_snapshot segment-any-text/sat-12l-sm d70c72a9331b2d5a9e82baad00c64964a23a09bb
hf_refs_main segment-any-text/sat-12l-sm d70c72a9331b2d5a9e82baad00c64964a23a09bb
hf_snapshot facebookAI/xlm-roberta-base e73636d4f797dec63c3081bb6ed5c7b0bb3f2089
hf_refs_main facebookAI/xlm-roberta-base e73636d4f797dec63c3081bb6ed5c7b0bb3f2089
hf_snapshot oliverguhr/fullstop-punctuation-multilang-large 345e80adc07e761d3a35feafd20f2f44a151f453
hf_refs_main oliverguhr/fullstop-punctuation-multilang-large 345e80adc07e761d3a35feafd20f2f44a151f453
fi

# =========================================================================
if want hf-sateval; then
echo "== HF snapshots into data/sateval/hf_home (what scripts/sateval uses) =="
HF_HOME="$ROOT/data/sateval/hf_home" "$PY" - <<'PYEOF'
import os
from huggingface_hub import snapshot_download
for repo, rev, pats in [
    ("segment-any-text/sat-1l", "9a19799b04da9d9aea976d857da9d5ec97cf71a2", None),
    ("segment-any-text/sat-1l-sm", "00a783439c201b20ee91ee1624dc817f1bf0e578", None),
    ("facebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
     ["config.json", "sentencepiece.bpe.model", "tokenizer_config.json", "tokenizer.json"]),
]:
    print(f"[hf-sateval] {repo}@{rev[:12]} -> {snapshot_download(repo_id=repo, revision=rev, allow_patterns=pats)}")
PYEOF
fi

# =========================================================================
if want trankit; then
echo "== Trankit v1 adapter models (HF mirror uonlp/trankit at pinned revision;"
echo "   host nlp.uoregon.edu is down - see results/baselines/AUDIT.md) =="
# Pre-snapshot the pinned revision, then the committed downloader fills the
# trankit cache layout from the HF cache.
hf_snapshot uonlp/trankit 1add34e3909949dbb98523ed6cfcb4e9393e2c8e \
  "models/v1.0.0/xlm-roberta-base/*.zip" || true
"$PY" scripts/baselines/download_trankit_models.py
fi

if want udpipe; then
echo "== UDPipe 1 models, UD 2.5 bundle 191206 (LINDAT handle 11234/1-3131) =="
# LINDAT moved to DSpace 7 (2026): the .../xmlui/bitstream/handle/... URLs
# used by scripts/baselines/download_udpipe_models.py now answer with the
# repository web app instead of the file (the polish-pdb download failed
# that way). Fetch each model from its bitstream content URL instead, as
# linked on the handle page
# https://lindat.mff.cuni.cz/repository/handle/11234/1-3131 ; the
# per-bitstream UUIDs are pinned here and the sha256s stay in ASSETS.sha256.
for spec in \
  "english-ewt-ud-2.5-191206.udpipe 8d51e3d3-1f87-47fe-8975-c197ddf7907b" \
  "english-gum-ud-2.5-191206.udpipe ecd50243-9b53-4254-b4b7-3e8480a060aa" \
  "french-gsd-ud-2.5-191206.udpipe 75091a21-f175-4a57-8bbd-8f9a12a7d417" \
  "german-gsd-ud-2.5-191206.udpipe 9aacee5d-a347-42ac-89cf-f509511f8592" \
  "italian-isdt-ud-2.5-191206.udpipe ee10c62a-01c5-42cb-a8b6-b7751c5da12c" \
  "polish-pdb-ud-2.5-191206.udpipe 3da49192-d502-483b-8592-66eb503b8e60" \
  "russian-syntagrus-ud-2.5-191206.udpipe f612687b-e000-4493-b078-b2d8fd9e008c" \
  "russian-taiga-ud-2.5-191206.udpipe 6a63cf59-05ee-4f51-a26a-12b32e1b152b" \
  "spanish-ancora-ud-2.5-191206.udpipe 52474ca8-939b-4fcf-80b0-228679464582" \
  "spanish-gsd-ud-2.5-191206.udpipe 57283bec-66b7-4662-bfc7-c5901f14d1ba" \
  "turkish-imst-ud-2.5-191206.udpipe 9308edfd-6a11-4774-8dac-c64f13778d2a" \
; do
  fname="${spec%% *}"
  uuid="${spec##* }"
  fetch_url "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/$uuid/content" \
    "results/baselines/udpipe_models/$fname"
done
fi

# =========================================================================
if want tweets; then
echo "== short-sequence tweets sources (CLARIN.SI repository bitstreams) =="
fetch_url "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1794/reldi-normtagner-sr-train.conllu.gz?sequence=3&isAllowed=y" \
  data/sateval/external/short-sequences/serbian/reldi-normtagner-sr-train.conllu.gz
fetch_url "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1794/reldi-normtagner-sr-test.conllu.gz?sequence=5&isAllowed=y" \
  data/sateval/external/short-sequences/serbian/reldi-normtagner-sr-test.conllu.gz
# Janes-Tag 3.0 (untrusted archive -> extract into its own new empty dir;
# plain mktemp -d honours $TMPDIR so restricted machines can keep the
# scratch inside an allowed location):
if [ ! -e data/sateval/external/short-sequences/slovenian/Janes-Tag.3.0.CoNLL-U/janes-tag.ud.conllu ]; then
  TMP="$(mktemp -d)"
  fetch_url "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1732/Janes-Tag.3.0.CoNLL-U.zip?sequence=2&isAllowed=y" "$TMP/janes.zip"
  mkdir -p data/sateval/external/short-sequences/slovenian
  unzip -q "$TMP/janes.zip" -d data/sateval/external/short-sequences/slovenian/
  rm -rf "$TMP"
fi
fi

# =========================================================================
if want stanza; then
echo "== Stanza tokenize models (HF revisions pinned from the local snapshots) =="
hf_snapshot stanfordnlp/stanza-en 03960e981a2e7e86151a898a8e675d2026cecc73
hf_snapshot stanfordnlp/stanza-de e7acb8e5f0ff683032c9c60fe95c2a003c672a16
hf_snapshot stanfordnlp/stanza-es d14af22f10ba89693231cacf1cbc073b5e56fe89
hf_snapshot stanfordnlp/stanza-fr caeb7742148cb0368e4a0f2c68a0f7b09bc22880
hf_snapshot stanfordnlp/stanza-it 56584df8218c8db87a8941383cd3ab9741bc28d2
hf_snapshot stanfordnlp/stanza-pl 1930012370854bb19fb29e33e86203fef47c7941
hf_snapshot stanfordnlp/stanza-ru 5cb6d5c9240c721af08c9a66edefdc9ea8dc4c0b
hf_snapshot stanfordnlp/stanza-tr 3d689197d175200faaa98110542e2b507ccc3db1
echo "[stanza] resources.json is fetched by stanza itself on first use"
fi

# =========================================================================
if want nltk; then
echo "== NLTK pretrained Punkt (punkt_tab) =="
# NLTK_DATA redirects the download dir away from the default ~/nltk_data.
# nltk downloads into $NLTK_DATA when the variable is set AND the directory
# exists and is not group/world-writable (modern nltk refuses those; hence
# the mkdir + chmod). Default (NLTK_DATA unset) is unchanged: ~/nltk_data.
# Baseline runs that use Punkt must export the same NLTK_DATA - see
# SETUP.md, section "Home-directory caches on restricted machines".
NLTK_DIR="${NLTK_DATA:-$HOME/nltk_data}"
mkdir -p "$NLTK_DIR" && chmod go-w "$NLTK_DIR"
NLTK_DATA="$NLTK_DIR" "$PY" -c "import nltk; nltk.download('punkt_tab')"
fi

# =========================================================================
if want home-models; then
echo "== runtime model caches (auto-downloaded on first use;"
echo "   pre-fetched here and verified with ASSETS.home.sha256) =="
# ersatz honours an ERSATZ env var for its model cache (ersatz.utils:
# ERSATZ_DIR = os.environ.get("ERSATZ", ~/.ersatz)); nnsplit caches under
# $HOME/.cache/nnsplit by default. ERSATZ / NNSPLIT_CACHE override those
# locations (e.g. ERSATZ=~/.cache/sat-cascade-home/.ersatz on machines
# where $HOME must stay read-only except for ~/.cache); baseline runs must
# export the same variables. Defaults unset are unchanged. See SETUP.md,
# section "Home-directory caches on restricted machines".
ERSATZ_DIR="${ERSATZ:-$HOME/.ersatz}"
NNSPLIT_DIR="${NNSPLIT_CACHE:-$HOME/.cache/nnsplit}"
mkdir -p "$ERSATZ_DIR" "$NNSPLIT_DIR"
for lang in en de es fr pl ru tr; do
  fetch_url "https://github.com/rewicks/ersatz-models/raw/main/monolingual/$lang/01.Jun.21.$lang.gz" \
    "$ERSATZ_DIR/01.Jun.21.$lang.gz"
done
fetch_url "https://github.com/rewicks/ersatz-models/raw/main/multilingual/wmtlangs/01.Jun.21.multilingual.gz" \
  "$ERSATZ_DIR/01.Jun.21.multilingual.gz"
for lang in de en fr ru tr; do
  fetch_url "https://raw.githubusercontent.com/bminixhofer/nnsplit/0.5.9/models/$lang/model.onnx" \
    "$NNSPLIT_DIR/$lang/model.onnx"
done
fi

# =========================================================================
if want misc; then
cat <<'NOTE'
== No bulk download needed (streaming or auto-download on first use) ==
- OPUS100 / TED-2020 eval sources: re-acquired by rebuilding the eval sets
      envs/sateval/bin/python -I scripts/sateval/build_evalsets.py --datasets opus100 ted2020 --langs all
  (downloads into data/sateval/external/hf_cache/; per-file sha256 of the
  built evalsets are in the committed data/sateval/evalsets/MANIFEST.json;
  opus100 hub revision pinned: 805090dc28bf78897da9641cdf08b61287580df9;
  TED-2020 .txt.gz sha256 in ASSETS.sha256.)
- FineWeb / FineWeb-2 training streams (scripts/distill0/fetch_data.py):
  streamed from HF, nothing kept on disk; the exact dataset revisions are
  recorded in data/distill_pilot/raw/progress.json (in git):
  fineweb 9bb295ddab0e05d785b879661af7260fed5140fc,
  fineweb-2 af9c13333eb981300149d5ca60a8e9d659b276b9.
- spaCy model wheels: installed by requirements/main.txt (direct GitHub
  release URLs, version 3.8.0 - see the freeze entries).
NOTE
fi

# =========================================================================
if want verify; then
echo "== checksum verification (repo-relative) =="
sha256sum -c ASSETS.sha256
echo "== checksum verification (runtime models) =="
# ASSETS.home.sha256 lists paths relative to $HOME. When the ERSATZ /
# NNSPLIT_CACHE overrides (see home-models above) are in effect, the
# .ersatz/ and .cache/nnsplit/ entries are checked at the override
# locations instead; every other entry is checked under $HOME as before.
# The committed checksums are untouched - only the checked path changes.
ERSATZ_CHECK="${ERSATZ:-$HOME/.ersatz}"
NNSPLIT_CHECK="${NNSPLIT_CACHE:-$HOME/.cache/nnsplit}"
sed -e "s#^\([0-9a-f]\{64\}  \)\.ersatz/#\1$ERSATZ_CHECK/#" \
    -e "s#^\([0-9a-f]\{64\}  \)\.cache/nnsplit/#\1$NNSPLIT_CHECK/#" \
    "$ROOT/ASSETS.home.sha256" \
  | ( cd "$HOME" && sha256sum -c - )
if [ -n "${ERSATZ:-}" ] || [ -n "${NNSPLIT_CACHE:-}" ]; then
  echo "[note] .ersatz/ and .cache/nnsplit/ entries were checked at the ERSATZ/NNSPLIT_CACHE override locations"
fi
fi

# =========================================================================
if want check; then
echo "== --check: verify every pinned source resolves (no downloads) =="
fail=0
ck () {  # ck <ok?> <description>
  if [ "$1" = 0 ]; then echo "[ok]   $2"; else echo "[FAIL] $2"; fail=1; fi
}
check_gh_commit () {  # <owner/repo> <sha>
  if gh api "repos/$1/commits/$2" --jq .sha >/dev/null 2>&1; then
    ck 0 "GitHub commit $1 @ ${2:0:12}"
  else
    ck 1 "GitHub commit $1 @ ${2:0:12} (UNREACHABLE - pin a tag or update the pin)"
  fi
}
check_gh_tag () {  # <owner/repo> <tag> <expected sha>
  local got
  got="$(git ls-remote "https://github.com/$1.git" "refs/tags/$2" 2>/dev/null | awk '{print $1}')"
  if [ -n "$got" ] && [ "$got" = "$3" ]; then
    ck 0 "GitHub tag $1 @ $2 == ${3:0:12}"
  else
    ck 1 "GitHub tag $1 @ $2 (got ${got:-none}, expected ${3:0:12})"
  fi
}
check_url () {  # <url> [curl extra args...]
  local u="$1"; shift
  if curl -sIL -o /dev/null -w "%{http_code}" -m 30 "$@" "$u" 2>/dev/null | grep -q "^2\|^3"; then
    ck 0 "URL $u"
  else
    ck 1 "URL $u"
  fi
}
check_hf () {  # <repo id> <revision>
  if python3 - "$1" "$2" <<'PYEOF'
import sys, urllib.request
repo, rev = sys.argv[1], sys.argv[2]
url = f"https://huggingface.co/api/models/{repo}/revision/{rev}"
try:
    with urllib.request.urlopen(url, timeout=30) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PYEOF
  then
    ck 0 "HF revision $1 @ ${2:0:12}"
  else
    ck 1 "HF revision $1 @ ${2:0:12}"
  fi
}
check_hf_dataset () {  # <repo id> <revision>
  if python3 - "$1" "$2" <<'PYEOF'
import sys, urllib.request
repo, rev = sys.argv[1], sys.argv[2]
url = f"https://huggingface.co/api/datasets/{repo}/revision/{rev}"
try:
    with urllib.request.urlopen(url, timeout=30) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PYEOF
  then
    ck 0 "HF dataset revision $1 @ ${2:0:12}"
  else
    ck 1 "HF dataset revision $1 @ ${2:0:12}"
  fi
}
for r in UD_English-EWT UD_English-GUM UD_English-PUD UD_French-GSD UD_German-GSD UD_Italian-ISDT UD_Polish-PDB UD_Russian-PUD UD_Russian-SynTagRus UD_Russian-Taiga UD_Spanish-AnCora UD_Spanish-GSD UD_Spanish-PUD UD_Turkish-IMST; do
  check_gh_commit "UniversalDependencies/$r" "$(grep -o "clone_at data/ud/$r [^ ]* [0-9a-f]*" scripts/setup/fetch_assets.sh | awk '{print $NF}')"
done
for r in UD_English-EWT UD_English-GUM UD_English-PUD UD_French-GSD UD_French-PUD UD_German-GSD UD_German-PUD UD_Hindi-HDTB UD_Hindi-PUD UD_Italian-ISDT UD_Italian-PUD UD_Korean-Kaist UD_Korean-PUD UD_Polish-PDB UD_Polish-PUD UD_Russian-PUD UD_Russian-SynTagRus UD_Russian-Taiga UD_Spanish-AnCora UD_Spanish-GSD UD_Spanish-PUD UD_Turkish-BOUN UD_Turkish-IMST UD_Turkish-PUD; do
  check_gh_tag "UniversalDependencies/$r" \
    "$(grep -o "clone_at_tag data/ud219/$r [^ ]* [^ ]* [0-9a-f]*" scripts/setup/fetch_assets.sh | awk '{print $(NF-1)}')" \
    "$(grep -o "clone_at_tag data/ud219/$r [^ ]* [^ ]* [0-9a-f]*" scripts/setup/fetch_assets.sh | awk '{print $NF}')"
done
check_gh_commit UniversalDependencies/tools 41e70016dd96b88b9a6c3b78b9df4e93624ea024
check_gh_commit segment-any-text/wtpsplit 3ef928c8e163d11dc6f6336ad610bff2ffe0bda4
check_gh_commit rewicks/ersatz-test-suite 062b4dc8881f9d3fafde8c71e0157474404ff486
check_gh_commit tobiasbrugger/MultiLegalSBD cd96f9790462e301d0eedf3f48a050c5f5319827
check_gh_commit Bak3rLi/CanVEC 7059d2a83622088ed9a607e52f636e26ca2a922f
check_gh_commit HaifaCLG/Denglisch 091013054fc4c5d40ede8c9692df572459a70832
check_url "https://raw.githubusercontent.com/UniversalDependencies/UD_Spanish_English-Miami/annotating/not-to-release/en-spa_codeswitched_sentences.conllu"
check_url "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/446344b2-9352-4807-9099-6612418521fb/content"  # ud-treebanks-v2.10.tgz (11234/1-4758)
check_url "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/b1705579-4ecd-4a7a-854b-438227bc9c67/content"  # ud-treebanks-v2.13.tgz (11234/1-5287)
for spec in \
  "english-ewt-ud-2.5-191206.udpipe 8d51e3d3-1f87-47fe-8975-c197ddf7907b" \
  "english-gum-ud-2.5-191206.udpipe ecd50243-9b53-4254-b4b7-3e8480a060aa" \
  "french-gsd-ud-2.5-191206.udpipe 75091a21-f175-4a57-8bbd-8f9a12a7d417" \
  "german-gsd-ud-2.5-191206.udpipe 9aacee5d-a347-42ac-89cf-f509511f8592" \
  "italian-isdt-ud-2.5-191206.udpipe ee10c62a-01c5-42cb-a8b6-b7751c5da12c" \
  "polish-pdb-ud-2.5-191206.udpipe 3da49192-d502-483b-8592-66eb503b8e60" \
  "russian-syntagrus-ud-2.5-191206.udpipe f612687b-e000-4493-b078-b2d8fd9e008c" \
  "russian-taiga-ud-2.5-191206.udpipe 6a63cf59-05ee-4f51-a26a-12b32e1b152b" \
  "spanish-ancora-ud-2.5-191206.udpipe 52474ca8-939b-4fcf-80b0-228679464582" \
  "spanish-gsd-ud-2.5-191206.udpipe 57283bec-66b7-4662-bfc7-c5901f14d1ba" \
  "turkish-imst-ud-2.5-191206.udpipe 9308edfd-6a11-4774-8dac-c64f13778d2a" \
; do
  check_url "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/${spec##* }/content"  # ${spec%% *} (11234/1-3131)
done
check_url "https://drive.switch.ch/public.php/webdav/sepp_nlg_2021_data_v5.zip" -u "g3fMhMZU2uo32mf:"
check_url "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1794/reldi-normtagner-sr-train.conllu.gz?sequence=3&isAllowed=y"
check_url "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1794/reldi-normtagner-sr-test.conllu.gz?sequence=5&isAllowed=y"
check_url "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/1732/Janes-Tag.3.0.CoNLL-U.zip?sequence=2&isAllowed=y"
check_url "https://github.com/rewicks/ersatz-models/raw/main/monolingual/en/01.Jun.21.en.gz"
check_url "https://github.com/rewicks/ersatz-models/raw/main/multilingual/wmtlangs/01.Jun.21.multilingual.gz"
check_url "https://raw.githubusercontent.com/bminixhofer/nnsplit/0.5.9/models/en/model.onnx"
for mr in segment-any-text/sat-1l segment-any-text/sat-1l-sm segment-any-text/sat-3l segment-any-text/sat-3l-sm segment-any-text/sat-12l segment-any-text/sat-12l-sm facebookAI/xlm-roberta-base oliverguhr/fullstop-punctuation-multilang-large stanfordnlp/stanza-en stanfordnlp/stanza-de stanfordnlp/stanza-es stanfordnlp/stanza-fr stanfordnlp/stanza-it stanfordnlp/stanza-pl stanfordnlp/stanza-ru stanfordnlp/stanza-tr uonlp/trankit; do
  rev=$(awk -v m="$mr" '$1=="hf_snapshot" && $2==m {print $3; exit}' scripts/setup/fetch_assets.sh)
  check_hf "$mr" "$rev"
done
check_hf_dataset HuggingFaceFW/fineweb 9bb295ddab0e05d785b879661af7260fed5140fc
check_hf_dataset HuggingFaceFW/fineweb-2 af9c13333eb981300149d5ca60a8e9d659b276b9
check_hf_dataset opus100 805090dc28bf78897da9641cdf08b61287580df9
if gh release view "$RELEASE_TAG" --repo "$GH_REPO" >/dev/null 2>&1; then
  ck 0 "release $GH_REPO@$RELEASE_TAG (sepp_nlg_2021_data_v5.zip asset)"
else
  ck 1 "release $GH_REPO@$RELEASE_TAG (sepp_nlg_2021_data_v5.zip asset)"
fi
echo "== --check done (fail=$fail) =="
[ "$fail" = 0 ]
fi

if ! want check && ! want verify; then
  echo "fetch_assets.sh done. Recommended: bash scripts/setup/fetch_assets.sh verify"
fi

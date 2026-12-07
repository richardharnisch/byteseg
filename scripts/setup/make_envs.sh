#!/usr/bin/env bash
# Recreate every Python environment of this repository with uv.
# Requirements files (exact pins, generated with `uv pip freeze`) are in
# requirements/; each header records the Python version.
#
# torch is installed FIRST from the PyTorch CPU-wheel index
# (https://download.pytorch.org/whl/cpu) because the pins carry the `+cpu`
# local version, which exists only on that index; the remaining pins then
# resolve from PyPI with torch already satisfied.
#
# Usage:   bash scripts/setup/make_envs.sh            # all environments
#          bash scripts/setup/make_envs.sh main       # only .venv
#          Unknown arguments are rejected with a usage message and exit 2.
# Requires: uv (https://docs.astral.sh/uv/), network access, ~6 GB disk
# for all environments (torch wheels included).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

TORCH_INDEX="https://download.pytorch.org/whl/cpu"

make_env () {  # make_env <env path> <requirements name> <python> [torch pin]
  local path="$1" req="$2" pyv="$3" torchpin="${4:-}"
  if [ -x "$path/bin/python" ]; then
    echo "[skip] $path exists"
    return 0
  fi
  echo "[env] $path (Python $pyv, requirements/$req.txt)"
  uv venv "$path" --python "$pyv"
  if [ -n "$torchpin" ]; then
    uv pip install --python "$path/bin/python" "$torchpin" \
      --index-url "$TORCH_INDEX"
  fi
  uv pip install --python "$path/bin/python" -r "requirements/$req.txt"
  echo "[ok]  $path"
}

ENVS="main ersatz nnsplit trankit fullpunct sateval corpus distill0_data"

usage () {
  cat <<'USAGE'
Usage: bash scripts/setup/make_envs.sh [env]
Environments: main ersatz nnsplit trankit fullpunct sateval corpus distill0_data
No argument: all environments. -h/--help prints this help. Unknown
arguments are rejected with this message and exit 2.
USAGE
}

if [ $# -gt 1 ]; then
  echo "make_envs.sh: too many arguments ($*)" >&2
  echo >&2
  usage
  exit 2
fi
wanted="${1:-all}"
case "$wanted" in
  -h|--help) usage; exit 0 ;;
  all) ;;
  *) case " $ENVS " in
       *" $wanted "*) ;;
       *) echo "make_envs.sh: unknown environment '$wanted'" >&2
          echo >&2
          usage
          exit 2 ;;
     esac ;;
esac

want () { [ "$wanted" = "all" ] || [ "$wanted" = "$1" ]; }

# path                            req file          python   torch pin (CPU index)
want main       && make_env .venv                     main        3.12.9 "torch==2.7.1+cpu"
want ersatz     && make_env envs/ersatz               ersatz      3.9.23 "torch==1.7.1+cpu"
want nnsplit    && make_env envs/nnsplit               nnsplit     3.10.22 ""
want trankit    && make_env envs/trankit               trankit     3.10.22 "torch==2.0.1+cpu"
want fullpunct  && make_env envs/fullpunct             fullpunct   3.11.13 "torch==2.7.1+cpu"
want sateval    && make_env envs/sateval              sateval     3.12.9 ""
want corpus     && make_env envs/corpus                corpus      3.12.9 ""
want distill0_data && make_env scripts/distill0/.venv_data distill0_data 3.12.9 ""

echo "Done. NLTK Punkt data (pretrained-Punkt baseline):"
echo "  .venv/bin/python -c \"import nltk; nltk.download('punkt_tab')\""

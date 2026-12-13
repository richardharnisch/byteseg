#!/usr/bin/env bash
# Create the Python environments of this repository with uv.
#
#   bash scripts/0_setup/make_envs.sh [ENV ...]
#
# Environments (default: all of them):
#   research  .venv         Python 3.12.9  requirements/research.txt: training,
#                                          labelling, evaluation, timing and
#                                          12 of the 14 tool baselines
#   ersatz    envs/ersatz   Python 3.9.23  requirements/ersatz.txt (the Ersatz
#                                          baseline pins torch 1.7.1)
#   nnsplit   envs/nnsplit  Python 3.10.22 requirements/nnsplit.txt (NNSplit
#                                          ships wheels up to Python 3.10)
#   corpus    envs/corpus   Python 3.12.9  requirements/corpus.txt (the web
#                                          corpus build, scripts/1_data)
# An existing environment is left as it is.  The requirements files are
# exact pins (uv pip freeze).  torch is installed first from the PyTorch
# CPU-wheel index because the pins carry the `+cpu` local version, which
# exists only there; the other pins then resolve from PyPI.
# Requires uv (https://docs.astral.sh/uv/), network access and ~5 GB disk.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
ENVS="research ersatz nnsplit corpus"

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

wanted="${*:-$ENVS}"
for e in $wanted; do
  case "$e" in
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    research) make_env .venv        research 3.12.9  "torch==2.7.1+cpu" ;;
    ersatz)   make_env envs/ersatz  ersatz   3.9.23  "torch==1.7.1+cpu" ;;
    nnsplit)  make_env envs/nnsplit nnsplit  3.10.22 "" ;;
    corpus)   make_env envs/corpus  corpus   3.12.9  "" ;;
    *) echo "make_envs.sh: unknown environment '$e' (known: $ENVS)" >&2; exit 2 ;;
  esac
done

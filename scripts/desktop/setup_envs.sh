#!/usr/bin/env bash
# G0c environments on the desktop (WSL2 Ubuntu, GTX 1660 SUPER, no sudo).
#
# Recreates the two environments gate G0c needs, equivalent to codeserver's
# (scripts/setup/make_envs.sh, requirements/): .venv (main) and
# scripts/distill0/.venv_data (distill0_data), both Python 3.12, EXCEPT
# that torch is the CUDA build of the SAME version (2.7.1, cu126 wheels -
# the +cpu pin exists only on the PyTorch CPU index; cu126 supports
# compute capability 7.5 = Turing). Training stays fp32; fp16 is never
# used on this GPU (no tensor cores).
#
# Usage (on the desktop, in the clone):
#   bash scripts/desktop/setup_envs.sh
# Resumable: a venv that already imports its key package is skipped;
# interrupted installs are simply continued (uv pip install is
# idempotent). UV_HTTP_TIMEOUT is raised for the large nvidia wheels
# (pypi.nvidia.com can be slow).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
UV="$HOME/.local/bin/uv"
PYV=3.12.9
TORCH_INDEX="https://download.pytorch.org/whl/cu126"
TORCH_PIN="torch==2.7.1+cu126"
export UV_HTTP_TIMEOUT=600

[ -x "$UV" ] || { echo "uv not found at $UV" >&2; exit 1; }

# ---------------------------------------------------------- .venv (main) --
if [ -x .venv/bin/python ] && .venv/bin/python -c "import torch" 2>/dev/null; then
  echo "[skip] .venv exists and imports torch"
else
  echo "[env] .venv (Python $PYV, requirements/main.txt, torch $TORCH_PIN)"
  [ -x .venv/bin/python ] || "$UV" venv .venv --python "$PYV"
  # torch FIRST from the CUDA index (the CPU pin in main.txt exists only
  # on the CPU index); the rest of main.txt then resolves with torch
  # already satisfied. The torch line itself is filtered out.
  "$UV" pip install --python .venv/bin/python "$TORCH_PIN" \
    --index-url "$TORCH_INDEX"
  grep -v '^torch==' requirements/main.txt > "$ROOT/.venv_main_req.tmp"
  "$UV" pip install --python .venv/bin/python -r "$ROOT/.venv_main_req.tmp"
  rm -f "$ROOT/.venv_main_req.tmp"
  echo "[ok]  .venv"
fi

# ------------------------------------------------- .venv_data (datasets) --
if [ -x scripts/distill0/.venv_data/bin/python ] \
   && scripts/distill0/.venv_data/bin/python -c "import datasets" 2>/dev/null; then
  echo "[skip] scripts/distill0/.venv_data exists and imports datasets"
else
  echo "[env] scripts/distill0/.venv_data (Python $PYV, requirements/distill0_data.txt)"
  [ -x scripts/distill0/.venv_data/bin/python ] \
    || "$UV" venv scripts/distill0/.venv_data --python "$PYV"
  "$UV" pip install --python scripts/distill0/.venv_data/bin/python \
    -r requirements/distill0_data.txt
  echo "[ok]  scripts/distill0/.venv_data"
fi

# ------------------------------------------------------------ verification --
echo "== .venv =="
.venv/bin/python - <<'EOF'
import torch
import transformers
import onnxruntime
import wtpsplit

print(f"torch {torch.__version__} (cuda {torch.version.cuda})")
assert torch.__version__.startswith("2.7.1"), torch.__version__
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
print(f"cuda available: True; device 0: {torch.cuda.get_device_name(0)} "
      f"(compute {torch.cuda.get_device_capability(0)})")
assert torch.cuda.get_device_capability(0) == (7, 5), \
    "this script is for the GTX 1660 SUPER (compute 7.5)"
a = torch.randn(768, 768, device="cuda")
b = a @ a
torch.cuda.synchronize()
ref = (a.double() @ a.double()).cpu()
got = b.float().cpu()
rel = (got - ref.float()).abs().max() / ref.abs().max()
print(f"gpu fp32 matmul ok: max rel err {float(rel):.2e}")
assert float(rel) < 1e-4, "GPU matmul deviates"
print(f"transformers {transformers.__version__}  "
      f"onnxruntime {onnxruntime.__version__}  wtpsplit {wtpsplit.__version__}")
assert transformers.__version__ == "4.51.3", transformers.__version__
assert wtpsplit.__version__ == "2.2.2", wtpsplit.__version__
assert onnxruntime.__version__ == "1.32.0", onnxruntime.__version__
EOF
echo "== scripts/distill0/.venv_data =="
scripts/distill0/.venv_data/bin/python - <<'EOF'
import datasets
import pyarrow
print(f"datasets {datasets.__version__}  pyarrow {pyarrow.__version__}")
EOF
echo "envs done."

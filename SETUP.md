# Setup Guide

This guide explains how to recreate the Python environments, fetch third-party datasets and baseline models, and rebuild local caches needed for full training, baseline evaluation, and reproduction.

For inference only (`microsplit` package), `pip install .` is sufficient.

## Quick start

```bash
bash scripts/setup/make_envs.sh         # create Python environments via uv
bash scripts/setup/fetch_assets.sh      # download pinned third-party datasets & models
bash scripts/setup/rebuild_caches.sh    # rebuild decontamination indices & ONNX caches
pytest                                  # run the test suite
```

Both `fetch_assets.sh` and `rebuild_caches.sh` accept individual section names (run with `--help` to list them) and are idempotent/resumable. Checksums for downloaded assets are recorded in `ASSETS.sha256` and `ASSETS.home.sha256`.

## Python environments

`scripts/setup/make_envs.sh` uses `uv` and the pinned requirements in `requirements/`:

| Environment | Path | Purpose |
|---|---|---|
| `main` | `.venv` | Core library, training, evaluation, paper scripts, tests, and most baselines |
| `corpus` | `envs/corpus` | Corpus sampling and decontamination (`zstandard`, `xxhash`) |
| `sateval` | `envs/sateval` | Evaluation set reconstruction (`datasets`, `sacremoses`) |
| `ersatz` | `envs/ersatz` | Ersatz baseline tool (Python 3.9, pinned PyTorch) |
| `nnsplit` | `envs/nnsplit` | NNSplit baseline tool (Python 3.10) |
| `trankit` | `envs/trankit` | Trankit baseline tool (Python 3.10) |

PyTorch CPU wheels are installed first from `https://download.pytorch.org/whl/cpu`. For GPU training/labelling, install the matching CUDA builds of `torch` and `onnxruntime-gpu`.

## What is tracked vs. fetched / rebuilt

### Tracked in git

- `data/sateval/`: rebuilt SaT benchmark evaluation and development sets (checksums in `MANIFEST.json`).
- `data/corpus/`: corpus manifests, language size tables, and decontamination metadata.
- `results/`: committed evaluation cells, paired bootstrap comparisons, timing records, ablations, and hardware metadata used to build `paper/`.
- `src/`, `scripts/`, `tests/`, `paper/`, `docs/release/`, `requirements/`.

### Third-party downloads (`scripts/setup/fetch_assets.sh`)

- **Evaluation sources**: `wtpsplit` repository (authors' reference results), Ersatz test suite, UD v2.10 & v2.13 treebanks, OPUS-100 / TED-2020, Serbian/Slovenian tweet datasets, SEPP-NLG 2021 data (`scripts/sepp/download.sh`).
- **Models**: HuggingFace `sat-{1l,3l,12l}{,-sm}` and `xlm-roberta-base` snapshots (respects `HF_HOME`), Stanza models, UDPipe 1 models, NLTK `punkt_tab`, Ersatz models, NNSplit models.

### Rebuilt caches (`scripts/setup/rebuild_caches.sh`)

- `sepp-convert`: converts extracted SEPP-NLG TSVs into `data/sepp/{en,de,fr,it}/`.
- `decontam`: builds the memory-mapped decontamination indices `data/corpus/decontam/` and `data/corpus/decontam_dev/`.
- `speed2-onnx`: builds 8-bit quantized SaT ONNX models (`results/speed2/int8/`) and student ONNX timing models (`results/speed2/students/`).

## Redirecting home-directory caches

Three baseline tools download models under `$HOME` by default. To redirect them (e.g. on shared or read-only-home clusters), set these variables before running `fetch_assets.sh` and evaluation scripts:

```bash
export NLTK_DATA=~/.cache/nltk_data
export ERSATZ=~/.cache/sat-cascade-home/.ersatz
export NNSPLIT_CACHE=~/.cache/nnsplit
```

## Verification

```bash
# Verify paper numbers, tables, and figures match committed results
.venv/bin/python scripts/paper/check_numbers.py

# Run the full test suite (.venv + envs/corpus)
bash scripts/run_all_tests.sh
```

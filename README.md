# sat-cascade

Code, evaluation results, and LaTeX sources for **"Byte-Level Sentence Segmenters on the Speed–Accuracy Frontier with and without Punctuation"** (`paper/`).

We distil Segment any Text (`sat-3l-sm`, wtpsplit) into lightweight dilated convolutional networks over UTF-8 bytes with a hashed byte $n$-gram embedding table (~67 MB on disk, lookup-based at 0.8% extra compute). Because one student does not serve punctuated and unpunctuated text equally well, we train two students of the same architecture:

- **General student**: trained on clean web text and corrupted views (lowercased, punctuation removed, Moses-tokenized) across 81 languages.
- **Clean-text student**: trained on clean text only.
- **Routed pair**: routes each input to the clean-text student when it contains sufficient capitalization or sentence-final punctuation, and to the general student otherwise.

Every number, table, and figure in `paper/` is generated programmatically from the committed result files under `results/` and verified by `scripts/paper/check_numbers.py`.

## Main results

Test results on SaT's 81-language benchmark (Universal Dependencies, OPUS-100, Ersatz; 3 seeds, macro F1 in points; paired block-bootstrap 95% CIs over seeds). Throughput is end-to-end characters per second on an Intel Core i7-1195G7 CPU (`results/speed2/timing_d31/` and `results/speed2/timing_punct/`).

| System | Clean F1 | Corrupted F1 | 1-thread chars/s | 4-thread chars/s | Disk size |
|---|---:|---:|---:|---:|---:|
| `sat-3l-sm` (fp32) | 91.47 | 65.33 | 2,675 | 6,753 | 127.0 MB |
| `sat-3l-sm` (int8, stride 256) | 91.37 | 64.93 | 6,860 | 12,575 | 127.0 MB |
| `sat-1l-sm` (int8, stride 256) | 82.29 | 42.06 | 19,864 | 27,232 | 109.7 MB |
| General student (mean, 3 seeds) | 82.03 | 44.72 | 106,628 | 225,340 | 67.9 MB |
| Routed pair (mean, 3 seeds) | 85.15 | 45.08 | 111,263* | 222,436* | 135.9 MB |

*\*Timed in a second session alongside the general student (112,199 and 225,165 chars/s), giving a 0.8% / 1.2% routing overhead and a 15.4× speed-up over 8-bit `sat-3l-sm` on one thread.*

- **Speed-accuracy frontier**: Across 18 measured systems (14 rule-based/statistical tools and 4 SaT configurations), no faster system is more accurate than the routed pair on either clean or corrupted text in any of the three seeds (`results/final/compare/final-cleanonly48k__test_rule.json`).
- **Clean-text leads over faster tools** (each on its supported languages, all 95% CIs > 0): Punkt (+1.63 to +1.68, 19 langs), spaCy `senter` (+1.80 to +1.86, 7 langs), anySeg (+3.00 to +3.13, 2 langs), Razdel (+2.17 to +2.42, 1 lang). Counting slower tools too, the pair beats all 14 tools on clean text in every seed.
- **Without punctuation**: every faster tool trails by at least 35.8 F1 points. Both the general student and the routed pair outperform `sat-1l-sm` (8-bit) while running over 5× faster.
- **Trade-offs**: Higher accuracy is available from slower multi-layer transformers such as `sat-3l-sm` (+6.32 clean / +20.25 corrupted over the pair; even in 8-bit it runs 15.4× slower on one thread). On short unpunctuated inputs (sentence pairs), the general student alone is stronger than the routed pair.

## Installation and inference

`pip install .` installs the lightweight `microsplit` inference package (requires only `numpy`, `onnxruntime`, and `tokenizers`; `import microsplit` never imports PyTorch). Training, evaluation, and baseline scripts require the `[research]` extra and the environments documented in [SETUP.md](SETUP.md).

```python
from microsplit import Segmenter, RoutedSegmenter

# Single byte student
seg = Segmenter.load("path/to/student_model_dir", threads=1)
seg.split("Hello world. This is a test.")
seg.split_offsets("Hello world. This is a test.")
seg.predict_proba("Hello world. This is a test.")

# Routed pair (clean-text + general student)
pair = RoutedSegmenter.load("path/to/routed_model_dir", threads=1)
pair.split("Hello world. This is a test.")
```

Command-line usage:

```bash
microsplit split --model path/to/model_dir --offsets < input.txt
```

Packaging a trained export into a standalone model directory:

```bash
# Single student
python scripts/release/package_model.py \
    --byte-student-dir EXPORT_DIR \
    --card-sections docs/release/model_card_sections.md \
    --out MODEL_DIR

# Routed pair
python scripts/release/package_model.py \
    --routed-dir ROUTED_DIR \
    --card-sections docs/release/model_card_sections_routed.md \
    --out MODEL_DIR
```

## Reproducing the paper

### Verifying paper numbers, tables, and figures

All paper artifacts can be regenerated and verified against the committed results in `results/`:

```bash
python scripts/paper/make_numbers.py
python scripts/paper/make_tables.py --config paper/tables_config_final.json
python scripts/paper/make_figures.py --config paper/tables_config_final.json
python scripts/paper/check_numbers.py
```

Compile the paper PDF:

```bash
cd paper && latexmk -pdf main.tex
```

### Reproducing evaluation and timing from a packaged model

```bash
OMP_NUM_THREADS=1 bash scripts/release/reproduce.sh MODEL_DIR --out "$TMPDIR/repro" \
    [--split test|dev] [--langs all | en de ...] [--threads-list 1 4] [--skip-speed]
```

This evaluates the packaged model on the 81-language benchmark, compares cell-by-cell against the committed results and SaT reference cells with paired bootstrap CIs, optionally benchmarks CPU throughput, and writes `<out>/REPRODUCTION.md`.

### Training from scratch

See [SETUP.md](SETUP.md) for environment and data setup. The end-to-end training steps are:

1. Build decontamination indices (`scripts/corpus/build_decontam_index.py`) and sample web corpora (`scripts/corpus/build_corpus.sh`, `scripts/corpus/sample.py`).
2. Label clean text with the SaT teacher (`scripts/corpus/label_shard.py`, `scripts/student/phase1_label.py`).
3. Train the byte student (`scripts/student/train_byte_student.py`) and export to ONNX (`scripts/student/export_byte_student.py`).
4. Select thresholds on development data (`scripts/final_eval/threshold_sweep.py`, `scripts/final_eval/apply_threshold.py`) and build the routed pair (`scripts/final_eval/router_select.py`, `scripts/release/make_routed.py`).

## Running tests

```bash
pytest                  # main test suite (.venv)
bash scripts/run_all_tests.sh   # full suite across .venv and envs/corpus
```

## Repository layout

- `src/microsplit/`: inference package (`segmenter.py`, `byte_segmenter.py`, `routed.py`, `cli.py`), byte-student architecture and training (`byte_student.py`, `students.py`, `student_data.py`, `student_train.py`, `views.py`, `corpus.py`, `devsets.py`), optimized SaT inference (`fastinfer.py`, `fastinfer_gpu.py`), and evaluation (`final_eval.py`, `sateval.py`, `secondary_eval.py`).
- `scripts/corpus/`: decontamination index builder, corpus sampler, and teacher shard labeller.
- `scripts/student/`: student training, export, and pipeline drivers.
- `scripts/final_eval/`: benchmark evaluation (`run_eval.py`, `run_secondary.py`), paired bootstrap comparison (`compare.py`), threshold sweeps, router selection, and baseline tool workers.
- `scripts/baselines/`: adapters for the 14 baseline segmentation tools.
- `scripts/sateval/`, `scripts/sepp/`: benchmark reconstruction and official SEPP-NLG scorer.
- `scripts/speed2/`: steady-state CPU timing harness, SaT quantization, and profiling.
- `scripts/paper/`: deterministic generators and checker for `paper/numbers.tex`, tables, and figures.
- `scripts/release/`: model packaging (`package_model.py`, `make_routed.py`) and reproduction (`reproduce.sh`).
- `scripts/setup/`: environment creation and third-party asset fetching.
- `results/`: committed evaluation cells, paired comparisons, timing records, ablations, and hardware metadata used by the paper.
- `data/`: committed SaT benchmark evaluation and development sets (`data/sateval/`) and corpus metadata (`data/corpus/`).
- `paper/`: ACL LaTeX sources (`main.tex`, `sections/`, generated `tables/`, `figures/`, `numbers.tex`).
- `docs/release/`: model card section templates.
- `tests/`: unit and integration tests.

## License

MIT (see [LICENSE](LICENSE)). Training corpora carry their own licences (FineWeb / FineWeb-2: ODC-By 1.0; Universal Dependencies: per-treebank licences). No training text is distributed in this repository.

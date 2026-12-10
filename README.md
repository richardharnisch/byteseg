# sat-cascade: a fast byte-level sentence segmenter distilled from SaT

> **New to the repository?** [HANDOFF.md](HANDOFF.md) gives the project
> state and how to continue. [SETUP.md](SETUP.md) explains how to set up a
> fresh clone (environments, third-party assets, caches, licences).
> [docs/STATUS.md](docs/STATUS.md) is the decision log.

This repository distills SaT (wtpsplit; the `sat-3l-sm` model) into a small
byte-level student for multilingual sentence segmentation on CPU. The
student is a dilated convolutional network over UTF-8 bytes. It adds a
hashed table of byte n-gram embeddings: about 67 MB of memory that it
reads by lookup, at 0.8% extra computation. It was trained on SaT's
probabilities over web text in 81 languages. Those probabilities come from
clean text and are carried over to corrupted views of the same text
(lowercased, punctuation removed, Moses-tokenized).

The student is meant for pipelines that would otherwise use a fast
rule-based splitter. **It is not a replacement for SaT**: it is less
accurate, especially on text without punctuation.

The accompanying paper is "Memory, Not Compute: Distilling SaT into a Fast
Byte-Level Sentence Segmenter" (`paper/`, ACL 2027 short-paper submission,
anonymous). Every number in it is generated from a committed result file
(`scripts/paper/make_numbers.py`, `make_tables.py`); `check_numbers.py`
verifies them.

## Results so far

The final test results (three seeds, 81 languages, 95% CIs) are written to
`results/final/` and `paper/tables/` by the final evaluation. Until then,
the committed development evidence is the following.

**Accuracy.** Development data, 20 languages; each student at the
threshold the D35 rule picks for it:

| System | Clean F1 | F1 without punctuation |
|---|---|---|
| SaT `sat-3l-sm` (fp32) | 89.56 | 64.59 |
| Byte student with hashed table | 85.04 | 52.92 |
| Byte student without table | 81.08 | 36.58 |

Paired differences of the table student, with 95% CIs from a block
bootstrap:

| Difference | Clean | Without punctuation |
|---|---|---|
| Table student − SaT | −4.51 [−4.74, −4.24] | −11.67 [−12.09, −11.21] |
| Table student − student without table | +3.96 [+3.70, +4.22] | +16.34 [+15.92, +16.87] |

Against the same student without the table:
- a larger teacher (`sat-12l-sm`) changes F1 by at most 0.3 points;
- a wider network changes it by −0.2 clean and +2.4 without punctuation;
- a table twice as large adds at most 0.3.

Sources: `results/phase1/g1/*-d35__vs__*.json`, `docs/STATUS.md` D41.

**Speed.** End-to-end characters per second on the paper's laptop CPU,
fp32 student, optimized SaT (`sat-3l-sm`, int8, best batch), D31 protocol;
`results/speed2/timing_d31/`:

| Threads | SaT, optimized | Student | Speed-up |
|---|---|---|---|
| 1 | 6,860 | 108,164 | 15.8× |
| 4 (all cores) | 12,575 | 220,821 | 17.6× |

These speeds are those of the first-round student, which has the same
architecture and size as the final one. The final student's own timing
replaces them in `paper/tables/speed.tex`.

## Install and use

`pip install .` installs the `microsplit` inference package, which needs
only numpy, onnxruntime and tokenizers; `import microsplit` never imports
torch. The
research code (training, evaluation, baselines) needs the `[research]`
extra and the environments described in SETUP.md.

```python
from microsplit import Segmenter

seg = Segmenter.load(model_dir, threads=1)   # a packaged model directory
seg.split("Hello world. This is a test")     # -> list[str]
seg.split_offsets("text")                    # -> list[(start, end)]
seg.predict_proba("text")                    # one probability per character
```

A model directory is built from a trained export:

```bash
python scripts/release/package_model.py --byte-student-dir EXPORT_DIR --out MODEL_DIR
```

The directory holds `model.onnx`, `student.json` and `config.json`, which
record the architecture, the threshold with how it was selected, and the
sha256 values checked at load time. It also holds a model card. The model
is released by the owner upon publication; nothing is published from this
repository.

## Reproduction

From a released model, one command reproduces the main table and the
speed table (`docs/RELEASE.md`, "One-command reproduction"):

```bash
OMP_NUM_THREADS=1 bash scripts/release/reproduce.sh MODEL_DIR --out "$TMPDIR/repro" \
    [--split test|dev] [--langs all | en de ...] [--threads-list 1 4] [--skip-speed]
```

The command proceeds in five steps:
1. It evaluates the model on the benchmark's 81 languages (UD, OPUS100,
   Ersatz; clean and corrupted).
2. It compares every cell with the committed cells of the same model.
3. It compares the model with the committed SaT cells, with paired CIs.
4. Unless `--skip-speed` is given, it times the model at 1 and 4 threads.
5. It writes `REPRODUCTION.md`.

On the test split, it keeps its own test-access log and never touches
`results/final/TEST_LOG.jsonl` (`docs/TEST_ACCESS.md`). The full run takes
about 1 to 1.5 hours on one laptop CPU.

Training from scratch takes these steps; the drivers are in
`scripts/desktop/drivers/` and each decision is recorded in
`docs/STATUS.md`:
1. Build the corpus (`scripts/corpus/`).
2. Label it with the teacher (`scripts/student/phase1_label.py`).
3. Train the student (`scripts/student/train_byte_student.py`).
4. Export it (`scripts/student/export_byte_student.py`).
5. Select its threshold on development data (`scripts/final_eval/threshold_sweep.py`, `apply_threshold.py`).

## Repository layout

- `src/microsplit/`: the inference package (`segmenter.py`,
  `byte_segmenter.py`) and the research modules. These include the byte
  student (`byte_student.py`), the evaluation harness (`final_eval.py`,
  `sateval.py`) and the paired bootstrap (`paired.py`).
- `scripts/final_eval/`: evaluation of every system on the SaT benchmark
  (`run_eval.py`), paired comparisons (`compare.py`), the tools gate,
  threshold selection, and the one logged test evaluation per final seed
  (`final_student_eval.sh`).
- `scripts/speed2/`: the speed protocol (`run_timing.py`). The optimized
  SaT inference is `src/microsplit/fastinfer.py`.
- `scripts/student/`, `scripts/corpus/`, `scripts/desktop/drivers/`:
  corpus, labelling, training and the GPU-machine drivers.
- `scripts/paper/`: generated numbers, tables and figure, and the checker.
- `scripts/release/`: packaging, reproduction and the secrets checks.
- `results/`: every result the paper uses, with logs.
  `results/final/TEST_LOG.jsonl` records each test-set access.
- `paper/`: the ACL submission (`latexmk -pdf main.tex`).
- `docs/`: `STATUS.md` (decisions D1 to D41, spend), `TEST_ACCESS.md`,
  `RELEASE.md`, `reviews/`.

## Limitations

- The student does not reach SaT's accuracy. The gap is largest on text
  without punctuation (about 12 F1 points on development data).
- Its accuracy comes from a 67 MB table. It is fast because each byte
  costs little computation, not because the model is small.
- Speeds were measured on one laptop CPU. Other machines will give other
  absolute numbers; `reproduce.sh` prints both machines' descriptions
  next to each other.
- The benchmark's UD and OPUS100 parts overlap in domain with what some
  baselines were trained on; the paper's tools table flags this.
- The rule-based tools cover between 1 and 85 of the languages; each
  comparison uses only the languages a tool covers.

## Earlier phase

This repository first held a UD-only byte CNN with a confidence cascade to
SaT. That README, with its results, is kept at
[docs/archive/README_previous_phase.md](docs/archive/README_previous_phase.md).

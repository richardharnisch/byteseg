# sat-cascade: a fast byte-level sentence segmenter distilled from SaT

This repository distills SaT (wtpsplit; the `sat-3l-sm` model) into a small
byte-level student for multilingual sentence segmentation on CPU. The
student is a dilated convolutional network over UTF-8 bytes. It adds a
hashed table of byte n-gram embeddings: about 67 MB of memory that it
reads by lookup, at 0.8% extra computation. It was trained on SaT's
probabilities over web text in 81 languages. Those probabilities come from
clean text and are carried over to corrupted views of the same text
(lowercased, punctuation removed, Moses-tokenized).

The student is meant for text that may lack punctuation or casing, where
SaT is too slow. **It is not a replacement for SaT**: it is far less
accurate. On clean text in languages that Punkt, anySeg, razdel or spaCy
senter cover, those tools are faster and somewhat more accurate than the
student alone. A second student trained on clean text, behind a router
that sends it punctuated or cased input (the **routed pair**, below), is
more accurate than each of them.

The accompanying paper is "A Byte-Level Sentence Segmenter on the
Speed-Accuracy Frontier for Text without Punctuation" (`paper/`, ACL 2027
short-paper submission, anonymous). Every number in it is generated from a committed result file
(`scripts/paper/make_numbers.py`, `make_tables.py`, `make_figures.py`,
configured by `paper/tables_config_final.json`); `check_numbers.py`
verifies them. [SETUP.md](SETUP.md) explains how to set up a fresh clone
(environments, third-party assets, caches, licences).

## Results

Test results of the final student: three seeds, 81 languages,
one logged test evaluation per seed (`docs/TEST_ACCESS.md` A13). Macro F1
in points, mean over the seeds; differences with the seeds' 95% CIs from a
paired block bootstrap. Sources: `results/final/compare/`, `paper/numbers.tex`.

| Text | Student | SaT `sat-3l-sm` (fp32) | Student − SaT, seed CIs |
|---|---|---|---|
| Clean | 82.03 | 91.47 | −9.44 (CIs −9.98 to −9.01) |
| Without punctuation and casing | 44.72 | 65.33 | −20.61 (CIs −21.12 to −20.17) |

The goal of matching SaT at ten times its optimized speed was not reached.

**Speed-accuracy frontier.** The paper's claim was adopted after the test
results, from configurations fixed on development data. On text without
punctuation, the student lies on the speed-accuracy Pareto frontier of
the 18 systems measured, in every seed (`paper/figures/pareto_corrupted.json`):
- the 9 systems faster on one thread are 36.89 to 45.97 F1 points less
  accurate;
- the more accurate ones are slower: SaT by 15.5 to 39.9 times and
  nnsplit by 2.2 times (nnsplit leads by 5.7 to 6.9 points on its 9
  languages);
- SaT's smallest model, `sat-1l-sm` (int8), is 5.3 times slower and 2.5
  to 2.9 points less accurate.

On clean text, anySeg, Punkt, razdel and spaCy senter are both faster and
more accurate than the student alone on their languages, by 0.8 to 5.1
points.

**The routed pair** (paper Appendix G; decisions D45 to D51 in
`docs/STATUS.md`). A second student of the same architecture is trained
on clean text only. A router sends each input to it when the input has
any capitals (at least 0.1% of its cased letters) or enough
sentence-final punctuation (at least 1.3% of its non-space characters for
the released seed). Every other input goes to the student. All of this
was chosen on development data before one logged test evaluation per
seed (`docs/TEST_ACCESS.md` A14). Test results over three seeds
(`results/final/compare/final-cleanonly48k__test_rule.json`):
- No faster system is more accurate in any seed, on clean text or
  without punctuation, so the pair is on the frontier for both.
- On clean text it leads the four tools above, every 95% CI above zero:

  | Tool | Languages | Lead (points) | Lowest CI bound |
  |---|---|---|---|
  | Punkt | 19 | +1.63 to +1.68 | +1.42 |
  | spaCy senter | 7 | +1.80 to +1.86 | +1.46 |
  | anySeg | 2 | +3.00 to +3.13 | +2.31 |
  | razdel | 1 | +2.17 to +2.42 | +0.83 |

- Counting the slower tools too, it is more accurate on clean text than
  all 14 tools, each on its own languages, in every seed (lowest CI
  bound +0.15, Stanza).
- Without punctuation, every faster tool trails by at least 35.8 points.
- It is more accurate than SaT's smallest model, `sat-1l-sm` int8, which
  is 5.6 times slower (timed in a separate session, `timing_d31`): +2.82
  to +2.94 on clean text and +2.72 to +3.24 without punctuation, every CI
  above +2.4.
- Against the student alone it gains +2.92 to +3.45 on clean text, and
  differs by −0.19 to +0.77 without punctuation. The −0.19 (seed 1) is
  a small but significant loss.
- Mean macro F1: 85.15 clean and 45.08 without punctuation (SaT 91.47
  and 65.33).
- Speed, timed in one block with the student (`results/speed2/timing_punct/`):

  | Threads | Routed pair | Student |
  |---|---|---|
  | 1 | 111,263 | 112,199 |
  | 4 | 222,436 | 225,165 |

  It holds both models in memory: peak 703 MiB against 574 MiB, and
  135.9 MB on disk against 67.9 MB.

**Speed.** End-to-end characters per second on the paper's laptop CPU
(Intel Core i7-1195G7). The student is the fp32 seed 0; SaT is
`sat-3l-sm`, int8, stride 256, at its best batch (`results/speed2/timing_d31/`):

| Threads | SaT, optimized | Student | Speed-up |
|---|---|---|---|
| 1 | 6,860 | 106,628 | 15.5× |
| 4 (all cores) | 12,575 | 225,340 | 17.9× |

**Why it works** (development data, 20 languages,
`results/phase1/g1/*-d35__vs__*.json`). The hashed n-gram table adds
+3.96 [+3.70, +4.22] F1 on clean text and +16.34 [+15.92, +16.87]
without punctuation, at 0.8% more computation.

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
sha256 values checked at load time. It also holds a model card. With
`--byte-checkpoint best.pt` it also holds the PyTorch weights
(`pytorch_model.pt`). The model is released by the owner upon publication;
nothing is published from this repository.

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

Before a release or a submission, `bash scripts/release/check_all.sh` runs
the secrets, anonymity and privacy checks and the paper number check
(`docs/RELEASE.md`).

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
  (`final_student_eval.sh`; for the routed pair `final_routed_eval.sh`
  and `routed_test_rule.py`). The router is `src/microsplit/routed.py`.
- `scripts/speed2/`: the speed protocol (`run_timing.py`). The optimized
  SaT inference is `src/microsplit/fastinfer.py`.
- `scripts/student/`, `scripts/corpus/`, `scripts/desktop/drivers/`:
  corpus, labelling, training and the GPU-machine drivers.
- `scripts/paper/`: generated numbers, tables and figure, and the checker.
- `scripts/release/`: packaging, reproduction and the secrets checks.
- `results/`: every result the paper uses, with logs.
  `results/final/TEST_LOG.jsonl` records each test-set access.
- `paper/`: the ACL submission (`latexmk -pdf main.tex`), with its
  generated tables, figure and number macros.
- `docs/`: `STATUS.md` (the decision log, D1 to D51), `TEST_ACCESS.md`
  (every access to test data), `TESTING.md`, `RELEASE.md`,
  `ARR_CHECKLIST.md`, `reviews/paper/`, `release/` (model card sections).
- `OWNER_ACTION_NEEDED.md`: the open items for the owner.

## Limitations

- The student does not reach SaT's accuracy. The gap is largest on text
  without punctuation: 20.6 F1 points on test, 9.4 on clean text.
- The frontier claim was chosen after the test results. It holds for
  the 18 systems measured on one laptop CPU at one thread. The routed
  pair was built after the student's test results, chosen on development
  data and evaluated once.
- The router picks one model per input. Mixed input goes to one model,
  and unpunctuated text that keeps its capitals goes to the clean-text
  model. The "without punctuation" results are for the benchmark's
  corruption, which also lowercases.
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
SaT. The earlier README, with its results, is in the git history at commit
`20455b4` under `docs/archive/README_previous_phase.md`.

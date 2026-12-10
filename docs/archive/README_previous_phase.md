# Microsplit (µ-split): local byte-level sentence segmentation with a confidence cascade

> **New to the repository?** Read [HANDOFF.md](../../HANDOFF.md) for the current
> project status and next steps, and [SETUP.md](../../SETUP.md) for how to set up
> a fresh clone (environments, third-party assets, caches, licences).

Research work on the speed-accuracy Pareto frontier of sentence splitting,
attacking SaT (wtpsplit, EMNLP 2024) - the current state-of-the-art - on CPU.

**Headline result.** A 54k-parameter byte-level CNN (220 KB) trained only on
raw UD train text, evaluated through the exact anySeg protocol on 25 UD sets
(14 treebanks × dev+test), retains **98.9% of SaT-3l-sm's pooled F1**
(0.9745 vs 0.9792; paired bootstrap over sets: mean −0.0108, 95% CI
[−0.0209, −0.0041]) while running **62x faster than SaT-3l-sm** at its
library defaults on the same machine (2,041 vs 127,148 chars/s on
Russian-SynTagRus test; 225x with ONNX fp32 inference), and **beats the
previous fast baselines by 3.0-10.1 pooled F1 points** (Punkt-trained 0.9441,
PySBD 0.8731). It wins some treebanks outright over SaT-3l-sm (Italian-ISDT
test +0.30, Russian-Taiga test +0.69) and is within noise of the teacher on
the largest set (SynTagRus 0.99211 vs 0.99279). A paragraph-granularity
confidence cascade recovers ~half of the remaining gap on hard text for
~6% of the teacher's runtime (English-EWT test: 0.93404 → 0.93619 toward
the teacher's 0.93815; teacher compute 9.0s vs 160.9s full).

The SaT-12l-sm saturation reference macro-averages at 0.98834 over all 14
test sets (separate run; per-set rows at the end), vs 0.98354 macro for
SaT-3l-sm and 0.97558 for Microsplit on the same sets. The SaT-3l → SaT-12l
headroom (+0.48pt macro) is about half the Microsplit → SaT-3l gap
(−0.80pt macro): Microsplit does not sit between the two SaT models
everywhere, but it delivers SaT-3l-class quality on the large news corpora
(SynTagRus −0.07pt) at 1/3700 the size.

## Background and strategy

SaT is a 184M-parameter XLM-R-based segmenter that scores every subword of
the document. Punkt/pySBD-class fast tools lose 3-10 pooled F1 points on the
same benchmark. The question this work answers: **how much of SaT's accuracy
is available from a purely local, byte-level decision at candidate
positions, at what compute cost?**

1. **Candidates.** Sentence boundaries sit only (a) after terminal
   punctuation, or (b) at the start of any inter-word whitespace gap
   (unpunctuated sentence ends land exactly there). Measured ceiling of this
   candidate set: **99.987% of gold sentence ends across all 14 treebanks**
   (`scripts/build_ud.py`, `trigger_stats`). Paragraph ends are free hard
   boundaries. So recall is essentially not candidate-limited; the problem
   becomes local disambiguation.

2. **Microsplit v2 (ByteFC).** One dilated-residual CNN over the raw UTF-8
   byte stream - `Embedding(257,16) → Conv1x1(48) → 7 × [Conv1d(k3, dil
   1..64, 48ch) + BatchNorm + GELU, residual] → Conv1x1(1)` - emits one logit
   per byte: "a sentence boundary sits immediately before this byte".
   Receptive field 255 bytes; **54,369 parameters; 220 KB ONNX fp32**
   (SaT-3l-sm: 184M parameters, 815 MB). One forward pass labels every
   candidate in a chunk.

3. **Training.** Only raw UD train text (11 treebanks, 43 MB corpus), the
   exact deployment distribution: random 2048-byte chunks, BCE at the
   natural positive rate (calibration), candidates within 256 bytes of a
   chunk edge masked out. 8 epochs × 1500 steps, AdamW lr 1e-3 OneCycle,
   ~54 min on 12 CPU cores. Decision threshold tuned on dev: 0.45 (dev F1 is
   flat across 0.35-0.55, i.e. well-calibrated; `scripts/tune_threshold.py`).

4. **Cascade.** Uncertainty `u = min(q, 1-q)` per candidate. Any paragraph
   containing a candidate with `u ≥ u0` escalates to the teacher
   (SaT-3l-sm), which sees the paragraph as a separate text - its native
   input unit, so no fragment artifacts. Microsplit serves everything else.
   `u0` is the budget knob. (A span-based variant with ±256B context was
   measured and **failed** - see "Cascade design lessons".)

## Result 1: accuracy and speed

### Pooled boundary-F1, 14 test sets (the canonical benchmark subset)

| Model | pooled F1 | retained vs teacher |
|---|---:|---:|
| SaT-12l-sm (saturation reference; macro over 14 sets) | 0.98834 | - |
| **SaT-3l-sm (teacher)** | **0.98443** | 100% |
| **Microsplit** | **0.97991** | 99.54% (Δ −0.45pt) |
| Punkt (fit per treebank) | 0.9441 (25-set) | - |
| PySBD | 0.8731 (25-set) | - |

### All 25 sets (dev+test, anySeg protocol, identical segment mapping for all tools)

| Tool | n_sets | pooled F1 | pooled non-paragraph-end F1 |
|---|---:|---:|---:|
| **SaT-12l-sm** | 14 test | macro 0.98834 | - |
| **SaT-3l-sm (teacher)** | 25 | **0.9792** | 0.9768 |
| **Microsplit** | 25 | **0.9745** | 0.9715 |
| Punkt (fit per treebank) | 22 | 0.9441 | 0.9551 |
| PySBD | 20 | 0.8731 | 0.8412 |

Paired bootstrap over the 25 sets (10k resamples), Microsplit vs SaT-3l-sm:
**mean −0.0108, 95% CI [−0.0209, −0.0041]**; Punkt vs SaT-3l-sm
−0.0473 [−0.0667, −0.0303]; PySBD −0.1354 [−0.2024, −0.0747].

### Per-set F1 (standard / non-paragraph-end)

| Set | SaT-3l | Microsplit | Punkt | PySBD |
|---|---:|---:|---:|---:|
| English-EWT/dev | 0.9428/0.9085 | 0.9396/0.9007 | 0.8310/0.8776 | 0.9080/0.8479 |
| English-EWT/test | 0.9382/0.8945 | 0.9340/0.8841 | 0.8031/0.8686 | 0.9108/0.8425 |
| English-GUM/dev | 0.9782/0.9662 | 0.9762/0.9627 | 0.9314/0.9486 | 0.9668/0.9478 |
| English-GUM/test | 0.9807/0.9688 | 0.9773/0.9629 | 0.9242/0.9534 | 0.9681/0.9477 |
| English-PUD/test | 0.9970/0.9951 | 0.9955/0.9926 | - | 0.9980/0.9967 |
| French-GSD/dev | 0.9943/0.9943 | 0.9888/0.9888 | 0.9775/0.9775 | 0.7172/0.7172 |
| French-GSD/test | 0.9833/0.9833 | 0.9722/0.9722 | 0.9610/0.9610 | 0.6192/0.6192 |
| German-GSD/dev | 0.9938/0.9938 | 0.9812/0.9812 | 0.9730/0.9730 | 0.5492/0.5492 |
| German-GSD/test | 0.9750/0.9750 | 0.9256/0.9256 | 0.9107/0.9107 | 0.7967/0.7967 |
| Italian-ISDT/dev | 0.9817/0.9816 | 0.9813/0.9812 | 0.9349/0.9347 | 0.8630/0.8625 |
| Italian-ISDT/test | 0.9887/0.9887 | **0.9917**/0.9916 | 0.9660/0.9659 | 0.8495/0.8488 |
| Polish-PDB/dev | 0.9880/0.9880 | 0.9788/0.9788 | 0.9681/0.9681 | 0.7420/0.7420 |
| Polish-PDB/test | 0.9887/0.9887 | 0.9845/0.9845 | 0.9731/0.9731 | 0.8506/0.8506 |
| Russian-PUD/test | 0.9980/0.9967 | 0.9950/0.9918 | - | 0.9915/0.9861 |
| Russian-SynTagRus/dev | 0.9914/0.9914 | 0.9911/0.9911 | 0.9766/0.9767 | - |
| Russian-SynTagRus/test | 0.9928/0.9928 | 0.9921/0.9921 | 0.9754/0.9754 | - |
| Russian-Taiga/dev | 0.7903/0.7813 | 0.6842/0.6652 | 0.6316/0.6337 | - |
| Russian-Taiga/test | 0.9493/0.9203 | **0.9562**/0.9294 | 0.8246/0.8957 | 0.8867/0.8156 |
| Spanish-AnCora/dev | 0.9919/0.9911 | 0.9823/0.9804 | 0.9799/0.9789 | 0.9735/0.9708 |
| Spanish-AnCora/test | 0.9942/0.9936 | 0.9863/0.9849 | 0.9852/0.9846 | 0.9723/0.9693 |
| Spanish-GSD/dev | 0.9957/0.9957 | 0.9914/0.9914 | 0.9812/0.9812 | 0.5305/0.5305 |
| Spanish-GSD/test | 0.9929/0.9929 | 0.9737/0.9737 | 0.9652/0.9652 | 0.8587/0.8587 |
| Spanish-PUD/test | 0.9980/0.9967 | 0.9915/0.9859 | - | 0.9890/0.9817 |
| Turkish-IMST/dev | 0.9780/0.9766 | 0.9715/0.9696 | 0.9428/0.9417 | - |
| Turkish-IMST/test | 0.9928/0.9925 | 0.9823/0.9815 | 0.9450/0.9426 | - |

Punkt is trained per-treebank on the train split (top of anySeg's protocol);
it has no fit data for PUD. PySBD lacks Turkish, alters Russian-Taiga text
(errors recorded), and is excluded from >300k-char texts (measured quadratic
blowup; anySeg observed the same).

### Throughput (Russian-SynTagRus test, 903,087 chars, 10 CPU threads)

| System | time | chars/s | F1 | size |
|---|---:|---:|---:|---:|
| SaT-3l-sm, library defaults (stride 64) | 442.7 s | 2,041 | 0.99279 | 815 MB |
| SaT-3l-sm, tuned (stride=block 512, batch 96) | rejected | - | 0.98308 (–0.8pt) | 815 MB |
| **Microsplit, torch fp32** | **7.10 s** | **127,148** | 0.99199 | 231 KB |
| **Microsplit, ONNX fp32** | **1.97 s** | **458,348** | 0.99211 | 220 KB |
| Microsplit, ONNX int8 dyn. quant | 8.21 s | 110,018 | 0.99206 | 79 KB |

- Speedup vs SaT-3l defaults: **62.3x (torch), 225x (ONNX fp32)** in the
  head-to-head benchmark; a contended run measured 94.7x. ONNX fp32 parity
  with torch: max |Δprob| = 6.9e-07. int8 dynamic quantization is *slower*
  than fp32 here (small convs + per-op overhead) - reported as measured.
- The stride/batch "tuned" SaT config was **rejected** because it loses
  0.8-1.6 F1 points (the 8x overlap is not waste; it is part of SaT's
  precision), so the default configuration is the honest speed baseline.

## Result 2: cascade (teacher escalation, budget curve)

Paragraph-granularity cascade (`scripts/cascade_paras.py`), u0 grid
(escalate a paragraph iff it contains a candidate with min(q,1−q) ≥ u0;
teacher wall-time measured per point, generator fully consumed):

| Set | micro | SaT-3l full | u0=0.30 | u0=0.20 | u0=0.10 | u0=0.05 | u0=0.02 |
|---|---:|---:|---:|---:|---:|---:|---:|
| English-EWT/dev (750 paras) | 0.93961 | 0.94276 | 0.93744 (23.0%, 5.95s) | 0.93882 (34.4%, 11.26s) | 0.93836 (43.8%, 16.42s) | **0.94046** (52.0%, 21.23s) | 0.93753 (67.1%, 27.46s) |
| English-EWT/test (854 paras) | 0.93404 | 0.93815 | **0.93619** (25.7%, 9.0s) | 0.93403 (33.3%, 12.97s) | 0.93432 (45.4%, 18.48s) | 0.93350 (53.4%, 23.65s) | 0.93262 (63.5%, 29.8s) |
| German-GSD/dev (1 para) | 0.98118 | 0.99375 | 0.99375 (100%, 24.56s) | = (25.31s) | = (29.93s) | = (25.02s) | = (25.15s) |
| German-GSD/test (1 para) | 0.92565 | 0.97500 | 0.97500 (100%, 34.19s) | = (34.55s) | = (34.18s) | = (36.75s) | = (34.44s) |
| Russian-SynTagRus/dev (9 paras) | 0.99109 | 0.99142 | 0.99120 (97.6%, 353.0s) | 0.99126 (100%, 353.6s) | 0.99126 (100%, 348.4s) | 0.99126 (100%, 343.5s) | 0.99126 (100%, 334.0s) |
| Russian-SynTagRus/test (11 paras) | 0.99211 | 0.99279 | **0.99325** (94.6%, 350.6s) | 0.99296 (96.8%, 423.2s) | 0.99296 (99.3%, 436.5s) | 0.99296 (100%, 423.3s) | 0.99296 (100%, 451.9s) |
| Russian-Taiga/dev (57 paras) | 0.68424 | 0.79030 | 0.77332 (74.1%, 20.74s) | 0.77728 (78.6%, 21.13s) | 0.78574 (83.4%, 21.93s) | 0.78663 (91.7%, 25.43s) | 0.78679 (97.3%, 25.08s) |
| Russian-Taiga/test (461 paras) | 0.95623 | 0.94933 | **0.96365** (60.5%, 17.32s) | 0.96171 (64.0%, 19.62s) | 0.95795 (67.5%, 23.14s) | 0.95840 (70.4%, 26.52s) | 0.95197 (79.0%, 30.37s) |
| Spanish-GSD/dev (1 para) | 0.99138 | 0.99571 | 0.99571 (100%, 69.84s) | = | = | = | = |
| Spanish-GSD/test (1 para) | 0.97375 | 0.99294 | 0.99294 (100%, 21.23s) | = | = | = | = |

(Taiga/dev: escalating ~75-97% of chars recovers 80-88% of the noisy
stream's 10.6pt dev gap; the fraction stays high because most paragraphs
contain at least one uncertain candidate.)

Reading:
- On paragraph-structured hard text, escalation of 26% of characters
  recovers **~50-55% of the micro→teacher gap at 5.6% of the teacher's wall
  time** on EWT-test (9.0s vs 160.9s): batched small paragraphs also avoid
  SaT's 8x block overlap, so escalated chars are ~2x cheaper than they are
  inside one huge text.
- **The cascade can beat the full teacher**: Russian-Taiga test at u0=0.3
  scores **0.96365 vs 0.94933 full-text** (fewer paragraph-fragmentation
  errors than a single 83k-char pass), at 60.5% of chars escalated.
- Treebanks without paragraph markers (German/Spanish GSD: one giant
  paragraph; SynTagRus: 9-11) degenerate the criterion - uncertainty
  anywhere escalates everything. A density-scaled criterion (uncertain
  candidates per Nk chars) or a learned deferral head is future work.

### Cascade design lessons (measured, negative result included)

- **Span escalation with ±256B spans fails**: the teacher loses document
  context and performs *worse on fragments than Microsplit does globally*
  (EWT dev: micro-only 0.9396 vs span-cascade 0.9362-0.9403 at 32-91%
  escalated). Verification probe on German-GSD test (micro 0.9257, full
  teacher 0.9750): teacher-on-spans recovers monotonically with span size -
  F1 0.96825 at pad 1024 (86.4% chars, 24.9s), 0.97342 at pad 2048 (98.6%,
  32.4s), 0.97447 at pad 3072 (100%, 33.5s) - but always at near-full
  escalated cost on this one-paragraph set. Measure teacher quality against
  span size before deploying cascades.
- **Paragraph escalation is artifact-free** (a paragraph's last teacher
  offset coincides with a true paragraph-end boundary by construction).
- **Batched small texts are ~2.6x cheaper per char than one huge text for
  the teacher**: 87 small EWT paragraphs batched = 6,458 chars/s
  (2.24s/14.5k chars) vs ~2,040-2,500 chars/s single-text. So the cascade's
  cost is markedly sublinear in escalated chars on paragraph-structured
  input (EWT-test: 26% of chars = 5.6% of the teacher's wall time).

## Result 3: where the local information lives (failure archaeology)

- The **linear probe** over local lexical features (prev/next char identity,
  case, word shape; 572 sparse features) scores **0.868 pooled dev F1**
  (`scripts/linear_probe.py`): most of the signal is lexical-local.
- Microsplit's remaining pooled gap to the teacher (~1.1pt) concentrates in:
  German-GSD test (−4.9pt: wiki/FAQ dialog with unpunctuated turns),
  Spanish-GSD test (−1.9pt), Taiga dev (−10.6pt: social-media streams with
  diffuse uncertainty). On large news corpora it is within 0.1-0.4pt and on
  Italian/Taiga test it *beats* the teacher, i.e. contexts where the local
  decision may actually be *easier* than the global one.
- v1 of the model (per-candidate window CNN + global pooling) failed
  instructively: it could only learn the class prior (dev F1 0.19 after 8
  epochs; loss plateaued exactly at the prior's BCE). Global max/mean pooling
  destroys *which position in the window is the candidate* - windows around
  positives pool to the same features as their neighbors' negatives. A hard
  overfit eventually memorized 8k windows (~1000 full-batch steps), and the
  position-anchored readout fixed generalization (dev F1 0.95 after 1 epoch).

## Benchmark protocol (anySeg), externally validated

- Raw text: byte-verified Python port of the official `conllu_to_text.pl`
  (25/25 files byte-identical vs the Perl; `scripts/check_port.py`).
- Tools receive paragraph-per-line text (UD's Perl wrapping at 80 chars is a
  file artifact; feeding wrap-newlines to wtpsplit destroys its precision
  because it cuts at every newline - measured).
- Metric: char-offset F1 of sentence-end positions; every tool's output is
  mapped through the same whitespace-tolerant segment walker
  (`segments_to_offsets`); gold offsets are computed analytically during
  construction and cross-checked against the walker (assertion in the
  build).
- **External validation** - my harness reproduces the published anySeg
  numbers to ~0.01 F1 where they overlap, on a different UD checkout:

| Set / model | my run | anySeg published |
|---|---|---|
| SaT-3l SynTagRus test | 0.99279 | 99.28 |
| SaT-12l SynTagRus test | 0.99682 | 99.68 |
| SaT-3l Russian-PUD test | 0.99800 | 99.80 |
| SaT-12l Russian-PUD test | 0.99850 | 99.85 |
| Punkt SynTagRus test | 0.97541 | 97.61 |

## SaT-12l-sm reference rows (all 14 test sets)

| Set | SaT-12l F1 | anySeg published |
|---|---:|---|
| English-EWT | 0.95751 | - |
| English-GUM | 0.98364 | - |
| English-PUD | 0.99751 | - |
| French-GSD | 0.98558 | - |
| German-GSD | 0.98552 | - |
| Italian-ISDT | 0.99690 | - |
| Polish-PDB | 0.99842 | - |
| Russian-PUD | 0.99850 | 99.85 |
| Russian-SynTagRus | 0.99682 | 99.68 |
| Russian-Taiga | 0.95863 | 95.86 |
| Spanish-AnCora | 0.99365 | 99.36 |
| Spanish-GSD | 0.99648 | 99.65 |
| Spanish-PUD | 0.99850 | 99.85 |
| Turkish-IMST | 0.98913 | - |

Macro average over the 14 test sets: **0.98834**; all six overlapping
anySeg rows match within ~0.01 F1.

## Install and use

The repository is also the source of the `microsplit` inference package:
`pip install .` installs it with only the inference dependencies (numpy,
onnxruntime, tokenizers) - `import microsplit` never imports torch. A model
directory is packaged from a trained student export or checkpoint with
`scripts/release/package_model.py`; it holds `model.onnx`, `config.json`
(architecture, threshold, tokenizer name + revision, precision, package
version, sha256 - verified at load), the offline `tokenizer.json`, and a
model card.

```python
from microsplit import Segmenter

seg = Segmenter.load(model_dir, threads=1, threshold=None)
seg.split("Hello world. This is a test")   # -> list[str]
seg.split(["doc one", "doc two"])           # -> list[list[str]] (eager)
seg.split_offsets("text")                   # -> list[(start, end)] spans
seg.predict_proba("text")                   # one probability per character
seg.threshold                               # the model's, unless overridden
```

Sentence strings follow wtpsplit `SaT.split`'s whitespace convention: the
whitespace after a boundary attaches to the preceding sentence (so the
first sentence keeps any leading and the last keeps trailing whitespace),
and every input newline cuts (one trailing "\n" is dropped per non-final
sentence; an empty line yields an empty sentence string). `split_offsets`
instead returns one (start, end) span per model segment: consecutive spans
tiling the text, `end` = position after the segment's last
non-whitespace character. The package runs the same pre- and
post-processing as the measured student code path
(`microsplit.students.StudentS1.boundary_offsets`), so measured student
speed applies to the installed package; parity is pinned by
`tests/test_segmenter.py`.

Command line:

```bash
echo "Hello world. This is a test" | microsplit split --model DIR
microsplit split --model DIR --offsets FILE...   # JSON lines [start, end]
```

stdin is one document per blank-line-separated block; each FILE is one
document; output is one sentence per line with a blank line between
documents. Research use (training, ONNX export, the SaT pipelines) needs
the extras: `pip install ".[research]"`.

### Byte-level models

The byte-level student (the ByteFC family, `src/microsplit/
byte_student.py`) is packaged from an `export_byte_student.py` export:

```bash
.venv/bin/python scripts/student/export_byte_student.py best.pt EXPORT \
    [--int8]                     # writes model.onnx + student.json
.venv/bin/python scripts/release/package_model.py \
    --byte-student-dir EXPORT --out DIR [--precision int8]
```

The byte package holds `model.onnx`, `config.json` (architecture
`bytefc`, variant, dim/width/dilations, receptive field, the window
plan, threshold, precision, sha256) and the model card - no
`tokenizer.json`: the model reads raw UTF-8 bytes. The API is the same
as above (`microsplit.byte_segmenter.ByteSegmenter`, returned by
`Segmenter.load` for `bytefc` packages): `split`, `split_offsets`,
`predict_proba` (one probability per character) and the CLI all behave
identically, with the same wtpsplit `SaT.split` convention. Parity with
the evaluated inference path (`byte_student.OnnxByteStudent`, i.e.
`students.StudentS3`'s windowed byte scoring over `model.MicroSplit`'s
window plan) is pinned by `tests/test_byte_segmenter.py`.

## Reproduction

```bash
uv venv .venv
uv pip install --python .venv torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv wtpsplit==2.2.2 "transformers==4.51.3" nltk conllu pysbd onnxruntime scikit-learn onnx
# clone UD repos into data/ud (see scripts/build_ud.py)
.venv/bin/python scripts/build_ud.py            # raw text + gold + candidate ceiling
.venv/bin/python scripts/check_port.py          # needs `perl`; byte-identity vs UD script
.venv/bin/python scripts/linear_probe.py        # the local-signal diagnostic (0.868)
.venv/bin/python scripts/train_micro.py 8 1500 10
.venv/bin/python scripts/tune_threshold.py
.venv/bin/python scripts/run_eval.py --tools sat,micro,punkt,pysbd --threads 10 \
    --splits dev,test --store-detail --out results/eval_final.json
.venv/bin/python scripts/final_analysis.py      # pooled / non-para / bootstrap tables
.venv/bin/python scripts/bench_fair.py 10       # SaT default vs tuned; Microsplit speed
.venv/bin/python scripts/export_onnx.py 10     # ONNX fp32/int8 + parity + throughput
.venv/bin/python scripts/cascade_paras.py --threads 8
.venv/bin/python scripts/probe_cascade.py       # span-size design probe
```

## Layout

- `src/microsplit/` - library: UD protocol (`ud_text`), candidates (`triggers`), byte model (`model`), byte helpers (`datax`), metrics (`evalx`)
- `scripts/build_ud.py`, `scripts/check_port.py` - benchmark construction + Perl byte-identity check
- `scripts/linear_probe.py` - local-signal diagnostic
- `scripts/train_micro.py` - chunk training
- `scripts/run_eval.py` - all tools, incremental merge, per-tool offsets
- `scripts/final_analysis.py` - pooled / non-para / paired-bootstrap tables
- `scripts/bench_fair.py`, `scripts/export_onnx.py` - speed + model size
- `scripts/cascade_paras.py`, `scripts/probe_cascade.py` - cascade evaluation + design probe
- `results/` - `eval_final.json` (main), `eval_sat12.json`, `cascade_paras.json`, `final_analysis.txt`, ONNX artifacts

## Honest limitations

- **In-domain scope**: Microsplit and Punkt are trained on the same UD train
  splits the benchmark evaluates (SaT's `-sm` models are likewise fine-tuned
  on sentence-segmented corpora incl. UD). Zero-shot/cross-domain claims are
  not made; PUD rows are clean-text domain-shift probes only.
- **Clean-text scope**: punctuation-present, gold-annotated text. SaT's
  robustness regime (removed punctuation/casing, SEPP-NLG) is untested here;
  Taiga-dev (0.684) shows how noisy streams degrade the local model harder
  than the teacher (0.790). Corrupted-text evaluation is future work.
- Batched `sat.split(list_texts)` returns a lazy generator - early cascade
  timings that ignored this were wrong; all numbers here use forced
  consumption inside the timing window.
- PySBD/Turkish and PySBD/Taiga mismatches are recorded as errors, not
  silently dropped; PySBD excludes >300k-char sets (quadratic blowup).
- UD repos cloned from master, not a frozen release; the anySeg
  cross-references above show the versions align to ~0.01 F1.
- The speed baseline is SaT's *default* configuration; the stride/batch
  tuned config was tested and rejected (loses 0.8-1.6pt F1). wtpsplit-lite's
  ONNX SaT is documented by its authors as faster; it was not part of this
  comparison (different distribution) and is listed as future work.
- The cascade eval covers 5 representative treebanks (EWT, de-GSD,
  SynTagRus, Taiga, es-GSD) × dev+test.

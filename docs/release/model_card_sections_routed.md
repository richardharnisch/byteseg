## Training data

Both models learn the same teacher targets from the same corpus:
- **Teacher targets:** boundary probabilities from SaT `sat-3l-sm`
  (wtpsplit 2.2.2, stride 256), computed on clean web text from FineWeb
  and FineWeb-2 (ODC-By 1.0). The cap is 20 million characters per
  language, 1.62 billion in total, over 81 languages
  (`results/phase2/label_plan.json`).
- **Gold sentences:** gold sentence boundaries from the training splits of
  Universal Dependencies v2.13, where a treebank exists. UD licences vary
  per treebank, and some exclude commercial use.
- **Decontamination:** web documents and gold sentences that overlap any
  evaluation set were removed before training. The rules (exact document,
  exact sentence, shared word 13-gram) are described in the paper's
  appendix and in `results/corpus/CORPUS.md`. For the clean model's
  corpus, the development sets were filtered out as well.
- **`unpunct/`** is the paper's final student, `p2-hash-t3l-s0`. It reads
  the clean text and corrupted views of it: lowercased, punctuation
  removed, and the SaT benchmark's Moses-based corruption. Each view
  inherits the teacher's clean-text probabilities.
- **`clean/`** is `p5-cleanonly48k-s0`. It has the same architecture and
  reads only the clean text, for 48,000 steps.
- The training text is not released.

## Languages

The 81 languages of SaT's main benchmark table that have evaluation data.
The full list is in `results/phase2/label_plan.json`.

## Accuracy

This is seed 0 of the paper's routed pair (paper Appendix G; decisions D45
to D51 in `docs/STATUS.md`). Everything was chosen on development data
before one logged test evaluation (`docs/TEST_ACCESS.md` A14):
- the clean model's threshold, 0.30;
- the student's threshold for text without punctuation, 0.15;
- the router: clean if capitals make up at least 0.1% of the cased
  letters, or sentence-final punctuation at least 1.3% of the non-space
  characters.

Test results on SaT's benchmark: 81 languages; Universal Dependencies,
OPUS-100 and Ersatz; macro F1 in points.

| Text | This system | SaT `sat-3l-sm` (fp32) | Difference [95% CI] |
|---|---|---|---|
| Clean | 85.22 | 91.47 | −6.25 [−6.38, −6.12] |
| Without punctuation and casing | 45.25 | 65.33 | −20.08 [−20.31, −19.83] |

Against the student alone (`unpunct/` on every input): +2.92 [+2.79,
+3.04] on clean text and +0.50 [+0.38, +0.63] without punctuation.
Sources: `results/final/compare/final-cleanonly48k-s0__vs__*.json`
(paired block bootstrap, 10,000 resamples).

**Speed-accuracy frontier.** No measured system that is faster on one CPU
thread is more accurate, on clean text or without punctuation
(`results/final/compare/final-cleanonly48k__test_rule.json`). On clean
text, each tool is compared on the languages it supports:

| Faster tool | Languages | Lead [95% CI] |
|---|---|---|
| anySeg | 2 | +3.10 [+2.40, +3.85] |
| Punkt | 19 | +1.67 [+1.45, +1.88] |
| spaCy senter | 7 | +1.80 [+1.46, +2.15] |
| razdel | 1 | +2.33 [+0.99, +3.77] |
| the other five | 55 to 81 | at least +14.0 |

Counting the slower tools as well, this system is more accurate on clean
text than all 14 tools, every CI above zero (the closest is Stanza, +0.43
[+0.15, +0.70]).

Without punctuation, every faster tool trails by at least 35.8 points.
The more accurate systems are all slower: SaT `sat-3l-sm` on both kinds
of text, and `sat-3l` and nnsplit without punctuation. SaT's smallest
model, `sat-1l-sm` with 8-bit weights, is 5.6 times slower (timed in a
separate session, `results/speed2/timing_d31/`) and less
accurate on both: +2.94 [+2.78, +3.12] on clean text and +3.24 [+2.96,
+3.54] without punctuation.

Speed, end to end, on an Intel Core i7-1195G7
(`results/speed2/timing_punct/`), timed in one block with the student
alone:

| Threads | This system | The student alone |
|---|---|---|
| 1 | 111,263 | 112,199 |
| 4 | 222,436 | 225,165 |

Peak memory is 703 MiB, against 574 MiB for one model, because both
models are loaded. The two models take 135.9 MB on disk (67.9 MB each).

## Licence

The package code and these weights are released under the MIT licence
(the repository's `LICENSE`, as SaT), pending the owner's confirmation
before publication (`OWNER_ACTION_NEEDED.md` item 3). The training data
carry their own terms: FineWeb and FineWeb-2 are ODC-By 1.0, and the
Universal Dependencies treebanks used for the gold sentences have
per-treebank licences, some of which exclude commercial use. The release
includes no training text.

## Intended use and limitations

This system splits text into sentences in the 81 languages above,
quickly, on a CPU, whether or not the text has punctuation. It is far
less accurate than SaT: by 6.3 F1 points on clean text and 20.1 without
punctuation. Where SaT's quality is needed, use SaT.

- **One model per input.** The router picks one model for each input
  text. An input that mixes punctuated and unpunctuated text is segmented
  by one model. Text without punctuation that keeps its capital letters
  goes to the clean model; the "without punctuation" results above are
  for the benchmark's corruption, which also lowercases. Split long
  mixed documents first, or call `unpunct/` directly for text known to
  lack punctuation.
- **Small coverage for two tools.** The lead over anySeg rests on 2
  languages and the lead over razdel on 1.
- **Corruption tested.** "Without punctuation" means the benchmark's
  corruption of written text. Speech-recognition output differs in other
  ways (disfluencies, recognition errors) that were not tested.
- **Size and speed.** Most of each model's size is its 67 MB hashed
  n-gram table, which it reads by lookup. The system is fast because it
  does little computation per byte, not because it is small.

## Training data

- **Teacher targets:** boundary probabilities from SaT `sat-3l-sm`
  (wtpsplit 2.2.2, stride 256), computed on clean web text from
  FineWeb and FineWeb-2 (ODC-By 1.0). The cap is 20 million characters
  per language, 1.62 billion in total, over 81 languages
  (`results/phase2/label_plan.json`).
- **Views:** the student reads the clean text and corrupted views of it:
  - lowercased;
  - punctuation removed;
  - the SaT benchmark's Moses-based corruption.

  Each view inherits the teacher's clean-text probabilities.
- **Gold sentences:** gold sentence boundaries from the training splits
  of Universal Dependencies v2.13 are mixed in at 10% of a language's web
  characters, where a treebank exists. UD licences vary per treebank,
  and some exclude commercial use.
- **Decontamination:** web documents and gold sentences that overlap any
  evaluation set were removed before training. The rules (exact
  document, exact sentence, shared word 13-gram) are described in the
  paper's appendix and in `results/corpus/CORPUS.md`.
- The training text is not released.

## Languages

The 81 languages of SaT's main benchmark table that have evaluation
data. The full list is in `results/phase2/label_plan.json`.

## Accuracy

This is seed 0 (`p2-hash-t3l-s0`) of the paper's final student. The
numbers below are its one logged test evaluation on SaT's benchmark: 81
languages; Universal Dependencies, OPUS-100 and Ersatz; macro F1 in
points. The decision threshold is 0.20, chosen on development data.

| Text | This model | SaT `sat-3l-sm` (fp32) | Difference [95% CI] |
|---|---|---|---|
| Clean | 82.30 | 91.47 | -9.17 [-9.32, -9.01] |
| Without punctuation and casing | 44.75 | 65.33 | -20.58 [-20.83, -20.33] |

Source: `results/final/compare/p2-hash-t3l-s0__vs__sat-3l-sm_fp32.json`
(paired block bootstrap, 10,000 resamples).

Against 14 common segmenters, each compared on the languages it
supports (`results/final/compare/tools/p2-hash-t3l-s0__tools_gate.md`):
- Clean text: this model is more accurate than 7 of them and less
  accurate than 7, by 0.9 to 3.4 points.
- Without punctuation: it is more accurate than every tool except
  nnsplit, which leads by 5.7 points on nnsplit's 9 languages.

**Speed-accuracy frontier** (the paper's claim; adopted after the test
results, from configurations fixed on development data; figure data in
`paper/figures/pareto_corrupted.json`). On text without punctuation and
casing, no measured system is both faster and more accurate than this
model, on 1 CPU thread:
- The 9 faster systems are 37.6 to 46.0 F1 points less accurate (seed 0):
  7 rule-based tools, plus spaCy's senter and xx_sent_ud models.
- The more accurate ones are all slower: SaT (15.5 to 39.9 times
  slower) and nnsplit (2.2 times slower).
- SaT's smallest model, `sat-1l-sm` with 8-bit weights, is 5.3 times
  slower and 2.7 points less accurate.

On clean text this does not hold. Where anySeg, Punkt, razdel or spaCy's
senter support the language, they are both faster and somewhat more
accurate (by 1.0 to 3.4 points, seed 0).

Without punctuation, precision is 45.6 and recall 46.9. Fewer than half
of the predicted boundaries are correct, and fewer than half of the true
boundaries are found. Per-language F1 ranges from 15.2 (Hausa) to 81.5
(Korean), with a median of 43.0 (`paper/tables/perlang.tex`).

Speed, end to end, measured on an Intel Core i7-1195G7
(`results/speed2/timing_d31/`):
- 1 thread: 106,628 characters per second, 15.5 times SaT `sat-3l-sm`
  optimized for speed (stride 256, 8-bit, best batch size).
- 4 threads: 225,340 characters per second, 17.9 times.

On development data, the 8-bit version of this model differs from it by
-0.04 F1 points, and its file is 17 MB instead of 68 MB. It is slower,
though: 34,308 characters per second on 1 thread and 73,864 on 4 threads
(dynamic quantization of the convolutions). Use the 32-bit model unless
memory is the constraint.

## Licence

The package code and these weights are released under the MIT licence
(the repository's `LICENSE`, as SaT), pending the owner's confirmation
before publication (`OWNER_ACTION_NEEDED.md` item 3). The training data
carry their own terms: FineWeb and FineWeb-2 are ODC-By 1.0, and the
Universal Dependencies treebanks used for the gold sentences have
per-treebank licences, some of which exclude commercial use. The release
includes no training text.

## Intended use and limitations

This model splits text into sentences in the 81 languages above, quickly,
on a CPU. It suits pipelines whose text may lack punctuation or casing
and for which SaT is too slow. There, an approximate split is better than
none: at this model's speed or faster, the rule-based tools find almost
no boundaries (F1 of 3.4 or less).

It is far less accurate than SaT, by 20.6 F1 points without punctuation
and 9.2 on clean text (see Accuracy). Where SaT's quality is needed, use
SaT. On clean text in a language that Punkt, anySeg or razdel supports,
those tools are faster and somewhat more accurate.

"Without punctuation" means the benchmark's corruption of written text:
punctuation removed and text lowercased. Speech-recognition output
differs in other ways (disfluencies, recognition errors) that were not
tested.

Accuracy varies by language and register. Check the per-language results
in the paper's appendix for the languages you need.

Most of the model's size is its 67 MB hashed n-gram table, which it
reads by lookup. The model is fast because it does little computation
per byte, not because it is small.

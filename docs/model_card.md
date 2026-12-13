# {name}

Sentence segmentation for {n_langs} languages on a CPU, for text with or
without punctuation. Two small byte-level convolutional models, distilled
from SaT (`sat-3l-sm`), and a router that sends each input to one of
them.

## Contents

- `clean/`: the clean-text model, for text with punctuation or capital
  letters (boundary threshold {thr_clean}).
- `general/`: the general model, trained on clean text and on versions of
  it without punctuation, casing or both (boundary threshold
  {thr_general}).
- `routed.json`: the router. An input goes to `clean/` if uppercase letters
  make up at least {upper_min_pct}% of its cased letters, or sentence-final
  punctuation at least {cutoff_pct}% of its non-whitespace characters;
  otherwise it goes to `general/`.
- `LICENSE`.

## Usage

Install the `byteseg` package from a clone of the repository, then
download and unpack this release from the repository's Releases page:

```bash
pip install .
gh release download {tag} --pattern '*.tar.gz'
tar -xzf {name}.tar.gz
```

In Python:

```python
import byteseg

seg = byteseg.load("{name}")
seg.split("This is one sentence. This is another one.")
```

On the command line (one sentence per line; blank lines separate
documents):

```bash
byteseg split --model {name} < input.txt
```

Each model directory also loads on its own. For short inputs without
punctuation, the general model alone, at its own threshold of
{thr_general_alone}, is more accurate than the pair (see below):

```python
seg = byteseg.load("{name}/general", threshold={thr_general_alone})
```

or `byteseg split --model {name}/general --threshold {thr_general_alone}`.

## Accuracy

Test results on SaT's benchmark ({n_langs} languages; Universal
Dependencies, OPUS-100 and Ersatz): macro F1 in points. "Without
punctuation" is SaT's corruption of the test sets, which removes
punctuation and casing.

| Text | This model | SaT `sat-3l-sm` | Difference [95% CI] |
|---|---:|---:|---|
| Clean | {clean_f1} | {sat_clean_f1} | {clean_diff} [{clean_lo}, {clean_hi}] |
| Without punctuation | {corr_f1} | {sat_corr_f1} | {corr_diff} [{corr_lo}, {corr_hi}] |

Against SaT's smallest model, `sat-1l-sm` with 8-bit weights, which it
runs {speedup_onel} times as fast: {onel_clean} [{onel_clean_lo},
{onel_clean_hi}] on clean text and {onel_corr} [{onel_corr_lo},
{onel_corr_hi}] without punctuation.

Against the general model alone (threshold {thr_general_alone}):
{gen_clean} [{gen_clean_lo}, {gen_clean_hi}] on clean text and {gen_corr}
[{gen_corr_lo}, {gen_corr_hi}] without punctuation.

Short inputs (SaT's protocol for short sequences: every pair of adjacent
test sentences segmented on its own; mean F1 per pair, averaged over the
languages):

| Pairs of sentences, without punctuation | This model | General model alone ({thr_general_alone}) |
|---|---:|---:|
{pairs_rows}

Differences are paired block-bootstrap estimates with 10,000 resamples.

## Speed and size

End to end, characters per second, on an Intel Core {cpu} ({cores} cores)
with ONNX Runtime {ort}:

| Threads | Characters per second |
|---:|---:|
| 1 | {cps1} |
| 4 | {cps4} |

On one thread that is {speedup1} times as fast as 8-bit `sat-3l-sm` in an
optimized ONNX pipeline, and {speedup_default} times `sat-3l-sm` with the
wtpsplit library's defaults. (This model and SaT were timed in different
sessions; the ratios correct for the speed drift between them.)

The two models take {size_total} MB on disk ({size_each} MB each). Most of
each model is a table of hashed byte n-gram embeddings that it reads by
lookup; the computation per byte is small.

## Training data

- Teacher: SaT `sat-3l-sm` (wtpsplit 2.2.2), whose boundary probabilities
  label clean web text from FineWeb (English) and FineWeb-2 (the other
  languages): up to {chars_per_lang} million characters per language,
  {chars_total} billion in total.
- Gold sentence boundaries from the training splits of Universal
  Dependencies v2.13, where a treebank exists for the language.
- Web documents and sentences that overlap the test sets were removed
  before training; for the clean-text model, those that overlap the
  development sets as well.
- The training text is not included in this release.

Licences: FineWeb and FineWeb-2 are released under ODC-By 1.0. The
Universal Dependencies treebanks have their own licences, some of which
do not allow commercial use.

## Intended use and limitations

- For splitting text into sentences quickly on a CPU, in the languages
  below, whether or not the text has punctuation.
- It is less accurate than SaT: by {clean_gap} F1 points on clean text and
  {corr_gap} without punctuation. Where accuracy matters more than speed,
  use SaT.
- Short inputs: for short texts without punctuation, use `general/` alone
  at threshold {thr_general_alone}; this was measured on pairs of sentences.
- The router picks one model per input. A document that mixes punctuated
  and unpunctuated text is segmented by one model, and text without
  punctuation that keeps its capital letters goes to the clean-text model.
- Not tested on speech transcripts. "Without punctuation" means written
  text with punctuation and casing removed; speech recognition output with
  disfluencies and recognition errors was not evaluated.

## Languages

{languages}

## Licence

MIT (see `LICENSE`). The training data have their own licences, listed
above.

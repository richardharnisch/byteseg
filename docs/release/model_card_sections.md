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

TODO(lead, final results): the test macro F1 of this seed and its
difference to SaT `sat-3l-sm` (fp32), with 95% CIs, on clean and
corrupted text (`results/final/compare/p2-hash-t3l-s<k>__vs__sat-3l-sm_fp32.json`);
the best common tool; the speed on 1 and 4 threads against the optimized
SaT (`results/speed2/timing_d31/`).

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
on a CPU. It suits pipelines that would otherwise use a fast rule-based
segmenter.

It is less accurate than SaT, and the gap is largest on text without
punctuation (see Accuracy). Where SaT's quality is needed, use SaT.

Accuracy varies by language and register. Check the per-language results
in the paper's appendix for the languages you need.

Most of the model's size is its 67 MB hashed n-gram table, which it
reads by lookup. The model is fast because it does little computation
per byte, not because it is small.

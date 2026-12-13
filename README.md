# byteseg

Fast multilingual sentence segmentation on CPUs with byte-level models distilled from SaT. `byteseg` splits text into sentences in 81 languages, with or without punctuation. The released model, `byteseg-pair`, pairs two byte-level convolutional models with a router that sends each input to one of them.

## Motivation

Fast rule-based and statistical segmenters rely on punctuation, and every tool faster than `byteseg` scores at most 3.41 F1 on text without punctuation and casing. SaT (Segment any Text) handles 85 languages with or without punctuation, but reads only 667 characters per second on one CPU thread with its library defaults and 6,860 in an optimized 8-bit ONNX pipeline.

## Method

SaT's `sat-3l-sm` is distilled into dilated convolutional networks that read UTF-8 bytes; most of each model's capacity is a table of hashed byte n-gram embeddings (67.1 of its 67.9 MB), read by lookup at 0.8% extra computation. The teacher's boundary probabilities on clean web text are transferred to corrupted views of the same text (lowercased, punctuation removed, or both), so one model learns both kinds of text. Because one compact model loses clean-text accuracy when it also learns unpunctuated text, there are two: a general model trained on all views and a clean-text model trained on clean text only; a rule sends an input to the clean-text model if uppercase letters make up at least 0.1% of its cased letters or sentence-final punctuation at least 1.3% of its non-whitespace characters, and to the general model otherwise.

## Results

On SaT's 81-language test benchmark (Universal Dependencies, OPUS-100, and Ersatz; macro F1, mean over three training seeds unless stated):

- **Accuracy:** `byteseg-pair` scores 85.15 on clean text and 45.08 without punctuation and casing (released seed: 85.22 and 45.25), compared with 91.47 and 65.33 for `sat-3l-sm`.
- **Speed:** 111,263 characters per second on one thread of an Intel Core i7-1195G7 — 15.4 times as fast as 8-bit `sat-3l-sm` in an optimized ONNX pipeline and 159 times as fast as `sat-3l-sm` with the library defaults.
- **Comparison with `sat-1l-sm`:** More accurate than SaT's smallest model, 8-bit `sat-1l-sm`, in every seed (+2.82 to +2.94 F1 on clean text and +2.72 to +3.24 without punctuation), at 5.3 times its speed.
- **Comparison with other systems:** More accurate on clean text than each of the 14 rule-based and statistical tools measured, in every seed. Across all 18 systems measured (14 tools and 4 SaT configurations), none that is faster is more accurate, on clean text or without punctuation, in any seed.
- **Short unpunctuated inputs:** On pairs of sentences without punctuation, the general model alone at its own threshold (0.2 in the release) is more accurate than the pair.

## Using the model

Install inside a clone of this repository (Python 3.11 or newer):

```bash
pip install .
```

Download the released model (version 1.0.0, tag `v1.0.0`) from the Releases page of this repository, for example with the GitHub CLI inside the clone:

```bash
gh release download v1.0.0 --pattern '*.tar.gz'
tar -xzf byteseg-pair-v1.0.0.tar.gz
```

Use it from Python:

```python
import byteseg

seg = byteseg.load("byteseg-pair-v1.0.0")
seg.split("This is one sentence. This is another one.")
seg.split_offsets("This is one sentence. This is another one.")   # (start, end) character spans
```

For short unpunctuated inputs, load the general model alone:

```python
seg = byteseg.load("byteseg-pair-v1.0.0/general", threshold=0.2)
```

Or from the command line (reads stdin, one document per blank-line-separated block; writes one sentence per line):

```bash
byteseg split --model byteseg-pair-v1.0.0 < input.txt
```

## Reproducing the results

Each script's `--help` documents its options. To evaluate the released model after downloading and extracting it:

```bash
bash scripts/0_setup/make_envs.sh        # Python environments (needs uv)
bash scripts/0_setup/fetch_assets.sh     # SaT models and the baseline tools' models
bash scripts/1_data/run.sh --steps ab    # SaT's test and development sets, checked against data/sateval/SHA256SUMS
bash scripts/5_evaluate/run.sh byteseg-pair-v1.0.0 --split test   # evaluates the released model and compares it with the committed results
```

To train the models from scratch (requires a CUDA GPU for labelling and training):

```bash
bash scripts/1_data/run.sh      # evaluation sets, decontamination indices, web-text sample
bash scripts/2_labels/run.sh    # SaT teacher labels
bash scripts/3_train/run.sh     # the general and clean-text models, seeds 0 1 2
bash scripts/4_export/run.sh    # ONNX export, thresholds and router chosen on development data
```

## License

MIT (see the `LICENSE` file). The training data have their own licences: FineWeb and FineWeb-2 are ODC-By 1.0, and the Universal Dependencies treebanks have per-treebank licences, some of which do not allow commercial use. No training text is included in the repository or the release.

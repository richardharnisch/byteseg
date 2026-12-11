# microsplit byte student segmenter `p5-cleanonly48k-s1`

Sentence segmentation model of the `microsplit` inference package
(0.1.0): a BYTE-LEVEL student of the ByteFC
family (variant `hash`), distilled from SaT (Segment any
Text), running entirely on ONNX Runtime. It reads raw UTF-8 bytes: there
is NO tokenizer and no tokenizer.json is shipped or needed. See the
repository README ("Install and use" > "Byte-level models") for usage;
the Python and CLI API are the same as the subword model's.

## Model facts

| field | value |
|---|---|
| architecture | ByteFC byte-level dilated-conv residual stack (`bytefc`) |
| variant | `hash` |
| dim / width / dilations | 16 / 96 / [1, 2, 4, 8, 16, 32, 64] |
| hashed byte n-grams (orders / buckets / dim) | [3, 4, 6, 8] / 1048576 / 16 |
| receptive field (bytes) | 269 |
| inference window / batch | 65536 bytes / 8 windows |
| precision | fp32 (ONNX, CPUExecutionProvider) |
| threshold | 0.3 (selected on development data (threshold_selection)) |
| threshold selection record | D45: argmax over the grid of the clean macro on the dev cells of all benchmark languages (clean-text model); ties -> higher threshold |
| selection sweep / selected dev macro F1 (mean of clean and corrupted) | `p5-cleanonly48k-s1-best.json` / 85.02 |
| tokenizer | none (byte-level: raw UTF-8) |
| source export | `/home/richard/sat-cascade/results/punct/final_models/final-cleanonly48k-s1/clean-thr` |
| packaged at | 2026-12-11T21:12:36Z (package_model.py 0.1.0) |

## Training data

TODO(lead): dataset(s), size, teacher (SaT variant), decontamination.

## Languages

TODO(lead): languages covered by the training and evaluation data.

## Accuracy

TODO(lead): benchmark accuracy (and speed) vs the teacher and the
subword student.

## Licence

TODO(lead): licence of this model and of the training data.

## Intended use / limitations

TODO(lead): fill in from the final model card (trained weights, measured
accuracy/speed); this packaging template ships no accuracy claim.

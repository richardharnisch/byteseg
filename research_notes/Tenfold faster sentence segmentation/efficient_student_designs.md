# Efficient student designs for SaT-quality sentence segmentation at ≥10× speed

Research notes, 2026-11-26. Scope: model architectures, distillation methods and inference
techniques that could make a SaT-quality multilingual sentence segmenter at least 10x faster
on CPU and on GPU. Baseline: `sat-3l` / `sat-3l-sm` in wtpsplit (3-layer XLM-R encoder, hidden
768, FFN 3072, 250k-subword vocabulary, 512-token blocks with stride 64, i.e. each token
processed ~8x).

Evidence conventions:
- Every external numeric claim has an inline source URL. Where the source gives the number in a
  figure/section, the section/table is named.
- Items marked **[ESTIMATE]** are my own back-of-envelope calculations, not measurements.
  Formulas and assumptions are given so they can be checked.
- Local pilot evidence (avoided duplicating numbers here) is in
  `sat-cascade/results/pilot/PILOT.md`: a 54k-param dilated byte CNN (`pilot-aug`, receptive
  field 255) reaches 96.3 macro non-paragraph F1 vs SaT-3l-sm 97.8 on clean UD text, collapses
  to 18.7 vs 65.9 under nopunct_all_lower; a hashed lexical logistic regression stays strong
  on Korean (sentence-final "-다") and Hindi (post-verbal clitics) without punctuation.

---

## 1. Distillation for sequence labelling / token classification: measured speed-ups and accuracy retention

### Takeaway
Multilingual sequence-labelling distillation has measured 17-51x speed-ups with ~95-99%
accuracy retention (XtremeDistil, Tsai et al. 2019). The ingredients that mattered, in order of
evidence strength: (1) soft targets on large unlabelled in-domain transfer data, (2) two-stage
distillation (general pretraining-stage distillation, then task-stage), (3) intermediate-layer /
self-attention losses, (4) reusing teacher embeddings, (5) sequence-level (k-best Viterbi)
targets for CRF students, (6) temperature ~3 for very confident teachers. Shrinking the
embedding table compresses parameters but not latency; shrinking the compute layers (BiLSTM
hidden size, FFN) is what buys latency.

### Cited findings
- XtremeDistil (Mukherjee & Awadallah, ACL 2020) distils mBERT (179M) into a BiLSTM student
  for NER over 41 languages: "massive compression of teacher models like mBERT by upto 35x in
  terms of parameters and 51x in terms of latency for batch inference while retaining 95% of
  its F1-score for NER over 41 languages" ([ACL 2020 paper abstract](https://aclanthology.org/2020.acl-main.202.pdf)).
  The 51x is **GPU batch inference** (P100, batch size 32, 1000 queries of sequence length 32);
  "compared to batch inference, the speedups are less for online inference (batch size = 1) at
  17x on Intel(R) Xeon(R) CPU (E5-2690 v4 @2.60GHz)" (same paper, Section 6 "Inference speedup",
  [PDF](https://aclanthology.org/2020.acl-main.202.pdf)).
  The best configuration at that point on their F1-vs-speed frontier was embedding dim E=50,
  BiLSTM hidden H=200 ("Data point (50, 200) in both figures correspond to 35x compression and
  51x speedup", Section 6.2, same PDF).
- XtremeDistil ingredient findings: "Reduction in the word embedding dimension leads to
  massive model compression, however, it does not have a similar effect on the latency. The
  BiLSTM hidden states, on the other hand, constitute the real latency bottleneck" (Section 6.2,
  same PDF). Stage-wise optimization "leveraging teacher internal representations... outperforms
  strategies employed in prior works" (abstract).
- The monolingual follow-up (Mukherjee et al., "Distilling BERT into Simple Neural Networks with
  Unlabeled Transfer Data") restates the multilingual XtremeDistil numbers ("35x in terms of
  parameter compression and 51x in terms of latency speedup for batch inference while retaining
  95% of its F1-score for NER over 41 languages") and shows simple RNN students match the
  teacher "given the transfer set", with gains "further improved with soft distillation and
  leveraging teacher intermediate representations"; compression up to 26x while matching or
  marginally exceeding teacher performance in low-resource settings
  ([arXiv:1910.01769 abstract](https://arxiv.org/pdf/1910.01769)).
- Tsai et al. 2019, "Small and Practical BERT Models for Sequence Labeling" (EMNLP 2019) distil
  mBERT into "MiniBERT" (3 layers, hidden 256, FFN 1024, 4 heads, 120k wordpiece vocab;
  2M hidden + ~30.7M embedding params, "6x smaller and 27x faster" than the BERT baseline) for
  multilingual POS + morphology over 70 UD treebanks / 48 languages: POS F1 93.7 vs mBERT 94.5,
  morphology 88.6 vs 91.0 ([ACL Anthology D19-1374](https://aclanthology.org/D19-1374/) and
  [arXiv:1909.00100](https://arxiv.org/abs/1909.00100), Table 4).
- CPU/GPU speedup detail for MiniBERT (Table 3, arXiv version): relative CPU speedup over the
  mBERT baseline 27.7x at 32 words and 14.0x at 128 words (Intel Xeon E5-1650 v3); GPU only
  4.3x / 2.6x (Titan V). The LSTM baseline (Meta-LSTM) got only 6.8x / 2.3x on CPU and
  0.8x / 0.2x on GPU — the sequential char-LSTM is a bottleneck on both
  ([arXiv:1909.00100](https://arxiv.org/abs/1909.00100), Table 3).
  Note: a Google Research page for the same paper states "34x smaller and 15x faster"
  ([research.google](https://research.google/pubs/small-and-practical-bert-models-for-sequence-labeling/)),
  which conflicts with the paper's 6x/27x; the paper is the authoritative source.
- Distillation ablation in Tsai et al.: training the same MiniBERT from scratch on the labelled
  data only gives POS 90.2 / morph 85.5 vs 93.7 / 88.6 with distillation, i.e. distillation is
  worth +3.5 / +3.1 F1 (Table 7, [arXiv:1909.00100](https://arxiv.org/abs/1909.00100)).
  Their recipe: soft targets (cross-entropy on wordpiece logits) over unlabelled Wikipedia
  sentences, temperature T=3 ("BERT is very confident on its predictions, and using a large
  temperature T=3 to soften the distribution consistently yields the best result"), then
  finetune on the labelled task data (Section "Distillation", same paper).
- Tang et al. 2019, "Distilling Task-Specific Knowledge from BERT into Simple Networks": a
  single-layer BiLSTM (0.96M params) distilled from BERT matches ELMo on NLI/paraphrase/sentiment
  with "~100 times fewer parameters and 15 times less inference time" vs ELMo; vs BERT-LARGE:
  349x fewer parameters and 434x faster (V100, batch 512, SST-2 67,350 sentences; Table 2)
  ([arXiv:1903.12136](https://arxiv.org/abs/1903.12136)).
- Multi-grained KD for NER (NAACL 2021): BiLSTM+CRF student from a BERT+CRF teacher; "our
  student model achieves over 40x reduction and speedup, while achieving comparable
  performance"; freezing/copying the teacher's embedding into the student helps most; sequence-level
  (k-best Viterbi) distillation "outperforms token-level distillation, especially in the absence
  of data augmentation"; data augmentation lifts the Weibo low-resource case F1 57.14 -> 71.62
  ([NAACL 2021](https://doi.org/10.18653/v1/2021.naacl-main.454), Tables 1 and 4 and Section
  "Analysis").
- Low-resource distillation study (SustainLP 2020): with ~10x compression and ~10x speedup,
  CBoW-FFN and BiLSTM students retain nearly all teacher accuracy on topic/sentiment tasks
  (AGNews 87.3 -> 86.3/86.4, IMDB 88.3 -> 87.6/85.6) and most on harder tasks (SST-2
  83.5 -> 79.1/80.7), with CoLA (small grammaticality data) degrading most
  ([ACL Anthology 2020.sustainlp-1.5](https://aclanthology.org/2020.sustainlp-1.5.pdf), Table 1;
  poor legibility of the fetched table for CoLA).
- TinyBERT (Hu et al.): 4-layer student "achieves more than 96.8% the performance of its
  teacher BERT-base on GLUE benchmark, while being 7.5x smaller and 9.4x faster on inference";
  6-layer TinyBERT performs on par with BERT-base. Two-stage learning: Transformer-layer
  distillation at both the pretraining and task-specific stages
  ([arXiv:1909.10351 abstract](https://arxiv.org/abs/1909.10351)).
- DistilBERT (Sanh et al. 2019): 40% smaller, 60% faster, "retaining 97% of its language
  understanding capabilities"; triple loss = MLM + distillation + cosine
  ([arXiv:1910.01108 abstract](https://arxiv.org/abs/1910.01108)).
- MobileBERT (Sun et al., ACL 2020): "4.3x smaller and 5.5x faster than BERT-base", GLUE 77.7
  (0.6 lower than BERT-base), "62 ms latency on a Pixel 4 phone"; uses bottleneck layers + a
  specially trained inverted-bottleneck BERT-LARGE teacher
  ([ACL Anthology 2020.acl-main.195](https://aclanthology.org/2020.acl-main.195/)).
- MiniLM (Wang et al. 2020) is the task-agnostic recipe behind the multilingual mMiniLM
  checkpoint: deep self-attention distillation (attention-value relations) instead of
  hidden-state mimicry ([arXiv:2002.10957, cited on the HF model card](https://arxiv.org/abs/2002.10957)).
- Modern clinical NER example (2025): distilled BERT-size NER models are "up to 101x cheaper
  and 12x faster than state-of-the-art LLMs (GPT-4o, o1-mini, Gemini Flash) while achieving
  similar performance" ([arXiv:2501.00031 abstract](https://arxiv.org/abs/2501.00031)) —
  evidence that task-specific encoder distillation is the standard cost-reduction route, not
  LLM prompting.

### Inferences
- For sentence segmentation the natural distillation recipe combines: Tsai-style soft targets
  on large unlabelled multilingual web text (the teacher, SaT-3l-sm, runs once over it to emit
  per-token boundary probabilities), TinyBERT/MiniLM-style two-stage or layer-wise losses,
  XtremeDistil-style multi-stage optimization if the student is a BiLSTM/GRU rather than a
  small transformer, and MultiGrained-style sequence-level targets if the student has a CRF or
  constrained decoder head (wtpsplit already ships a Viterbi mode for length-constrained
  splitting, so k-best targets are natural).
- The teacher here is unusual: SaT-3l-sm is itself the "small" model and already 3 layers. The
  literature's 17-51x speed-ups are against 12-layer teachers; against a 3-layer teacher at
  stride 64 (8x window redundancy), most of the achievable speed-up is in the window geometry
  and student size jointly (Section 7), not in distillation alone.
- Robustness transfer is the open scientific problem, not accuracy-on-clean-text: SaT's
  robustness to missing punctuation/casing comes from corruption pretraining plus an auxiliary
  punctuation loss ([SaT paper, Section 3 "To enhance robustness"](https://arxiv.org/html/2406.16678)).
  No distillation paper I found measures accuracy retention under input corruption. The pilot
  shows a from-scratch small model trained on corrupted data stays 47.2 F1 points behind SaT-3l-sm
  on nopunct_all_lower (PILOT.md, Verdict). Distilling on corrupted text variants (clean,
  nopunct_all_lower, etc., as in the pilot's training corpus mix) is an untested but plausible
  route to transfer robustness; it should be treated as a hypothesis.

### Gaps
- No published multilingual sequence-labelling distillation measures accuracy under corrupted
  input (no punctuation/casing). Closest evidence is SaT's own corruption pretraining plus the
  pilot's gap measurement. A distillation-robustness experiment would be novel.
- XtremeDistil's follow-up checkpoint family ("XtremeDistilTransformers",
  `microsoft/xtremedistil-l6-h384`) could not be fetched this session (HF API returned 401),
  so its layer/hidden/vocab details and any measured latency are unverified.
- The SustainLP 2020 table's CoLA column was illegible in the fetched PDF text; CoLA (small
  training set, syntactic task) is the known worst case for tiny students, but I could not read
  its exact number.

---

## 2. Small multilingual encoders usable as students or initialisations

### Takeaway
Useful MIT-licensed multilingual initialisations exist at two compute tiers: mMiniLM-L12xH384
(12 layers, hidden 384, 21M transformer params + 96M embedding params, XLM-R tokenizer) and
mDeBERTa-v3-base (12 layers, hidden 768, 86M backbone + ~190M embedding params, CC100-trained,
stronger than XLM-R-base on XNLI: 79.8 vs 76.2). A smaller tier than these does not exist as a
widely used multilingual fixed vocabulary checkpoint; it must be distilled. Within the SaT
family itself, the released 1-layer checkpoints lose ~5-6 macro F1 vs the 3-layer ones, so
"SAT with fewer layers" alone is not SaT-quality.

### Cited findings
- `segment-any-text/sat-3l`: MIT license, `SubwordXLMForTokenClassification`, token-classification
  pipeline; the repo ships LoRA modules for UD / OPUS100 / Ersatz / TED styles in 81 languages,
  plus legal (6 languages), code-switching (4 language pairs) and tweets (3 languages)
  ([wtpsplit README, Adaptation section](https://github.com/segment-any-text/wtpsplit);
  [HF model API page](https://huggingface.co/api/models/segment-any-text/sat-3l));
  wtpsplit itself is MIT ([wtpsplit README](https://github.com/segment-any-text/wtpsplit)).
- Layer-count scaling inside the SaT family (macro-average F1 across datasets/languages,
  wtpsplit README "Available Models" table):
  sat-1l English 88.5 / Multilingual 84.3; sat-1l-sm 88.2 / 87.9; sat-3l 93.7 / 89.2;
  sat-3l-sm 96.5 / 93.5; sat-12l-sm 97.4 / 96.0
  ([wtpsplit README](https://github.com/segment-any-text/wtpsplit)). The 1-layer tiers are the
  published speed tier and lose 5-6 points multilingually vs sm-3l.
- `microsoft/Multilingual-MiniLM-L12-H384` (mMiniLM-L12xH384): "12-layer, 384-hidden, 12-heads,
  21M Transformer parameters, 96M embedding parameters", uses the XLM-R tokenizer, MIT license.
  XNLI cross-lingual transfer: average 71.1 vs XLM-R-base 74.5 (15 languages, XLM-R is +3.4);
  MLQA average F1 63.2 vs XLM-R-base (their fine-tune) 64.9
  ([HF model card](https://huggingface.co/microsoft/multilingual-MiniLM-L12-H384)).
- `microsoft/mdeberta-v3-base`: "12 layers and a hidden size of 768. It has 86M backbone
  parameters with a vocabulary containing 250K tokens which introduces 190M parameters in the
  Embedding layer. This model was trained using the 2.5T CC100 data as XLM-R." MIT license.
  XNLI zero-shot cross-lingual avg 79.8 vs XLM-R-base 76.2 (mDeBERTa better everywhere listed)
  ([HF model card](https://huggingface.co/microsoft/mdeberta-v3-base)).
  The 190M-embedding figure is the same structural fact as SaT-3l's parameter domination
  (SaT-3l = XLM-R truncated to 3 layers, task given ~184M parameters mostly embeddings per the
  shared project context; mDeBERTa's card confirms 250k x 768 ≈ 190M embedding params).
- `intfloat/multilingual-e5-small`: MIT-licensed (license tag mit), BERT architecture with
  sentence-similarity pipeline, ONNX and OpenVINO exports listed among library tags,
  XLM-R-family papers linked (arXiv 2402.05672)
  ([HF model API page](https://huggingface.co/api/models/intfloat/multilingual-e5-small)).
  Parameter count not verified: the full model card exceeded the fetch limit this session;
  commonly reported as a 12-layer, 384-hidden model with a 250k-token vocabulary (~118M params)
  — treat the size as unverified. It is trained contrastively (retrieval), so as a student
  initialisation it provides multilingual subword representations but not a token-classification
  prior.
- Tokenizer-free checkpoints for this exact task exist: WtP (`benjamin/wtp-canine-s-12l`,
  `wtp-canine-s-3l`, CANINE-S based) are the predecessor state of the art and remain in
  wtpsplit for reproducibility ([wtpsplit README](https://github.com/segment-any-text/wtpsplit),
  "For comparison... WtP (3l)" table row links to `benjamin/wtp-canine-s-3l`).
- SaT all models trained/released 1-12 layers without language codes; SaT+SM is finetuned on a
  diverse multilingual mixture and is the drop-in general-purpose variant
  ([SaT paper, Section 3](https://arxiv.org/html/2406.16678)).

### Inferences
- Two practical distillation patterns for SaT-quality students, both permissive (MIT):
  (a) keep the XLM-R tokenizer + 250k vocab, distil into a 6-12 layer H384 body (init from
  mMiniLM-L12-H384, or from mDeBERTa if staying at H768); (b) reuse SaT-3l's own first 1-3
  layers as the student body and re-distil the head, which preserves alignment of teacher
  hidden layers (TinyBERT-style layer-wise losses need aligned depth).
- The student's embedding table (250k x 384 ≈ 96M params, mMiniLM card) or (250k x 768 ≈ 190M)
  dominates model size but not FLOPs; it is a memory/cache problem, addressable with int8/int4
  weight-only quantization of the Gather (Section 6).
- multilingual-e5-small-style checkpoints give a third, retrieval-style body, but there is no
  evidence for their token-classification strength, so they are a weak default vs mMiniLM.

### Gaps
- Parameter/layer/hidden metadata for `multilingual-e5-small` and `microsoft/xtremedistil-l6-h384`
  unverified this session (card too large; HF API 401 respectively). Verify before relying on
  them for initialization choices.
- "Glot500 small variants": none found in this session's searches; Glot500 as I know it is
  base-sized and under a research license, but I could not verify, so treat small multilingual
  Glot500 checkpoints as not-available-unverified.
- Measured CPU latencies for small multilingual encoders (mMiniLM, e5-small, mDeBERTa) are not
  published on the model cards; MTEB metadata carries accuracy, not CPU latency. Any CPU
  selection between candidates must be measured locally (the PLAN.md idle-machine protocol).

---

## 3. Tokenizer-free / byte-level designs and their efficiency

### Takeaway
Byte/char-level designs remove the tokenizer and its 250k-row embedding table, but raw
byte/char processing multiplies sequence length 4-10x; measured costs relative to an
equal-quality subword encoder are ~1.4x (CANINE at 4x downsampling), ~10x (char-BERT without
downsampling, training-time), and ~20x (ByT5 autoregressive tag generation at NER; 2.6x peak
memory at long inputs). Patch-based byte models (BLT, MEGABYTE family) recover the loss by
running a heavy transformer on ~1 position per 4-8 bytes, and BLT matches Llama 3 with up to
50% fewer inference FLOPs at 8B scale — but all published throughput numbers are GPU/decoder
scales, not CPU sequence labelling. For the segmentation task specifically, the strongest
evidence is that the predecessor state of the art in this very project family (WtP, CANINE-based)
was displaced by subword SaT for a ~3x and ~5x speed gain at higher quality.

### Cited findings
- CANINE (Clark et al., TACL 2022): character input, strided-conv downsampling rate r=4 chosen
  because it resulted in "high quality with a speed comparable to BERT" (Section "Downsampling",
  [arXiv:2103.06874 HTML v4](https://arxiv.org/html/2103.06874v4)). 2048-char input -> 512
  downsampled positions in its transformer stack. Pre-training throughput table: mBERT 9000
  examples/sec vs 925 for a no-downsampling char-BERT ("not only is the model 10X slower than
  subword-based BERT, but the quality also suffers greatly") and 6400 for CANINE-S; the paper
  also states a "28% increase in training time over mBERT" (Table 2 and text; the table ratio
  9000/6400 = 1.41x vs the stated 28% — these two numbers from the same paper do not fully
  agree; report both).
- CANINE accuracy: outperforms a comparable mBERT by +2.8 F1 SelectP on TyDi QA with ~30%
  fewer parameters (127M vs 179M) ([arXiv:2103.06874 abstract](https://arxiv.org/abs/2103.06874);
  Table 2: CANINE-S SelectP 66.0 vs mBERT(ours) 63.2, MinSpan 52.5 vs 51.3).
- CANINE counter-evidence under modern fine-tuning: Sun et al. (EACL Findings 2023), finetuning
  CANINE-S vs mBERT on XTREME tasks: average F1 NER 86.1 vs mBERT 88.4; XNLI 70.5 vs 74.7;
  TyDiQA-GoldP 74.1 vs 78.1; and "CANINE performs poorly compared to mBERT in all three tasks,
  and the performance gap increases as fewer finetuning data are available" (hypothesis:
  character models must learn composition and need more data). Latency: XNLI 21.04 ms vs 15.24;
  NER 20.96 ms vs 15.30; TyDi QA 26.89 ms vs 16.10 (V100, single-example latency); peak memory
  at TyDi QA 1006MB vs 748MB ([Findings of EACL 2023](https://aclanthology.org/2023.findings-eacl.128.pdf),
  Tables 1 and 3).
- ByT5 (Xue et al., TACL 2022): standard transformer on UTF-8 bytes, 300M small model with only
  1.1M vocab-related parameters (0.3%); competitive quality and "significantly more robust to
  noise" ([arXiv:2105.13626 abstract](https://arxiv.org/abs/2105.13626)). Measured multilingual
  costs: NER latency 333.72 ms vs mBERT 15.30 ms (~22x) because tags are generated
  autoregressively at byte level; TyDi QA latency 286.76 ms and peak memory 1948MB vs mBERT
  748MB ([Sun et al., Table 3](https://aclanthology.org/2023.findings-eacl.128.pdf)).
- Byte Latent Transformer (Pagnoni et al., ACL 2025): encodes bytes into dynamically sized
  patches segmented by next-byte entropy (patch size ~4-8 bytes; small byte-LM runs as a
  lightweight preprocessing step); "BLT matches training FLOP-controlled performance of Llama 3
  while using up to 50% fewer FLOPs at inference" at up to 8B params / 4T training bytes; the
  paper's FLOP accounting explicitly treats input embedding as a 0-FLOP lookup
  ([ACL 2025 PDF, abstract + Appendix H](https://aclanthology.org/2025.acl-long.453.pdf)).
  All latencies in that paper are GPU-scale autoregressive decoding; no encoder/CPU numbers.
- WtP vs SaT measured on this task (GTX 2080 Ti, 1000 sentences, Ersatz):
  3-layer SaT ≈ 0.5 s/1000 sentences and is "3 times faster than WtP, while also outperforming
  WtP models in all sizes"; 3-layer SaT+SM is "≈5x faster" than WtP with higher scores
  ([SaT paper, Section 3](https://arxiv.org/html/2406.16678)). WtP models are CANINE-based
  ([wtpsplit README](https://github.com/segment-any-text/wtpsplit)); so subword XLM-R-style
  SaT beat the tokenizer-free predecessor by ~3-5x wall-clock at the same quality tier — the
  single most relevant measured datapoint for byte-vs-subword on segmentation.
- nnsplit (the author's earlier Rust char-BiLSTM sentence splitter) is superseded:
  `github.com/bminixhofer/nnsplit` redirects to `segment-any-text/wtpsplit`
  ([redirect observed this session](https://github.com/bminixhofer/nnsplit)). Its published
  speed numbers could not be recovered. A maintained Rust port of the current models exists:
  `wtsplit-rs` ([wtpsplit README, Community Ports](https://github.com/segment-any-text/wtpsplit)).
- MEGABYTE / Charformer / hourglass patching: referenced within BLT as the patch-based
  predecessors ("Following Yu et al. (2023); Nawrot et al. (2023); Slagle (2024)...");
  [BLT PDF](https://aclanthology.org/2025.acl-long.453.pdf). Not individually measured this
  session.

### Inferences
- For a CPU student, the byte-design menu items that survive the evidence are:
  (i) dilated CNN over raw bytes (the pilot's ByteFC; trivially cheap, ONNX-friendly, but the
  pilot shows the accuracy ceiling under corruption); (ii) CANINE-style 4x downsampled
  transformer (the only byte design that has been SoTA on this task, as WtP); (iii) BLT-style
  entropy patching is attractive in principle (sentence boundaries are exactly next-byte
  entropy spikes) but has no encoder/sequence-labelling evidence and adds a second model to
  the inference graph — an engineering risk, not a quick win.
- The main byte-vs-subword cost asymmetry is positions per character. At equal transformer
  depth and width, a 4x-downsampled byte model sees ~the same number of positions as a subword
  model at 3.5-4 bytes/token, so compute can match; the byte advantage is no tokenizer + free
  robustness to any script/mixing (CANINE/C ByT5 robustness claims above), with the cost
  shifted to needing more pretraining data for composition (Sun et al. hypothesis).
- Expected relevance to GPU: the WtP->SaT measured 3-5x gain suggests byte design alone will
  not yield a 10x student on GPU; joint changes (patching + fewer layers + stride) are needed.

### Gaps
- No published CPU (ONNX Runtime) latency for CANINE, ByT5, BLT, MEGABYTE or Charformer on
  sequence labelling. The V100 latencies above are the benchmark quality closest to deployment
  numbers that exists.
- nnsplit's historical MB/s figure: unrecoverable this session (repo redirect). If a
  pre-wtpsplit char-BiLSTM reference number is needed, the archived PyPI page
  (`pypi.org/project/nnsplit`) is the remaining lead.
- MEGABYTE/Charformer/hourglass efficiency claims not verified; treat their headline speed-ups
  as unassessed rather than small.

---

## 4. Cheap lexical capacity: hash embeddings, fastText subwords, n-gram tables

### Takeaway
Lexical capacity is parameters, not compute: hashed n-gram/subword embedding tables add near-
zero FLOPs (they are lookups) and are the mechanism by which small models memorise closed-class
language-specific cues. The verified accuracy purchase at near-zero compute: CANINE's character
n-gram lookup added +2.1 F1 TyDi QA SelectP over CANINE-C (68.1 vs 65.7) with +40M parameters;
the pilot's hashed lexical logistic regression reaches 92-99 F1 without punctuation exactly on
the languages with closed-class end markers. The right mental model for the student: big hashed
tables + tiny mixer, mirroring XtremeDistil's finding that embedding width compresses size and
hidden layers compress latency.

### Cited findings
- CANINE + vocab-free character n-grams: "CANINE-C + n-grams ... 68.1 (+4.9) [vs mBERT SelectP]
  ... 57.0 (+5.7) [MinSpan]" with 167M params vs 127M without n-grams (Table 2,
  [arXiv:2103.06874 HTML v4](https://arxiv.org/html/2103.06874v4)) — i.e. a +40M-parameter
  n-gram lookup bought +2.1 SelectP over the same model without it, and +4.9 over the mBERT
  baseline.
- fastText subword n-gram embeddings (Bojanowski et al. 2016): words as bags of character
  n-grams with a shared embedding table, designed to share subword parameters across words
  and scripts ([arXiv:1607.04606](https://arxiv.org/abs/1607.04606)). No throughput statistic
  was fetched this session.
- Pilot local evidence (PILOT.md): one-feature lexical lookups beat the byte CNN on 10 of 11
  corrupted sets; Korean "-다" covers 95.5% of sentence ends and 60.6% of Hindi ends fall after
  five auxiliary/copula words; the hashed logistic regression reaches 92-99 on Hindi/Korean vs
  SaT-3l-sm 65.9 macro under nopunct_all_lower — lexical memory, not architecture, carries
  corrupted-text accuracy (PILOT.md, sections "Verdict", "Results" and PLAN.md item C4).
- Hash/multi-hash embedding references to follow up (NOT verified this session; my single
  arXiv-ID guess fetched was a physics paper — included only as leads): Svenstrup et al. 2017,
  "Hash Embeddings for Efficient Word Representations" (NIPS 2017 workshop; find via Google
  Scholar), and spaCy's `MultiHashEmbed` multi-table hash embedding architecture
  (`spacy.io` docs / GitHub; used to keep embedding tables small with multiple hashed feature
  views).

### Inferences
- The corrupted-text regime (PLAN.md C2/C4) will not be fixed by compute; it needs parameterised
  lexical memory. Any student which is byte-CNN-only will inherit the pilot's collapse; any
  student distilled from SaT on clean text only will not inherit SaT's corruption robustness
  (which comes from corrupted pretraining; see Section 1).
- A concrete design: hash byte/char n-grams (1-5, both directions) into 2^20-2^22 pocketed
  rows x 16-32 dims (fastText/CANINE-ngram style); concatenate with the byte CNN or small GRU;
  the table costs ~100-400MB fp32 and zero FLOPs (int8/int4-Gather addresses the memory).
- For languages without lexical end markers (Turkish in the pilot), no amount of hash tables
  helps — the pilot shows the lookup does not generalise; only pretrained context (SaT)
  currently does. Expect per-language retained-gap heterogeneity, which is itself a paper
  result (RQ framework).

### Gaps
- Hash-embedding accuracy-vs-table-size curves (Svenstrup et al.) and spaCy MultiHashEmbed
  production numbers unverified this session; the two named leads must be pulled before
  citing any number from them.
- No literature number found for "how much F1 hashed subword features buy over learned word
  embeddings at fixed tiny scale in multilingual token classification" beyond CANINE's n-gram
  ablation above.

---

## 5. Sequence mixers for long text without 512-token window redundancy

### Takeaway
On CPU the empirically strong mixers are the fully-parallel ones: small transformers (Tsai
27x CPU speedup) and convs (batched trivially). BiLSTM/GRU are FLOP-cheap but parallelise
poorly: the multilingual SoTA LSTM was actually slower than mBERT on GPU (0.2-0.8x) and only
2.3-6.8x faster on CPU (Table 3, Tsai). Mamba-class SSMs promise 5x inference throughput over
Transformers (GPU, causal decoding) and linear-time context, but are causal and their CPU/ONNX
story is unverified. Overlap-free or downsampled context is legitimate for segmentation: SaT's
own "limited lookahead" (48 tokens) costs nothing and slightly improves scores.

### Cited findings
- SaT limited lookahead: SaT introduces "a novel limited lookahead mechanism" and trains/
  scores models with lookahead 48; proportion-of-perfectly-segmented-sequences with SaT+SM-3l
  look=48 vs look=inf on UD: 93.1 vs 91.4; Ersatz 85.8 vs 85.9; TED 28.4 vs 29.4 —
  far-future context is not needed and constraining it can help training stability
  ([SaT paper, Section 3 "limited lookahead" and Table 9](https://arxiv.org/html/2406.16678)).
- BiLSTM/GRU on CPU and GPU (Tsai et al. Table 3, [arXiv:1909.00100](https://arxiv.org/abs/1909.00100)):
  Meta-LSTM vs the mBERT baseline: CPU 6.8x (32 words) / 2.3x (128 words); GPU 0.8x / 0.2x.
  "The inference-speed bottleneck for Meta-LSTM is the sequential character-LSTM-unrolling."
  MiniBERT: CPU 27.7x / 14.0x, GPU 4.3x / 2.6x.
- XtremeDistil BiLSTM student (E=50,H=200): 51x batch GPU speedup, 17x batch-1 CPU speedup over
  mBERT ([ACL 2020 PDF, Section 6](https://aclanthology.org/2020.acl-main.202.pdf)).
- Single-layer BiLSTM with batching: 434x faster than BERT-LARGE at batch 512 on V100
  ([Tang et al., Table 2](https://arxiv.org/abs/1903.12136)) — batching hides the recurrence
  cost; at batch 1 the advantage shrinks (Tsai numbers apply).
- Mamba (selective SSM): "Mamba enjoys fast inference (5x higher throughput than Transformers)
  and linear scaling in sequence length"; Mamba-3B matches Transformers of twice its size
  ([arXiv:2312.00752 abstract](https://arxiv.org/abs/2312.00752)). Causal model; evidence is
  LM-style GPU generation.
- Dilated CNN segmenter at pilot scale: dilated ByteFC, RF 255, 54k params → 96.3 clean macro
  nonpara F1; on-wall end-to-end 22 s vs SaT-3l 2517-2945 s for the identical kept test text
  (loaded machine, 4-thread cap caveat; PILOT.md "Wall time") — >100x wall headroom before
  any distillation.
- Sliding-window / block-local attention used by the byte designs: CANINE's first-stage block-
  local attention (128-char blocks) + strided-conv downsample
  ([CANINE paper](https://arxiv.org/html/2103.06874v4)); BLT's latent transformer runs over
  patch positions only ([BLT](https://aclanthology.org/2025.acl-long.453.pdf)).

### Inferences
- The 512-block/64-stride overlap (8x) is not architectural necessity; it is a smoothing
  scheme. Overlap-free blocks lose the 8-pass prediction averaging; the accuracy price is
  unknown for SaT and must be measured (it is the single cheapest >8x on the table).
- For a CPU student at ≥10x: prefer (convs | downsampled transformer | small full transformer)
  over RNNs; RNNs are acceptable only if the vocabulary/lexical side needs recurrence and the
  deployment is batched-GPU.
- Mamba/RWKV-class mixers would need a bidirectional pair (two causal passes) for boundary
  context and have no ONNX-CPU evidence; they are a research option, not an engineering one.

### Gaps
- No verified CPU/ONNX numbers for Mamba/RWKV inference of any size; the 5x figure is GPU,
  causal, LM-generation. If pursued, `mamba.cpp`/`rwkv.cpp` community runtimes are the lead
  to evaluate first (not verified this session).
- No literature CPU benchmark for dilated-CNN sequence labellers specifically (the pilot's
  own measurement is the best available evidence for this family).
- Sliding-window attention (Mistral-style) numbers not gathered; at the 512-token scale of
  this task global attention within a block is already cheap compared to stride redundancy,
  so it was deprioritized.

---

## 6. Inference engineering: ONNX Runtime, quantisation, batching, threads, tokenizer floor, Rust/C++

### Takeaway
The measured engineering wins over this exact baseline: wtpsplit's own ONNX path is ~1.5x on
GPU (sat-3l-sm: 144 ms -> 94.9 ms per 1000 texts on RTX 3090). On CPU, ONNX Runtime documents
that int8 helps only with VNNI/AVX512 or Arm dot-product instructions and that "it is not rare
to get worse performance" otherwise; dynamic quantization is the recommended mode for
transformer models, and transformer models must be run through the transformer optimization
(fusion/QAttention) tool before quantizing. For an embedding-dominated student, int8/int4
weight-only quantization of the 250k-row Gather shrinks the dominant memory structure
(250k x 768 fp32 ≈ 768MB -> int8 ~192MB, int4 ~96MB), which changes cache behavior even though
it changes no FLOPs. The tokenizer floor is real but unquantified in the sources read.

### Cited findings
- Measured ONNX gain on the exact target model: wtpsplit README benchmark — sat-3l-sm,
  1000 copies of a two-sentence text: PyTorch half-precision GPU 144 ms ± 252 μs vs ONNX
  Runtime GPU 94.9 ms ± 165 μs, "this should be ~50% faster! (tested on RTX 3090)"
  ([wtpsplit README, ONNX Support section](https://github.com/segment-any-text/wtpsplit)).
  PyTorch `torch.compile` (Inductor) is also supported via `optimize()`; NVIDIA AITune /
  TensorRT backends optional ([same README](https://github.com/segment-any-text/wtpsplit)).
- ONNX Runtime quantization guidance (official docs):
  - "It is recommended to use dynamic quantization for RNNs and transformer-based models, and
    static quantization for CNN models" ("Method selection",
    [ORT quantization docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)).
  - "The performance gain from quantization has two aspects: compute and memory. Old hardware
    has none or few of the instructions needed to perform efficient inference in int8. And
    quantization has overhead (from quantizing and dequantizing), so it is not rare to get
    worse performance on old devices. x86-64 with VNNI, GPU with Tensor Core int8 support and
    Arm-based processors with dot-product instructions can get better performance in general."
    ("FAQ: Why am I not seeing performance improvements?", same page.)
  - "S8S8 with QOperator will be slow on x86-64 CPUs and should be avoided in general"
    ("Data type selection", same page.)
  - Transformer-specific: "there are specific optimizations for transformer-based models, such
    as QAttention for quantization of attention layers. In order to leverage these
    optimizations, you need to optimize your models using the Transformer Model Optimization
    Tool before quantizing" ("Transformer-based models", same page).
  - Int4 block-wise weight-only quantization includes MatMul and (since ORT 1.20 / opset 21)
    Gather via `GatherBlockQuantized` — i.e. the embedding lookup table can be 4-bit
    ("Quantize to Int4/UInt4", same page; known 2GB model-size limitation for the optimizer
    noted under "Pre-processing").
  - Pre-processing for quantization: symbolic shape inference "is best suited for transformer
    models", and separate model optimization (fusion) before quantization is recommended
    ("Pre-processing" and "Dynamic Quantization", same page).
- Batch and shape effects measured in Section 1: XtremeDistil batch-32 GPU 51x vs batch-1 17x;
  Tsai's per-model CPU speedup falls from 27.7x to 14.0x as the document grows 32 -> 128 words
  (fill rate and attention length grow); MobileBERT 62 ms on a Pixel 4 at 128 tokens
  ([ACL 2020](https://aclanthology.org/2020.acl-main.195/)).
- Batched input vs per-text calls: wtpsplit documents calling `sat.split([...])` on a list as
  "much better performance" vs per-text calls
  ([wtpsplit README](https://github.com/segment-any-text/wtpsplit)).
- Threading / execution providers: ORT documents thread management and a wide set of CPU EPs
  (oneDNN, OpenVINO, XNNPACK; mobile NNAPI/CoreML/QNN) — pointers for tuning; no per-EP latency
  numbers were gathered this session
  ([ORT quantization docs navigation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html);
  threading guide exists at
  [onnxruntime.ai/docs/performance/tune-performance/threading.html](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)).
- Tokenizer floor: Hugging Face `tokenizers` is a Rust library (Apache-2.0) whose README
  presents a performance chart but gives no numeric MB/s in text form readable this session;
  a detailed benchmark page is linked from the README
  ([tokenizers README](https://github.com/huggingface/tokenizers)). SentencePiece (C++)
  throughput was not gathered.
- Rust/C++ deployment of this exact tooling: `wtsplit-rs` community port (Rust) of
  wtpsplit SaT models ([wtpsplit README, Community Ports](https://github.com/segment-any-text/wtpsplit));
  ONNX Runtime itself ships C/C++ APIs ([ORT docs navigation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)).
- GPU int8 caveat: "Hardware support is required to achieve better performance with
  quantization on GPUs. You need a device that supports Tensor Core int8 computation, like T4
  or A100. Older hardware will not benefit from quantization." ("Quantization on GPU",
  [ORT quantization docs](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).)

### Inferences
- For CPU deployment of a SaT-quality student, the engineering stack with published rooted
  support is: export ONNX (wtpsplit already does), run ORT transformer optimizer, then dynamic
  int8 (per-channel/reduce-range on AVX2-only hosts per docs), meanwhile int8-quantizing — and
  on modern ORT int4-quantizing — the embedding Gather, which is where most of SaT-3l's bytes
  live. The FP32 baseline for comparisons must be wtpsplit's default-stride run; ONNX+stride
  changes should be measured jointly (stride changes the number of encoder calls, ONNX changes
  per-call cost).
- Composed estimate [ESTIMATE]: the wtpsplit README's own measured ~1.5x ONNX factor, combined
  with stride 256/512 (2-8x fewer encoder passes) and conditional int8, plausibly yields an
  engineering-only ~3-12x on CPU relative to the default-stride run. Each factor must be
  measured at PLAN.md's idle-machine protocol before being claimed: the ONNX 1.5x figure is
  GPU-measured, int8 is explicitly untested for this model and the ORT docs warn it can hurt,
  and the stride factor has an unmeasured accuracy cost (Section 7 risks).

### Gaps
- No measured int8/int4 numbers for sat-3l/sat-3l-sm on CPU exist publicly; the ORT docs are
  qualitative-conditional here. This is a mandatory local measurement before promising quantized
  speedups (especially since tiny per-layer tensors can make dequantization overhead visible —
  the ORT FAQ warning is the only published statement, and it is not size-specific).
- Tokenizer throughput (chars/s per thread for XLM-R SentencePiece via HF tokenizers or
  SentencePiece) was not quantified; it is the floor of any subword student and must be
  benchmarked locally (byte-level designs avoid it entirely — that is part of their value).
- Threading scaling of ORT for this workload unmeasured; the 12-core shared machine (PLAN.md)
  caps processes at 4 threads, so dim returns beyond that are expected but undocumented.

---

## 7. Back-of-envelope compute per input character: SaT-3l vs candidate students

### Takeaway
Every candidate except "same architecture, same stride" beats the default SaT-3l pipeline by
≥10x in FLOPs — because 8x of the headroom is just the stride-64-to-1-pass redundancy. Against
an optimized SaT-3l at stride 256 (2 passes), only the byte/char-level and small-hidden configs
(3L-H256 subword, byte CNN, 4x-downsampled patch transformer, hash-BiGRU) still carry ≥7-40x
FLOP headroom, of which ≥10x end-to-end is plausible. Wall-clock ≠ FLOPs: embedding-lookup
memory traffic, cache behavior, and kernel efficiency routinely exceed the FLOP ratio, as
Tsai's 27x CPU speedup (vs ~30x FLOPs, but starting from a bigger teacher) and ORT's int8
caveats show. All numbers below are ESTIMATES with formulas.

### Assumptions and formulas [all items ESTIMATE]
- Encoder MACs per token per pass, per layer = 4·d² (QKVO) + 2·d·f (FFN) + 2·L·d (attention
  scores + weighted sum), L = block length 512. FLOPs = 2 x MACs. Embedding lookup = 0 FLOPs
  (convention as in BLT Appendix H: [ACL 2025 PDF](https://aclanthology.org/2025.acl-long.453.pdf)).
- SaT-3l (d=768, f=3072, 3 layers): per pass per token = 3 x (2,359,296 + 4,718,592 +
  786,432) ≈ 23.6M MACs ≈ 47.2 MFLOPs.
- Characters per XLM-R subword token in UD-style European text ≈ 3-4 (midpoint 3.5; CJK is
  closer to 1-1.5 and shifts all per-char numbers upward together, preserving ratios).
- Passes per token: stride 64 over block 512 -> 512/64 = 8; stride 256 -> 2; non-overlapping
  -> 1.

### Table: estimated encoder FLOPs per input character [ESTIMATE]

| Configuration | MFLOPs/char at default windowing | MFLOPs/char reduced windowing | vs SaT-3l stride 64 (~108) | vs SaT-3l stride 256 (~27) |
|---|---|---|---:|---:|
| SaT-3l (3L, H768), stride 64 (default) | ~108 (94-126) | — | 1x | 4x |
| SaT-3l, stride 256 | — | ~27 | 4x | 1x |
| SaT-3l, non-overlapping blocks | — | ~13.5 | 8x | 2x |
| (a) Student 6L-H384-FFN1536, XLM-R vocab, stride 256 / non-overlap | 52.9 (stride 64, not used) | 14.9 / 7.4 | 7.2x / 14.6x | 1.8x / 3.6x |
| (b) Student 3L-H256-FFN1024 ("MiniBERT" arch), stride 256 / non-overlap | 14.4 (stride 64, not used) | 3.6 / 1.8 | 30x / 59x | 7.5x / 15x |
| (c) Byte CNN ~pilot ByteFC (dilated, RF 255, 54k params) | ~0.02-0.2 | same | ~500-5000x | ~150-1500x |
| (d) 4x-downsampled byte/char transformer, 3L-H384 (CANINE-lite), long windows, 1 pass | ~3.4 (per char, incl. cheap conv stages) | ~3.4 | ~32x | ~8x |
| (e) hash n-gram embeddings + 2-layer BiGRU (H256, in 64) over chars/bytes | ~2 | ~2 | ~54x | ~13.5x |

Worked details [ESTIMATE]: (a) 6L x (4·384² + 2·384·1536 + 2·512·384) = 6 x 2.16M = 12.97M
MACs/pass/token; at 3.5 chars/token: 7.4 MFLOPs/char at 1 pass, 14.9 at 2 passes. (b) 3L x
(4·256² + 2·256·1024 + 2·512·256) = 3 x 1.05M = 3.15M MACs/pass/token → 1.8 / 3.6 MFLOPs/char.
(c) 1D-conv arithmetic over bytes is in the 10³ MACs/char range (width x channels per layer x
~5 layers); the pilot's measured >100x wall advantage under load is consistent with the
per-char FLOP gap being ≥100x. (d) per 4-byte patch: 3 layers x 2.16M = 6.49M MACs →
1.62M MACs/char ≈ 3.2-3.4 MFLOPs/char including local conv/upsample stages. (e) GRU per
direction per char ≈ 3 x ((64x256)+(256x256)) ≈ 0.25M MACs; x2 directions x2 layers ≈ 1M MACs
≈ 2 MFLOPs/char; hash lookups are O(1) gathers.

### Which configuration families plausibly reach ≥10x end-to-end, and the main risks
- Versus the CURRENT default (SaT-3l at stride 64, PyTorch): everything above except (a)-at-
  stride-256 vs an int8-shifted baseline; the safest single change is non-overlapping windows
  for the 8x FLOP factor, composed with the measured ~1.5x ONNX factor and (conditionally)
  int8. Risks: stride/overlap accuracy is UNMEASURED for SaT (the 8-pass averaging smooths
  per-token probabilities; the wtpsplit defaults were chosen by the authors); boundary tokens
  near block edges lose context; must be measured with the PLAN.md protocol. This path alone
  may reach ~10x without any student training, but it will not be robust on corrupted text
  unless the overlap findings say otherwise.
- Versus an OPTIMIZED SaT (stride 256 + ONNX): candidates (b), (c), (d), (e) retain ≥7.5-500x
  FLOP headroom. Plausible ≥10x end-to-end families: 3L-H256 subword students (Tsai's family
  with published 27x CPU speedup on 48-language sequence labelling); 4x-downsampled byte
  transformers (CANINE family with published ~1.4x cost vs BERT and prior SoTA status on this
  task via WtP); hash-lexical + BiGRU (XtremeDistil's family, published 17x CPU speedup at
  batch 1 over a 12-layer teacher — but see Section 5's CPU-parallelism caveat for RNN
  students at long sequences).
- The 6L-H384 tier (a) is the "safe accuracy" tier (mMiniLM XNLI retention data, Section 2) but
  only ~1.8-3.6x vs optimized SaT; it only meets ≥10x against the un-optimized default.
  Choose it for accuracy-first claims, not speed-first.
- Risks carried by every family [partly ESTIMATE, partly cited]:
  (i) corrupted-text robustness is not transferred automatically by distillation on clean
  data (Section 1 gap; SaT's robustness comes from corruption pretraining
  [SaT paper](https://arxiv.org/html/2406.16678); the pilot's 47-point gap is the measured
  failure mode); (ii) RNN students underperform FLOPs on CPU at long sequences (Tsai Table 3);
  (iii) byte/char students need more pretraining/finetuning data (Sun et al. 2023) — a real
  constraint given our 345MB training corpus; (iv) int8 can hurt (ORT FAQ); int8/int4 of the
  250k-embedding helps memory/cache, must be measured; (v) hashes need collision-tolerant
  training and per-script tuning; the pilot shows lexical memory wins only where languages
  have end-markers, so per-language retained-gap heterogeneity must be reported, and
  no-hash-helps languages define the floor that only pretrained knowledge (SaT) currently
  clears.
- Recommended measured-first order of experiments (cheapest evidence per hour): (1) stride
  sweep 64/256/384/512 on the existing sat-3l/sat-3l-sm checkpoints (no training, direct
  accuracy-vs-speed Pareto of the pure-engineering route); (2) ONNX + conditional int8 for the
  same checkpoints (no training); (3) distil SaT-3l-sm per-token probabilities on corrupted
  variants into a 3L-H256 student ((b), single-day training scale) with hash n-gram side
  features ((e) merged in) and measure the nopunct_all_lower macro before any further
  architecture work.

### Gaps
- All wall-clock cross-device claims for the student families are estimates; only the pilot's
  own loaded-machine wall times and the papers' CPU/GPU ratios in Sections 1/3 are measured.
  The final report must keep the FLOP table separate from any measured-latency table the
  sat-cascade project produces under the PLAN.md idle-machine protocol.
- The chars/token ratio 3-4 is an estimate for UD European text; measurement on the project's
  own 17 treebanks would replace it (it cancels in within-model comparisons anyway).

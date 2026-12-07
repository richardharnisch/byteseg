# SaT (Segment any Text) evaluation suite, metric, corruption scheme and training recipe — source-code-level notes

Scope: SaT (Frohmann et al., EMNLP 2024; arXiv 2406.16678v2) and its predecessor WtP (Minixhofer et al., ACL 2023; arXiv 2305.18893). Goal: evaluate a NEW segmenter with SaT's own protocol, and/or replicate SaT's training/corruption recipe for distillation. Researched 2026-11-26.

**Code source convention.** The installed wtpsplit 2.2.2 package at
`/home/richard/Documents/academics/1b/natural-language-processing-1/name-that-llm/sat-cascade/.venv/lib/python3.12/site-packages/wtpsplit/` (call it `WTPSPLIT/` below) is byte-equivalent in structure to the GitHub `main` branch of https://github.com/segment-any-text/wtpsplit (same file list, same `__version__ = "2.2.2"` at `WTPSPLIT/__init__.py:33`; GitHub tree SHA `3ef928c`). Important: the installed package DOES include the evaluation and data-acquisition scripts (`wtpsplit/evaluation/`, `wtpsplit/data_acquisition/`, `wtpsplit/train/`). All line numbers below refer to this local copy; the same files exist on GitHub at `https://github.com/segment-any-text/wtpsplit/blob/main/<path>`.

---

## Key Question 1: Evaluation suite — which datasets/languages are in the main tables, how does wtpsplit obtain each, are prepared files released, and under which licenses?

### Takeaway
SaT's paper evaluates on 8 corpora (UD, OPUS100, Ersatz, SEPP-NLG, tweets sl/sr, TED-2020 "speeches" pairs, code-switching ×4 pairs, MultiLegalSBD, WASABI lyrics), 85 languages, with per-corpus acquisition code in `wtpsplit/data_acquisition/` and evaluation code in `wtpsplit/evaluation/`. The prepared evaluation files (`.pth` dumps like `data/all_data_11_05-all.pth`) are NOT publicly released — only the raw upstream sources (UD treebanks, HF `opus100`, the ersatz-test-suite GitHub repo, OPUS TED2020, the SEPP-NLG shared-task page, WASABI, MultiLegalSBD) plus the building scripts are public. The paper's own raw per-language/per-dataset result JSONs ARE published in the repo under `wtpsplit/evaluation/evaluation_results/`.

### Cited Findings

**Corpora in the main tables (paper Table 1, https://arxiv.org/html/2406.16678v2#S3.T1):**
- Clean text: **UD** (Universal Dependencies treebanks, gold sentence segmentation), **OPUS100** (subtitles/news in 100 languages, Zhang et al. 2020), **Ersatz** (WMT shared-task test suites with manual segmentation corrections, Wicks & Post 2021).
- Noisy text: **SEPP-NLG** surprise test set (500 transcribed TED talks per language; en/de/fr/it; no casing/punctuation), **Tweets** (Slovene "sl" and Serbian "sr"; noisy, short).
- **Code-switching**: de-en Reddit (Denglisch, Osmelak & Wintner 2023) + 3 pairs from bilingual transcriptions: es-en (Miami, Deuchar 2009), tr-de (Çetinoğlu 2017), vi-en (CanVEC, Nguyen & Bryant 2020). All treated as transcriptions (all punctuation and casing removed); only sentences with at least one token of each language kept.
- **Legal**: MultiLegalSBD (Brugger et al. 2023), laws and judgements.
- **Lyrics**: verse segmentation on 35,389 English songs, 16 genres, 3 repetitiveness levels (WASABI database, Meseguer-Brocal et al. 2017), replicating Fell et al. (2018).
- **Short sequences / ASR simulation**: non-overlapping **sentence pairs** generated from the clean-text datasets; a "real-time ASR" scenario using **TED-2020 speeches transcripts in 76 languages** (https://opus.nlpl.eu/TED2020/corpus/version/TED2020), lowercased with all punctuation tokens removed (Moses tokenizer where available, otherwise all punctuation characters).

**Per-dataset acquisition code and formats:**
- `wtpsplit/data_acquisition/extract_eval_data.py` (WtP-era; local lines 15-21): builds `data/eval.pth` from `UD_TREEBANK_PATH = "data/external/ud-treebanks-v2.10"` (source: universaldependencies.org/#download), OPUS100 via `load_dataset("opus100", <lang-pair>)` (lines 113-142; only parallel samples where the two languages differ textually are kept, lines 123-127), Ersatz from `data/external/ersatz-test-suite/segmented` (source: https://github.com/rewicks/ersatz-test-suite; per-language test files copied from Table 8 of Wicks & Post 2021, `ERSATZ_TEST_DATASETS` lines 24-48, e.g. `en = wsj.03-06.en`, `de = wmt20.de-en.de`; training files in `ERSATZ_TRAIN_DATASETS` lines 49-73).
- `wtpsplit/data_acquisition/extract_all_data.py`: the SaT-era extraction including SM-corruption variants; defines `corrupt_asr()` (lines 80-113) and `corrupt_social_media()` (lines 116-137) and writes `../data/preprocessed_training_data/all_data.pth` (line 142), also producing `{dataset}-corrupted-asr` variants (e.g. lines 178-184 for ersatz).
- `wtpsplit/data_acquisition/extract_shared_task_data.py`: SEPP-NLG loader, with comment at lines 63-64: "this must be downloaded first from the linked drive here https://sites.google.com/view/sentence-segmentation".
- `wtpsplit/evaluation/intrinsic_ted.py`: TED/speeches pairwise eval; default args `block_size=512, stride=64, batch_size=32, threshold=0.025` (lines 72-77), eval data `data/ted2020.pth` (line 69); aligns char labels to subword tokens with `spacy_alignments as tokenizations` (lines 29-49).
- `wtpsplit/evaluation/evaluate_sepp_nlg_subtask1.py` + `wtpsplit/evaluation/intrinsic_ted.py` (imports `evaluate_subtask1`, line 20): SEPP-NLG token-level eval with the official script.
- `wtpsplit/evaluation/legal_baselines.py`: MultiLegalSBD eval; reads the same `data/all_data_11_05-all.pth` and the mLSBD-T baseline checkpoints (`rcds/distilbert-SBD-...`, lines 175-176).
- Lyrics eval data is `data/lyrics.pth` per `configs/lora/lora_lyrics.json` (`"text_path": "data/lyrics.pth"`); train/test song counts per genre are in paper Table 11 (e.g. Country 2916/711, Rock 4611/1182, Southern Hip Hop 836/208).
- Tweet/code-switching sizes (paper Table 10): sl 2728 train/2728 test; sr 1727/192; es-en 1335/1334; en-de 678/599; tr-de 578/805; vi-en 1360/1361. Tweets are preprocessed by filtering out emojis and words starting with `http`, `#`, `@` (paper §A.2 "Dataset details").

**Evaluation dataset sizes and the 85 languages:** paper Table 15 (https://arxiv.org/html/2406.16678v2#A1.T15) lists, per language: ISO code, whether whitespace separates sentences (no-whitespace: ja, km, my, zh), the UD treebank used (UD **v2.13** per its caption), OPUS100 test size (mostly ~2.0k sentences), Ersatz size (23 languages), and Speeches size (used only pairwise). The full 85-language ISO list is in the repo README ("Supported Languages", from README_WTP.md): af am ar az be bg bn ca ceb cs cy da de el en eo es et eu fa fi fr fy ga gd gl gu ha he hi hu hy id ig is it ja jv ka kk km kn ko ku ky la lt lv mg mk ml mn mr ms mt my ne nl no pa pl ps pt ro ru si sk sl sq sr sv ta te tg th tr uk ur uz vi xh yi yo zh zu.
- The 81-language average: "For the average, we only consider languages with datasets with both train and test sets for a fair comparison. While we evaluate on 85 languages, this is the case in 81 languages" (paper §5.1 footnote 6). The exact language set is enumerable from `wtpsplit/evaluation/stat_tests/main-table-p-values/main_table_mean/*_f.tex` (repo tree), which contains one file per averaged language.

**Released resources:**
- Models on HF org https://huggingface.co/segment-any-text: sat-1l, sat-3l, sat-6l, sat-9l, sat-12l, `-sm` variants, `sat-{1,12}l-no-limited-lookahead` (used by `train_SM.py` lines 126-149), with English/multilingual scores in the repo README model table (e.g. sat-3l-sm: EN 96.5 / multiling 93.5; sat-12l-sm: 97.4/96.0). WtP models are under https://huggingface.co/benjamin (wtp-bert-tiny/mini, wtp-canine-s-{1,3,6,9,12}l[-no-adapters]) per README_WTP.md.
- Raw result JSONs for all paper tables: repo `wtpsplit/evaluation/evaluation_results/{main,short,lyrics}/*.json` (e.g. `main/sat-3l.json`, `short/sat-12l.json`, `lyrics/sat-12l_lora.json`), permutation-test code and per-language p-values in `wtpsplit/evaluation/stat_tests/`.
- LoRA adapters: in `sat-3l` and `sat-12l` repos under `<model>/loras/<style_or_domain>/<language>/` with files `adapter_config.json`, `head_config.json`, `pytorch_adapter.bin`, `pytorch_model_head.bin` (loaded in `WTPSPLIT/__init__.py:808-819`). README: LoRA for UD/OPUS100/Ersatz/TED in 81 languages, legal (laws/judgements) 6 languages, code-switching 4 pairs, tweets 3 languages, verse segmentation 16 genres for `sat-12l-no-limited-lookahead`.
- The SaT **pretraining corpus is released** on HF as `markus583/mC4-TEST` (https://huggingface.co/datasets/markus583/mC4-TEST): 312,492,580 rows, 40.5 GB, columns `text` (paragraph ending with `\n`), `ends_with_punctuation` (bool), `lang` (ISO code); splits train (312M rows) + valid (311k rows). This is the dataset `wtpsplit/train/train.py` actually loads (line 317: `load_dataset("markus583/mC4-TEST", split=split)`).
- SEPP-NLG: from the shared task site (https://sites.google.com/view/sentence-segmentation) — download required.
- The prepared eval `.pth` files themselves (`data/all_data_11_05-all.pth`, `data/ted2020.pth`, `data/lyrics.pth`, `data/eval.pth`) are referenced by scripts but NOT in the repo tree or on HF (verified against the full GitHub tree listing; no Zenodo/Drive links in README or tree).

**Licenses/registration (partially verified):**
- wtpsplit code+models: MIT (paper; repo LICENSE). sat-3l-sm HF card: "License: mit" (https://huggingface.co/segment-any-text/sat-3l-sm).
- UD treebanks: per-treebank licenses on the UD download page (mostly CC BY-SA-family; a few GPL) — always check the specific treebank.
- Ersatz test suite: from https://github.com/rewicks/ersatz-test-suite; source test data originates from WMT/shared-task corpora.
- mC4: Raffel et al. 2019 (via HF datasets; C4 is distributed under ODC-BY — verify on the HF `allenai/c4` card before redistribution).
- TED-2020: derived from TED talks, whose content is under a non-commercial CC license (BY-NC-ND) — verify on the OPUS TED2020 page before commercial use.

### Inferences
- To make numbers "directly comparable to SaT's published tables", the practical path for most corpora is to rebuild the eval sets with the public scripts (exact test-file lists for Ersatz and the parallel-sample filter for OPUS100 are in code), because the `.pth` snapshots are not distributed.
- The fact that `evaluation_results/*.json` and `stat_tests/main_table_mean/*.tex` are published lets you check precisely which (dataset, language) pairs form the 81-language macro average, and to date your numbers against theirs without re-running their models.
- Since the pretraining mC4 paragraph corpus (markus583/mC4-TEST) is public, the full two-stage recipe is reproducible offline; the non-public parts are only the curated eval `.pth` files (rebuildable) and the LoRA training data dump for lyrics/tweets/code-switching (rebuildable from the cited sources).

### Gaps
- **Licenses of individual upstream resources were not exhaustively verified** (Ersatz test-suite repo license, OPUS100 license, TED-2020 license, WASABI access agreement, MultiLegalSBD license, JANES/Serbian tweet corpus access). WASABI historically requires signing a research agreement; verify at the WASABI project page before use.
- How exactly MultiLegalSBD/text data enters `all_data.pth` is not visible in the repo (no dedicated acquisition script); presumably assembled manually by the authors from the paper's sources.
- UD version discrepancy: the local/GitHub `extract_eval_data.py` references `ud-treebanks-v2.10` (line 15), while the SaT paper states **UDv2.13** (Table 15 caption). The paper's numbers were presumably built with v2.13; the committed script constant may be stale. Unverified which was actually used for the published tables.
- How the mC4-TEST HF dataset was generated (the exact `target_chars` used) is not documented on its (empty) dataset card; `extract_sentences.py` defaults imply `target_chars = 400*256*512` characters split evenly across 85 languages (~52.4M chars), which is far smaller than the released 312M-row/40.5GB dataset — the actual dataset is much larger than the script default. Treat the script as the format spec, the HF dataset as the actual artifact.

---

## Key Question 2: Metric — how exactly is F1 computed, how are thresholds chosen, how are macro averages formed, which "81 languages", how are LLM baselines aligned?

### Takeaway
The paper metric is sklearn `f1_score` (binary, zero_division=0) over a character-level label vector: sentences are joined with a language-specific separator (space, or "" for ja/km/my/zh), and the positive label is placed at each position where a new sentence starts (i.e., cumsum of sentence lengths including separators; the final label sits at the virtual end-of-text position). For LLM comparability, every 10th true boundary label and always the final label are removed from scoring (`exclude_every_k`); for lyrics/short-sequence datasets no labels are excluded. Model operating thresholds are NOT tuned per dataset: SaT uses fixed defaults (0.25 for `-sm`, 0.025 with limited lookahead, 0.01 without; 0.5 when a LoRA adapter is active in wtpsplit ≥2.2.2). Averages are macro (per-language F1 averaged over the 81 languages with train+test available, after averaging each language over its available datasets). LLM outputs are first realigned to the input with Needleman-Wunsch because LLMs alter text.

### Cited Findings — exact code

**Label construction (`WTPSPLIT/evaluation/__init__.py:23-40`):**
```python
def get_labels(lang_code, sentences, after_space=True):
    separator = Constants.SEPARATORS[lang_code]          # " " or "" (utils/__init__.py:63-66, driven by language_info.csv "no_whitespace")
    text = separator.join(sentences)
    true_end_indices = np.cumsum(np.array([len(s) for s in sentences])) + np.arange(1, len(sentences) + 1) * len(separator)
    if not after_space:
        true_end_indices -= len(separator) + 1
    else:
        true_end_indices[-1] -= len(separator)   # "no space after last"
    labels = np.zeros(len(text) + 1)             # NOTE: +1 -> an extra virtual position at end-of-text
    labels[true_end_indices] = 1
```
Positive class = position `i` such that a new sentence starts at `i` (the separator is charged to the preceding sentence); the last sentence's label is at index `len(text)` (one past the last character).

**Scoring (`WTPSPLIT/evaluation/__init__.py:43-87`):**
```python
def evaluate_sentences(lang_code, sentences, predicted_sentences, return_indices=False, exclude_every_k=0):
    text = separator.join(sentences)
    assert len(text) == len("".join(predicted_sentences))     # predictions must be an exact character-preserving re-segmentation of `text`
    labels = get_labels(lang_code, sentences)
    predicted_end_indices = np.cumsum(np.array([len(s) for s in predicted_sentences]))
    predictions = np.zeros_like(labels); predictions[predicted_end_indices] = 1
    if exclude_every_k > 0:
        # remove every k-th true boundary label AND always the final label
        # comment in code: "we exclude labels for metrics calculation to enable a fair comparison with LLMs."
        indices_to_remove = np.where(labels == 1)[0][exclude_every_k - 1 :: exclude_every_k]
        mask = np.ones_like(labels, dtype=bool); mask[indices_to_remove] = False; mask[-1] = False
        labels, predictions = labels[mask], predictions[mask]
    return f1_score(labels, predictions, zero_division=0), {recall..., precision..., "correct_pairwise": np.all(labels[:-1] == predictions[:-1]), ...}
```
- `exclude_every_k = 10` is the default in the baselines driver `WTPSPLIT/evaluation/intrinsic_baselines.py:43` and is set to 0 for dataset names containing "lyrics" or "short" (lines 84-87).
- Short sequences (sentence pairs): the reported "proportion of perfectly segmented sequences" is `correct_pairwise`/accuracy — in `WTPSPLIT/train/evaluate.py:180-199` a pair counts as correct only if predicted labels in between (ignoring the end-of-text label) exactly match.
- A second, shifted label convention exists in `WTPSPLIT/train/evaluate.py:108-110` (`newline_labels[true_end_indices - 1] = 1`, i.e., positive = the sentence's LAST character) used for PR-AUC/threshold analysis (`get_metrics`, lines 39-68) — equivalent up to a one-character shift because predictions use the same convention.
- `preprocess_sentence` (`evaluation/__init__.py:16-20`): strip right-to-left mark, NFKC normalize, `lstrip("-")`, strip, collapse whitespace — applied to all UD/OPUS100/Ersatz eval sentences (`data_acquisition/extract_eval_data.py:12`).
- SEPP-NLG is scored with the **official shared-task script at token level** (`evaluate_sepp_nlg_subtask1.py`; paper §4.1), reported separately from the character-level tables.

**Thresholds — fixed per model family, not tuned:**
- Paper §A.2 "Training of SaT": "For models without limited lookahead … we follow Minixhofer et al. (2023) and use a threshold of 0.01 … When using limited lookahead … we use a constant threshold of 0.025"; SaT+SM "during inference, we use a constant threshold of 0.25" (§A.2 "Training of SaT+SM"). WtP threshold α=0.01 (WtP lineage; also `WTPSPLIT/__init__.py:546-547` "the established default for newline prob threshold is 0.01").
- wtpsplit 2.2.2 code (`WTPSPLIT/__init__.py:1218-1231`, `SaT._split`):
```python
def get_default_threshold(model_str: str):
    if self.use_lora:   return 0.5
    if "sm" in model_str:  return 0.25
    if "no-limited-lookahead" in model_str and "sm" not in model_str:  return 0.01
    return 0.025
```
(Confirms the parent's recollection: 0.25 for `-sm`; 0.025 default / 0.01 for no-limited-lookahead; plus 0.5 for LoRA-loaded models.) The `WtP` class hardcodes 0.01 when no style-mixture is used (`__init__.py:547`).
- Threshold "adaptation" only exists for WtP (WtP-T tunes α on train data; WtP-PUNCT fits a logistic regression on aux-punctuation logits) via `train_mixture`/`evaluate_mixture` (`evaluation/__init__.py:123-229`) and `evaluation/adapt.py`; SaT+LoRA tunes the classification threshold on its training split when >512 sentences are available (paper §A.2).

**Macro averaging:**
- Table 2 reports "Mean sentence segmentation F1 scores over OPUS100, UD and Ersatz", with the "81 langs" column = "macro F1 over languages from all datasets where train and test sets are available" (paper §5.1 + footnote 6). README model table defines the multilingual score as "macro-average F1 score across all datasets and languages".
- Short-sequence macro avg (Table 4) averages the per-corpus scores (tweets sl, tweets sr, Speeches, Ersatz).

**LLM alignment (`wtpsplit/evaluation/llm_sentence.py`):**
- Prompts (lines 30-47): "Separate the following text into sentences by adding a newline between each sentence. Do not modify the text in any way … you get fined $1000 per word … Indicate sentence boundaries only via a single newline, no more than this!", appended with `\n\n# Input:\n\n<chunk>\n\n# Output:\n\n` (paper §A.2 LLM details); a separate double-newline "semantic units" prompt for lyrics.
- Inputs are chunked into 10 sentences per prompt ("we split up each dataset into chunks of 10 sentences … we thus exclude every 10th label when calculating F1 scores" — paper §4.1 Baselines; `k: int = 10` default in llm_sentence.py Args line 64).
- Providers: Cohere `command-r` (API, `seed=42`, max_tokens 4000) and `meta/meta-llama-3-8b-instruct` via Replicate (models listed in `llm_sentence.py:57-59`).
- Alignment: Needleman-Wunsch via `genalog.text.alignment` with gap penalty −0.5, gap extension −0.5, match +1, mismatch −0.5; chunks with no alignment get zero predicted boundaries (paper §A.2; constants in llm_sentence.py).
- Statistical significance: paired two-tailed permutation tests, N=10,000, α=0.05 (paper §4.1); implementations in `wtpsplit/evaluation/stat_tests/permutation_test*.py`.

### Inferences
- A new model's headline "SaT-comparable" number for a clean-text table = macro over the 81 languages of the mean F1 over the 2-3 available datasets per language, evaluated per (dataset, language) with `evaluate_sentences(..., exclude_every_k=10)` and the model's fixed default threshold, after joining gold sentences with `Constants.SEPARATORS[lang]` and `preprocess_sentence`-normalized gold text.
- Your segmenter must produce an exact re-segmentation of the joined text (assertion in `evaluate_sentences`); tools that insert/strip whitespace can be repaired with `reconstruct_sentences` (used by all built-in baseline sentencizers, e.g. `evaluation/__init__.py:337, 344`).
- Whether the missing main driver applied `exclude_every_k=10` to SaT's own rows cannot be verified from code (see Gaps), but the code comment says the exclusion exists precisely to make all models comparable to LLMs, and the same exclusion is present in the LLM scoring path `evaluate_sentences_llm` (`evaluation/__init__.py:90-120`).

### Gaps
- **The README names `intrinsic.py` as the "evaluation (i.e. sentence segmentation results)" script, but no `intrinsic.py` exists in the repo tree or the installed package** (repo tree lists only adapt.py, intrinsic_baselines.py, intrinsic_baselines_multilingual.py, intrinsic_pairwise.py, intrinsic_ted.py, legal_baselines.py, llm_sentence.py, extrinsic.py). The exact driver that produced `evaluation_results/main/sat-*.json` is therefore not public — reproduction relies on `evaluate_sentences` plus the published result JSONs (intrinsic_ted.py refers to `process_logits used in intrinsic.py` at line 87 as if it once existed upstream).
- UD version used for the published numbers (v2.13 per paper vs v2.10 path in the committed extraction script) — unresolved; expect minor F1 differences from treebank-version drift.
- The exact list/step of the macro average (my count of `stat_tests/main_table_mean/*.tex` yields 82 files incl. kk, excluding ceb/jv/mn; paper says 81) — enumerate the folder before finalizing a comparison table; treat ±1 language as the uncertainty.

---

## Key Question 3: Corruption scheme — exact code and probabilities (punctuation removal, Moses vs all-char, lowercasing, 10% rule, aux objective, limited lookahead, corrupted EVAL sets)

### Takeaway
Training corruption happens token-wise at batch-collate time (`corrupt_training`): all newlines are always removed (replaced by a space with p=0.99 for whitespace languages so the boundary is not leaked), auxiliary punctuation tokens are dropped with the config probability (0.2 in the released configs; paper text says 0.25), and with p=0.1 the entire chunk is instead fully corrupted (lowercase + remove all punctuation characters). Auxiliary punctuation prediction (109-token label head) supplies the second objective. The same code defines the corrupted EVALUATION sets (`corrupt` / `corrupt_asr` in `wtpsplit/utils/__init__.py`): for corrupted eval, all punctuation characters in `data/punctuation.txt` are deleted (MosesTokenizer tokenize→filter→detokenize where available, else plain character removal) and text is lowercased.

### Cited Findings — exact code

**Config values (released configs, GitHub `configs/sat_3l.json`, identical shape for 1/6/9/12l and `_no_ll` variants):**
```json
"lookahead": 48, "block_size": 256, "eval_stride": 128,
"corrupt_entire_chunk_prob": 0.1, "auxiliary_remove_prob": 0.2, "use_auxiliary": true,
"custom_punctuation_file": "punctuation_xlmr_unk.txt", "non_punctuation_sample_ratio": 0.1,
"per_device_train_batch_size": 64, "learning_rate": 1e-4, "max_steps": 200000, "warmup_steps": 5000,
"do_sentence_training": true, "do_auxiliary_training": true, "use_subwords": true
```

**`LabelArgs` defaults (`WTPSPLIT/utils/__init__.py:72-88`):**
```python
newline_remove_prob: float = 1.0          # ALL newlines removed in training
auxiliary_remove_prob: float = 0.5        # overridden to 0.2 by config
hyphen_remove_prob: float = 0.9
newline_whitespace_prob: float = 0.99     # w.p. 0.99 replace the newline with a space token (only if lang separator == " ")
newline_chars = ["\n"]; hyphen_chars = ["-", "‐"]
use_auxiliary: bool = False
retain_first_consecutive_punctuation: bool = True
corrupt_entire_chunk_prob: float = 0.0    # set to 0.1 by config
corrupt_entire_chunk_strategy: str = "mix" # installed code currently resolves "mix" -> "full" (utils/__init__.py:231-236)
```

**`corrupt_training(input_ids, block_ids, lang, label_args, label_dict, ...)` (`WTPSPLIT/utils/__init__.py:219-366`), verified line-by-line:**
1. With probability `label_args.corrupt_entire_chunk_prob` (=0.1 in SaT configs) the whole chunk is replaced by a corrupted version: strategy `"full"` decodes the chunk, applies `corrupt(text, do_lowercase=True, do_remove_punct=True)` and re-encodes it, and sets `auxiliary_remove_prob=1.0` (utils lines 246-250, 343-346). (The installed `"mix"` case currently hardcodes `"full"` — the alternative `"asr"` branch, Moses-based like `corrupt_asr`, is selectable via config but not drawn under `"mix"` in 2.2.2.) `block_ids` reset to zeros after full-chunk corruption (line 258).
2. Otherwise, token-wise: for each newline-labeled token, remove it w.p. 1.0; if the language separator is " ", replace with a space token w.p. 0.99, else delete and also delete a leaked `▁` space-prefix token (lines 276-339).
3. Auxiliary punctuation tokens (labels > `Constants.AUX_OFFSET`) are removed w.p. `auxiliary_remove_prob`, EXCEPT when the following token is labeled (".\n" keeps its "." so the newline label is not destroyed — `retain_first_consecutive_punctuation`, lines 341-359).
4. Labels follow: `label()` maps ids via `label_dict`: newline → class 1 (`1 + NEWLINE_INDEX`), punctuation char i → `1 + AUX_OFFSET + i`, else 0 (`utils/__init__.py:98-107, 155-156`); the label of the character BEFORE a removed token records what followed it (paper A.5 equations 3-4).

**The "30 most common punctuation tokens ∪ per-language → 109 tokens" auxiliary head (paper §A.5):** punctuation inventory = `data/punctuation_xlmr_unk.txt` (the punctuation list restricted to tokens XLM-R encodes as single pieces, plus `<unk>`; compare `data/punctuation.txt`, the full Unicode punctuation/symbol char list used for character-level removal — verified contents locally: ASCII punctuation, various-script punctuation, dashes, quotes, deixis marks, CJK brackets, emoji 💘 etc.). Subword label dict in `get_subword_label_dict` (`utils/__init__.py:110-132`). Classification head size: base SaT models have `num_labels ≈ 111` (comment at `WTPSPLIT/__init__.py:729-731`: "sm models have num_labels=1 but LoRA training uses num_labels=111+"). Loss = newline CE + auxiliary CE summed (paper §A.5 eq. 5; flags `do_sentence_training`, `do_auxiliary_training`).

**Limited lookahead (48 tokens):** paper §3: attention mask `a_ij = 0 for j > i + N/L` with N=48 total lookahead split evenly over L layers (3-layer models: 16 per layer). Code: `train.py:261-263` ("we split lookahead evenly into N layers", `assert args.lookahead % args.num_hidden_layers == 0`); model config keys `lookahead`, `lookahead_split_layers` (train.py:104-105). SM models are trained WITHOUT it (`configs/SM/*.json` `"lim_lookahead": false`; paper §A.1: "SaT+SM hardly benefits from limited lookahead").
- Tokenization happens once before corruption, never re-tokenized (paper §A.5: "We also tokenize the whole batch at the start before applying any corruptions and do not re-tokenize later").

**Corrupted EVALUATION sets:**
- Full removal corruption (used for the "Corrupted?" columns on lyrics/legal/speeches): ``WTPSPLIT/utils/__init__.py:184-216` `corrupt_asr(text, lang)`` — split at `\n`, and if the language uses whitespace, `MosesTokenizer(lang).tokenize → drop tokens in Constants.PUNCTUATION_CHARS → detokenize → .lower()`; **fallback and no-whitespace languages (ja/km/my/zh): simply delete every punctuation char and lowercase**. ("We generally derive punctuation tokens with the commonly used Moses tokenizer … For all other languages, we simply remove all punctuation characters" — paper §A.2.)
- Simple variant used in train/evaluate.py: `corrupt(text, do_lowercase, do_remove_punct)` = lowercase + delete every char in `data/punctuation.txt` (`utils/__init__.py:175-181`).
- SM training-set corruptions (see Key Question 4 for the training loop): `corrupt_asr(sentences, lang)` and `corrupt_social_media(sentences, lang)` in `data_acquisition/extract_all_data.py:80-137` (identical logic to the eval corruption, applied to TRAIN splits, producing `{ud|opus100|ersatz|nllb}-corrupted-asr` and `-corrupted-social-media` variants).

### Inferences
- For distillation you do NOT need `punctuation.json` maps or the hyphen logic — those serve WtP's language-adapter/compound experiments; the SaT-relevant knobs are exactly: `newline_remove_prob=1.0`, `newline_whitespace_prob=0.99`, `auxiliary_remove_prob` (0.2-vs-0.25 discrepancy below), `corrupt_entire_chunk_prob=0.1` (lowercase+strip-all-punctuation), aux objective over `punctuation_xlmr_unk.txt`, lookahead 48.
- The 10% "remove all casing and punctuation" rule applies per training chunk/sample ("10% of samples within a batch", paper §3) — matched by `corrupt_entire_chunk_prob=0.1` checked per chunk in the collate function.

### Gaps
- **Paper vs config discrepancy on aux removal probability**: paper §A.2 says "we set the removal probability p=0.25", while the released `configs/sat_3l.json` has `"auxiliary_remove_prob": 0.2`. Unresolvable from public sources which produced the released checkpoints; test both when distilling (difference is likely immaterial).
- The exact 30-most-common-per-language punctuation intersection procedure (paper A.5) vs the released static `punctuation_xlmr_unk.txt` (≈100 lines) — the two views are consistent in spirit but I did not verify token-by-token equality (would require the training-time punctuation stats).
- `hyphen_smooth_prob` / compound-path details are for WtP's compound-word experiments; not relevant to SaT numbers.

---

## Key Question 4: Training recipe — pretraining data, steps, hardware; the "-sm" mixture; LoRA; 85 languages; default thresholds

### Takeaway
Stage 1 (SaT): continue-train trimmed XLM-R-base stacks (1-12 layers) for 200k steps, batch 512 (=64×8 TPUv4 cores), block 256, LR 1e-4 (5k warmup → linear decay), on 85-language mC4 paragraphs (released as HF `markus583/mC4-TEST`, 312M rows / 40.5 GB), with the Key-Question-3 corruptions and aux objective, lookahead 48. Stage 2 (SaT+SM): continue-train SaT for 20k steps, batch 128, LR 3e-5 (500 warmup → decay), on sentence-segmented UD train (fallback OPUS100 train, fallback NLLB 10k sentences: ceb/jv/mn/yo), packed to 256-token blocks, as an even 1/3 mixture of uncorrupted / "ASR-corrupted" / "social-media-corrupted" text, single-language round-robin batches; head reduced to num_labels=1; no limited lookahead; threshold 0.25. Stage 3 (SaT+LoRA): adapters-library LoRA r=16 α=32 on query, value and intermediate matrices, LR 3e-4, 30 epochs, ≤10k sentences per target corpus, on TPUv3-1.

### Cited Findings

**Pretraining (SaT):** paper §4.2 + §A.2 ("Training of SaT"): mC4, sampled uniformly from the 85 languages (uniform language sampling confirmed in-code: `extract_sentences.py` allocates equal characters per language, lines 37-39; batch grouping per language in `train.py:398+`), paragraphs with at most 10% not ending in punctuation except punctuation-less languages (`non_punctuation_sample_ratio: 0.1`; filter code `train.py:346-388`, language whitelist from `language_info.csv`'s `no_punctuation` column); 200k steps, batch size 512, LR warmup 0→1e-4 then decay to 0 over remaining 195k steps, AdamW; context window 256 during training, 512 at inference; auxiliary objective p=0.25 (text) / 0.2 (config); TPUv4 VM 8 cores. Ablation configs: `sat_*_only_clean.json` (no corruptions), `sat_*_no_ll.json` (no lookahead), `configs/SM/sat_sm_*_no-pretraining.json`, `-only_clean` (§A.1 Table 7/8 ablations).
- Pretraining corpus: tokenized once with `xlm-roberta-base` tokenizer; blocks truncated/padded to 256 (collate in `train.py:118-169`); data from `load_dataset("markus583/mC4-TEST")` (`train.py:317`).
- Training time is not stated in the paper (only hardware: TPUv4-8 for SaT, TPUv3-1 for LoRA, single A100 for SaT+SM — §A.2 "Computing infrastructure").

**Supervised Mixture (SaT+SM) — `wtpsplit/train/train_SM.py` verified:**
- Data selection per language (lines 50-111): UD train if available, else OPUS100 train, else NLLB (`nllb`); languages with "-" or "_" (code-switching) are excluded ("we only train on monolingual data in SM"); small datasets upsampled to ≥10k sentences via repetition (lines 60-87). Paper §A.2: NLLB fallback used for ceb, jv, mn, yo (10k sentences each).
- Three equally-weighted variants per language: `"uncorrupted"`, `"corrupted-asr"` (lowercase + remove all punct tokens — `extract_all_data.py:80-113`: MosesTokenizer token-wise punct removal, fallback char removal, lowercase), `"corrupted-social-media"` (`extract_all_data.py:116-137`): per sentence, remove all punct chars w.p. 0.5, lowercase w.p. 0.5, then per punctuation char duplicate with geometric count (`while random.random() < 0.5: count += 1; sentence.replace(punct, punct * count)` — so k copies with P(k)=0.5^(k+1), k≥0); PLUS during packing, w.p. 0.1 a sentence ending in punctuation is joined with a swapped separator (" " ↔ "" — `train_SM.py:182-187`), implementing the paper's "join sentences without a whitespace w.p. 0.1".
- Packing (`train_SM.py:223-291`): sentences packed into blocks of `block_size=256` (minus 4 tokens), each block padded with pad tokens, labels = 1 on the token containing each sentence's last character and on the chunk-final token, -100 on padding (lines 174-220). `"corrupted-social-media"` blocks add each next sentence only w.p. 0.5 (`p_add_to_block = 0.5`, the geometric "s sentences per block" of the paper); others pack to fullness.
- Batching: `DistributedRoundRobinBatchSampler`/`RoundRobinSampler` round-robin over per-(language, variant) datasets with `reinit=True`, i.e., one batch drawn per dataset cycle = uniform sampling across languages AND across the 3 corruption variants (`train_SM.py:408-506`) — matches paper §A.2 "uniformly sample batches of sentences from a single language and evenly sample batches corrupted with one of the three corruption schemes".
- Hyperparameters (`configs/SM/sat_sm_3l.json`, `sat_sm_12l.json`): `max_steps=20000`, `learning_rate=3e-5`, `warmup_steps=500` (paper: warmup 500 steps then linear decay for another 19,500), `per_device_train_batch_size=128`, `weight_decay=0.01`, `block_size=256`, `lim_lookahead=false`, `no_sm_corruption=false` (ablation flag). Model loaded with `num_labels=1, ignore_mismatched_sizes=True` (`train_SM.py:167-171`). Eval-during-training threshold fixed at 0.25 (`train_SM.py:337-339`); inference default 0.25 (`__init__.py:1227-1228`).
- Which SM data got corruption: corruption is applied to the TRAIN splits of the SM corpora at data-prep time (`extract_all_data.py` writes both clean and corrupted train variants per dataset); the mixture also includes clean text (1/3 of batches).

**LoRA (SaT+LoRA) — `wtpsplit/train/train_lora.py` + `configs/lora/*.json`:**
- `lora_3l.json` / `lora_12l.json`: `model_name_or_path: segment-any-text/sat-{3l,12l}`, `"adapter_config": "lora[r=16,alpha=32,intermediate_lora=True]"` (query, value and intermediate/MLP LoRA; matches paper §A.2 "query and value matrices … as well as the intermediate layer … r=16, a=32"), `learning_rate=3e-4`, `num_train_epochs=30`, `warmup_ratio=0.1`, `subsample=10000` (paper: "the respective training set using max. 10,000 sentences"), `auxiliary_remove_prob=0.0`, `do_auxiliary_training=false`, `train_adapter=true`, block_size 256; lyrics config uses `block_size=512`, `eval_stride=256`, sat-12l base (verse segmentation uses NO-limited-lookahead SaT because future verses are informative — paper §A.2; the lyrics adapter repo is `sat-12l-no-limited-lookahead`).
- Threshold additionally tuned on the LoRA training data if >512 sentences (paper §A.2); when a LoRA adapter is active at inference, wtpsplit's default threshold becomes 0.5 (`__init__.py:1225-1226`). Task head is kept during LoRA training for stability (paper §4.2 fn. 5; head weights saved in `pytorch_model_head.bin`, loaded via `head_config.json` per `__init__.py:733-795`).
- `adapters==0.2.1 --no-dependencies` recommended in README for training.
- Sample-efficiency: SaT+LoRA beats WtP-PUNCT with as few as 16 sentences and beats plain SaT from 16 sentences (paper §6 Fig. 3).

**85 languages + defaults:** the 85 ISO codes are in `README.md`/`README_WTP.md` and `wtpsplit/data/language_info.csv` (which also drives `SEPARATORS` via the `no_whitespace` column, `utils/__init__.py:62-66`). Default thresholds (2.2.2 code): 0.5 LoRA / 0.25 sm / 0.01 no-limited-lookahead / 0.025 otherwise (`__init__.py:1218-1231`); WtP-style newline threshold 0.01 (`__init__.py:546-547`).

### Inferences
- A distillation of SaT into a smaller student can reuse stage-1 (mC4-TEST public; corrupt_training public) and/or stage-2 (SM data = UD/OPUS100/NLLB train splits + two corruption functions public) exactly as the authors did; the only non-public artifact is their assembled `all_data_11_05-all.pth`, whose construction is fully specified by `extract_all_data.py` (+ paper tables 10-13, 15 for splits/sizes).
- Budget estimate (arithmetic, not a source claim): 200k steps × 512 × 256 tokens ≈ 26.2B subword-token slots; since average mC4 paragraphs are much shorter than 256 tokens, the model sees roughly 100M paragraph draws from the 312M-row corpus — i.e., well under one pass on average, but many epochs over the uniform per-language slices.
- For a "smaller student" the paper's own size ablation (Table 9 / §A.1 "Effect of model size": even 1-layer SaT variants beat WtP on code-switching; 12-layer is best overall) justifies distilling to 1-3 layers.

### Gaps
- WtP-paper-specific training details (Canine-S backbone, TPUv3-8, 85 languages, WtP-PUNCT mixtures) are taken from the SaT paper §2.2, `README_WTP.md` ("We trained on a TPUv3-8"), and code (`evaluation/adapt.py`), NOT re-verified against arXiv 2305.18893 directly.
- Exact training wall-clock time, TPU v4 core count details beyond "TPUv4 VM with 8 cores", and bf16/fp16/bf16-vs-fp32 precision policy are not documented anywhere public (config has `fp16: false`; TPUs typically default to bf16 — unverified).
- Whether SaT+SM's 20k steps are per-size model or shared schedule (configs identical for 3l/12l: same max_steps) — likely both; unverified beyond configs.

---

## Key Question 5: Can a custom model plug into wtpsplit's evaluation code? Simplest faithful way to get SaT-paper-comparable numbers?

### Takeaway
Yes, at two levels. (a) If your model is a HF `AutoModelForTokenClassification`-compatible XLM-R stack emitting per-token newline logits, you can register `wtpsplit.models` and pass the model object into `SaT(model_name_or_model=...)`'s `PyTorchWrapper` path or call `extract()` directly; the eval scripts only need `model(input_ids, attention_mask)["logits"]` + `model.config`. (b) If your model only produces sentences, the entire metric path is 3 functions (`get_labels`, `evaluate_sentences`, `preprocess_sentence`) with zero model dependency — the simplest faithful protocol is to rebuild the eval data via the data_acquisition scripts, segment the joined texts, and call `evaluate_sentences(lang, gold_sentences, predicted_sentences, exclude_every_k=10)`.

### Cited Findings
- **Model-object pathway:** `SaT.__init__` (2.2.2) accepts only string/Path, but `WtP.__init__` accepts an in-memory model object (`WTPSPLIT/__init__.py:211-215, 922-926`: `self.model = model_name_or_model` when not a path, wrapped nowhere — it must already behave like the wrapped interface). `PyTorchWrapper` simply forwards `model(...)` and `.config` (`extract.py:104-112`); `extract(..., model, ...)` calls `model(attention_mask=..., input_ids=...)["logits"]` (`extract.py:376-379`) and — for subword models — later maps token logits to characters with `token_to_char_probs(..., special_tokens, offsets_mapping)` (`__init__.py:1041-1063`). So the minimal custom-model interface is: a callable returning `{"logits": [batch, seq, num_labels]}` with the newline head at `Constants.NEWLINE_INDEX = 0` (num_labels may be 1), plus `.config`.
- **Transformers pathway (README "Load a SaT model in HuggingFace transformers"):** `import wtpsplit.models; AutoModelForTokenClassification.from_pretrained(...)` — the custom model classes `SubwordXLMRobertaModel`/`SubwordXLMForTokenClassification` are registered by `wtpsplit/configs.py`/`wtpsplit/models.py` (registered for AutoConfig in `__init__.py:191, 709`).
- **Sentence-level pathway (model-agnostic):** `evaluate_sentences(lang_code, gold_sentences, predicted_sentences, exclude_every_k=10)` — only requires your predictions to be a character-preserving re-segmentation (`assert len(text) == len("".join(predicted_sentences))`, `evaluation/__init__.py:50`); all built-in baselines (punkt/spacy_dp/spacy_sent/pysbd/ersatz) go through `reconstruct_sentences(...)` to guarantee this (`evaluation/__init__.py:340-345, 426-433`; driver `intrinsic_baselines.py:75-101`). Driver-level reference implementation: `intrinsic_baselines.py` iterates `{lang: {dataset: {"data": [sentence, ...]}}}` from a `data/all_data.pth` torch dump (format documented in README "Adapt to your own corpus via LoRA" and intrinsic_ted.py:56-68).
- **Threshold rule for a new model:** to be comparable with SaT's tables you must fix ONE constant threshold a priori (0.025 for a lookahead model, 0.01 otherwise, 0.25 for sentence-supervised), NOT tune on test; only SaT+LoRA/WtP-T/WtP-PUNCT tune on *train* data. (If your model outputs probabilities, threshold them; predictions are wherever prob > threshold.)
- **Result-JSON ground truth:** repo `wtpsplit/evaluation/evaluation_results/main/*.json` (one per model) + `short/*.json` + `lyrics/*.json` contain the authors' own raw numbers to diff against.

### Inferences — simplest faithful recipe for an external model (per main-table cell)
1. Rebuild eval data: UD v2.13 test conllu (per Table 15 treebank names), HF `opus100` test split (filter identical parallel pairs), ersatz-test-suite segmented test files (per `ERSATZ_TEST_DATASETS`); `preprocess_sentence` each sentence.
2. For each (dataset, language): `text = Constants.SEPARATORS[lang].join(sentences)`; run your segmenter on `text` (language-blind); repair whitespace with `reconstruct_sentences` if needed.
3. Score with `evaluate_sentences(lang, sentences, predicted, exclude_every_k=10)`.
4. Average per language over its available datasets; macro-average over the 81 train+test languages (enumerate `stat_tests/main_table_mean/`).
5. For noisy/short tables: speeches pairs via `intrinsic_ted.py` conventions (threshold we apply = your model's fixed threshold; perfect-pair proportion metric), SEPP-NLG via the official script, code-switching/tweets/legal/lyrics per their table-specific notes above.

### Gaps
- Since the flagship driver (`intrinsic.py`) is not public, subtle driver details (e.g., whether SaT's own rows used per-dataset best thresholds anywhere) can only be inferred from the released result JSONs; sanity-check one language of your pipeline against `evaluation_results/main/sat-3l.json`.

---

## Key Question 6: Inference details that matter for speed (block_size 512, stride 64, batching, overlap weighting, tokenizer, ONNX, paper speed settings)

### Takeaway
Default user-facing inference (`SaT.split`): block_size 512, stride 64, batch_size 32, `weighting="uniform"`, tokenizer `facebookAI/xlm-roberta-base`, char-level probabilities via offset mapping, thresholding at the family default. `extract()` slices long texts into stride-overlapping chunks and averages overlapping predictions (uniform or "hat" trapezoid weights, fp16 accumulation). ONNX: SaT models ship `model_optimized.onnx` on HF; `SaT(..., ort_providers=[...])` uses ONNX Runtime (~50% faster than PyTorch on an RTX 3090 per README); `torch.compile` via `optimize(backend="inductor")` and NVIDIA AITune are the newer optimization paths. The paper's speed figure used the default stride 64 on 1,000 Ersatz sentences (10 runs) on a consumer GTX/RTX 2080 Ti + AMD EPYC 7402P.

### Cited Findings
- Defaults: `SaT.split(..., threshold=None, stride=64, block_size=512, batch_size=32, pad_last_batch=False, weighting="uniform", ...)`, and `SaT.predict_proba(..., stride=256, block_size=512, batch_size=32, weighting="uniform")` (`WTPSPLIT/__init__.py:1092-1101, 953-964`). `WtP.split` uses the same stride 64/block 512 (`__init__.py:410-415`).
- Chunking & averaging (`extract.py:208-391`): texts "sliced into partially overlapping chunks by moving forward by a `stride`" (comment at line 226); `num_chunks = ceil((length - block) / stride) + 1` (line 260); block_size = `min(max_block_size, max(text_lengths))` (line 250). Overlap averaging: `weights` uniform = ones, "hat" = `1 - |linspace(-(1-1/B), 1-1/B, B)|` (lines 343-348); accumulations `all_logits[x] += weights[:n] * chunk_logits` and `all_counts[x] += weights[:n]`, then `logits / counts` in fp16 (lines 384-391). Language-adapter models (WtP-canine) require `lang_code`; SaT does not (lines 328-341).
- Tokenizer: `SaT.__init__` loads `AutoTokenizer.from_pretrained("facebookAI/xlm-roberta-base")` by default (`__init__.py:647`); token logits are converted to char logits via `token_to_char_probs` with `offset_mapping` (`__init__.py:1041-1063`); padding uses the pad token; empty texts yield -inf logits (`__init__.py:1037-1069`).
- `pad_last_batch=True` is required on TPUs (README Usage; also `extract.py:360-368` pads the final batch to fixed shape).
- `split_on_input_newlines=True` default additionally splits on input newlines since newlines are treated as spaces inside the model (`__init__.py:1103, 1326-1337`).
- Length-constrained segmentation (`min_length`/`max_length`, Viterbi/greedy, priors) is a v2.2+ feature unrelated to the paper (`wtpsplit/utils/constraints.py`, `priors.py`, README "(NEW! v2.2+)").
- ONNX: `SaT(..., ort_providers=["CUDAExecutionProvider", "CPUExecutionProvider"])` loads `model_optimized.onnx` from the model dir (`__init__.py:685-693`); `SaTORTWrapper` feeds `input_ids` int64 + fp16 attention mask and reads "logits" (`extract.py:83-101`). Exports via `scripts/export_to_onnx_sat.py` (LoRA merge supported); WtP-bert models use `model.onnx` via `BertCharORTWrapper` (char hashes; canine models not ONNX-exportable, README_WTP). README benchmark (RTX 3090, 1000 texts): PyTorch-GPU 144 ms vs ONNX GPU 94.9 ms for sat-3l-sm (~50% faster); install extras `wtpsplit[onnx-gpu]` / `[onnx-cpu]`.
- `optimize()` = `torch.compile` TorchInductor, `dynamic=True` by default; NVIDIA AITune auto backend selection via `wtpsplit[aitune]` (README "Faster PyTorch inference"; `extract.py:114-150`; `aitune_integration.py`). Extras and deps: PyPI metadata requires `transformers>=4.22.2`, `mosestokenizer`, `skops`, etc.; extras onnx-gpu/onnx-cpu/adapters/aitune (https://pypi.org/pypi/wtpsplit/json).
- Paper speed measurement (Figure 1/4 + §A.2): "the average time (10 runs) for variants with different sizes (L = #layers) to segment 1,000 sentences", on Ersatz, hardware = "a consumer-grade GPU, the Nvidia GTX 2080 Ti with an AMD EPYC 7402P CPU" (the paper writes "GTX 2080 Ti"); stride: "we use a default stride of 64 during evaluation" (§A.4 "Effect of stride", Figure 7 shows F1 vs time across strides). Speed claims: 3-layer SaT ≈ 0.5 s per 1000 sentences, "3 times faster than WtP" (§1; abstract: "threefold gain in speed over the previous state of the art"). Performance plateaus >3 layers for SaT; SM keeps improving to 12 (§6 Efficiency).

### Inferences
- The paper's speed figure almost certainly used the default PyTorch path with stride 64 (ONNX is never mentioned in the paper; ONNX support was added around wtpsplit v2.0.6-2.1). Not stated explicitly — treat "PyTorch, stride 64, batch 32, 1000 Ersatz sentences, GTX/RTX 2080 Ti" as the reproducible protocol and report your hardware alongside.
- When benchmarking a distilled student, match: block_size 512 / stride 64 / uniform weighting / batch 32 / fp16 ONNX vs fp16 PyTorch, and state the GPU; that covers both the paper's Figure-1 protocol and the README's ONNX protocol.

---

## Key Question 7: Follow-up work (2025-2026) — does anything change the SOTA or the evaluation?

### Takeaway
No new universal successor model from the SaT authors exists as of Nov 2026; the SaT authors' post-2024 output moved to other topics (AI-lyrics detection at ACL 2025 Findings / ISMIR 2025), and wtpsplit continues as a maintained library (PyPI releases through 2.2.2, Sep 2026) with feature (length constraints, torch.compile/AITune, ONNX) rather than model updates. A 2025-2026 wave of domain-specific/eval papers builds on SaT as baseline or preprocessing — clinical SBD via LoRA (ICHI 2025), DISRPT 2025 systems using SaT-3L, ancient-Hebrew segmentation (ALP 2025), low-resource spoken dialects and Arabic genre robustness (arXiv 2026) — none overturns SaT's multilingual SBA SOTA claim.

### Cited Findings
- wtpsplit release timeline from PyPI (https://pypi.org/pypi/wtpsplit/json): 2.0.0 2024-06-25 (SaT release), …, 2.1.7 2025-11-19, 2.2.0 2026-02-26, 2.2.1 2026-04-11, **2.2.2 2026-09-25 (latest)**. v2.2+ added length-constrained segmentation (README); v2.1.x added torch.compile/AITune and ONNX refinements. No new model families on HF (segment-any-text org model list = same sat-*/wtp lineup as 2024).
- SaT authors' 2025 publications are in other areas: "Double Entendre: Robust Audio-Based AI-Generated Lyrics Detection via Multi-View Fusion" (ACL 2025 Findings) and "AI-Generated Song Detection via Lyrics Transcripts" (ISMIR 2025) (markusfrohmann.com/publications). Frohmann is now a PhD student at the University of Toronto / Vector Institute advised by Colin Raffel (alphaxiv profile) — no announced segmentation successor.
- Clinical domain: "Improving Clinical Report Classification with Sentence Boundary Detection" (IEEE ICHI 2025, doi 10.1109/ichi64645.2025.00030) fine-tunes SaT with LoRA for Italian clinical text.
- DISRPT 2025 (MELODI system, aclanthology.org/2025.disrpt-1.2, Nov 9 2025) uses SaT-3L as the sentence splitter for discourse segmentation preprocessing ("we tested a recent, high-performing sentence splitter, SaT … chose the SaT-3L version").
- Ancient/historic Hebrew (ALP workshop 2025, "Automatic Text Segmentation of Ancient and Historic Hebrew") benchmarks SaT-12L-sm against Hebrew BERTs and LLMs; a Hebrew-BERT approach wins there.
- 2026 work: "Arabic Sentence Segmentation Across Genres and Punctuation Conditions" (arXiv 2606.08025, introduces AraSEG corpus) and "Linear Semantic Segmentation for Low-Resource Spoken Dialects" (arXiv 2605.06276) both use SaT as a baseline — evidence that SaT remains the reference multilingual splitter, while new robustness-oriented corpora are appearing in specific languages.

### Inferences
- For a 2026 paper claiming improvements, comparing against SaT-12l-sm/-3l-sm with the protocol in these notes remains the expected standard; the DISRPT/clinical/ALP papers show the accepted practice of using SaT with adapters rather than replacing it.
- Since 2.2.2 is both the installed and latest version, code paths above are the current protocol; nothing after publication changed scoring semantics (v2.2 changes are additive: constraints/priors/get_threshold helpers).

### Gaps
- I found no dedicated 2025-2026 "universal SBD SOTA" paper (nothing beating SaT on its own benchmark suite). Absence of evidence only — a publication could exist that my searches missed, especially in non-English venues.
- No wtpsplit changelog exists in the repo (RELEASE.md is a one-liner); per-release deltas beyond README claims ("NEW! v2.2+") were not verified file-by-file.

---

## Appendix — Cross-check table of parent-session assumptions

| Parent-session claim | Verdict | Evidence |
|---|---|---|
| Positive class = "char followed by a boundary" | Essentially yes, with an off-by-one nuance: main eval places the positive label at the START char of the *next* sentence (cumsum incl. separator, +1 virtual end slot); the pairwise variant places it at the sentence's LAST char. Both equivalent as long as predictions share the convention. | `evaluation/__init__.py:23-40, 54-56`; `train/evaluate.py:108-110` |
| Thresholds "0.25 for -sm; 0.025 or 0.01 otherwise; verify in wtpsplit/__init__.py of 2.2.2" | Confirmed exactly; plus LoRA→0.5 default. | `WTPSPLIT/__init__.py:1218-1231` (v2.2.2) |
| Limited lookahead 48 tokens | Confirmed (48 total, split evenly over layers; disabled for SM). | `configs/sat_3l.json` `"lookahead": 48`; paper §3; `configs/SM/*` `lim_lookahead: false` |
| "Remove all casing and punctuation in 10% of samples" | Confirmed (`corrupt_entire_chunk_prob = 0.1`, strategy lowercases + strips all punctuation). | `configs/sat_3l.json`; `utils/__init__.py:231-258` |
| Moses path vs all-punctuation removal | Both exist: training-time "asr" strategy and eval-time corrupted sets use MosesTokenizer when available, else all-character removal. | `utils/__init__.py:184-216`; `data_acquisition/extract_all_data.py:80-113`; paper §A.2 |
| Aux punct objective | Confirmed, 109-token punctuation set (incl. `<unk>`), removal prob 0.25 (paper) vs 0.2 (released configs) — flagged discrepancy. | paper §A.5; `configs/sat_3l.json` |
| Prepared eval files released? | No — only raw sources + building scripts; authors' raw result JSONs are released. Pretraining mC4 corpus IS released (`markus583/mC4-TEST`, 312M rows/40.5 GB). | repo tree; HF dataset card |
| ONNX support | Yes, `model_optimized.onnx` on HF model repos, ~50% faster on RTX 3090 per README benchmark. | README; `__init__.py:685-693`; sat-3l-sm HF card (ONNX library tag) |
| wtpsplit releases after 2.2.2 | None as of 2026-11-26 (2.2.2, 2026-09-25, is latest). | PyPI JSON API |

**Primary sources used:** arXiv 2406.16678v2 HTML (https://arxiv.org/html/2406.16678v2, incl. Appendices A.1-A.5, Tables 1-32); wtpsplit GitHub repo main (tree SHA 3ef928c, README.md, README_WTP.md, configs/); installed wtpsplit 2.2.2 (`WTPSPLIT/` = `.venv/lib/python3.12/site-packages/wtpsplit/`: `__init__.py`, `evaluation/__init__.py`, `evaluation/intrinsic_baselines.py`, `evaluation/intrinsic_ted.py`, `evaluation/intrinsic_pairwise.py`, `evaluation/llm_sentence.py`, `evaluation/legal_baselines.py`, `evaluation/evaluate_sepp_nlg_subtask1.py`, `train/{train,train_SM,train_lora,evaluate}.py`, `data_acquisition/{extract_eval_data,extract_all_data,extract_sentences,extract_shared_task_data}.py`, `utils/__init__.py`, `extract.py`, `data/{punctuation.txt,punctuation_xlmr_unk.txt,language_info.csv}`); HuggingFace (segment-any-text/sat-3l-sm card, datasets/markus583/mC4-TEST card); PyPI JSON API for wtpsplit. Full fetched copies cached at `/home/richard/.local/share/opencode/tool-output/tool_2179a5364001fsK58Ulhlnm8az` (SaT paper) and `tool_2179bdd97001AmINRu23taGCEk` (PyPI JSON).

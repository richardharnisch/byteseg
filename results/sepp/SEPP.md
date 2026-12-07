# SEPP-NLG 2021 data: acquisition, conversion, verification, smoke tests

Status: DRAFT (numbers being filled in as pipelines complete)

## 1. Provenance: official source and downloads

SEPP-NLG 2021 = 1st Shared Task on Sentence End and Punctuation Prediction in
NLG Text, SwissText 2021; organizers Don Tuggener and Ahmad Aghaebrahimian,
ZHAW. Official site: https://sites.google.com/view/sentence-segmentation/

Official data share (SWITCHdrive, still public, no registration, no
password):

* Browser: https://drive.switch.ch/index.php/s/g3fMhMZU2uo32mf
* WebDAV (what we used): `curl -u "g3fMhMZU2uo32mf:" https://drive.switch.ch/public.php/webdav/<FILE>`

The registration form mentioned on the task page was only for receiving the
same link plus the leaderboard; nothing is blocked, all files below were
downloaded without registration. The share also contains
`sepp_nlg_2021_train_dev_data_v5.zip` (371,785,792 B) and
`sepp_nlg_2021_test_data_unlabeled_v5.zip` (106,563,087 B) — not downloaded:
`sepp_nlg_2021_data_v5.zip` is the complete, fully labelled data (superset,
uploaded to the same drive 8.6.2021), and the evaluation-period unlabeled zip
is superseded by the labelled one.

### Files downloaded into `data/sepp/raw/`

| file | size (bytes) | sha256 |
|---|---:|---|
| sepp_nlg_2021_data_v5.zip | 482,242,207 | 88ee3ef9de5023eca1b887016f808b19f3968eee578561654a2b71abefe62d5c |
| evaluate_sepp_nlg_2021_subtask1.py | 2,516 | 27bba7a6cef0b04b1df607da7fbc15a0846f0937eae35364d1873df6dfdb53e0 |
| evaluate_sepp_nlg_2021_subtask2.py | 3,086 | f1b419d32112ac3095f58a0f6eac0458ccba3703189ba9cbae5eda9bb57e228a |
| baseline_bert_sepp_nlg_2021.py | 6,813 | 2fe5e940fb0e7886c80cabbbb5665e8aaf63e2c714772f1788e7510b1935ddf3 |
| baseline_spacy_sepp_nlg_2021_subtask1.py | 3,873 | 2edaabf2a79f059559ecfa23087e58723c82b61d5863baa8ea394cfe4758b00f |
| SEPP-NLG 2021 Evaluation results.ods | 25,143 | b38917cf0ebc78c6de584f96f31b1f08adab213568773a2a72931e520defd5cb |
| sepp-nlg-2021-classification_reports.zip | 79,306 | 100ca80bd0cf6337e076ee346f834ac0862c5e008b24c5d7fc6c8a31fe81156f |

`sepp_nlg_2021_data_v5.zip` contains only TSV files (no README, no license
file): `sepp_nlg_2021_data/{en,de,fr,it}/{train,dev,test,surprise_test}/NNN.tsv`
— 19,109 TSVs in 16 language-split folders (19,130 entries including
directories).

Task description paper (data format reference):
https://ceur-ws.org/Vol-2957/sepp_paper1.pdf (CC BY 4.0), local copy at
`/tmp/opencode/sepp/sepp_paper1.pdf`, sha256
3d83aefb9401e2c252c1e6b52e0989b3b854b9aeeaf8ca29a15d7c3fe534a3ad.

### License / terms

* The archive and the share carry no license file; download is public.
  The task paper is CC BY 4.0; the organizers' code
  (https://github.com/dtuggener/SEPP-NLG-2021) is MIT.
* Task data = OPUS Europarl v8 XML (Koehn 2005 corpus, Tiedemann 2012 OPUS),
  lower-cased, punctuation removed, relabelled. Europarl (statmt.org) terms:
  "We are not aware of any copyright restrictions of the material. If you use
  this data in your research, please contact phi@jhu.edu."
  Attribution requested: Koehn (2005), Europarl; Tiedemann (2012), OPUS.
* Surprise test = TED2020 OPUS corpus (500 TED talk transcripts per
  language), same processing. TED content remains subject to TED's terms.
* All use here is local and non-redistributing: raw zips stay in
  `data/sepp/raw/`, derived token files are internal research artifacts.

## 2. File format of the official data (verified against the organizers' creation scripts)

* One document = one TSV file, named `<docid>.tsv` (integer ids).
* Each row: `token<TAB>label1<TAB>label2`.
  - token: lower-cased, all punctuation already removed from the token
    stream (the organizers' `create_shared_task_data.py` drops sentences
    containing any punctuation outside {'.', ',', '?', '-', ':', '!', ';'},
    and drops those symbols from the stream; sentences shorter than 3
    tokens and documents with fewer than 2 sentences were removed).
  - label1 = subtask 1: `1` on the final token of every sentence,
    else `0`. Sentence ends INCLUDE the final token of each document.
  - label2 = subtask 2: the punctuation emitted after the token
    (`0`, `.`, `,`, `?`, `-`, `:`; `!` and `;` were mapped to `.`).
* Documents are delimited by FILE boundaries only — within a file,
  sentences are concatenated without separators.
* The scorer aggregates label column 2 (index 1) of every file of a split.

Example from `en/surprise_test/1.tsv` (TED, id = TED talk "Dannielle
Hadley"):

```
dannielle	0	0
hadley	0	:
life	0	0
...
```

## 3. Converted format (this repo)

`data/sepp/<lang>/<split>/` for lang in {en,de,fr, it},
split in {train, dev, test, surprise_test} (`surprise_test` = the TED
"surprise" set):

* `text.txt` — all tokens of a document joined by single spaces, one
  document per line, blank line between documents, single trailing
  newline. Char dimensions = Python `str` positions.
* `gold.json` — sorted list of sentence-end offsets: the position after
  the last character of each token labelled `1` (end-exclusive). This is
  the same offset semantics as `microsplit.ud_text.segments_to_offsets`.
* `para.json` — sorted document-end offsets, same semantics (end of the
  last token of each document). Every para end coincides with a gold
  offset (documents end with sentence ends in SEPP).
* `tokens.json` — `[[start, end), ...]` char span of every token, in
  text order (stream-written, 100M+ entries total; load per split).
* `docs.json` — `[[tsv_name, n_tokens], ...]` per document, in text
  order; needed to write prediction TSVs with official file names.
* Invariants checked at conversion time (asserts in
  `scripts/sepp/convert.py`): tokens are non-empty and contain no
  whitespace/tab/newline characters, so `' '.join(tokens)` is exactly
  invertible (`split(" ")`); re-derived join equals the original token
  list; every gold offset is unique and equals a token end; recomputed
  document bases match the emitted text length.

Inverse function (used by any system for official scoring):
`scripts/sepp/to_tsv.py` → `sepp_io.offsets_to_tsv(split_dir, offsets,
out_dir)` writes `token<TAB>0|1` TSVs named exactly as the official files;
a token is `1` iff its end offset is in the predicted set. Offsets not
coinciding with a token end are reported as unmatched (they score as no
prediction). Then:

```
.venv/bin/python -I scripts/sepp/official/evaluate_sepp_nlg_2021_subtask1.py \
  data/sepp/raw/sepp_nlg_2021_data_v5.zip <lang> <split> <preds_root>
```

(official script, verbatim copy — sha256 identical to the downloaded
original — executed from `scripts/sepp/official/`).

## 4. Statistics per language/split (measured from the converted data)

| lang | split | documents | tokens | sentences | chars | avg sentence length |
|------|-------|----------:|-------:|----------:|------:|---------------------:|
| en | train | 3,063 | 33,779,095 | 1,406,577 | 198,764,780 | 24.0 |
| en | dev | 736 | 7,743,489 | 321,333 | 45,636,474 | 24.1 |
| en | test | 944 | 10,039,222 | 420,446 | 59,001,668 | 23.9 |
| en | surprise_test | 500 | 1,081,910 | 67,446 | 5,709,138 | 16.0 |
| de | train | 2,492 | 28,645,112 | 1,308,508 | 204,152,281 | 21.9 |
| de | dev | 623 | 6,358,683 | 291,443 | 45,341,729 | 21.8 |
| de | test | 778 | 9,575,861 | 436,139 | 68,148,995 | 22.0 |
| de | surprise_test | 500 | 979,982 | 73,278 | 6,191,451 | 13.4 |
| fr | train | 2,663 | 32,690,367 | 1,236,504 | 195,719,388 | 26.4 |
| fr | dev | 657 | 8,781,593 | 332,330 | 52,581,829 | 26.4 |
| fr | test | 870 | 11,297,534 | 429,210 | 67,575,771 | 26.3 |
| fr | surprise_test | 500 | 1,143,911 | 72,156 | 6,252,583 | 15.9 |
| it | train | 2,714 | 28,167,993 | 1,132,554 | 182,290,405 | 24.9 |
| it | dev | 685 | 7,194,189 | 290,089 | 46,561,886 | 24.8 |
| it | test | 884 | 10,193,542 | 410,915 | 65,996,339 | 24.8 |
| it | surprise_test | 500 | 985,448 | 70,459 | 5,752,075 | 14.0 |
| **total** | | **19,109** | **198,657,931** | **8,299,387** | **1,255,676,792** | 24.0 |

Sentences == label-1 tokens (gold offsets) in every split; documents == paragraphs.

Cross-checks against the task description paper (all exact):
- Train: en 1'406'577 sentences / 33'779'095 tokens; de 1'308'508 / 28'645'112;
  fr 1'236'504 / 32'690'367; it 1'132'554 / 28'167'993 (Table 2) — all match.
- en test: 9'618'776 label-0 + 420'446 label-1 = 10,039,222 tokens (text) — match.
- en surprise: 1'014'464 label-0 + 67'446 label-1 = 1,081,910 tokens, avg
  sentence length 16.0 (paper: 16) — match. Same counts appear in the
  official classification reports (support 1,081,910 / 67,446).
- Note on the "German test set ~6.4M tokens" figure: NOT confirmed. The
  official German test measured here has 9,575,861 tokens in 778 documents.
  (de dev has 6,358,683 tokens, possibly the origin of that figure.)

### Fixed subsample of test documents for slow systems

`data/sepp/<lang>/test_subsample_300k.json`, written by
`scripts/sepp/subsample.py` (seed 2021, target >= 300,000 tokens,
see JSON 'rule' field). Selection: shuffle the canonical document order
with `random.Random(2021)`, take documents until the cumulative token
count first reaches >= 300k, keep those document ids (canonical order).
The official scorer cannot score subsets (it expects one prediction file
per official TSV), so the subsample is for development only; headline
numbers use full splits.

## 5. Round-trip verification: gold offsets -> TSVs -> official scorer -> F1 = 1.0

Command (all 16 splits, ran it as two invocations for en+de and fr+it):

```bash
.venv/bin/python -I scripts/sepp/roundtrip.py \
  --data-root data/sepp --official-zip data/sepp/raw/sepp_nlg_2021_data_v5.zip \
  --log-dir results/sepp/roundtrip            # [--langs en de] then [--langs fr it]
```

Per split: load gold.json -> `sepp_io.offsets_to_tsv` writes prediction TSVs ->
run the OFFICIAL `evaluate_sepp_nlg_2021_subtask1.py` (verbatim copy) ->
compare. Also recomputed exact label equality from the official zip.

**Result: F1 = 1.00 on every one of the 16 splits, and predicted token labels
are IDENTICAL to the official gold labels everywhere.** Official scorer rows
(precision/recall/F1/support of class 1, parsed from
`results/sepp/roundtrip/official_<lang>_<split>.txt`):

| lang | split | official P | R | F1 | support (== label-1 tokens) |
|---|---|---:|---:|---:|---:|
| en | train | 1.00 | 1.00 | 1.00 | 1,406,577 |
| en | dev | 1.00 | 1.00 | 1.00 | 321,333 |
| en | test | 1.00 | 1.00 | 1.00 | 420,446 |
| en | surprise_test | 1.00 | 1.00 | 1.00 | 67,446 |
| de | train | 1.00 | 1.00 | 1.00 | 1,308,508 |
| de | dev | 1.00 | 1.00 | 1.00 | 291,443 |
| de | test | 1.00 | 1.00 | 1.00 | 436,139 |
| de | surprise_test | 1.00 | 1.00 | 1.00 | 73,278 |
| fr | train | 1.00 | 1.00 | 1.00 | 1,236,504 |
| fr | dev | 1.00 | 1.00 | 1.00 | 332,330 |
| fr | test | 1.00 | 1.00 | 1.00 | 429,210 |
| fr | surprise_test | 1.00 | 1.00 | 1.00 | 72,156 |
| it | train | 1.00 | 1.00 | 1.00 | 1,132,554 |
| it | dev | 1.00 | 1.00 | 1.00 | 290,089 |
| it | test | 1.00 | 1.00 | 1.00 | 410,915 |
| it | surprise_test | 1.00 | 1.00 | 1.00 | 70,459 |

Exact tp/fp/fn confirm: fp = fn = 0 per split. Machine-readable outputs:
`results/sepp/roundtrip/roundtrip_summary.json` (per-split: exact F1, label
identity, timings) and `results/sepp/roundtrip/official_report_rows.json`.
Timings (single-threaded, heavily loaded machine, not benchmark-grade):
TSV regeneration 1-36 s per split, official scorer 11-380 s per split.

This proves the round trip is exact: any system producing char offsets for
our converted text can be scored against the official gold with the official
scorer via `scripts/sepp/to_tsv.py` alone.



## 6. Smoke test: wtpsplit SaT("sat-3l-sm") on the en TED surprise set

Run: `scripts/sepp/run_sat_en_ted.py` (.venv, wtpsplit 2.2.2, torch 2.7.1+cpu,
torch threads = 2). Input: data/sepp/en/surprise_test/text.txt, document by
document (500 docs, 1,081,910 tokens, 67,446 gold sentence ends). Predicted
segments are mapped to offsets with
`src/microsplit/ud_text.py::segments_to_offsets` (strict, same offsets
semantics as gold), converted to official TSVs with the inverse function, and
scored with the official scorer on the official zip.

Threshold used: "the default" = `model.split(content)` without arguments.
In wtpsplit 2.2.2, `SaT._split` picks the model-family default: **0.25 for
"-sm" models** (do not confuse with the WtP class's 0.01 paragraph-era
fallback, or with the SaT paper's internal SEPP protocol threshold 0.025 at
subword level — see the sweep below).

**Results (default threshold 0.25):**

- 94,822 predicted segments / 94,822 predicted token-end offsets
  (3 predicted offsets did not coincide with a token end, as reported by
  to_tsv; dropped for scoring, like every mid-word boundary would be).
- Official scorer (printed): **precision 0.55, recall 0.77, F1 = 0.64**
  (`results/sepp/sat_en_ted/official_scorer.txt`).
- Exact: tp=51,819 fp=43,000 fn=15,627 → P=0.5465, R=0.7683, **F1=0.6387**.
- The over-segmentation (94,822 ends vs 67,446 gold) is a property of the
  default threshold on this unsegmented, unpunctuated TED material.
- Wall time: model load 3.3 s (weights cached), inference 7,803.7 s,
  official scorer 12.2 s. Timing measured while the machine ran other heavy
  jobs (load average ~10-13 on 12 cores; one foreign 3+ thread job), i.e.
  NOT benchmark-grade (PLAN.md: speeds only on an idle machine).

Reference points (paper "Segment Any Text", arXiv 2406.16678, Table 3, all
12-layer models with their own token-level protocol): SaT en 73.4, SaT+SM en
79.7; shared task winners: htw+t2k 77, OnPoint 80, Unbabel 83. Our sat-3l-sm
(3 layers) F1 0.64 sits below those as expected for the smaller model; the
experiment validates the pipeline, it is not a SaT-paper reproduction.

Threshold sweep (single inference pass, same code path as `SaT.split`, then
official scoring per threshold):

SEE_RESULTS_SWEEP

Run records: `results/sepp/sat_en_ted/run.json` (default),
`results/sepp/sat_en_ted_sweep/run.json` (sweep),
`results/sepp/sat_sweep_run.log`.



## 7. Smoke test: deepmultilingualpunctuation (SEPP-NLG 2021 winner family) on en TED

The task named model **`oliverguhr/fullpunctuation`, which does not exist on
the Hugging Face hub** (queried 2026-11-25; "Invalid username or password").
The package `deepmultilingualpunctuation` (Guhr et al., the SEPP 2021 winner
team "htw+t2k", paper: "FullStop", sepp_paper4.pdf) defaults to
**`oliverguhr/fullstop-punctuation-multilang-large`** (MIT license, XLM-R
large token-classification head, labels `0 , . ? : -`), trained on SEPP-NLG
Europarl data. That default is the actual SEPP-NLG 2021 winner model and is
what we ran.

Local executability: YES.
- own venv `envs/fullpunct` (python 3.11.13), `torch 2.7.1+cpu`,
  `transformers 4.51.3` (mirrors the pinned main .venv; the package is
  incompatible with transformers v5 because of the removed
  `grouped_entities` pipeline argument), `deepmultilingualpunctuation 1.0.1`.
- Inference protocol: `PunctuationModel().predict(words)` document by
  document (words = our tokens), 2 torch threads; the package chunks into
  230-word blocks with 5-word overlap; word count and text equality checked
  per document (500/500 passed).

Derivation of sentence ends: token predicted label in {'.', '?', '!'} →
sentence end → token-end char offset → `sepp_io.offsets_to_tsv` → official
scorer. (This model cannot predict '!' or — the corpus maps '!' and ';' to
'.' — so effectively {'.', '?'} are used.)

**Results on data/sepp/en/surprise_test (500 docs, 1,081,910 tokens):**

- 60,325 tokens predicted as sentence ends (gold: 67,446).
- Official scorer (printed): **precision 0.83, recall 0.74, F1 = 0.78**
  (`results/sepp/fullpunct_en_ted/official_scorer.txt`).
- Exact: tp=50,048 fp=10,277 fn=17,398 → P=0.8296, R=0.7420, **F1=0.7834**.
- Reference: the official winner run of this model family ("htw+t2k
  fullstop multilang", SEPP-NLG 2021 results spreadsheet and
  classification reports) scored en surprise P=0.85, R=0.70, F1=0.77. Our
  reproduction (0.83/0.74/0.78) matches within reproduction tolerance.
- Wall time: load + inference 2026-11-25 01:40:59 -> 17:44:00 = **16 h 03 m
  wall clock**, on a machine whose 12 cores ran at sustained load average
  11-13 from other jobs; the process received only a small CPU share. NOT
  benchmark-grade (PLAN.md: speeds only on an idle machine). The official
  scoring step itself took ~12 s.

Run record: `results/sepp/fullpunct_en_ted/run.json`,
`scripts/sepp/run_fullpunct_en_ted.py`,
`scripts/sepp/score_saved_preds.py` (final scoring; the in-run scorer
invocation initially failed because the model venv lacks scikit-learn — the
official scorer must run with the main .venv python; fixed in the script).



## 8. Reproduction commands

All commands run from `sat-cascade/`. Scripts that read downloaded/untrusted
data use only the standard library and are run with `python -I`.

```bash
# 1. Download + extract official files (SWITCHdrive WebDAV, public)
bash scripts/sepp/download.sh          # writes data/sepp/raw/ and data/sepp/extracted/

# 2. Convert all 16 splits into the in-repo format
#    (~12 min single-threaded; writes data/sepp/{en,de,fr,it}/{train,dev,test,surprise_test}/
#     and results/sepp/stats/<lang>_<split>.json)
.venv/bin/python -I scripts/sepp/convert.py \
  --indir data/sepp/extracted/sepp_nlg_2021_data_v5/sepp_nlg_2021_data \
  --outdir data/sepp --statsdir results/sepp/stats

# 3. Subsample of test documents for slow systems (~300k tokens/lang)
.venv/bin/python -I scripts/sepp/subsample.py --data-root data/sepp

# 4. Statistics table
.venv/bin/python -I scripts/sepp/stats.py --statsdir results/sepp/stats --out results/sepp/stats.md

# 5. Round-trip check on every split: gold offsets -> TSVs -> official scorer
#    (writes prediction TSVs into results/sepp/roundtrip/preds/ and the
#     official scorer output per split; asserts exact F1 = 1.0)
.venv/bin/python -I scripts/sepp/roundtrip.py \
  --data-root data/sepp \
  --official-zip data/sepp/raw/sepp_nlg_2021_data_v5.zip \
  --log-dir results/sepp/roundtrip

# 6a. Smoke test: SaT sat-3l-sm on the en TED surprise set (~2 threads)
.venv/bin/python scripts/sepp/run_sat_en_ted.py

# 6b. Smoke test: deepmultilingualpunctuation on the en TED surprise set
#     needs the dedicated env (torch 2.7.1+cpu, transformers 4.51.3, deepmultilingualpunctuation 1.0.1)
envs/fullpunct/bin/python scripts/sepp/run_fullpunct_en_ted.py
```

The dedicated env was created with:

```bash
uv venv envs/fullpunct --python 3.11
uv pip install --python envs/fullpunct/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python envs/fullpunct/bin/python deepmultilingualpunctuation==1.0.1 transformers==4.51.3
```

(The main `.venv` was not modified; its wtpsplit 2.2.2 / torch 2.7.1+cpu /
transformers 4.51.3 are unchanged.)


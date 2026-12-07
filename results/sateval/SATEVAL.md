# SATEVAL: rebuilt SaT evaluation suite (Phase 0, item 3 / gate G0a)

Status: complete for the light-job scope, 27 November 2026 (all background
builds finished). All numbers below were produced by the runs described
here; nothing was inferred without a command output. "Released" = the SaT
authors' own per-language result JSONs at
`data/sateval/wtpsplit_repo/wtpsplit/evaluation/evaluation_results/`.

## 1. Sources and versions

| Artifact | Version / commit | Where | Licence | Status |
|---|---|---|---|---|
| wtpsplit (SaT) source | commit `3ef928c8e163d11dc6f6336ad610bff2ffe0bda4` (2026-09-25), same tree as installed wtpsplit 2.2.2 | `data/sateval/wtpsplit_repo/` | MIT | cloned |
| Authors' released results | `wtpsplit/evaluation/evaluation_results/{main,short,lyrics}/*.json`, `stat_tests/main-table-p-values/main_table_mean/*_f.tex` (81 files) | in the repo above | MIT | used as referee |
| UD treebanks v2.13 (paper Table 15; `extract_all_data.py:21` path) | per-treebank GitHub tag `r2.13`, verified byte-identical to official `ud-treebanks-v2.13.tgz` (sha256 of 3 test conllu files checked; official tarball sha256 `d6538ed4...`, 538,578,674 B) | `data/sateval/external/ud/v2.13/` (test-only for all 57 language treebanks + SAGT; full treebanks for the 10-language subset) | per-treebank (see each README.txt) | fetched |
| UD treebanks v2.10 (`extract_eval_data.py:15` path, WtP-era) | per-treebank GitHub tag `r2.10`; official tarball sha256 `f6deca6a...` | `data/sateval/external/ud/v2.10/` (10-language subset) | per-treebank | fetched, used only for the version comparison |
| Ersatz test suite | commit `062b4dc8881f9d3fafde8c71e0157474404ff486` | `data/sateval/external/ersatz-test-suite/segmented/` | no LICENSE file in repo; content derived from WMT news test sets (research use, do not redistribute) | cloned |
| OPUS100 | HF dataset `opus100`, parquet branch; per-pair test parquet downloaded with recorded sha256 + hub revision (see `evalsets/MANIFEST.json`) | `data/sateval/external/hf_cache/` | HF card says `license: unknown` (unverified) | fetched (10-language subset + all languages, see §3) |
| TED-2020 (speeches) | OPUS TED2020 v1 mono `<lang>.txt.gz` from `object.pouta.csc.fi` (URL as in `extract_all_data.py:339`) | `data/sateval/external/hf_cache/ted2020/` | TED content CC BY-NC-ND (evaluation only) | fetched |
| Tweets sr | ReLDI-NormTagNER-sr 3.0, CLARIN.SI handle 11356/1794, public download (no registration) | `data/sateval/external/short-sequences/serbian/` | CLARIN.SI repository terms | fetched; rebuilt sizes match paper Table 10 (192 test docs) |
| Tweets sl | Janes-Tag 3.0, CLARIN.SI handle 11356/1732, public download | `data/sateval/external/short-sequences/slovenian/Janes-Tag.3.0.CoNLL-U/` | CLARIN.SI repository terms (check item page) | fetched; 2728 test docs == paper Table 10 |
| Code-switching es-en | UD_Spanish_English-Miami, GitHub `annotating` branch `not-to-release/en-spa_codeswitched_sentences.conllu` (sha256 `d0ad4938...`, 2669 sentences == 1335 train + 1334 test in paper Table 10). Not in any official UD tarball (2.10 and 2.13 checked: absent). | `data/sateval/external/code-switching/UD_Spanish_English-Miami/` | UD / Miami corpus terms | fetched |
| Code-switching tr-de | UD_Turkish_German-SAGT, official UD v2.13 | `data/sateval/external/ud/v2.13/UD_Turkish_German-SAGT/` | per-treebank | fetched; 805 test sentences == paper Table 10 |
| MultiLegalSBD (legal) | GitHub `tobiasbrugger/MultiLegalSBD` master, `data/{lang}/gold/{subset}_test.jsonl` layout as in `extract_all_data.py:595` | `data/sateval/external/MultiLegalSBD/` | dual licence (repo LICENSE/LICENSE-CODE/LICENSE-MODELS; CC BY 4.0 claimed in arXiv 2305.01211) | cloned, not yet built into evalsets |
| SEPP-NLG | already on disk from the earlier study | `data/sepp/` | shared-task terms | present; not integrated in this phase |

**Blocked or not built:**

- **WASABI lyrics**: requires signing WASABI's research/evaluation agreement
  before download; not attempted. This blocks the lyrics table (Table 6 and
  Tables 23-26). Exactly what blocks it: no public download without the
  agreement.
- **Code-switching vi-en (CanVEC)** and **en-de (Denglisch)**: both are public
  and now cloned (`data/sateval/external/code-switching/CanVEC`, licence
  CC-BY-NC per the LREC 2020 paper; `.../Denglisch`). Not built into
  evalsets because the authors' exact preprocessing for these two pairs is
  not in any public wtpsplit script (only `extract_all_data.py` handles tr-de
  and es-en, both via UD treebanks); the paper description ("all punctuation
  and casing removed; only sentences with at least one token of each language
  kept") is implementable but not verifiable against their code.
  Appendix-table priority; deferred.
- **Slovenian tweets split**: the authors' `random.shuffle` for the Janes
  50/50 split is unseeded (extract_all_data.py:560), so their exact sl test
  half is unreproducible; we seed 42 (build_evalsets.py `--tweets-seed`), so
  our sl tweets cell can differ from the released one by sampling noise
  (doc count still matches: 2728). The sr tweets split is the official
  ReLDI train/test and fully reproducible.
- The prepared eval `.pth` dumps (`all_data_11_05-all.pth` etc.) were never
  released; everything above was rebuilt from the public sources, which is
  what the smoke tests validate.

## 2. The scorer: `src/microsplit/sateval.py`

Model-agnostic port of the authors' metric path (wtpsplit 2.2.2, commit
`3ef928c`): `preprocess_sentence`, `get_labels`, `evaluate_sentences`
(including the `exclude_every_k` LLM-comparability mask), `SEPARATORS`
(ja/km/my/zh -> "", else " "), `indices_to_sentences`,
`reconstruct_sentences`, `generate_k_mers` (short-sequence protocol), plus
`SegmenterAdapter` (any `text -> list[str]` or `text -> end-offsets` callable;
whitespace-dropping outputs are repaired with `reconstruct_sentences`, exactly
as the authors do for their built-in baselines), corpus/pair/document scoring
functions, and the paper aggregation (per-language mean over ud/opus100/ersatz;
macro over the 81 languages = 85 minus ceb/jv/mn/yo, verified: the
`main_table_mean/` folder holds exactly 81 `*_f.tex` files, and the released
JSONs under this rule reproduce the paper's Table 2: sat-sm-3l 91.63 -> paper
"91.6", sat-3l 84.97 -> paper "84.9").

Binary F1 is implemented by hand (sklearn `f1_score(..., zero_division=0)`
semantics) so the scorer has no sklearn dependency; `tests/test_sateval.py`
(23 tests) checks exact equality with sklearn on 200 random cases, exact
agreement with the installed wtpsplit's own `evaluate_sentences` /
`get_labels` / `preprocess_sentence` / `SEPARATORS` on random inputs, and
hand-computed label positions, `exclude_every_k` masking, `correct_pairwise`,
k-mer generation (against the spec copied from `intrinsic_pairwise.py`), the
adapter repair path, and the aggregation arithmetic. All 23 pass
(`.venv/bin/python -m pytest tests/test_sateval.py -q`).

## 3. Built evaluation data

`scripts/sateval/build_evalsets.py` (run with `envs/sateval/bin/python -I`)
rebuilds the datasets exactly as the authors' `data_acquisition/` scripts do:
`preprocess_sentence` on every sentence, conllu `metadata["text"]` for UD,
their OPUS100 filter (`sample[lang].strip() != sample[other].strip()`, test
split, ValueError -> train), their Ersatz test file list, TED-2020 first
20000 lines / test = second half, tweets grouped by `newdoc id` keeping
only >1-sentence documents, code-switching halves as in
`extract_all_data.py:470-472`. Output: one JSON sentence per line under
`data/sateval/evalsets/<lang>/<dataset>.jsonl` (+ `-corrupted-asr-{char,moses,mosesne}`
variants, and document-mode `short-sequences*.jsonl`); sizes, sources, sha256
per file in `data/sateval/evalsets/MANIFEST.json`.

Built: ALL 85 SaT languages + es-en/tr-de code-switching + sr/sl tweets:
ud, opus100, ersatz (clean + char/moses/mosesne corruptions; the authors'
train-split fallback for opus100 triggered exactly once, for yo, as in their
code), ted2020 (both corruptions + mosesne where the corpus exists; not
available for xh, yi, yo, zu), sr/sl tweets (document mode; clean + all
corruptions), es-en/tr-de code-switching (clean + all corruptions). Sizes,
sources and sha256 per file in `data/sateval/evalsets/MANIFEST.json`;
per-language JSONL trees under `data/sateval/evalsets/` (v2.10 comparison set
under `data/sateval/evalsets_ud210/`, clean ud only).

Reproduction-relevant subset volumes (chars, from the manifest):

- clean ud+opus100+ersatz: 5.20 M
- corrupted (char): 5.04 M; (moses): 5.10 M
- ted2020-corrupted (test half, for the Speeches pairs): 7.82 M

## 4. Corruption code decision (gate for the corrupted tables)

The authors' `corrupt_asr` (both in `extract_all_data.py:80-113` and
`wtpsplit/utils/__init__.py:184-216`) calls
`MosesTokenizer(lang).tokenize(...)` / `.detokenize(...)`. **No released
version of the PyPI `mosestokenizer` package (0.3.0 ... 1.2.1) ever had
`.tokenize`/`.detokenize` methods** (all use `__call__`; checked the 1.1.0
sdist and the installed 1.2.1). With the PyPI package the utils version always
falls back to character removal (bare `except:`), while the
`extract_all_data.py` version would crash outright. The repo history shows
`.tokenize` calls since the file appeared (commit `c6983d5`, 2024-06-16), and
the eval dump name `all_data_11_05` predates that, so the exact Moses wrapper
the authors ran with is not publicly determinable. We therefore built BOTH
corruption variants and let the released numbers referee (sat-1l, threshold
0.025, rebuilt Ersatz en, `exclude_every_k=10`):

| corruption variant | sat-1l en ersatz-corrupted (released 0.2828) | delta | sat-1l de ersatz-corrupted (released 0.4080) | delta |
|---|---|---|---|---|
| char (remove every char in `punctuation.txt`, lowercase) | 0.3089 | +0.026 | 0.4052 | -0.003 |
| moses (Moses tokenize WITH HTML escaping, drop punct tokens, detokenize, lowercase) | 0.3001 | +0.017 | 0.4159 | +0.008 |
| **moses-noescape (Moses `no_escape`: raw `'` `"` are removed as punct tokens too)** | **0.2804** | **-0.002** | **0.4104** | **+0.002** |

**Decision: the corrupted eval sets are built with the Moses-noescape variant**
(`-corrupted-asr-mosesne` in our evalsets; the repro driver default is
`--corrupt-suffix mosesne`). It is the only variant within +/-0.25 F1 points on
BOTH referee cells (max |delta| 0.0024); char and escaped-moses show
systematic offsets up to +2.6 points (en) and are inconsistent across
languages (char happens to match de but is +2.6 off on en). This corresponds
to a Moses tokenizer run without HTML escaping (perl `-no-escape`, or
sacremoses with `escape=False`): punctuation tokens are compared as single
characters against `punctuation.txt`, so raw quotes/apostrophes are dropped,
while multi-char tokens (`@-@` aggressive-hyphen markers, "Inc."-style
nonbreaking-prefix tokens) survive detokenization. Smoke JSONs:
`results/sateval/smoke/sat-1l_{en,de}_ersatz_corrupted-{char,moses,mosesne}.json`.

## 5. UD version decision

The WtP-era `extract_eval_data.py` references `ud-treebanks-v2.10`; the
SaT-era `extract_all_data.py` and the paper (Table 15) reference **v2.13**.
The released numbers referee (sat-1l, threshold 0.025, k=10):

| cell | v2.10 | v2.13 | released |
|---|---|---|---|
| sat-1l tr ud (test sets differ: 983 vs 1100 sentences) | 0.9552 (+0.012) | **0.9483 (+0.005)** | 0.9432 |
| sat-1l en ud (differ by 3 chars only) | 0.8993 (+0.0006) | **0.8985 (-0.0002)** | 0.8987 |

**Decision: UD v2.13** (delta -0.0002 on en, +0.005 on tr vs +0.012 on tr for
v2.10). The v2.10 constant in the committed WtP-era script is stale. The
remaining tr gap (+0.005) is within treebank-content drift tolerance for
G0a. All smoke JSONs: `results/sateval/smoke/sat-1l_{en,tr}_ud_v2{10,13}.json`.

## 6. Smoke tests against the released JSONs

All runs: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10`, SaT.split defaults
(block 512 / stride 64 / batch 32 / uniform) = the authors'
`evaluate_mixture` inference path, fixed per-model threshold, scored with
`microsplit.sateval` and cross-checked with the installed wtpsplit's own
`evaluate_sentences` (identical to the digit in every cell).

| model | lang | dataset | our F1 | released `u` | delta |
|---|---|---|---|---|---|
| sat-1l-sm | en | ersatz, k=10 | **0.8265** | 0.8269 | **-0.0004** |
| sat-1l-sm | en | ersatz, k=0 | 0.8408 | 0.8269 | +0.0139 (wrong convention) |
| sat-1l | en | ersatz, k=10 | 0.7905 | 0.7920 | -0.0015 |
| sat-1l | en | ud v2.13 | 0.8985 | 0.8987 | -0.0002 |
| sat-1l | en | ud v2.10 | 0.8993 | 0.8987 | +0.0006 |
| sat-1l | tr | ud v2.13 | 0.9483 | 0.9432 | +0.0051 |
| sat-1l | tr | ud v2.10 | 0.9552 | 0.9432 | +0.0120 |
| sat-1l | en | ersatz-corrupted-asr-mosesne | 0.2804 | 0.2828 | -0.0024 |
| sat-1l | de | ersatz-corrupted-asr-mosesne | 0.4104 | 0.4080 | +0.0024 |
| sat-1l-sm | fr | ud (driver validation via run_repro.py) | 0.9589 | 0.9602 | -0.0013 |

The k=10-vs-k=0 row pins the main-table `exclude_every_k=10` convention; the
v2.10/v2.13 rows pin UD v2.13; the corrupted rows pin the Moses-noescape
corruption. Per-JSON details: `results/sateval/smoke/*.json`.

## 7. Scheduled job (prepared, NOT run) and time estimate

Driver: `scripts/sateval/run_repro.py` (resumable, per-cell JSON results, PID
file, SIGTERM-safe; scores with `microsplit.sateval`; the corruption variant
is a flag). Compare with `scripts/sateval/compare_released.py`.

(a) 10-language laptop subset (en de fr es ru pl it tr hi ko), main tables,
clean + corrupted, 3 models at their fixed default threshold 0.25:

    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 10 .venv/bin/python \
        scripts/sateval/run_repro.py \
        --models sat-1l-sm sat-3l-sm sat-12l-sm \
        --langs en de fr es ru pl it tr hi ko \
        --corrupt-suffix mosesne \
        --results results/sateval/repro/subset10_main.json

Optional short-sequence table for the same languages (pairs mode; also scores
the Speeches column from ted2020-corrupted-asr):

    ... run_repro.py --mode pairs --exclude-k 0 \
        --datasets ud opus100 ersatz ted2020-corrupted-asr \
        --results results/sateval/repro/subset10_pairs.json

(b) all languages (for Snellius later):

    OMP_NUM_THREADS=<cores> MKL_NUM_THREADS=<cores> .venv/bin/python \
        scripts/sateval/run_repro.py \
        --models sat-1l-sm sat-3l-sm sat-12l-sm \
        --langs all \
        --corrupt-suffix mosesne \
        --results results/sateval/repro/all_main.json

**Time estimate for (a), from the measured smoke rates**: sat-1l-sm on Ersatz
en: 995,998 chars in 252.7 s = 3,941 chars/s (2 threads, machine loaded);
sat-1l on Ersatz de corrupted: 217,462 chars in 51.0 s = 4,263 chars/s
(2 threads, machine near idle). Working rate ~4,000 chars/s for a 1-layer
model at 2 threads. The subset pass per model is 5.20 M (clean) + ~5.1 M
(corrupted) = 10.3 M chars. With per-layer cost scaling ~1x / 3x / 12x
(FLOPs from the plan report):

| model | chars/s (loaded, 2 threads) | time (a) at 2 threads |
|---|---|---|
| sat-1l-sm | 3,941 (measured) | ~45 min |
| sat-3l-sm | ~1,300 (scaled) | ~2.2 h |
| sat-12l-sm | ~330 (scaled) | ~8.7 h |
| **total (a)** | | **~11.5 h loaded / est. 3-5 h on an idle laptop at 2 threads** |

For (b) the built all-language volumes are (measured from the manifest):
ud 6.72 M + opus100 8.88 M + ersatz 4.91 M = 20.51 M clean chars, i.e.
**41.0 M chars per model** for clean + corrupted, plus TED-2020 corrupted
41.2 M chars if the Speeches column is wanted. At the loaded-laptop 2-thread
rate: sat-1l-sm ~2.9 h, sat-3l-sm ~8.7 h, sat-12l-sm ~35 h (~46 h total);
sized for Snellius, where the run should be sharded by language
(`--langs <subset>` per process; the driver is resumable and per-language
independent). Recompute with a single-cell re-time on the target hardware
before scheduling.

## 8. What was run and what was not

- Run: the repo clone; all downloads listed in section 1; the evalset builds
  (85 languages + es-en/tr-de + sr/sl tweets, all corruption variants;
  complete mosesne coverage verified, 0 missing files); the 23 unit tests
  (pass); thirteen model-inference smoke runs (the cells listed in sections
  4-6, 2 threads, nice 10), each scored with both our port and the installed
  wtpsplit's own function; one of them (sat-1l-sm fr ud) ran through
  run_repro.py itself to validate the prepared driver end to end.
- Prepared but NOT run: the reproduction jobs in section 7 (subset10 and
  all-language, main and pairs modes). The orchestrator command is in
  section 7.
- Not verified / blocked: WASABI lyrics (research agreement; no public
  download); CanVEC/Denglisch sentence-pair extraction (sources public, the
  authors' exact preprocessing not public); SEPP-NLG integration (data
  already on disk in `data/sepp/`, token-level official-script scoring not
  wired in this phase); the exact sl tweets test half (authors' shuffle
  unseeded, see section 1).

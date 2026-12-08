# DEVSETS: the development mirror of SaT's benchmark (Q25)

Status: complete, 8 December 2026. `data/sateval/devsets/` is the
development split the final-evaluation driver reads with `--split dev`
(`scripts/final_eval/run_eval.py`, `DEVSETS_ROOT`); every model choice is
made on it (D1, D14), and the final test tree
(`data/sateval/evalsets/`) is evaluated once per final configuration.

## 1. What was built

The same languages, datasets, file names, formats and corrupted variants
as `data/sateval/evalsets/`, from the corresponding DEVELOPMENT splits,
built by the same code (`scripts/sateval/build_evalsets.py --split dev`):

- **UD**: the `*-ud-dev.conllu` of the SAME UD v2.13 treebanks the test
  side uses (`data/sateval/external/ud/v2.13`), conllu
  `metadata["text"]` + `preprocess_sentence`, exactly as the test side.
- **OPUS100**: the pair's `validation` split (HF `opus100`, revision
  `805090dc28bf78897da9641cdf08b61287580df9`, the same revision as the
  test build) with the authors' filter
  (`row[lang].strip() != row[other].strip()`), NO fallback to train.
  Validation parquets are cached under `data/sateval/hf_home/` (232 KB).
- **Ersatz**: the test suite's dev files - the single file under
  `segmented/<lang>/` whose name has `dev` as a dot-separated component
  (e.g. `newscrawl.2019.dev.et`, `news-commentary-v15.dev.ar`,
  `wikimatrix.dev.km`), commit `062b4dc`.
- **Corrupted variants**: every variant the test side has
  (`-corrupted-asr-char`, `-corrupted-asr-moses`,
  `-corrupted-asr-mosesne`), produced from the dev clean sentences by
  the same functions, so clean and corrupted files are aligned sentence
  by sentence.
- **Not built**: TED-2020, tweets, code-switching (dropped from the main
  table by D4; the driver never reads them for the main tables).

**D14 filter** (docs/STATUS.md): before writing, every sentence whose
normalized form occurs in ANY benchmark file of the language is removed
from all variants of the dataset - the clean pass with
`microsplit.devsets.filter_selection_sentences` (eligible or short), plus
the same removal for indices whose CORRUPTED form matches a benchmark
norm (`normalize_eval_text` replaces punctuation with spaces while the
corruptions delete it, so a corrupted dev sentence can equal a corrupted
benchmark sentence without the clean forms matching; 34 such sentences
across 16 languages: az 1, bn 1, cy 6, fy 1, gd 3, kk 4, km 4, kn 3,
ku 2, ky 1, ne 1, ps 1, si 1, ta 1, te 2, zu 2). `assert_no_benchmark_overlap` runs on every written
file at build time, and an independent post-build pass re-verified all
548 files (137 clean + 411 corrupted): all overlap-free. Total: 246,008
clean dev sentences before the filter, 222,697 kept (18.04 M chars);
removed 23,311 = 6,269 eligible + 17,042 short + 34 by corrupted form.

## 2. Coverage and what is missing

All 85 SaT languages were attempted (the 20 Phase-1 languages first,
then the remaining 65). 137 clean cells were built: 48 UD + 76 OPUS100 +
13 Ersatz, 548 JSONL files (every clean cell with its three corrupted
variants), per-language sentence counts in section 4. Missing, with the
reason recorded in `devsets/MANIFEST.json` under `dev_missing`:

- **UD, no dev split (9 treebanks)**: official UD v2.13 provides no
  `*-ud-dev.conllu` (verified: HTTP 404 at the per-treebank GitHub tag
  `r2.13`): Albanian-TSA (sq), Bengali-BRU (bn), Cebuano-GJA (ceb),
  Galician-TreeGal (gl), Indonesian-PUD (id), Javanese-CSUI (jv),
  Kazakh-KTB (kk), Thai-PUD (th), Yoruba-YTB (yo). These languages have
  no UD dev cell.
- **OPUS100, no validation split (6 languages)**: the pair has a test
  split but no validation split at the pinned revision, and the dev
  build does not fall back to train: fr (fr-nl), hy (en-hy), mn (en-mn),
  nl (nl-ru), ru (ru-zh), yo (en-yo). (The test side's one train
  fallback, yo, therefore has no dev counterpart.)
- **Ersatz, no dev file (9 of the 22 languages with an Ersatz test
  cell)**: the suite provides only test files for cs, de, en, es, fi,
  fr, ru, tr, zh. (The suite's dev files cover ar, et, gu, hi, ja, kk,
  km, lt, lv, pl, ps, ro, ta.)
- **No dev data at all (4 languages)**: ceb, jv, mn, yo have no UD dev
  split, no OPUS100 pair or no validation split, and no Ersatz data.
  These are exactly the four languages excluded from the paper's 81
  language macro (`MACRO81_EXCLUDED`); they have no devsets directory.

## 3. Exact commands (codeserver, all single-process, nice 19, 4 GiB cap)

Build (dev defaults: `--datasets ud opus100 ersatz`, `--corruptions char
moses mosesne`; the manifest merges per language, so the two runs are
one build):

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 prlimit --as=4294967296 \
        envs/sateval/bin/python -I scripts/sateval/build_evalsets.py \
        --split dev --out data/sateval/devsets \
        --langs en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 prlimit --as=4294967296 \
        envs/sateval/bin/python -I scripts/sateval/build_evalsets.py \
        --split dev --out data/sateval/devsets \
        --langs af am az be bg bn ca ceb cs cy da eo et eu fy ga gd gl gu ha \
                hu hy id ig is jv ka kk km kn ku ky la lt lv mg mk ml mn mr ms \
                mt my ne nl no pa ps pt ro si sk sl sq sr sv te tg uk ur uz \
                xh yi yo zu

Test-default-unchanged proof (deliverable A): the test split rebuilt into
$TMPDIR is byte-identical to the committed tree - en and de (all three
datasets, all three corruptions, 24 files, opus100 parquet sha256 and hub
revision equal to the committed manifest) and la and ceb (UD, 8 files):
32/32 sha256 MATCH. Example:

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 prlimit --as=4294967296 \
        envs/sateval/bin/python -I scripts/sateval/build_evalsets.py \
        --langs en de --datasets ud opus100 ersatz \
        --corruptions char moses mosesne --out-root $TMP/evalsets
    # then sha256-compare every $TMP/evalsets/<lang>/*.jsonl with
    # data/sateval/evalsets/<lang>/<same file>

Tests (`tests/test_devsets_build.py`, 7 tests, synthetic data, no
network; plus the pre-existing suites that import the script):

    .venv/bin/python -m pytest tests/test_devsets_build.py -q        # 7 passed
    envs/corpus/bin/python -m pytest tests/test_devsets.py -q        # 4 passed
    .venv/bin/python -m pytest tests/test_views.py -q               # 239 passed

Driver proof (deliverable D): `--split dev` reads the dev tree, writes to
$TMPDIR and never touches the real test log
(`results/final/TEST_LOG.jsonl` was absent before and after; 0 lines):

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 prlimit --as=4294967296 \
        .venv/bin/python scripts/final_eval/run_eval.py \
        --system tool:pysbd:default --langs en --datasets opus100 \
        --variants clean --split dev --threads 1 --out-root $TMP/devout
    # [done] tool:pysbd:default:pysbd-0.3.4 en/opus100__clean: f1=0.4039 (8.5s, 76470 chars)
    # cell JSON: evalset data/sateval/devsets/en/opus100.jsonl
    # (sha256 533b9cc2...), "split": "dev", n_sentences 1929, f1 0.4039,
    # precision 0.9074, recall 0.2598, 193 blocks of 10.

Post-build verification (both reported in section 1): manifest/file
consistency (548 files, sha256 and line counts match the manifest, every
clean cell has its three aligned variants) and the independent
`assert_no_benchmark_overlap` pass over every written file (137 clean +
411 corrupted, all overlap-free).

## 4. Per-language cells and sentence counts

Clean sentences kept per cell (after D14); the corrupted variants hold
the same counts (aligned). "D14 removed" sums the cell's three datasets.

| lang | ud | opus100 | ersatz | D14 removed (eligible/short/corrupted-form) |
|---|---|---|---|---|
| af | 194 | 1747 | - (no test cell) | 24/161/0 |
| am | - (no test cell) | 1497 | - (no test cell) | 315/181/0 |
| ar | 909 | 1968 | 1637 | 1/25/0 |
| az | - (no test cell) | 1784 | - (no test cell) | 149/65/1 |
| be | 1265 | 1351 | - (no test cell) | 17/626/0 |
| bg | 1112 | 1957 | - (no test cell) | 0/43/0 |
| bn | - (no dev split) | 1966 | - (no test cell) | 5/17/1 |
| ca | 1708 | 1932 | - (no test cell) | 1/39/0 |
| ceb | - (no dev split) | - (no test cell) | - (no test cell) | 0/0/0 |
| cs | 9006 | 1935 | - (no dev file) | 12/281/0 |
| cy | 409 | 1151 | - (no test cell) | 171/500/6 |
| da | 561 | 1969 | - (no test cell) | 1/24/0 |
| de | 788 | 1901 | - (no dev file) | 8/12/0 |
| el | 401 | 1952 | - (no test cell) | 0/42/0 |
| en | 1066 | 1929 | - (no dev file) | 2/108/0 |
| eo | - (no test cell) | 1923 | - (no test cell) | 2/63/0 |
| es | 1654 | 1959 | - (no dev file) | 0/12/0 |
| et | 3119 | 1944 | 3000 | 0/36/0 |
| eu | 1798 | 1943 | - (no test cell) | 3/26/0 |
| fa | 1456 | 1954 | - (no test cell) | 0/37/0 |
| fi | 1348 | 1957 | - (no dev file) | 1/49/0 |
| fr | 1475 | - (no validation split) | - (no dev file) | 1/0/0 |
| fy | - (no test cell) | 875 | - (no test cell) | 119/869/1 |
| ga | 451 | 1799 | - (no test cell) | 36/140/0 |
| gd | 646 | 488 | - (no test cell) | 278/374/3 |
| gl | - (no dev split) | 1942 | - (no test cell) | 9/29/0 |
| gu | - (no test cell) | 1364 | 2999 | 135/438/0 |
| ha | - (no test cell) | 1687 | - (no test cell) | 307/6/0 |
| he | 348 | 1934 | - (no test cell) | 0/61/0 |
| hi | 1659 | 1764 | 2999 | 94/127/0 |
| hu | 440 | 1945 | - (no test cell) | 1/42/0 |
| hy | 478 | - (no validation split) | - (no test cell) | 0/1/0 |
| id | - (no dev split) | 1921 | - (no test cell) | 0/40/0 |
| ig | - (no test cell) | 47 | - (no test cell) | 582/1030/0 |
| is | 4846 | 1940 | - (no test cell) | 9/64/0 |
| it | 564 | 1948 | - (no test cell) | 0/25/0 |
| ja | 507 | 1955 | 2997 | 4/34/0 |
| jv | - (no dev split) | - (no test cell) | - (no test cell) | 0/0/0 |
| ka | - (no test cell) | 1919 | - (no test cell) | 12/69/0 |
| kk | - (no dev split) | 1049 | 2999 | 111/792/4 |
| km | - (no test cell) | 1300 | 2606 | 283/355/4 |
| kn | - (no test cell) | 633 | - (no test cell) | 36/233/3 |
| ko | 2066 | 1940 | - (no test cell) | 3/32/0 |
| ku | - (no test cell) | 754 | - (no test cell) | 220/964/2 |
| ky | - (no test cell) | 486 | - (no test cell) | 208/978/1 |
| la | 1954 | - (no test cell) | - (no test cell) | 4/143/0 |
| lt | 616 | 1949 | 3000 | 2/40/0 |
| lv | 2061 | 1948 | 3000 | 4/46/0 |
| mg | - (no test cell) | 1954 | - (no test cell) | 10/11/0 |
| mk | - (no test cell) | 1931 | - (no test cell) | 0/67/0 |
| ml | - (no test cell) | 1926 | - (no test cell) | 7/63/0 |
| mn | - (no test cell) | - (no validation split) | - (no test cell) | 0/0/0 |
| mr | 46 | 1862 | - (no test cell) | 4/126/0 |
| ms | - (no test cell) | 1915 | - (no test cell) | 1/25/0 |
| mt | 433 | 1909 | - (no test cell) | 29/30/0 |
| my | - (no test cell) | 564 | - (no test cell) | 1128/286/0 |
| ne | - (no test cell) | 1229 | - (no test cell) | 105/575/1 |
| nl | 717 | - (no validation split) | - (no test cell) | 0/1/0 |
| no | 2398 | 1957 | - (no test cell) | 2/43/0 |
| pa | - (no test cell) | 844 | - (no test cell) | 198/906/0 |
| pl | 2206 | 1947 | 3000 | 2/43/0 |
| ps | - (no test cell) | 486 | 3166 | 193/1096/1 |
| pt | 1172 | 1956 | - (no test cell) | 0/16/0 |
| ro | 1048 | 1942 | 3000 | 1/40/0 |
| ru | 939 | - (no validation split) | - (no dev file) | 0/7/0 |
| si | - (no test cell) | 1894 | - (no test cell) | 6/91/1 |
| sk | 1056 | 1948 | - (no test cell) | 0/42/0 |
| sl | 1248 | 1942 | - (no test cell) | 1/47/0 |
| sq | - (no dev split) | 1916 | - (no test cell) | 1/52/0 |
| sr | 536 | 1969 | - (no test cell) | 1/20/0 |
| sv | 1031 | 1941 | - (no test cell) | 0/47/0 |
| ta | 80 | 1347 | 2997 | 114/503/1 |
| te | - (no test cell) | 1221 | - (no test cell) | 150/588/2 |
| tg | - (no test cell) | 1527 | - (no test cell) | 247/202/0 |
| th | - (no dev split) | 1939 | - (no test cell) | 1/39/0 |
| tr | 1085 | 1916 | - (no dev file) | 0/84/0 |
| uk | 661 | 1936 | - (no test cell) | 3/63/0 |
| ur | 552 | 1766 | - (no test cell) | 60/57/0 |
| uz | - (no test cell) | 1442 | - (no test cell) | 225/276/0 |
| vi | 1123 | 1854 | - (no test cell) | 1/77/0 |
| xh | - (no test cell) | 1871 | - (no test cell) | 15/47/0 |
| yi | - (no test cell) | 120 | - (no test cell) | 235/959/0 |
| yo | - (no dev split) | - (no validation split) | - (no test cell) | 0/0/0 |
| zh | 500 | 1991 | - (no dev file) | 0/0/0 |
| zu | - (no test cell) | 293 | - (no test cell) | 359/1234/2 |
| **TOTAL** | **61736** | **123561** | **37400** | **6269/17042/34 removed; 222697 kept** |

## 5. Manifest

`data/sateval/devsets/MANIFEST.json`: top level `split: "dev"`, `d14`
(rule and `eval_norm_version` 2), `dev_missing` (the three lists of
section 2), `punctuation_file` (sha256, as the test manifest), and one
`builds` entry per language. Every dataset entry holds: the source file
and split (`source_file` / `split` for UD, `pair` + `split_used:
"validation"` + parquet file/sha256 + hub revision for OPUS100, `dev_file`
for Ersatz), the sentence counts before and after the filter (`n_input`,
`n_kept`, `n_removed`, `removed_eligible`, `removed_short`,
`removed_by_corrupted_form`, `n_benchmark_norms`), `n_chars`, the `sha256`
of the written file, `corruption` (clean/char/moses/mosesne), versions
(`version: "v2.13"` for UD; Ersatz source names commit `062b4dc`), source
and licence strings identical to the test manifest.

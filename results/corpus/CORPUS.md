# Distillation data pipeline for Snellius (Phase 0, item 4)

Status: COMPLETE for Phase 0. Date: 27 November 2026. This report covers
the language map, the sampling pipeline, the decontamination index, the
teacher-target storage format, and the Snellius job layout. All numbers
below were produced by the commands listed in section 7 during this
session; anything not run is listed in section 8. Evidence files:
`results/corpus/config_sizes.json`, `results/corpus/contamination_smoke1.json`,
`results/corpus/contamination_distill_pilot.json`, and the run state files
under `data/corpus/samples/smoke1/`.

## 1. Language map (Task 1)

SaT's 85 languages are the wtpsplit README list (cited in
`research_notes/Tenfold faster sentence segmentation/distillation_corpora.md`,
Key Question 1); I verified the list against the installed wtpsplit 2.2.2
`data/language_info.csv` (85 rows, same codes, same order). The four
no-whitespace languages (separator "", from the `no_whitespace` column) are
ja, km, my, zh; th is the one `no_punctuation` language.

Mapping (in `src/microsplit/corpus.py`, verified against live metadata by
`scripts/corpus/verify_configs.py`):

- **FineWeb-2** (revision `af9c13333eb981300149d5ca60a8e9d659b276b9` =
  main = v2.1.1; branches `main`, `v2.1.0`, `v2.0.1`, `v2.0.0`): every one of
  the 84 non-English SaT languages has a config, under ISO 639-3 +
  script. Non-trivial remaps: ar→`arb_Arab`, et→`ekk_Latn`, sq→`als_Latn`,
  fa→`fas_Arab`, mg→`plt_Latn`, mn→`khk_Cyrl`, ms→`zsm_Latn`, ps→`pbt_Arab`,
  ku→`kmr_Latn`(+`kmr_Cyrl`,+`ckb_Arab`), no→`nob_Latn`(+`nno_Latn`),
  yi→`ydd_Hebr`, zh→`cmn_Hani`(+`yue_Hani`), az→`azj_Latn`(+`azb_Arab`),
  lv→`lvs_Latn`, ne→`npi_Deva`, si→`sin_Sinh`.
- **English** is NOT in FineWeb-2 (card: "For English data, please refer to
  the original FineWeb") → sampled from `HuggingFaceFW/fineweb`, config
  `sample-10BT` (a published random subset: 14,868,862 rows, 30.6 GB
  parquet), ample for the 200M-char English budget.
- **HPLT v3** (manifest `https://data.hplt-project.org/three/sorted/manifest.json`,
  198 languages): covers 82 of the 84 non-English languages. Differences:
  fa→`pes_Arab`, zh→`cmn_Hans`+`cmn_Hant`. HPLT v3 has **no** `fry_Latn`
  (fy) and no `lat_Latn` (la) - FineWeb-2 remains the only primary source
  for those two.
- Existence checking used the hub API cardData configs list (1,870
  entries) and the official FineWeb-2 language-distribution CSV
  (github.com/huggingface/fineweb-2). Note: the datasets-server size
  endpoint does not index every large config - `spa_Latn` and `tur_Latn`
  were missing from it on 26 Nov 2026 although both exist (verified in the
  CSV: 441M and 95M train documents). Existence is therefore checked
  against cardData + CSV, and the viewer gap is recorded per language
  (`in_viewer_index`) in `results/corpus/config_sizes.json`.

Per-language published sizes (FineWeb-2 train documents / UTF-8 bytes from
the CSV; HPLT v3 characters and documents from the manifest; Wikipedia
20231101 rows from the datasets-server) are in
`results/corpus/config_sizes.json`. Summary table (budget = tier budget,
see section 2):

| SaT | Tier | Budget (chars) | FineWeb-2 config(s) | FW2 train docs | FW2 utf8 | HPLT v3 chars | Wikipedia rows |
|---|---|---:|---|---:|---:|---:|---:|
| af | Low | 50,000,000 | `afr_Latn` | 1,992,040 | 8,254,403,024 | 8,804,187,845 | 112,518 |
| am | Low | 50,000,000 | `amh_Ethi` | 428,373 | 2,675,147,230 | 1,665,353,162 | 13,906 |
| ar | High | 200,000,000 | `arb_Arab` | 61,977,525 | 315,241,517,028 | 147,181,792,594 | 1,219,201 |
| az | Mid | 100,000,000 | `azj_Latn` +`azb_Arab` | 7,291,231 | 28,882,728,457 | 41,552,682,831 | 196,158 |
| be | Low | 50,000,000 | `bel_Cyrl` | 2,100,873 | 12,316,859,892 | 10,180,427,409 | 236,165 |
| bg | Mid | 100,000,000 | `bul_Cyrl` | 25,994,731 | 156,496,753,428 | 145,763,764,093 | 294,275 |
| bn | Mid | 100,000,000 | `ben_Beng` | 15,185,742 | 93,456,224,217 | 62,557,637,891 | 143,069 |
| ca | Mid | 100,000,000 | `cat_Latn` | 17,136,414 | 43,330,701,751 | 75,428,771,542 | 737,409 |
| ceb | Low | 50,000,000 | `ceb_Latn` | 204,636 | 692,041,428 | 1,257,462,100 | 6,122,708 |
| cs | High | 200,000,000 | `ces_Latn` | 66,067,904 | 221,544,258,565 | 367,843,050,788 | 534,044 |
| cy | Mid | 100,000,000 | `cym_Latn` | 831,878 | 2,680,853,098 | 3,191,763,694 | 279,455 |
| da | Mid | 100,000,000 | `dan_Latn` | 45,391,655 | 161,837,584,891 | 208,283,026,365 | 295,347 |
| de | High | 200,000,000 | `deu_Latn` | 495,964,485 | 1,654,784,757,688 | 2,425,070,869,936 | 2,845,308 |
| el | High | 200,000,000 | `ell_Grek` | 47,421,073 | 238,423,993,714 | 290,056,275,330 | 226,834 |
| en | High | 200,000,000 | fineweb `sample-10BT` | 14,868,862 | - | - | - |
| eo | Low | 50,000,000 | `epo_Latn` | 335,993 | 1,303,689,462 | 3,730,341,418 | 344,851 |
| es | High | 200,000,000 | `spa_Latn` | 441,287,261 | 1,447,166,708,770 | 2,752,996,385,520 | 1,841,155 |
| et | Mid | 100,000,000 | `ekk_Latn` | 10,218,587 | 43,834,195,267 | 60,665,667,504 | 240,397 |
| eu | Mid | 100,000,000 | `eus_Latn` | 1,569,434 | 4,616,894,404 | 9,546,461,384 | 416,347 |
| fa | High | 200,000,000 | `fas_Arab` | 58,843,652 | 327,079,306,116 | 549,136,341,063 | 979,869 |
| fi | Mid | 100,000,000 | `fin_Latn` | 36,710,816 | 153,578,789,445 | 219,225,323,646 | 561,598 |
| fr | High | 200,000,000 | `fra_Latn` | 360,058,973 | 1,220,202,265,605 | 2,274,227,004,408 | 2,564,646 |
| fy | Low | 50,000,000 | `fry_Latn` | 349,743 | 693,772,624 | - | 52,416 |
| ga | Mid | 100,000,000 | `gle_Latn` | 646,842 | 2,330,152,361 | 2,963,803,239 | 59,156 |
| gd | Low | 50,000,000 | `gla_Latn` | 222,468 | 935,026,939 | 629,981,690 | 15,979 |
| gl | Mid | 100,000,000 | `glg_Latn` | 2,522,814 | 6,947,044,419 | 11,698,993,225 | 200,092 |
| gu | Low | 50,000,000 | `guj_Gujr` | 2,127,094 | 12,573,380,396 | 8,386,363,379 | 30,445 |
| ha | Low | 50,000,000 | `hau_Latn` | 570,004 | 1,388,541,923 | 2,355,824,132 | 36,492 |
| he | Mid | 100,000,000 | `heb_Hebr` | 14,491,748 | 73,780,962,340 | 79,107,437,515 | 333,874 |
| hi | High | 200,000,000 | `hin_Deva` | 22,095,985 | 129,902,413,849 | 99,749,967,993 | 163,093 |
| hu | High | 200,000,000 | `hun_Latn` | 49,935,986 | 214,420,647,030 | 295,708,473,656 | 532,427 |
| hy | Mid | 100,000,000 | `hye_Armn` | 1,757,415 | 7,697,017,226 | 16,641,207,880 | 303,036 |
| id | High | 200,000,000 | `ind_Latn` | 100,238,529 | 374,364,271,538 | 610,518,833,701 | 665,622 |
| ig | Low | 50,000,000 | `ibo_Latn` | 98,785 | 396,446,133 | 603,414,096 | 22,908 |
| is | Mid | 100,000,000 | `isl_Latn` | 3,014,429 | 11,028,092,809 | 15,679,270,590 | 57,453 |
| it | High | 200,000,000 | `ita_Latn` | 238,984,437 | 793,750,885,035 | 1,301,596,943,788 | 1,833,639 |
| ja | High | 200,000,000 | `jpn_Jpan` | 400,138,563 | 1,650,248,456,871 | 1,496,529,468,749 | 1,389,467 |
| jv | Low | 50,000,000 | `jav_Latn` | 184,561 | 821,367,191 | 905,496,140 | 73,380 |
| ka | Mid | 100,000,000 | `kat_Geor` | 3,706,659 | 27,094,494,127 | 17,009,622,385 | 169,602 |
| kk | Mid | 100,000,000 | `kaz_Cyrl` | 3,344,366 | 22,198,217,777 | 17,212,906,937 | 238,615 |
| km | Low | 50,000,000 | `khm_Khmr` | 1,586,460 | 9,341,656,291 | 4,983,376,725 | 11,994 |
| kn | Mid | 100,000,000 | `kan_Knda` | 2,390,982 | 13,857,353,006 | 10,006,370,757 | 31,437 |
| ko | High | 200,000,000 | `kor_Hang` | 60,874,355 | 229,164,863,492 | 164,313,706,160 | 647,897 |
| ku | Low | 50,000,000 | `kmr_Latn` +`kmr_Cyrl`+`ckb_Arab` | 444,677 | 1,250,565,913 | 2,920,154,796 | 63,076 |
| ky | Mid | 100,000,000 | `kir_Cyrl` | 1,069,582 | 4,682,371,376 | 3,801,224,753 | 79,438 |
| la | Low | 50,000,000 | `lat_Latn` | 1,473,541 | 4,145,908,647 | - | 138,263 |
| lt | Mid | 100,000,000 | `lit_Latn` | 13,471,965 | 60,666,590,655 | 80,719,653,591 | 211,292 |
| lv | Mid | 100,000,000 | `lvs_Latn` | 8,030,316 | 35,823,658,462 | 44,628,069,436 | 123,413 |
| mg | Low | 50,000,000 | `plt_Latn` | 272,871 | 963,914,602 | 1,239,682,882 | 96,316 |
| mk | Low | 50,000,000 | `mkd_Cyrl` | 4,150,902 | 16,096,523,670 | 16,424,290,239 | 139,559 |
| ml | Mid | 100,000,000 | `mal_Mlym` | 3,322,526 | 23,909,881,915 | 19,080,201,923 | 85,791 |
| mn | Low | 50,000,000 | `khk_Cyrl` | 1,622,882 | 9,147,689,411 | 13,533,139,613 | 24,048 |
| mr | Mid | 100,000,000 | `mar_Deva` | 3,912,702 | 24,237,886,861 | 16,200,204,378 | 94,133 |
| ms | Mid | 100,000,000 | `zsm_Latn` | 9,421,248 | 34,291,909,291 | 71,228,607,449 | 368,628 |
| mt | Low | 50,000,000 | `mlt_Latn` | 489,190 | 1,642,185,804 | 2,461,762,667 | 5,743 |
| my | Low | 50,000,000 | `mya_Mymr` | 1,558,304 | 13,261,245,557 | 7,218,077,327 | 109,310 |
| ne | Low | 50,000,000 | `npi_Deva` | 4,888,163 | 26,982,905,157 | 15,081,344,479 | 32,885 |
| nl | High | 200,000,000 | `nld_Latn` | 147,301,270 | 426,818,652,448 | 643,031,113,200 | 2,135,977 |
| no | High | 200,000,000 | `nob_Latn` +`nno_Latn` | 38,144,343 | 184,736,905,731 | 177,057,076,382 | 617,937 |
| pa | Low | 50,000,000 | `pan_Guru` | 944,160 | 6,050,581,322 | 4,278,753,613 | 51,423 |
| pl | High | 200,000,000 | `pol_Latn` | 151,966,724 | 463,862,082,709 | 883,716,969,291 | 1,587,721 |
| ps | Low | 50,000,000 | `pbt_Arab` | 639,983 | 2,586,053,704 | 2,446,627,054 | 20,529 |
| pt | High | 200,000,000 | `por_Latn` | 199,737,979 | 611,213,407,211 | 1,242,747,052,113 | 1,112,246 |
| ro | High | 200,000,000 | `ron_Latn` | 58,303,671 | 199,920,561,455 | 339,290,869,882 | 442,389 |
| ru | High | 200,000,000 | `rus_Cyrl` | 699,083,579 | 6,400,108,560,340 | 15,949,995,348,865 | 1,945,063 |
| si | Low | 50,000,000 | `sin_Sinh` | 1,185,323 | 7,567,102,011 | 5,975,924,375 | 23,065 |
| sk | Mid | 100,000,000 | `slk_Latn` | 29,991,521 | 91,733,828,860 | 116,251,479,393 | 242,235 |
| sl | Mid | 100,000,000 | `slv_Latn` | 12,059,130 | 44,878,788,376 | 62,457,876,997 | 183,006 |
| sq | Low | 50,000,000 | `als_Latn` | 8,597,826 | 19,522,049,281 | 27,710,199,085 | 104,854 |
| sr | Mid | 100,000,000 | `srp_Cyrl` | 4,146,124 | 28,846,157,665 | 27,684,340,567 | 676,605 |
| sv | High | 200,000,000 | `swe_Latn` | 59,485,306 | 217,929,329,252 | 375,114,931,759 | 2,574,513 |
| ta | Mid | 100,000,000 | `tam_Taml` | 5,528,854 | 39,693,515,188 | 32,729,114,147 | 160,651 |
| te | Mid | 100,000,000 | `tel_Telu` | 1,964,395 | 15,478,493,847 | 15,066,349,281 | 87,854 |
| tg | Mid | 100,000,000 | `tgk_Cyrl` | 688,384 | 4,031,127,806 | 7,948,201,138 | 110,962 |
| th | Mid | 100,000,000 | `tha_Thai` | 35,897,202 | 299,226,473,998 | 154,505,167,493 | 159,719 |
| tr | High | 200,000,000 | `tur_Latn` | 95,129,129 | 305,497,429,770 | 512,610,667,130 | 534,988 |
| uk | High | 200,000,000 | `ukr_Cyrl` | 53,101,726 | 273,654,962,631 | 244,657,829,933 | 1,294,720 |
| ur | Mid | 100,000,000 | `urd_Arab` | 4,809,542 | 21,400,072,163 | 19,245,549,390 | 200,154 |
| uz | Mid | 100,000,000 | `uzn_Latn` | 1,233,463 | 4,780,890,804 | 6,511,347,341 | 246,729 |
| vi | High | 200,000,000 | `vie_Latn` | 61,064,248 | 343,416,915,256 | 475,625,917,866 | 1,288,680 |
| xh | Low | 50,000,000 | `xho_Latn` | 254,164 | 796,963,469 | 863,040,498 | 1,883 |
| yi | Low | 50,000,000 | `ydd_Hebr` | 135,116 | 936,578,790 | 715,205,558 | 15,179 |
| yo | Low | 50,000,000 | `yor_Latn` | 79,999 | 306,731,770 | 559,873,898 | 33,819 |
| zh | High | 200,000,000 | `cmn_Hani` +`yue_Hani` | 636,058,984 | 2,665,362,545,414 | 4,333,376,490,280 | 1,384,748 |
| zu | Low | 50,000,000 | `zul_Latn` | 127,335 | 511,054,246 | 1,121,289,293 | 11,561 |

**Tiny languages: none.** The research note flagged xh/zu/yo/gd/mt/ku/si/km
as possible top-up cases; the metadata says otherwise: with the criterion
"FineWeb-2 utf8 + HPLT chars < 3x the 50M low-tier budget" (150M chars),
zero of the 85 languages qualify. The smallest are yo (~870M), ig
(~1.0B), zu (~1.6B), xh (~1.7B chars-equivalent). Top-up sources stay
*available* in the map (Wikipedia configs verified for all 85; MADLAD-400
clean-split document counts recorded from the card audit table in
`scripts/corpus/verify_configs.py`, e.g. ha 173,485 / xh 53,672 / yo
52,067), but no language needs them to fill its budget. Caveat: raw
availability is not post-filter yield; the smoke test measured the actual
yield (below). Note also ceb's Wikipedia rows (6.1M) are Lsjbot stub
articles - use with care if ever needed.

Budget totals: 25 high x 200M + 32 mid x 100M + 28 low x 50M = 9.6B chars,
inside the plan's 9-11B target.

## 2. Sampler and policies (Task 2)

**Newline policy (decision, with evidence).** Stored text contains no
newline characters: any run of whitespace containing a newline becomes ONE
space (ja/km/my/zh: removed), the offsets of the collapsed breaks are kept
per document (`pb`), everything else stays byte-faithful. Evidence:

1. SaT's evaluation joins gold sentences with the language separator
   (" ", or "" for ja/km/my/zh) - `wtpsplit/evaluation/__init__.py
   get_labels`, `Constants.SEPARATORS` from `language_info.csv` - so
   evaluation text never contains newlines.
2. wtpsplit's default `split_on_input_newlines=True` documents that
   newlines are treated as spaces inside the model; with no newlines in
   the stored text, that default is a no-op and student inputs match
   evaluation inputs exactly.
3. wtpsplit's training corruption removes every newline anyway
   (`newline_remove_prob=1.0`; replaced by a space token with p=0.99 for
   whitespace languages, deleted for no-whitespace languages) - see the
   research note `sat_eval_suite_and_recipe.md`, Key Question 3.
4. FineWeb-2 documents have no paragraph breaks (trafilatura extraction;
   dataset card) while HPLT v3 and Wikipedia keep them; collapsing at
   ingestion makes the sources homogeneous and keeps per-character teacher
   targets aligned 1:1 with the stored text.

The paragraph-break offsets are retained in `pb` in case a paragraph-
boundary view is wanted later. One observed nuance: FineWeb-2's "no
paragraph breaks" is the pipeline's mainline behavior, but occasional
documents do contain newlines (the first `en` validation doc had 11; the
policy handles them regardless), and HPLT documents have many (the first
`xh` HPLT doc had 18 collapsed breaks).

**Filters.** Minimum length 500 characters; non-letter fraction at most
0.25, where letters are Unicode letters plus combining marks (marks are
listed explicitly because Python's `\w` excludes them; Devanagari/Thai
text is 30-50% vowel signs and would otherwise be rejected as junk).
Both defaults are constants in `sample_documents`.

**Dedup.** xxHash3-64 over the stored text (after the newline policy),
per language and source, in an append-only fsynced log
(`<lang>.<source>.dedup.bin`); the backend is recorded in every state
file. Crash recovery: each closed shard's sidecar records the durable
dedup-log position; on resume a torn trailing shard is discarded and the
log is rewound to the last closed shard, so no document is lost to a
stale hash and none is duplicated.

**Storage.** Sharded `jsonl.zst` (zstd level 3), one record per document:
`id` (source-native id), `lang`, `text`, `src`, `cfg` (dataset config),
`rev` (dataset revision sha, pinned at run time), `n` (chars), `pb`,
optional `url`/`dump` provenance. Shards roll at 100M chars (setting:
`--shard-chars`); per-shard sidecars carry n_docs/n_chars/dedup position.

**Smoke test (3 languages x ~2M chars, FineWeb-2 streaming; state files
under `data/corpus/samples/smoke1/`):**

| lang | config | chars | docs | seen | skipped short | skipped junk | skipped dup | elapsed | zstd bytes/char |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ru | `rus_Cyrl` | 2,005,067 | 437 | 485 | 48 | 0 | 0 | 27.9 s | 0.556 |
| tr | `tur_Latn` | 2,000,417 | 441 | 478 | 37 | 0 | 0 | 17.1 s | 0.439 |
| xh | `xho_Latn` | 2,001,060 | 731 | 746 | 13 | 2 | 0 | 18.5 s | 0.361 |

Zero exact duplicates within these runs is consistent with FineWeb-2's
global MinHash dedup; the dedup guard matters for the FW2+HPLT overlap
and re-runs (exercised in tests and in the crash simulation below).
Observed throughput including streaming download: ~72-120k chars/s on
one core under `nice -n 10` (FineWeb-2 parquet row groups are 1,000
documents / 1-8 MB, so streaming reads only the needed ranges).

**Crash-resume verification (run on the xh sample):** deleted the state
file, tore the last shard mid-zstd-stream and removed its sidecar; the
re-run deleted the torn shard, rewound the dedup log to the last closed
shard's position (64 B = 8 docs), replayed the stream, skipped exactly
those 8 documents as duplicates and rebuilt the shard; totals identical
(66,024 chars / 17 docs). The unit tests repeat this for the general case.

**Source-path validation (100k chars each, outside the owned data dir):**
HPLT v3 streaming (manifest -> `.map` -> best WDS bins 10/9/8, zstd
jsonl) produced 104,640 chars / 11 docs for `xh` in 0.75 s; FineWeb
`sample-10BT` streaming produced 100,118 chars / 31 docs for `en`
(8 short-skips) in 33 s. Both paths work end to end.

## 3. Decontamination (Task 3)

**Index** (`data/corpus/decontam/`, built by
`scripts/corpus/build_decontam_index.py`, registry in `sources.json`):

- **v219**: dev and test splits of every UD 2.19 treebank we hold,
  including all PUD treebanks (38 split dirs; 63,406 sentences). Train
  splits are NOT indexed - UD train is legitimate gold supervision for
  the student (plan section 3).
- **sepp**: dev + test + surprise_test for en/de/fr/it (8,177 documents,
  3,215,239 sentences). The train split is a permitted training source.
- **sateval**: placeholder globs (`data/sateval/**/sentences.json`) are
  registered NOW so the SaT-suite files are picked up by an index rebuild
  as soon as the harness agent produces them; the extension procedure is
  "add a glob to sources.json, rebuild".

Index contents (normalization: NFKC, casefold, punctuation and symbols
stripped with combining marks PRESERVED, whitespace collapsed; hashing:
xxHash3-64): 8,215 eval documents, 3,196,402 sentences (eligibility-
filtered, see below), 116,668,298 13-grams (word-13 for whitespace
languages, character-13 for ja/km/my/zh). Parts are sorted uint64 numpy
arrays searched with `np.searchsorted`; current disk use 0.9 GB.

**Marks-preserving normalization was itself a measured fix:** with plain
`[\W_]+` stripping, Hindi sentences decomposed into single consonants
(e.g. gram "भ रत य जनत प र ट क वर ष ठ न त"), and the pilot measurement
flagged 62/1,647 hi documents (3.8%) through degenerate character
sequences; after the fix (Devanagari words stay whole) hi dropped to
1/1,647 (0.06%).

**Rules.** A document is contaminated (dropped at sampling time) if
(a) its normalized text equals a normalized eval document (exact doc),
(b) any of its normalized candidate sentences equals a normalized eval
sentence (exact sentence; candidates are punctuation-split fragments
plus adjacent fragment pairs, which recovers sentences with internal
periods such as "PS. Love the new website!"), or (c) any of its 13-grams
overlaps the eval index (GPT-3-style, Brown et al. 2020 Appendix C, as
adopted by the data recipe).

**Exact-sentence eligibility threshold.** Eval sentences below 5 words
(10 chars for no-whitespace languages) are not indexed: they are too
generic to protect. Measured justification: before the threshold, an
ru sample showed 67 flagged documents of which 60 matched eval
"sentences" like ":D", "а" or "Спасибо!" - flagging any page containing
"спасибо" as contaminated. With the threshold, that sample shows zero
false flags. Cost: 1,660/19,974 (8.3%) of sampled eval sentences fall
below the threshold plus 26 (0.13%) that normalize to empty; they keep no
dedicated protection (13-gram protection starts at 13 words).

**Recall self-audit** (each sampled eval sentence measured as a standalone
document): **18,282/18,314 = 99.83%** of eligible eval sentences are
flagged. The 32 misses are short (<13 words) sentences whose punctuation
fragments into 3+ pieces (URLs, emails, "Il fut dédié en 493 av. J.-C.",
"Durun! Gitmeyin! diye ..."). Everything at 13+ words is caught by the
n-gram rule by construction. (History: this audit ran on the v1 index
under the rules of that time. The paper uses the audit below.)

**Recall self-audit on the v2 index** (9 Dec 2026, D23, TEST_ACCESS B12,
`scripts/corpus/recall_audit.py --files-per-source 2000 --sents-per-file
20 --seed 0`, `results/corpus/recall_audit_v2.json`, counts only): every
file of the index's three sources, up to 20 sentences each, measured as
standalone documents with `DecontamIndex.measure` under `DECONTAM_RULES`
(D12 + D20). All 17,162 eligible sentences of 21,935 sampled are flagged
(benchmark files, `sateval`: 16,253 of 16,253 of 20,935 sampled; v219
679 of 679; sepp 230 of 230); by channel 9,059 n-gram, 8,100 exact
sentence, 3 exact document. None of the 4,773 ineligible ones (22%,
shorter than 5 words or 10 characters) is flagged. The v1 misses (short
sentences that punctuation splits into 3+ fragments) are covered since
R2 minor 2: `candidate_sentences` also emits every window of 5 to 12
words (10 to 12 characters) ending at a punctuation run or at the
document end, and a standalone sentence ends at the document end. A standalone measure only shows the index covers the
sentences; embedding robustness for th/km/my is B8 (D20).

**Contamination measured on the smoke samples**
(`results/corpus/contamination_smoke1.json`): 1,609 documents,
1 flagged (0.06%). The single flag is a Turkish page whose 13-gram
"h i j k l m n o p q r s t" (a spelled-out alphabet) coincides with the
same letter sequence in a SEPP German surprise-test transcript - a
boilerplate coincidence, not evaluation leakage. ru 0/437, xh 0/731.

**Contamination measured on `data/distill_pilot/raw/`** (the decisive-
experiment agent's 10-language FineWeb sample, 55M chars; read-only)
(`results/corpus/contamination_distill_pilot.json`):

| lang | docs | contaminated | rate | reasons |
|---|---:|---:|---:|---|
| de | 1,896 | 14 | 0.74% | 10 exact_sentence, 4 ngram13 |
| en | 1,784 | 11 | 0.62% | 11 exact_sentence |
| es | 1,408 | 0 | 0.00% | |
| fr | 1,755 | 26 | 1.48% | 20 exact_sentence, 6 ngram13 |
| hi | 1,647 | 1 | 0.06% | 1 ngram13 |
| it | 1,830 | 14 | 0.77% | 8 exact_sentence, 6 ngram13 |
| ko | 3,994 | 3 | 0.08% | 3 ngram13 |
| pl | 1,377 | 1 | 0.07% | 1 ngram13 |
| ru | 1,099 | 0 | 0.00% | |
| tr | 1,239 | 1 | 0.08% | 1 ngram13 |
| **total** | **18,029** | **71** | **0.39%** | |

Inspection of the flagged documents: the exact_sentence hits are generic
5-7-word sentences ("that's a good thing", "I don't think so" - both real
SEPP/EWT test sentences that occur naturally in web text); the inspected
ngram13 hits are degenerate text (numbered lists "1 2 3 4 5 6 7 8 9 10
11 12 13", a spelled alphabet). No case of genuine evaluation-text
leakage was confirmed in either corpus. Interpretation: the 0.39% rate is
an upper bound; the n-gram channel alone (the high-precision rule) flags
only 0.1% of pilot documents, and the inspected examples of even that
channel were degenerate-text artifacts. Recommendation for the production
run: keep the any-13-gram drop rule (cheap, standard, and safe), and
report exact_sentence flags as counts only.

## 4. Teacher-target storage (Task 4)

Format (one directory per text shard, `<shard>.targets/`):
`probs.u8` (raw uint8, one byte per character, documents concatenated in
shard order; p -> round(255*p)), `offsets.npy` (uint64[n_docs+1] start
offsets), `ids.json` (document ids in shard order), `meta.json` (teacher,
engine, stride, quantization, per-shard provenance, xxHash3-64 checksum).
`TargetShard` provides random access: `probs(i)`/`probs_float(i)` read
exactly document i's bytes (no full-shard scan), `doc_index(id)` maps
source ids. The newline policy guarantees text and probabilities align
1:1 (the labelling job asserts this per document).

Verified with the mock engine on the ru smoke shard (the real teacher
runs on Snellius; see section 8):

```
labelled 241 docs / 1,001,849 chars (1,001,849 bytes targets) in 0.24s
verify: 241 docs, checksum ok=True, random-access read back 241/241 aligned
files: probs.u8 1,001,849 B + offsets.npy 2,064 B + ids.json 12,291 B
```

**Disk estimate for 10B characters** (measured bytes from the smoke run):
targets 10.0 GB (1 byte/char) + offsets 32 MB + ids ~96 MB (~4M docs) =
10.1 GB; text shards 0.36-0.56 bytes/char zstd-3 (ru 0.556, tr 0.439,
xh 0.361) -> 4-6 GB; index 0.9-2 GB; total ~15-19 GB, comfortably inside
the requested 500 GB project space (see section 5). A 4-bit packing would
halve the target bytes if ever needed; uint8 keeps the format trivially
memory-mappable.

## 5. Snellius job layout (Task 5)

Templates in `scripts/corpus/snellius/` (details and rationale in their
README): `env_setup.sh` (module load 2025 + Python 3.13.1 venv + pip;
Apptainer fallback documented), `download_assets.sh` (staging job:
pre-download sat-12l-sm/sat-3l-sm into the project HF cache; all compute
jobs then run with `HF_HUB_OFFLINE=1`), `sample_corpus_array.sh`
(`--partition=rome`, array 0-84%8, one language per task, PID file,
nice, resumable; staging partition as the documented fallback at 2
SBU/thread-hour if compute-node egress fails a curl test),
`teacher_label_array.sh` (gpu_h100/gpu_a100, 1 GPU + 16 cores per task,
array over shards, <= 1 h walltime with a 50-minute guard, skip-verified
shards for resume, offline models).

**SBU estimate** (arithmetic from measured rates + the plan's FLOP table;
rates A100 128, H100 192, CPU 1 per core-hour - from
`snellius_compute.md`):

| step | basis | estimate | SBU |
|---|---|---|---:|
| sampling 10B chars | measured 72-120k chars/s incl. download; assume 3-10x slower production I/O | 40-120 core-h | 40-120 |
| decontamination scan | measured 0.4-1.4M chars/s | 2-7 core-h | 2-7 |
| index rebuilds | current build ~2 min per rebuild | < 5 core-h | < 5 |
| teacher targets 10B chars (sat-12l-sm, stride 128) | ~212 MFLOPs/char (plan's table) = 2.1e18 FLOPs; H100 660 TFLOPS at 15-35% MFU; + tokenizer 1.4 core-h on the job's 16 cores | 4-10 H100-h | 770-1,920 |
| same on A100 | 250 TFLOPS at 15-35% MFU | 8-16 A100-h | 1,020-2,050 |
| **total (CPU + one GPU route)** | | | **~0.8k-2k** |

Consistent with the plan's budget table: "Data preparation and
decontamination (CPU) 2,000-4,000 core-hours" is an envelope 3-50x our
measured extrapolation, and "Teacher targets 2-20 H100-hours
(400-4,000 SBU)" brackets our 4-10 H100-hours. Data placement: corpus +
targets + index + model cache in project space (persistent); scratch only
as optional staging for training I/O (purged 6/14 days, never the only
copy).

## 6. Files

- `src/microsplit/corpus.py` - library: language map, tiers, newline
  policy, filters, xxhash dedup, sampler core, decontamination index,
  target store.
- `scripts/corpus/verify_configs.py` - Task 1 verification (+ cached
  metadata under `data/corpus/meta/`, ~2.5 MB).
- `scripts/corpus/sample.py` - streaming sampler CLI (fw2 / fineweb /
  hplt sources).
- `scripts/corpus/build_decontam_index.py` - index builder + self-check.
- `scripts/corpus/measure_contamination.py` - contamination reports.
- `scripts/corpus/label_shard.py` - teacher labelling entry point
  (engines: mock / wtpsplit / onnx) + `--verify`.
- `scripts/corpus/snellius/` - job templates, `requirements.corpus.txt`,
  `langs.txt`, README (placement + SBU).
- `data/corpus/samples/smoke1/` - the 3-language smoke corpus (shards +
  state + dedup logs + one demo targets dir).
- `data/corpus/decontam/` - the index + `sources.json` registry.
- `results/corpus/` - `config_sizes.json`,
  `contamination_smoke1.json`, `contamination_distill_pilot.json`,
  this report.
- `tests/test_corpus.py` - 11 tests (language map, newline policy,
  filters, normalization incl. marks, hashing, sampler budget/shards/
  dedup/resume, torn-shard crash recovery, decontamination index
  build/query incl. zh, target store round trip).

Tests: `envs/corpus/bin/python -m pytest tests/test_corpus.py -q` ->
11 passed. Base `.venv` (no zstandard/xxhash): 9 passed, 2 skipped (the
zst-dependent sampler tests). `ruff check` clean at the repo settings.

## 7. Commands that produced the numbers

```
envs/corpus/bin/python scripts/corpus/verify_configs.py
envs/corpus/bin/python scripts/corpus/build_decontam_index.py --verify
envs/corpus/bin/python scripts/corpus/sample.py --langs ru,tr,xh \
    --chars 2000000 --out data/corpus/samples/smoke1 --shard-chars 1000000
envs/corpus/bin/python scripts/corpus/measure_contamination.py \
    --dirs data/corpus/samples/smoke1 --name smoke1
envs/corpus/bin/python scripts/corpus/measure_contamination.py \
    --dirs data/distill_pilot/raw --name distill_pilot
envs/corpus/bin/python scripts/corpus/label_shard.py \
    --shard data/corpus/samples/smoke1/ru.fw2-00000.jsonl.zst --engine mock
envs/corpus/bin/python scripts/corpus/label_shard.py --verify \
    data/corpus/samples/smoke1/ru.fw2-00000.jsonl.zst.targets
envs/corpus/bin/python -m pytest tests/test_corpus.py -q
```

The crash-resume verification and the recall audits ran as inline
snippets (documented in sections 2-3); the sampler resume behaviour is
also pinned by `tests/test_corpus.py::test_sampler_resume_after_torn_shard`.

## 8. Not run (and why)

- The real teacher (sat-12l-sm / sat-3l-sm) inference: needs a 0.3-1.2 GB
  model download and heavy compute; the light-job budget forbids it and
  the plan assigns heavy compute to another workstream. The `wtpsplit`
  and `onnx` engines in `label_shard.py` are implemented but only the
  mock engine was executed (engine recorded in each `meta.json`).
- Production-scale sampling (85 languages) and any Snellius job: no
  cluster access yet; templates are untested on Slurm by necessity.
- MADLAD-400 / Wikipedia streaming paths: written (configs + counts
  recorded) but not needed for the smoke test and not exercised; no
  language requires them to fill its budget (section 1).
- The sateval part of the index is empty: the harness agent's evaluation
  files do not exist yet. Rebuild with
  `envs/corpus/bin/python scripts/corpus/build_decontam_index.py` after
  adjusting `data/corpus/decontam/sources.json` to their layout.

## 9. Follow-up (27 November 2026): index extended to the SaT evaluation suite

The harness agent completed `data/sateval/evalsets/` (87 language
directories; UD v2.13, OPUS100, Ersatz, TED-2020, tweets, code-switching;
clean + corrupted-asr variants; see `results/sateval/SATEVAL.md`). The
decontamination index now covers it.

**What was registered.** `data/corpus/decontam/sources.json` gained the
`sateval` source (kind `sateval`, glob `data/sateval/evalsets/*/*.jsonl`,
language from the directory name): 884 files - clean
ud/opus100/ersatz/code-switching/short-sequences files, all three
corrupted-asr variants (char/moses/mosesne) and the corrupted ted2020
files. Sentence-mode files (one JSON string per line) contribute every
sentence plus one file-level document; document-mode files
(short-sequences tweets) contribute one document and its sentences per
line.

**Corrupted variants needed separate entries - measured.** The task
hypothesis was that corrupted variants need no separate entries because
the normalization already lowercases and strips punctuation. Measured on
8 languages x ud/opus100/ersatz (44,421 sentence pairs), only
**64.4%** of `asr-char`, **80.1%** of `asr-moses` and **80.1%** of
`asr-mosesne` corrupted sentences normalize to the same string as their
clean source. The differences are real web-plausible forms: character
corruption deletes punctuation without leaving a space ("don't" becomes
"dont"; clean normalization yields "don t"). Since the paper's corrupted
tables are evaluated on the corrupted views, all variants are indexed;
identical normalized forms collapse to one hash in the merged index.

**Index contents after the extension** (index.json):

| part | files | docs | sentences | n-grams (pre-dedup) |
|---|---:|---:|---:|---:|
| v219 | 38 | 38 | 63,406 | 1,339,060 |
| sepp | 12 | 8,177 | 3,215,239 | 115,329,238 |
| sateval | 884 | 12,556 | 2,736,081 | 57,704,308 |
| **merged (distinct hashes)** | | **12,513** | **3,990,314** | **92,354,532** |

Disk: 1.44 GB of part files + 0.77 GB merged cache (see cost below) =
2.1 GB. In-memory/merged: 771 MB of uint64 arrays. The merged total is
LOWER than the pre-extension number (116.7M) because part files are now
deduplicated at merge time (`np.unique`): repeated SEPP sentences and
clean/corrupted collapses count once. Coverage now includes everything
the paper reports on: UD v2.13 (superseding the v2.19 dev/test sets from
the 10-language subset), OPUS100 test, Ersatz, TED-2020 corrupted
(eval-only licence, and the most crawlable of all: TED transcripts are
web pages), sr/sl tweets, es-en/tr-de code-switching, and the mosesne
corrupted views the corrupted tables use.

**Recall self-audit on the extended index** (30 files per source, up to
100 sentences per file, seeded): **6,054/6,067 = 99.79%** of eligible
eval sentences are flagged when measured as standalone documents
(v219 99.67%, sepp 100%, sateval 99.82%). The 13 misses are the known
residual class - short sentences fragmented by internal punctuation
(URLs, "330.000 persone, di cui 10.000 tecnici", "P.S. ...", an Urdu
"mr./mrs." TED line); everything at 13+ words is caught by the n-gram
rule by construction. 741 of the sampled sateval sentences (25%) were
below the 5-word eligibility threshold and 26 normalized to empty -
unprotected by design (section 3).

**Contamination re-measured with the extended index.**

- `data/distill_pilot/raw/` (18,029 documents, 55M chars):
  **72 flagged (0.40%)** (was 71 with the v219+sepp index). The new flag
  is a ru document containing "на самом деле это не так" - a 5-word
  generic sentence from the sateval part (OPUS100/TED class), same
  generic-short-sentence family as before. Per language: de 14, fr 26,
  en 11, it 14, ko 3, ru 1, pl 1, tr 1, hi 1, es 0. Reason split:
  50 exact_sentence, 22 ngram13. Inspection of a sample: the
  exact_sentence hits are generic 5-7-word sentences
  ("und das ist auch gut so", "meine sehr geehrten damen und herren" -
  real SEPP/sateval test sentences that occur naturally in web text);
  the ngram13 hits include the degenerate numbered-list/alphabet grams
  (now matched in both sepp and sateval parts). No genuine
  evaluation-text leakage was confirmed.
- smoke1 (1,609 documents): **1 flagged (0.06%)**, unchanged - the
  Turkish alphabet boilerplate 13-gram. ru 0, xh 0.

Evidence: `results/corpus/contamination_distill_pilot.json`,
`results/corpus/contamination_smoke1.json`.

**Per-document check cost on Snellius (for inline application in the
sampling array).** Measured single-threaded (`nice -n 10`) on real pilot
documents against the full extended index:

| quantity | measured |
|---|---|
| index load, first time (merge parts + write cache) | 110.6 s one-time |
| index load from merged memmap cache | < 0.1 s per task |
| per-document check, median | 0.56-0.59 ms (mean 1.4-1.5 ms) |
| throughput | 2.7-3.0 M chars/s |
| extra cost per 200M-char language task | ~1 core-minute (plus <0.1 s index load) |
| extrapolated inline cost for 10B chars | 3-6 core-hours |

The merged cache is written by `build()` and by the first `load()`
(`merged.{ngrams,sent,doc}.npy`, freshness = newer than every part), so
every array task memmaps it instead of re-merging. The sampling template
(`scripts/corpus/snellius/sample_corpus_array.sh`) now documents that the
index must be built before the array starts. Net effect on the SBU
estimate: negligible (the scan line moves from 2-7 to 3-6 core-hours;
total unchanged at ~0.8k-2k SBU).

**Files changed in this follow-up:** `src/microsplit/corpus.py` (new
`sateval` collection kind; `np.unique` merge; merged memmap cache with
freshness check), `scripts/corpus/build_decontam_index.py` (default
sources + docs), `data/corpus/decontam/sources.json` (sateval entry),
`scripts/corpus/snellius/` (README sizes, template index-ordering note),
`results/corpus/{contamination_smoke1,contamination_distill_pilot}.json`
(re-measured), this section. Tests: 11 passed under `envs/corpus`
(zst-dependent tests skip in the base `.venv`: 9 passed, 2 skipped);
`ruff check` clean.

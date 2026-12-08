# Q26: why the corrupted benchmark does not reproduce for hi, ko, ru

Written by the lead (8 Dec 2026, 19:45 UTC) from the files in this
directory: Vibe run q26 hit its price limit (USD 6.02) before writing its
report. SaT base models only (TEST_ACCESS A8); no student is involved.

## 1. What the two Moses implementations do to the text

`wrapper_behaviour.json` (`wrapper_probe.py`), invented sentences, the
authors' pipeline shape (tokenize, drop punctuation tokens, detokenize,
lowercase, `preprocess_sentence`):

| | clean | our `mosesne` (Perl Moses, no escaping) | sacremoses 0.1.0, no escaping |
|---|---|---|---|
| hi | इसके अतिरिक्त, “क्षेत्रीय विकास” की योजना बनी। | इसके अतिरिक ् त क ् षेत ् रीय विकास की योजना बनी | इसके अतिरिक्त क्षेत्रीय विकास की योजना बनी |
| ko | 그는 집에 갔다. | 그는집에갔다 | 그는 집에 갔다 |
| ru | Москва—Питер — это далеко. | москва питер это далеко | москва питер это далеко |

The Perl tokenizer splits Devanagari conjuncts at every virama (its
alphanumeric class excludes the combining sign), and the Perl detokenizer
joins all Korean words (it applies its CJK rule to Hangul). Both are
artefacts no speech recognizer produces. sacremoses keeps the words.

The authors' code (`extract_all_data.py:14,95-110`) imports
`from mosestokenizer import MosesTokenizer` and calls `.tokenize` and
`.detokenize`; the published `mosestokenizer` 1.2.1 has neither method,
so the exact implementation behind the released numbers is not public.

## 2. sat-3l (threshold 0.025) on the hi, ko, ru corrupted test cells

F1 x 100; released = SaT's `evaluation_results/main/sat-3l.json` key `u`;
bold = closest to the released value.

| cell | released | mosesne | moses | char removal | sacremoses (no esc.) |
|---|---|---|---|---|---|
| hi ud | 86.89 | 92.91 | 91.85 | 92.66 | **83.10** |
| hi opus100 | 47.16 | **52.14** | 54.44 | 53.65 | 56.61 |
| hi ersatz | 71.69 | 80.06 | 78.99 | 82.50 | **73.45** |
| ko ud | 98.18 | **98.11** | 97.01 | 98.26 | 98.30 |
| ko opus100 | 69.17 | 83.72 | 79.81 | **70.65** | 72.39 |
| ru ud | 47.53 | 48.73 | 49.33 | 48.42 | **48.38** |
| ru opus100 | 47.04 | 49.80 | **48.47** | 50.26 | 49.50 |
| ru ersatz | 56.39 | 57.00 | 57.91 | 57.15 | **56.68** |
| mean abs. delta (8 cells) | | 4.82 | | | **2.74** |

Clean cells of the same languages match the released numbers within 0.16
(`compare_sat3l_clean_hikoru.json`), so the sentences are right and the
difference is in the corruption. A Perl variant with a Hindi
nonbreaking-prefix file (`perlnehipfx`) moved hi ud only to 91.14.

## 3. Conclusion and next step

sacremoses without escaping is closer on 6 of the 8 cells and halves the
mean distance; it also produces text without the two artefacts. No
public implementation reproduces every cell (hi opus100 stays 4.9 to 9.5
points above the released value under every variant). Next (Q26b): the
`sacrene` build for all languages and the 7 other reproduction languages
under it, to decide the benchmark's corruption (docs/STATUS.md).

## Q26b (Vibe run q26b, 8 Dec 2026 21:05 UTC): the sacrene build and the 10-language referee

The `sacrene` corruption is now a first-class variant built by
`scripts/sateval/build_evalsets.py`
(`corrupt_asr_sacrene`: sacremoses 0.1.0,
`MosesTokenizer(lang).tokenize(s, escape=False)` -> drop
`punctuation.txt` tokens ->
`MosesDetokenizer(lang).detokenize(kept, return_str=True, unescape=False)`
-> lower -> `preprocess_sentence`; separator-"" languages ja/km/my/zh
and sacremoses construction failures use character removal, as in the
authors' code - no language hit the fallback). sacremoses 0.1.0 was
installed into `.venv` from the PyPI wheel
`sacremoses-0.1.0-py3-none-any.whl`, sha256
`85354ae5cab89db73f748230c48f514a4feac8cc893654045be9247653135e70`
(pip install report; its four dependencies were already satisfied).
Review R3 issue 8 is fixed in the same file: wtpsplit's
`punctuation.txt` is resolved from the installed package
(`importlib.util.find_spec("wtpsplit")`), not a constructed
`.venv/lib/python3.12/...` path.

Files added, both trees (`--add-corruption sacrene`, add-only: every
pre-existing file is byte-identical, proved by rebuilding en and hi
[ud/ersatz, char+mosesne] into `$TMPDIR` with the new code and `cmp`: 12/12
identical; opus100 and ted2020 sources are not cached locally, so the
rebuild proof covers the offline-rebuildable corpora):

- test tree 165 files: 57 ud + 82 opus100 + 22 ersatz + 2
  short-sequences (doc mode) + 2 code-switching (corrupt_lang en/es),
  46.6 s; the 72 ted2020 cells have no clean file (the test build never
  wrote one) and the OPUS source is no longer cached, so they are
  skipped and reported, not guessed;
- dev tree 137 files, 127.9 s, sentence-aligned with the mosesne files
  per cell (sentence counts equal in all 302 cells); the D14
  corrupted-form check found 0 sacrene forms matching benchmark norms,
  so the dev mirror stays overlap-free and aligned;
- both MANIFESTs gained only the new entries (every existing entry
  byte-identical; `corruption_backends.sacrene` records the package,
  version and pipeline).

### sat-3l (threshold 0.025) on the 28 corrupted test cells of the 10 reproduction languages

Base sat-3l, one process, 4 threads, offline, started after the lead's
dev run finished (20:23 UTC); 28 cells in 37.5 min of model time ->
`results/sateval/repro/referee_sat3l_sacrene.json`,
`compare_released.py` ->
`results/sateval/compare/referee_sat3l_sacrene.json`. Same cells and
released values as the D16 mosesne referee. F1 x 100; per-language mean
over the language's cells (it and ko have no ersatz cell).

| lang | released | mosesne | sacrene | mosesne delta | sacrene delta |
|---|---|---|---|---|---|
| en | 58.40 | 58.98 | 58.90 | +0.58 | +0.50 |
| de | 59.12 | 59.65 | 59.63 | +0.53 | +0.51 |
| fr | 53.46 | 53.95 | 53.81 | +0.49 | +0.36 |
| es | 52.86 | 53.38 | 53.39 | +0.53 | +0.53 |
| ru | 50.32 | 51.84 | 51.52 | +1.52 | +1.20 |
| pl | 54.87 | 55.17 | 55.17 | +0.29 | +0.29 |
| it | 51.55 | 51.76 | 51.72 | +0.20 | +0.16 |
| tr | 71.20 | 71.29 | 71.29 | +0.09 | +0.09 |
| hi | 68.58 | 75.04 | 71.05 | +6.46 | +2.47 |
| ko | 83.68 | 90.92 | 85.35 | +7.24 | +1.67 |
| **macro (10)** | **60.40** | **62.20** | **61.18** | **+1.79** | **+0.78** |

Per corpus, mean |delta| in points and cells within 0.5 points
(mosesne / sacrene, 28 cells; ud/opus100 n=10, ersatz n=8):

| corpus | mosesne mean \|delta\| | sacrene mean \|delta\| | mosesne within 0.5 | sacrene within 0.5 |
|---|---|---|---|---|
| ud | 1.28 | 1.01 | 3/10 | 4/10 |
| opus100 | 2.66 | 1.92 | 4/10 | 4/10 |
| ersatz | 1.34 | 0.45 | 5/8 | 6/8 |
| all 28 | 1.79 | 1.17 | 12/28 | 14/28 |

Languages within 0.5 points: 4/10 under both builds (fr, pl, it, tr;
sacrene also brings en to +0.50 and de to +0.51, both a hair over).

### Facts

- sacrene is closer than mosesne on every corpus and cuts the macro
  excess from +1.79 to +0.78 points; the remaining excess sits in hi
  (+2.47; its ud cell is now 3.79 BELOW the released value while its
  opus100 cell is 9.44 above), ko (+1.67, all of it opus100 +3.22) and
  ru (+1.20).
- The two artefacts are gone by construction: sacrene keeps
  `क्षेत्रीय` and `그는 집에 갔다` (section 1's sentences, pinned in
  `tests/test_q26_corruption.py` together with determinism, the
  no-whitespace/construction-fallback rules and the variant plumbing).
- hi opus100 stays above the released value under every variant tried
  (mosesne +4.98, moses +7.3, char +6.5, sacrene +9.44), so no public
  Moses implementation reproduces it; a per-corpus or per-language
  corruption mix remains possible only with non-public information.
- The Moses view kinds take a backend now
  (`microsplit.views.MOSES_BACKEND`, default `"perl"` unchanged;
  `train_byte_student.py --moses-backend {perl,sacre}` recorded in
  config.json and run_spec), so the training views can follow the
  decided benchmark build without new view kinds.

The lead decides the corrupted benchmark's build (D3/D16); no
recommendation is made here.


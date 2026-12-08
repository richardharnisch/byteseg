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

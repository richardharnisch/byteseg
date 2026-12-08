# TED-2020 corrupted check: is our test set the authors'? (Q10, referee for gate G0a)

Question: can the `ted2020-corrupted-asr` column of the released per-language
JSONs serve as the corrupted-text referee for gate G0a on the SaT `-sm`
models? The `-sm` released files
(`data/sateval/wtpsplit_repo/wtpsplit/evaluation/evaluation_results/main/sat-sm-{1l,3l,12l}.json`)
carry **no corrupted cells for ud / opus100 / ersatz** (verified: their only
dataset keys are `ud, opus100, ersatz, ted2020-corrupted-asr, code-switching(+corrupted), legal-*(+corrupted), short-sequences(+corrupted)`);
`ted2020-corrupted-asr` (76 languages) is the only main-table corrupted
reference for the `-sm` models. No clean `ted2020` key exists on either side,
so only the corrupted column is comparable (checked both the released files
and our results file: 0 clean TED cells).

**Answer in one line:** the column is a valid *corroborating* referee for
en/de/es/fr/it (deltas +0.2 to +0.9 pts, small positive skew), but it cannot
certify G0a as-is: ko is invalid (a degenerate corruption artifact explained
below, +6.7/+14.3 pts), hi is suspect (+2.0/+4.4 pts, corruption-side,
authors' variant undetermined), and even the five well-behaved languages sit
at or above the 0.3-pt macro bar at 3l/12l.

## 1. Gate statistics (`compare_released.py`, real output)

Command (run 2026-12-08, while the subset10 job was still appending; 16 TED
cells existed at that moment — sat-12l-sm had finished de/en only):

```
$ OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python scripts/sateval/compare_released.py \
    --results results/sateval/repro/subset10_main.json \
    --model sat-1l-sm sat-3l-sm sat-12l-sm \
    --datasets ted2020-corrupted-asr \
    --out results/sateval/ted_check/compare_ted.json
```

sat-1l-sm (released file `sat-sm-1l.json`; `sat-1l-sm.json` also present, identical):

```
lang   dataset                        ours  released    delta
de     ted2020-corrupted-asr        0.4367    0.4313  +0.0054
en     ted2020-corrupted-asr        0.4281    0.4284  -0.0003
es     ted2020-corrupted-asr        0.3796    0.3776  +0.0020
fr     ted2020-corrupted-asr        0.3591    0.3571  +0.0020
hi     ted2020-corrupted-asr        0.4729    0.4525  +0.0203
it     ted2020-corrupted-asr        0.3962    0.3900  +0.0062
ko     ted2020-corrupted-asr        0.8423    0.7753  +0.0669
cells compared: 7; max |delta| = 0.0669; within 0.5 pts: 3/7 (0.429)
macro over 7 languages: ours 47.35 vs released 45.89 (delta +1.47)
```

sat-3l-sm (`sat-sm-3l.json`):

```
de     ted2020-corrupted-asr        0.6438    0.6409  +0.0029
en     ted2020-corrupted-asr        0.5920    0.5834  +0.0086
es     ted2020-corrupted-asr        0.5869    0.5807  +0.0062
fr     ted2020-corrupted-asr        0.6259    0.6200  +0.0059
hi     ted2020-corrupted-asr        0.5493    0.5056  +0.0436
it     ted2020-corrupted-asr        0.5656    0.5602  +0.0054
ko     ted2020-corrupted-asr        0.9144    0.7717  +0.1427
cells compared: 7; max |delta| = 0.1427; within 0.5 pts: 1/7 (0.143)
macro over 7 languages: ours 63.97 vs released 60.89 (delta +3.08)
```

sat-12l-sm (`sat-sm-12l.json`; only the languages finished at report time):

```
de     ted2020-corrupted-asr        0.8111    0.8054  +0.0057
en     ted2020-corrupted-asr        0.7613    0.7552  +0.0061
cells compared: 2; max |delta| = 0.0061; within 0.5 pts: 0/2 (0.000)
macro over 2 languages: ours 78.62 vs released 78.03 (delta +0.59)
```

Against G0a (macro within 0.3 pts, >=90% of languages within 0.5 pts): the
column fails on the 7-language subset (1l-sm: macro +1.47, 3/7 within 0.5).
Excluding ko+hi, the five remaining languages give 1l-sm macro
(-0.03+0.54+0.20+0.20+0.62)/5 = **+0.31 pts** with 3/5 within 0.5, and 3l-sm
macro **+0.58** with 1/5 within 0.5 — the well-behaved languages corroborate
the conventions but carry a small positive skew and do not clear the strict
bars either.

## 2. Test split, joining, model: ruled out

**Test split.** Our `build_ted2020` is a verbatim port of the authors'
extraction (`extract_all_data.py:338-365`): same OPUS URL
(`.../OPUS-TED2020/v1/mono/{lang}.txt.gz`), same `gzip.open(...).read()`
+ `splitlines()`, same `[:20000]`, same `preprocess_sentence` per line, same
test = second half:

```python
# authors, extract_all_data.py:338-354                # ours, build_evalsets.py:213-227
url = .../OPUS-TED2020/v1/mono/{lang_code}.txt.gz     url = .../OPUS-TED2020/v1/mono/{lang}.txt.gz
sentences = f.read().splitlines()                     sentences = f.read().splitlines()[:20000]
sentences = sentences[:20000]                         sentences = [preprocess_sentence(s) for s in sentences]
sentences = [preprocess_sentence(s) ...]              test = sentences[len(sentences) // 2:]
train = sentences[: len(sentences) // 2]
test = sentences[len(sentences) // 2 :]
```

Our TED test half is exactly **10,000 sentences** for every compared language
(manifest + files), i.e. a full 20,000-line read. First/last test sentences
(char-variant corrupted forms, the closest surviving representation of the
clean half; the clean half is not stored and the source `.txt.gz` files were
removed after the build):

- ko first: `어느날 당신은 아침 토스트에 바르는 꿀이 전보다 더 비싸진 것을 깨닫게 됩니다`
- ko last: `조금 불안할 수도 있습니다`
- en first (prefix, 69 chars): `so your 58 percent of mothers surveyed report feelings of loneliness`
- hi first (prefix, 70 chars): `और क्यूंकि सबसे चिरस्थायी यात्रा वही है जो तुम्हें करनी ही न पड़े इसलि`

The extraction is deterministic, so the test halves are identical iff the
downloaded `.txt.gz` bytes equal the authors'; the URL is version-pinned (v1)
and the shared-language deltas below are far too small for a content drift,
but byte-identity cannot be re-verified offline (sources deleted; no network).

**Joining.** Separator for all seven languages is `" "` on both sides
(`language_info.csv` `no_whitespace=True` only for ja/km/my/zh — verified
with awk; the authors' `Constants.SEPARATORS` derives from the same column).

**Model/threshold/scoring.** Our cells use the `-sm` fixed threshold 0.25 and
`exclude_every_k=10`, and the en TED cell reproduces the released value to
**-0.0003** at 1l-sm — if threshold, k, scorer or joining were wrong, that
cell would be off (the k=0 convention is worth ~+1.4 pts on ersatz en,
SATEVAL.md §6). Clean-cell calibration from the same results file: our
`sat-1l-sm|hi|ud` = 0.9967 vs released `sat-sm-1l` hi ud u = 0.9967,
`sat-3l-sm` 0.9987 vs 0.9987, ko 0.9990/1.0000 vs 0.9988/0.9995 — exact.

So any TED gap is data-side (corrupted text), not split/join/model.

## 3. ko: the delta is a corruption artifact (explained)

### 3.1 The mechanism: the Moses detokenizer deletes Korean inter-word spaces

The authors' `corrupt_asr` for ko takes the Moses path (separator `" "`):
`MosesTokenizer(lang)` then tokenize -> drop tokens in `punctuation.txt` ->
`detokenize` (extract_all_data.py:80-113). In mosestokenizer 1.2.1 (the
installed package, `envs/sateval`), `detokenize.perl` performs a *left shift*
— no space — between consecutive CJK words, and `charIsCJK` explicitly covers
Hangul:

```perl
# detokenizer.perl (mosestokenizer 1.2.1)
if (&startsWithCJKChar($words[$i])) {
    if ($i > 0 && &endsWithCJKChar($words[$i-1])) {
        # perform left shift if this is a second consecutive CJK (Chinese/Japanese/Korean) word
        $text=$text.$words[$i];
    ...
# sub charIsCJK:
    # Hangul Syllables (AC00–D7AF)
    return 1 if (&between_hexes($codepoint, 'AC00', 'D7AF'));
```

Minimal repro (`OMP_NUM_THREADS=1 nice -n 15 envs/sateval/bin/python -I`):

```
detok(['한국어', '단어', '테스트']) -> '한국어단어테스트'      # spaces gone
detok(['한국어', '&apos;', '단어']) -> "한국어 '단어"           # non-CJK token keeps spaces;
                                                               # detokenizer de-escapes the entity
detok(['한국어', 'abc', '단어'])   -> '한국어 abc 단어'
MosesTokenizer('ko', no_escape=True) construction: OK           # our build took the Moses path
```

Korean *is* a space-separated language, but the detokenizer treats it like
Chinese/Japanese. The corrupted test half therefore loses essentially all
inter-word spaces:

```
lang  variant   sents    chars  len/s  spaces/s  F1split k=10  F1split k=0
ko    char      10000   464818   46.5     10.69        0.1441       0.1576
ko    moses     10000   364908   36.5      0.45        0.8004       0.8167
ko    mosesne   10000   361959   36.2      0.33        0.8449       0.8582
```

(`F1split` = F1 of the trivial "boundary after every space" predictor, scored
with the authors' own `evaluate_sentences` at k=10 — a legal exact
character-preserving re-segmentation, so it uses the authors' metric; no
model involved. `moses` = our escaped variant, `mosesne` = no-escape variant
scored by the job.)

With ~0.3 residual spaces per sentence, nearly every space in the joined
text (" "-joined) is a sentence boundary: the task collapses to
split-at-space. Example sentence 13 (TED ko test half):

```
mosesne : 그러나 2006년에이러한일들이미국전역의절반이상의벌집에서일어나고있다는것이밝혀지면서이현상은새로운이름을가지게되었습니다벌집군집붕괴현상
moses   : 그러나 2006년에이러한일들이미국전역의절반이상의벌집에서일어나고있다는것이밝혀지면서이현상은새로운이름을가지게되었습니다 "벌집군집붕괴현상"
char    : 그러나 2006년에 이러한 일들이 미국 전역의 절반 이상의 벌집에서 일어나고 있다는 것이 밝혀지면서 이 현상은 새로운 이름을 가지게 되었습니다 벌집 군집 붕괴 현상
```

Our sat-1l-sm scores 0.8423 on the mosesne text — exactly at the trivial
baseline 0.8449 (-0.0026); sat-3l-sm (0.9144) merely discriminates the few
remaining confuser spaces. The ko cell no longer measures segmentation
quality; it measures how few spaces the corruption variant left behind.

### 3.2 The authors' side had the same artifact, with more residual spaces

Released TED-ko F1 is **flat across every released configuration** — unlike
every other language (en TED: 0.4284 -> 0.5834 -> 0.7552 for 1l/3l/12l-sm):

```
            sat-sm-1l  sat-sm-3l  sat-sm-12l     sat-1l   sat-3l   sat-12l   (base, thr 0.025)
ted2020-ko   0.7753     0.7717     0.7701        0.7571   0.7468   0.7517
ted2020-en   0.4284     0.5834     0.7552        0.3812   0.5460   0.7089
ted2020-ja   0.7827     0.8388     0.9099        0.8412   0.9028   0.9263
```

Flatness across 12x capacity and two thresholds is the signature of a
degenerate task, not of spaced Korean (the char variant's trivial baseline is
0.1441; on a spaced text models must do real work and capacity helps, as it
does for every other language's corrupted cells). The same signature appears
in the released base-model **ud**-ko corrupted cells: 0.9810 / 0.9818 /
0.9550 — flat at 0.98 with a *dip* at 12l — while our own -sm results on our
space-less ud-ko text are 0.9843 / 0.9968 (same level, same flatness; our
split-at-space baselines there: char 0.1526, moses 0.7392, mosesne 0.7530).
So the authors' ko corruption also removed inter-word spaces: the artifact
is in the Moses detokenizer family itself, on both sides.

The TED-ko difference between the sides is the *residual* space count.
Accounting across our variants (whole test half):

```
variant    '     "     -    spaces inside sentences
char       0     0     0      106,871   (10.69/sentence)
moses    291  1418   323        4,489   (0.45/sentence; quotes kept as chars, de-escaped)
mosesne    0     0   323        3,304   (0.33/sentence; quote tokens dropped as punct)
```

The released values (0.7753/0.7717/0.7701/0.7571/0.7468/0.7517) sit 2.5 pts
*below* the trivial baseline of our escaped variant (0.8004) and 7-9 pts
below our mosesne baseline (0.8449), while our own models sit at/above our
baselines. That is consistent with the authors' text being space-less with
somewhat *more* residual intra-sentence spaces than our mosesne build —
exactly what HTML escaping of quotes produces (our escaped variant: +1,709
quote characters and +1,185 spaces vs mosesne) — with their models slightly
under their own trivial rule (as our own opus100-ko cells show models can:
our 1l-sm scored 0.5488 vs its 0.8191 trivial baseline there).

### 3.3 ko verdict

The ko TED delta (+0.0669 at 1l-sm, +0.1427 at 3l-sm) is **corruption-side**:
the Moses detokenizer's CJK left-shift makes the Korean corrupted cell a
degenerate split-at-space task, and the exact number of surviving spaces
(quote escaping, detokenizer detail) swings F1 by up to ~7 pts. Test split,
joining, threshold, k and scorer are ruled out (§2). What cannot be
determined offline: the authors' exact Moses wrapper (no released
mosestokenizer has `.tokenize`/`.detokenize`, SATEVAL.md §4) and hence
whether their escaping profile equals our `moses` variant. Note the open
inconsistency: the SATEVAL.md §4 ersatz en/de pinning (sat-1l, base model)
favours our *unescaped* variant, while the TED-ko released pattern favours a
text with *more* residual spaces than our unescaped build — the authors'
wrapper was neither of our two variants exactly. This does not change the
ko conclusion: every candidate explanation is corruption-side.

## 4. hi: corruption-side, mechanism found on our side, authors' variant undetermined

hi is the other language above 0.005 (+0.0203 at 1l-sm, +0.0436 at 3l-sm —
the gap grows with capacity). Our Moses variants *insert* spaces inside
Devanagari words: `tokenizer-v1.1.perl` splits every non-alphanumeric char
(`s/([^\p{IsAlnum}\s\.\'\`\,\-])/ $1 /g;`), which includes the combining
marks virama (् U+094D) and nukta (़ U+093C); the detokenizer re-joins
neither (they are not CJK, not in its re-join classes). Minimal repro:

```
in : क्योंकि यह बड़ी बात है।
tok: ['क', '्', 'योंकि', 'यह', 'बड', '़', 'ी', 'बात', 'है', '।']
det: क ् योंकि यह बड ़ ी बात है ।
```

So "क्योंकि" becomes "क ् योंकि", "बड़ी" becomes "बड ़ ी": +54,423 intra-word
spaces vs the char variant (21.55 vs 16.11 spaces/sentence), plus kept
hyphens (1,510) and, in the escaped variant, kept quotes (165 `'` + 1,439 `"`;
1,753 sentences differ between our moses and mosesne).

Since our clean hi cells match the released -sm values exactly (§2), the TED
gap is again text-side. The released hi TED numbers (0.4525/0.5056/0.6130,
capacity-growing, not degenerate) do not identify which corruption the
authors ran for hi — there are no released -sm corrupted ud/opus100 cells for
hi to triangulate against, and no model runs are permitted here. Verdict:
**corruption-side (conjunct splitting / quote escaping), authors' exact hi
variant not determinable offline** — "partially explained", not pinned.

## 5. The residual +0.2..+0.9 pts on en/de/es/fr/it

All five are positive (en at 1l-sm is -0.0003), grow somewhat with capacity
(en: -0.0003 -> +0.0086 -> +0.0061), and sit near/above the per-language gate
bar at 3l/12l. Candidates: the same escaping difference (their text may keep
quote characters — for ersatz en the escaped variant scored *higher* than
unescaped on the base model, so the sign is not settled for TED), or minor
OPUS source drift. Not fully explained; magnitude is ~2x the gate bar at
worst. These cells corroborate that our corrupted-evaluation conventions
(threshold 0.25, k=10, scorer, Moses-family corruption, same test half) are
correct, since a convention error would produce systematic ~1-pt-scale
disagreement (cf. the k=0 vs k=10 gap).

## 6. Conclusion

The TED-2020 corrupted column **cannot certify G0a's corrupted half for the
`-sm` models on its own**, but it is a usable corroborating referee with
these caveats:

1. **ko must be excluded** (or the corruption byte-matched to the authors',
   which is not determinable offline). The cell is dominated by the Moses
   detokenizer CJK left-shift artifact — both sides' Korean corrupted texts
   are nearly space-less, the task degenerates to split-at-space, and our
   mosesne variant retains fewer residual spaces (0.33/sentence) than the
   authors' (~escaped-variant level, 0.45+/sentence), inflating our ko by
   +6.7 to +14.3 F1 pts. The difference is corruption-side; test split,
   joining and model conventions are excluded with evidence (§2, §3).
2. **hi is suspect** (+2.0/+4.4): our corruption splits Devanagari conjuncts
   at virama/nukta; the authors' exact behaviour is undetermined.
3. **en/de/es/fr/it agree within +0.2..+0.9 pts** (en -0.0003 at 1l-sm):
   good enough to corroborate the corrupted-path conventions, but with a
   positive skew that already exceeds the 0.3-pt macro bar at 3l/12l
   (+0.58 over the five languages).
4. For an eventual all-language run: ja/km/my/zh take the *char* path in the
   authors' corruption code (separator `""`), so a mosesne score there would
   not be comparable either; ko is the only space-using CJK-script language,
   and it is exactly the one that breaks.

The certifying corrupted referee for the pipeline remains the base-model
released corrupted cells (SATEVAL.md §4); for `-sm`-specific behaviour the
TED column works only as secondary evidence under caveats 1-3.

## 7. Commands run (all real output above)

```
OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python scripts/sateval/compare_released.py --help
OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python scripts/sateval/compare_released.py \
    --results results/sateval/repro/subset10_main.json \
    --model sat-1l-sm sat-3l-sm sat-12l-sm --datasets ted2020-corrupted-asr \
    --out results/sateval/ted_check/compare_ted.json
OMP_NUM_THREADS=1 nice -n 15 envs/sateval/bin/python results/sateval/ted_check/analyze_ted.py
```

plus the read-only inspections quoted inline (authors' `extract_all_data.py`,
`detokenizer.perl`/`charIsCJK`, `tokenizer-v1.1.perl`, `language_info.csv`,
released JSONs, `subset10_main.json` + its `.log`/`.pid`). No SaT or other
model was run; the subset10 job (PID 53571) was left untouched.

## 8. Uncertainties

- The TED source `.txt.gz` files were deleted after the evalset build, so
  the clean test half cannot be re-derived or checksummed here; test-half
  identity with the authors rests on the identical extraction procedure and
  the pinned v1 URL, plus the small shared-language deltas.
- The authors' Moses wrapper is publicly undeterminable (SATEVAL.md §4);
  whether their escaping equals our `moses` variant cannot be settled
  offline, and §4's ersatz pinning (unescaped) and this report's TED-ko
  evidence (more residual spaces than our unescaped build) are in tension —
  their wrapper was neither of our variants exactly.
- Whether the small positive TED residuals on en/de/es/fr/it come from
  escaping, source drift, or something else is open.
- sat-12l-sm TED cells beyond de/en were still being computed by the running
  job at report time (fr next; ~16 cells total existed); the tables above
  cover the languages finished at that moment.

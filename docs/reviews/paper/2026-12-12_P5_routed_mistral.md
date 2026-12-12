<!-- Filed by the lead. Review r5 of the routed-pair additions (D45 to D51): reviewer B (Mistral Large 4, mistral-large-4-0, thinking high) through Vibe, run r5mistral (started 2026-12-12T01:02:18.756179Z, USD 0.34, 32 steps), on a git-archive export of commit 3663495f. Two reviewers ran in parallel (reviewer A: GLM-5.3 filed beside this file). The review text below is unedited; the lead's response follows it. -->

# Review r5 — the routed-system additions to the paper (commit `3663495f`)

Scope: the post-test additions only — the clean-text student behind the
punctuation/casing router, reported in the abstract, intro, results
("Clean text" / "A second student for clean text"), conclusion,
limitations and Appendix `app:routed` (Table `tab:routed`,
`tab:routed-speed`), with all numbers as macros in `paper/numbers.tex`.
I recomputed every routed macro by hand from the named result JSONs and
checked the prose against `src/microsplit/routed.py`, the seed-0
`routed.json`, `results/punct/final_config.json`,
`scripts/final_eval/punct_decide.py` and `scripts/paper/make_numbers.py`.
I did not run the test suite, any model, or anything reading
`data/sateval/`.

## Summary verdict

**Accept.** I found no major issue. Every new number I recomputed from the
result files matches its macro in `paper/numbers.tex` exactly; the order of
events (clean model built after the first test results, selected on dev
under a rule fixed beforehand, evaluated once on test) is disclosed in the
abstract, intro, limitations and appendix; the router is described as
`routed.py` and `routed.json` implement it, both conditions included, and
the cased-unpunctuated consequence is stated; the separate timing block
is disclosed and the speed margins are far outside cross-session noise; the
main text fits four pages with Limitations starting on page 5; and nothing
new de-anonymizes the authors. The remaining items are minor wording and
disclosure nuances, listed below.

## ARR form

- **Summary.** The paper distils SaT into a fast byte-level student that
  lies on the speed–accuracy frontier for text without punctuation, and
  adds — after its own test results showed four faster tools beating the
  student on clean text — a second clean-text student behind a
  punctuation/casing router, which puts the pair on the frontier with and
  without punctuation in all three seeds at 0.8% lower speed.
- **Strengths.** Pre-registered decision rules (STATUS D45–D50, TEST_ACCESS
  A14) with the configuration's sha256 committed before the single logged
  test run; every reported number is a generated macro traceable to a
  committed result file; the post-hoc reframing is disclosed prominently,
  not buried; negative results against SaT (−6.32 / −20.25 points) are
  reported alongside the frontier claim; the router's failure mode on
  corrupted text (−0.19 to +0.77 vs the contained student) is disclosed.
- **Weaknesses.** The clean-text frontier claim rests partly on anySeg over
  only 2 languages and razdel over 1 (disclosed, but thin); the 0.8%
  router cost is a single-block estimate smaller than the observed
  between-block session noise; the paper does not spell out in the text
  that the pair's own student component is faster than the pair and is not
  counted as a competitor.
- **Soundness: 4/5 (good).** All routed claims recompute exactly from the
  cited JSONs; the D45 item 2 test rule is applied as fixed (point
  estimates, ties do not break the frontier), and the CIs reported beside
  it are all positive anyway, so the claim is robust under either reading.
- **Excitement: 3/5.** A solid, honest systems contribution; the routed
  additions are a repair of a failed goal, transparently reported, which
  limits the headline novelty but not the usefulness.
- **Overall: 7/10 (accept).**
- **Confidence: 5/5.** I recomputed all 54 `Routed*`/`Router*` macros from
  the result files and inspected the generating code and the router
  implementation.
- **Reproducibility: 4/5.** Result JSONs, `routed.json`, `final_config.json`
  and the generator script are all present and mutually consistent; I did
  not execute the pipeline myself (per review rules), and the paper does
  not enumerate the router's punctuation character set (it is fixed in
  `routed.py:84-97` and recorded in `routed.json`).

## Major issues

None. I found no claim in the routed additions that is unsupported by the
result files, no misdescription of the router, no unfair or undisclosed
speed comparison, no page-limit violation, and no anonymity leak. The items
below are all minor.

## Minor issues

1. **"non-space" vs "non-whitespace"** — `appendix.tex:218` says the
   punctuation share is over "non-space characters"; `routed.py:112` counts
   non-*whitespace* characters (`text.split()` also drops tabs/newlines).
   Fix: write "non-whitespace" in `appendix.tex:218`.
2. **The router's punctuation set is not enumerated in the paper** — the
   rule is described but the fixed character set (`.!?…。！？؟۔।॥։።។។ doim`)
   lives only in `routed.py:84-97` and `routed.json`. Fix: add the set (or
   "as listed in the released `routed.json`") to `app:routed`.
3. **Empty/whitespace-only input routes to `clean`** (`routed.py:165-166`)
   is not mentioned in the paper. Fix: one clause in `appendix.tex:217-221`.
4. **The 0.8% router cost is stated as a point fact** in the abstract
   (`abstract.tex:21`) and results (`results.tex:53`), but the same student
   configuration measured 106,628 chars/s in `timing_d31` vs 112,199 in
   `timing_punct` (~5% between blocks), so 0.8% is only meaningful as the
   same-block paired difference — which the caption of `tab:routed-speed`
   (`appendix.tex:280`) does say. Fix: "0.8% lower speed in the same timing
   block" in the abstract, or drop the number there.
5. **The competitor-set exclusion of the student is not stated in the
   paper** — D50's addendum (STATUS.md:51+) records that the current student
   (0.8% faster than the pair in `timing_punct`) is not a frontier
   competitor because it is one of the pair's models; the paper only
   implies this. Fix: one sentence in `app:routed` or Limitations.
6. **Fragile envelope macros** — `results.tex:47-48` uses
   `\RoutedPunktLeadMin{}` to `\RoutedAnysegLeadMax{}` as a generic range;
   today these happen to be the min/max over the four tools (+1.63/+3.13).
   Fix: use `\RoutedCleanLeadMin{}`/`\RoutedCleanLeadMax{}` (defined over the
   faster tools) or add dedicated envelope macros.
7. **anySeg/razdel language base** is thin (2 and 1 languages) — disclosed
   in `tab:routed` (`appendix.tex:259-262`) and Limitations
   (`limitations.tex:31-32`), but the abstract's unqualified "on the
   frontier … in every seed" (`abstract.tex:20-21`) could be read more
   strongly. Fix: none required; optionally add "(on each system's
   languages)" in the abstract.

## Questions

**1. Is every new claim supported by the result files? Yes.** Recomputed by
hand from the JSONs (faster set = the 9 `figures.pareto` systems whose
`timing_d31` 1-thread `chars_per_s_median` exceeds the routed system's
`timing_punct` 111,262.98: anySeg, blingfire, Punkt, razdel, segtok, syntok,
spaCy sentencizer, spaCy senter, spaCy xx_sent_ud; `make_numbers.py:823-831`):

| Macro (`numbers.tex`) | Paper | Recomputed from JSONs | Match |
|---|---|---|---|
| `RoutedSeedsCleanFrontier` (337) | 3 | 3 — every faster tool has `clean.point >= 0` in all 3 `tools_gate` files | yes |
| `RoutedSeedsCorrFrontier` (338) | 3 | 3 — same for `corrupted.point` | yes |
| Punkt lead (344-347) | +1.63…+1.68, CI low min +1.42, 19 langs | +1.6276…+1.6841, +1.4239, `n_langs` 19 | yes |
| spaCy senter lead (348-351) | +1.80…+1.86, +1.46, 7 | +1.8014…+1.8570, +1.4599, 7 | yes |
| anySeg lead (352-355) | +3.00…+3.13, +2.31, 2 | +2.9989…+3.1274, +2.3113, 2 | yes |
| razdel lead (356-359) | +2.17…+2.42, +0.83, 1 | +2.1656…+2.4235, +0.8319, 1 | yes |
| `RoutedCleanLeadMin/Max` (339-340) | +1.63 / +20.48 | 1.6276 / 20.4774 | yes |
| `RoutedCleanCiLowMin` (341) | +0.83 | 0.8319 | yes |
| `RoutedCorrLeadMin` / `RoutedCorrCiLowMin` (342-343) | +35.89 / +34.79 | 35.8917 / 34.7942 | yes |
| `RoutedVsStudentCorrMin/Max` (368-369) | −0.19 / +0.77 | −0.1897 / +0.7678 (seeds 1, 2 of `…__vs__current_student.json`) | yes |
| `RoutedVsStudentCleanMin/Max` (364-365) | +2.92 / +3.45 | +2.9168 / +3.4479 | yes |
| `RouterCostPctOne` (376) | 0.8 | 100·(1 − 111262.98/112198.95) = 0.8342 → 0.8; `RouterCostPctFour` 1.2 vs 1.2116 | yes |
| `RoutedCleanMean`/`RoutedCorrMean` (360-361) | 85.15 / 45.08 | 85.1479 / 45.0812 | yes |
| `RoutedSatCleanDiffMean`/`…Corr…` (362-363) | −6.32 / −20.25 | −6.3195 / −20.2516 | yes |
| `RoutedFasterCount`/`MinRatio`/`SlowerMaxRatio` (334-336) | 9 / 2.1 / 0.73 | 9 / 2.1403 (senter 238,138) / 0.7267 (UDPipe 80,856) | yes |
| Speeds & RSS (372-379) | 111,263 / 222,436 / 112,199 / 225,165; 703 / 574 MiB | 111262.98 / 222436.36 / 112198.95 / 225164.50; 720352/1024=703.47, 587608/1024=573.8 | yes |
| Dev macros (382-389) | 9 tools, +1.16, +0.25, +1.29, −0.02; cutoff 1.3%, upper 0.1%, thr 0.30 | `final_config.json`: 9 leads, min 1.1599, min ci_low 0.2528, min mean_lead 1.2866, min sacrene_point −0.0153, `pretest_rule` PASS (recomputed PASS); `routed.json` s0: cutoff 0.013, upper_min 0.001, thresholds 0.30/0.15; seeds 0/1/2 cutoffs 0.013/0.013/0.03 as A14 records | yes |

**2. Is the order of events disclosed honestly? Yes.** The clean model
came after the first test results: abstract `abstract.tex:22-23` ("We
chose this framing, and added the second student, after seeing the test
results"), intro `intro.tex:47-52` ("adopted … after seeing the test
results; … each ran on the test sets once, and nothing was selected on
test"), Limitations `limitations.tex:4-21` (dedicated paragraph "A claim
chosen after the test results"; line 20 "The second student for clean text
came later still: we built it after the student's test results, chose among
three candidates on development data under a rule fixed beforehand, and
ran the chosen one on the test sets once"), appendix `appendix.tex:224-237`
and `:239`. This is exactly what D45 item 6 required (STATUS.md:267+), the
dev rule was fixed before any candidate was trained (STATUS.md D45 item 3,
line ~283; D47 line 164; D48 line 139), and TEST_ACCESS.md:34 (A14) records
one logged test evaluation per seed with `final_config.json` (sha256s)
committed (`7f94556e`) before the run; `punct_decide.py:87-111` (`pretest`)
wrote `pretest_rule: PASS`, which `make_numbers.py:1005` gates the dev
macros on.

**3. Is the router described exactly as implemented? Yes, both conditions.**
`appendix.tex:217-221`: clean model if "capitals make up at least
`\RouterUpperMinPct{}`% of its cased letters, **or** sentence-final
punctuation at least `\RouterCutoffPct{}`% of its non-space characters
(released seed; cutoff per seed)". `routed.py:158-169` (`route_text`)
implements exactly that: no non-whitespace → `clean` (165-166);
`upper_min` set and `upper_share(text) >= upper_min` → `clean` (167-168);
else `n_punct/nws >= cutoff` → `clean`, else `unpunct` (169).
`routed.json` (s0) records `cutoff 0.013`, `upper_min 0.001`, thresholds
0.30/0.15, matching `numbers.tex:382-389` (1.3%, 0.1%, 0.30). The
consequence for cased text without punctuation is stated:
`limitations.tex:27-29` — "text without punctuation that keeps its
capitals goes to the clean-text student; our results without punctuation
are for the benchmark's corruption, which also lowercases". The mixed-input
consequence (one model per input text) is also stated
(`limitations.tex:25-27`), matching per-text routing in
`routed.py:339-347` (`_delegate`).

**4. Is the speed comparison fair? Yes, and disclosed.** The pair was
timed in `results/speed2/timing_punct/` (with the student, same block),
the tools in `timing_d31`; the paper says so twice:
`appendix.tex:290-292` ("This block ran separately from
Table~`tab:speed`; the slowest faster tool is `\RoutedFasterMinRatio{}`
times as fast as the pair and the fastest slower system
`\RoutedSlowerMaxRatio{}` times, so the order does not depend on the
session") and the `tab:routed-speed` caption `appendix.tex:280` ("timed
together in one block"). The margin is robust: the slowest faster tool
(spaCy senter, 238,138 chars/s) is 2.14× the pair (111,263), the fastest
slower system (UDPipe, 80,856) is 0.73× — no system is near the boundary,
and `make_numbers.py:825-829` hard-refuses to emit the routed macros if
any system falls within 10% across the two blocks (none does). The 0.8%
router cost is a same-block paired comparison (routed vs student in
`timing_punct`), which is the correct design; see minor issue 4 for its
precision.

**5. Statistics: consistent.** The D45 item 2 frontier rule is
point-estimate-based and the code says so (`make_numbers.py:853-856`: "no
faster tool has a HIGHER point estimate (a tie does not break the
frontier)"). The paper reports the paired 95% CIs beside it
(`results.tex:47-49`), and they are all positive: min clean CI low over the
9 faster tools × 3 seeds is +0.83 (razdel, seed 1), min corrupted CI low
+34.79, so the "leads … every CI at or above +0.83" statement holds and the
frontier claim would survive a CI-based reading too. anySeg (2 languages:
es, ru) is **not overstated**: the language count is printed in
`tab:routed` (`appendix.tex:259-262`, `RoutedAnysegLangs`=2) and in
Limitations (`limitations.tex:31-32`, "rests on 2 and 1 languages"), and
the comparison convention "on the languages it supports" is stated in the
abstract (`abstract.tex:10-11`) and intro (`intro.tex:36-38`); its CI low
(+2.31) excludes zero even on those 2 languages.

**6. Page limit: met.** `pdfinfo paper/main.pdf`: 14 pages total, A4.
`pdftotext` shows the Conclusion on page 4 and the "Limitations" heading
first on page 5 (line 327) — the main text (title/abstract through
Conclusion) occupies exactly pages 1–4, so the 4-page short-paper limit
holds and Limitations starts after the main text, on page 5.

**7. Anonymity: clean.** `main.tex:6` uses `[review]` mode and
`main.tex:29-41` a placeholder author block; `pdfinfo` shows empty Author
metadata; no section contains author-identifying names, affiliations, e-mail
or self-referential URLs (the only URLs are cited third-party tools in the
references); `ethics.tex:33-37` discloses AI assistance. The new routed text
adds nothing identifying.

## What is correct

- All 54 routed/router macros in `paper/numbers.tex:333-389` reproduce
  exactly from the named result JSONs (table under Q1), including the dev
  macros from `results/punct/final_config.json` and `routed.json`
  (cutoff 0.013/0.013/0.03, upper_min 0.001, thresholds 0.30/0.15 across
  seeds, matching TEST_ACCESS.md:34).
- The frontier claim (3/3 seeds, clean and corrupted, point estimates;
  all CIs positive) is exactly what the D45 item 2 test rule demands, and
  `make_numbers.py` enforces the faster-set membership from the timing
  records, with a 10% cross-session safety guard.
- The selection story matches the pre-fixed rules: pilot rule
  (lead ≥ +1.0, CI low > 0, sacrene ≥ −0.2) in `punct_decide.py:28,54-84`,
  pre-test rule over three seeds (every seed CI low > 0, mean lead ≥ +1.0)
  in `punct_decide.py:87-111`, `pretest_rule: PASS` recomputed from
  `final_config.json`; the winner `cleanonly48k` had the highest routed
  clean dev macro (85.15) among passing candidates (D49, STATUS.md:101).
- The router prose matches `routed.py:158-169` and `routed.json` condition
  for condition, including the per-seed cutoff and the cased-unpunctuated
  consequence (`limitations.tex:27-29`).
- The separate timing block is disclosed (`appendix.tex:280,290-292`) and
  the order margins (2.1× / 0.73×) are far outside session noise; the 0.8%
  cost is a same-block paired measurement.
- Honest negatives are kept: −6.32/−20.25 vs sat-3l-sm
  (`appendix.tex:243-244`), the pair's corrupted difference vs its own
  student (−0.19…+0.77, `limitations.tex:33-35`), the 2/1-language base of
  the anySeg/razdel leads, and the post-test origin of the whole framing
  (`abstract.tex:22-23`, `intro.tex:47-52`, `limitations.tex:4-21`).
- Four-page main text confirmed in `paper/main.pdf` (Limitations on page 5);
  anonymity intact (review mode, placeholder authors, empty PDF metadata).


## Lead's response (01:15 UTC, 12 December 2026)

No major issues. The minor issues were checked against the code; the
fixes are in the commit that files this review (same checks as the GLM
review's response: four pages, `check_numbers.py` exit 0, anonymity exit
0, 95 paper tests pass).

| Issue | Checked | Action |
|---|---|---|
| m1: "non-space" against "non-whitespace" | `routed.py` counts non-whitespace characters | Appendix G: "non-whitespace". |
| m2: punctuation set | `routed.json` | Named as a fixed set listed in the released `routed.json` (also GLM m3). |
| m3: empty input | `routed.py` | Stated (also GLM m2). |
| m4: the 0.8% cost is a same-block difference | `timing_d31` student 106,628 against `timing_punct` 112,199 | Results: "0.8% slower timed with it". Appendix G: the cost is meaningful only as the paired difference within one block. The abstract keeps the number; the appendix gives the condition. |
| m5: the student is not counted as a competitor | STATUS D50 addendum (recorded before any A14 comparison file existed) | Appendix G: "The student is one of the pair's two models and is not counted among the systems it is compared with." |
| m6: fragile envelope macros | — | `RoutedFourLeadMin` and `RoutedFourLeadMax` (also GLM m5). |
| m7: anySeg and razdel coverage | Table 7 and Limitations already give 2 and 1 languages | No change; the abstract already says each system is compared on the languages it supports. |

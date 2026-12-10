<!-- Filed by the lead. Reviewer B of round 3: Mistral Large 4
(mistral-large-4-0) through Vibe, run p3-paper-review-mistral (started
2026-12-10T16:38:11Z, USD 0.35, 36 steps), on a git-archive export of
commit 970f07d (the first draft reframed around the Pareto frontier, owner
decision D43). Reviewer A: GLM-5.3, filed beside this file. The review
text below is unedited; the lead's response follows it. -->

# ARR review, round 3 — "A Byte-Level Sentence Segmenter on the Speed–Accuracy Frontier for Text without Punctuation"

Review of `paper/main.pdf` (4 content pages + Limitations/Ethics p. 5 + references/appendix) and its source against the committed evidence: `paper/figures/pareto_{corrupted,clean}.json`, `results/final/compare/p2-hash-t3l-s{0,1,2}__vs__*.json`, `results/final/compare/tools/p2-hash-t3l-s{0,1,2}__tools_gate.json`, `results/speed2/timing_d31/*__t1.json`, `docs/STATUS.md`, `docs/TEST_ACCESS.md`, `results/final/TEST_LOG.jsonl`, and the round-1/round-2 reviews. I ran `scripts/paper/check_numbers.py` from this directory: all checks OK (349 macros, all source files exist — including the per-cell `results/final/test` cells, so the usefulness precision/recall macros resolve; figures and all 13 tables regenerate). I recomputed frontier points by hand from the JSONs (below).

## Paper summary

The paper distils SaT into a byte-level dilated-CNN student with a 67.1 MB hashed byte n-gram table (196,704 MACs/byte, +0.8% for the table). The pre-registered goal (SaT-matching accuracy at 10x speed) failed and is reported as failed: test macro F1 44.72 vs SaT's 65.33 without punctuation, 82.03 vs 91.47 clean (Table 1, p. 3). The adopted claim (owner decision D43, post hoc): on text without punctuation and casing, on one CPU thread, the student lies on the speed–accuracy Pareto frontier of the 18 measured systems — 9 faster systems are 36.89–45.97 F1 points worse (all CIs above zero, all 3 seeds), every more accurate system (sat-3l-sm fp32/int8, sat-3l, NNSplit on 9 languages) is at least 2.2x slower. On clean text the claim explicitly does not hold (anySeg, Punkt, Razdel, spaCy senter are faster and more accurate on their languages).

## Summary of strengths

- Every number is a generated macro from a committed result file; `check_numbers.py` passes in full on this export, and I re-derived the headline points by hand (see "What is correct"). The frontier claim is arithmetically exact against the files.
- What does not hold is stated prominently and repeatedly: abstract (p. 1), intro "Two things do not hold" (p. 2), Results with CIs vs the −1.0/−0.5 margins (p. 3), Conclusion (p. 4). Nothing is buried; clean-text domination by four tools is in the abstract, intro, results and Figure 2.
- Test hygiene is verifiable: one logged `start`/`done` pair per system per cell in `TEST_LOG.jsonl` (5,392 pairs, 21 systems), last entry 2026-12-10T11:44:53Z, before the framing decision D43 at 16:21 UTC; thresholds fixed on dev before the test runs (0.20/0.15/0.20, §4); post-hoc comparisons (sat-1l-sm, sat-3l, sat-3l-sm int8) computed from logged cells only (STATUS.md:227–238, D43).
- The post-hoc framing is disclosed in three places (abstract, intro, Limitations first paragraph) with the exact scope: configurations fixed beforehand, one test run each, nothing selected on test, claim chosen knowing the results.
- Careful speed protocol (isolated processes, 3-min warm-up, power gates, median of 3 reps) with the fp32-student-vs-int8-SaT asymmetry disclosed (student int8 is 3.1x slower, Table 6) and tools' call-only, one-thread protocol labelled.

## Summary of weaknesses

- The headline "across all 81 languages" overstates the claim: only the student and the four SaT rows span 81 languages; 10 of the 14 tools cover subsets (Razdel 1, anySeg 2, spaCy senter 7, Stanza/UDPipe/Ersatz 8, NNSplit 9, Punkt 19, PySBD 23, sentencizer 55 — `pareto_corrupted.json` `points[].n_langs`). The paired-difference design correctly handles the non-comparable absolute F1s, but the quantifier reads as if every comparison spans 81 languages.
- The frontier claim is post hoc (disclosed), so it is descriptive of 18 measured systems on one laptop and one thread, not a confirmatory result; the paper says this in Limitations but the title/abstract lead with the claim.
- "In each of three seeds" combines per-seed accuracy differences with one measured throughput (only seed 0 is timed; Table 6 and Figure 1 plot a single student point). The assumption (seeds 1/2 share the architecture) is in STATUS D43 but not stated in the paper.
- Results still says "beats 7 of the 14 tools on clean text" (results.tex:40) without the comparable-only count; the macros for it exist in `numbers.tex` (`\TestToolsBeatCleanComparable` = 6 of 10) but are unused — a regression of round-2 M3's fix.
- The contribution is modest: 20.6 points below SaT without punctuation, below SaT on every secondary protocol, and dominated on clean text by tools users actually have.

## Comments, suggestions and typos

- Figure 1's y-axis ("F1 minus the student's (points)", paired) is explained in the caption and the shaded region is correctly the "faster and more accurate" quadrant (`make_figures.py:496-507`, `pareto_region`), but a difference axis can be misread as absolute accuracy; the tools' own F1 range (0.10–3.41) belongs in the caption, not only the text.
- §6 is titled "Why the Student Reaches the Frontier" but reports dev ablations; the cross-system reason (fast tools split at punctuation and score ~0 on corrupted text) sits in the intro. One linking sentence would close the gap. Causal wording ("the corrupted views carry the student's accuracy", +16.34 [+15.92, +16.87]; clean-view-only −32.30 [−33.06, −31.84]) is supported by the cited dev CIs.
- No multiplicity note for 18 systems x 2 variants x 3 seeds; the frontier claim needs all faster tools' CIs above zero, which is conservative, but one sentence would pre-empt the question.
- sat-12l-sm was evaluated on test (TEST_ACCESS A10) but is absent from the 18-system set; stride-64 SaT is discussed via dev numbers only (+0.07/+0.97, Appendix C). Neither changes the frontier; a clause in Limitations would pre-empt reviewer questions.
- "Without punctuation" is defined clearly (benchmark corruption of written text, not speech output — §4, intro, Limitations) and the "is 44.7 F1 useful?" answer is supported by the cited numbers (precision 45.58 / recall 46.86; beats sat-1l-sm's 42.02 in 51/81 languages; faster alternatives ≤ 3.41 F1) without overclaiming.

## Soundness (1-5)

4 — methodology, statistics and reporting are sound and the numbers verify; the post-hoc claim is honestly disclosed; held from 5 by the 81-language overstatement and the unstated seed-speed assumption.

## Excitement (1-5)

3 — a real, verified speed–accuracy point and an exemplary negative-result disclosure, but the student stays far below SaT, loses on clean text to common tools, and the headline claim was chosen after seeing the test results.

## Overall assessment (1-5)

3.5 — a rigorous, verifiable short paper whose reframed claim is correct as stated in the files, weakened by post-hoc framing and headline overstatement.

## Reviewer confidence (1-5)

4.5 — I recomputed the frontier points from the JSONs, ran the number checker (passes), and cross-checked the test-access logs against STATUS times.

## Reproducibility

High. All prose numbers regenerate from committed files (`check_numbers.py`: OK, 349 macros; figures and tables regenerate); the per-cell test results are present in the export; the speed protocol is documented to batch sizes and power gates; run logs are committed.

## Major issues

- **M1 — "across all 81 languages" overstates the frontier claim.** Evidence: `paper/sections/abstract.tex:9-11`, `intro.tex:47-49`; `pareto_corrupted.json` `points[].n_langs` (Razdel 1, anySeg 2, senter 7, Stanza/UDPipe/Ersatz 8, NNSplit 9, Punkt 19, PySBD 23, sentencizer 55; only the 4 SaT rows and 4 tools have 81). Fix (no new test runs): reword the claim to "across all 81 languages against SaT, and on each tool's own languages" in title/abstract/intro; the paired design and Figure 1 caption already do the right thing.
- **M2 — Round-2 M3 is regressed: "7 of the 14 tools" counts tools the paper itself marks non-comparable.** Evidence: `results.tex:40` uses only `\TestToolsBeatClean`/`\TestToolsCount`; `\TestToolsBeatCleanComparable` (6) / `\TestToolsComparableCount` (10) exist in `numbers.tex` but appear in no section; Table 5 (p. 10) marks Stanza, UDPipe, spaCy senter, spaCy xx_sent_ud with †. Fix: add the existing macros' count to the Results sentence ("7 of 14; 6 of the 10 not trained on the test treebanks").

## Minor issues

- m1: seeds 1/2 are claimed on the frontier ("in each of three seeds") using seed 0's single measured throughput; only seed 0 is timed (Table 6 caption, Figure 1 "released seed"). State the assumption in the figure caption or Results.
- m2: Figure 1's difference y-axis could be misread; add the faster tools' own corrupted F1 range (0.10–3.41) to the caption.
- m3: no multiplicity statement for the 18-system x 2-variant x 3-seed comparisons.
- m4: §6 title promises a causal account of the frontier but delivers dev ablations; link to the punctuation-dependence of the fast tools.
- m5: sat-12l-sm (evaluated on test, TEST_ACCESS A10) and stride-64 SaT are absent from the comparison set; one Limitations clause would do.

## Earlier rounds

- Round 1: M1 (no test results) resolved — Tables 1/2/5/6 present, checker passes; M2 (equal-compute/RF wording) resolved ("0.8% more computation"; abl-deep +2.03 reported as compute/RF control); M3 (threshold confound) resolved (D35 rule, paired CIs, per-seed thresholds 0.20/0.15/0.20 in §4); M4 (single seed) resolved (rep-base/rep-hash rows in Table 4, files committed, checker OK); M5 (speed table/stride) resolved (Table 6 complete incl. 4 threads, latency, RSS; stride cost +0.07/+0.97 in Appendix C; tools call-only labelled); M6 (tools caveats in main text) resolved (Table 5 Langs + †); M7 (synthetic guard) resolved (checker passes on this export).
- Round 2: M1 (checker fails on export) resolved — I ran it here: all OK; M2 (boundary-identity claim) resolved ("at the same stride", stride check run and reported); M3 (7-of-14 counts a † tool) **not** carried into this draft (see M2 above); minors m2–m5, m7, m8 resolved in this version; m6 (owner TODOs: licence, AI wording) are process items outside the paper — the Ethics section now carries compute hours and the AI-assistance statement.

## What is correct

- Hand-recomputed frontier points: (i) student vs optimized SaT int8: 106,628.2978 / 6,860.0640 = 15.54x (`timing_d31/bytestudent__p2-hash-t3l-s0__fp32__t1.json` vs `fastsat__sat-3l-sm__s256b1int8pc__t1.json`); 225,339.83 / 12,574.62 = 17.92x on 4 threads. (ii) Student minus SaT fp32, corrupted, seed 0: point −20.579, 95% CI [−20.826, −20.329] (`p2-hash-t3l-s0__vs__sat-3l-sm_fp32.json` `variants.corrupted`), matching Table 1; seed mean −20.61. (iii) Student minus NNSplit, corrupted, seed 0: −5.670 [−6.264, −5.067] (`tools_gate.json` nnsplit row), speed ratio 106,628.30 / 47,826.04 = 2.229 → "2.2x slower"; per-seed gains 5.67/6.86/6.05. (iv) Clean dominator spaCy senter: clean point −1.427 [−1.798, −1.049], 238,137.85 / 106,628.30 = 2.23x faster.
- Across all three `tools_gate` files the 9 faster tools' corrupted points span 36.8897–45.9717 (paper: 36.89–45.97) with minimum CI lower bound 35.65 > 0; their own corrupted F1 spans 0.10–3.41; `pareto_corrupted.json` `region.faster_and_more_accurate` is empty and `student_on_frontier: true`; `pareto_clean.json` lists exactly anySeg, Punkt, Razdel, spaCy senter as faster-and-more-accurate (gaps 0.78–5.11). "At least 2.2x slower" for all more-accurate systems verified (39.9x, 15.5x, 17.6x, 2.23x).
- Test hygiene: `TEST_LOG.jsonl` has exactly one start/done pair per system per cell, last timestamp 2026-12-10T11:44:53Z, before D43 (16:21 UTC); TEST_ACCESS.md logs all access including the one deviation (a dev-only Punkt check after the test result, disclosed in STATUS); nothing was selected on test.
- The failure of the original goal is reported with numbers and CIs in four places; the post-hoc framing is disclosed in abstract, intro and Limitations; `check_numbers.py` passes in full (349 macros) on this export.


## Lead's response (16:53 UTC, 10 December 2026)

Fixes are in `eda251b` and `9bd6ac5`. Reviewer A (GLM-5.3) raised both
major issues as well; the response there has the details.

| Issue | What was checked | Action |
|---|---|---|
| M1 "across all 81 languages" | `pareto_corrupted.json` `points[].n_langs`. | Accepted; reworded as "on the 81-language benchmark, each system compared on the languages it supports" in the abstract and introduction. The title never carried the count. |
| M2 round-2 M3 regressed (7 of 14) | The comparable-count macros existed but were unused. | Accepted; Results restores "(6 of the 10 not trained on the test treebanks)". |
| m1 seed-speed assumption | Only seed 0 has timing records. | Stated in Results ("only the released seed was timed; the others share its architecture and size") and in Table 1's caption. |
| m2 the tools' own F1 in the caption | Page budget. | Kept in Results ("they score 0.10 to 3.41 F1 themselves") and in the introduction; the caption stays short for the page limit. |
| m3 multiplicity | 9 faster systems x 3 seeds. | Limitations (Statistical scope): the claim needs every faster system's interval to exclude zero in every seed; no correction is applied, and the smallest lower bound is 35.65 points. |
| m4 §6 title | The section's content. | Retitled "What Moves the Student along the Frontier", with the no-table comparison (reviewer A, M1). |
| m5 sat-12l-sm and stride-64 SaT absent | `results/final/test` has no sat-12l-sm cells: sat-12l-sm was evaluated only in the 10-language reproduction (TEST_ACCESS A4). TEST_ACCESS A10 names it as an operating-point-B reference, but no final cells exist. SaT's library default (stride 64) was timed at 667 chars/s. | Limitations now says both are slower than the SaT configurations shown, so neither could be faster than the student, and that we used them only for the reproduction, the timing of SaT's defaults and the stride check. |

One correction to the review's own claims: sat-12l-sm was not part of
the final 81-language test evaluation (see m5).

All checks were run after the last edit (`9bd6ac5`): latexmk exit 0, 0 undefined references; the content ends on page 4; `check_numbers.py` exits 0; 94 paper tests pass.

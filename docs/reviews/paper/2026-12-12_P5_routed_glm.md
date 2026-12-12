<!-- Filed by the lead. Review r5 of the routed-pair additions (D45 to D51): reviewer A (GLM-5.3, zai-glm-5-3, thinking high) through Vibe, run r5glm (started 2026-12-12T01:02:18.688657Z, USD 0.60, 46 steps), on a git-archive export of commit 3663495f. Two reviewers ran in parallel (reviewer B: Mistral Large 4 filed beside this file). The review text below is unedited; the lead's response follows it. -->

# Review r5: the routed-system additions (commit 3663495f)

## Summary verdict

I recomputed every routed-system macro by hand from the result JSONs:
all of them match, to the digit, including the four the brief names
(`RoutedSeedsCleanFrontier` = 3, the four per-tool clean lead ranges,
`RoutedVsStudentCorrMin/Max` = −0.19/+0.77, `RouterCostPctOne` = 0.8).
The order of events is disclosed honestly in the abstract, intro and
limitations; the router is described as `routed.py` implements it, with
the cased-without-punctuation consequence stated; the separate timing
block is disclosed with margins (2.1x / 0.73x) that make the faster/
slower split robust; the anySeg and razdel language counts are not
hidden; the main text still fits four pages with Limitations starting
on page 5; and I found no anonymity problem. The remaining issues are
about what the paper does *not* say: the clean-side frontier evidence
shown covers only the four tools that beat the student, not all nine
faster tools the claim needs; the unpunctuated path's re-thresholding
(0.15 vs the released 0.20) is disclosed only in words; and one
pre-registration sentence overstates when the rule was fixed relative
to what STATUS records. None of these changes the numbers; all have
one-line fixes. Accept with minor revisions.

## ARR form

**Summary.** A short paper on a byte-level student of SaT that claims a
speed-accuracy Pareto frontier position for unpunctuated text, and — new
in this revision — extends the claim to clean text with a second
clean-only student behind a punctuation/casing router, developed after
the first test results under dev-only selection rules and one logged test
run per seed.

**Strengths.**
- Every routed number in the paper is a macro traced to a specific JSON
  field, and the macros are correct (I recomputed them all; see "What is
  correct").
- The order of events is disclosed repeatedly and accurately: abstract
  (`paper/sections/abstract.tex:22-23`), intro
  (`paper/sections/intro.tex:52-55`), limitations
  (`paper/sections/limitations.tex:20-23`), appendix
  (`paper/sections/appendix.tex:225,239`).
- The router is described exactly as implemented, both conditions
  (`paper/sections/appendix.tex:216-222` vs
  `src/microsplit/routed.py:158-168`), and its sharpest failure mode —
  cased text without punctuation goes to the clean model — is stated
  (`paper/sections/limitations.tex:28-29`).
- The cross-session speed comparison is handled the right way: same-block
  student/routed timing, explicit disclosure of the separate block, and
  ratio margins (2.1x fastest-slower-faster gap, 0.73x) that make the
  faster/slower classification insensitive to session noise
  (`paper/sections/appendix.tex:288-293`); `make_numbers.py:826-831`
  even refuses to emit macros if any tool lands within 10% of the routed
  speed.
- The weakest comparisons (anySeg on 2 languages, razdel on 1) are flagged
  in the table (`paper/sections/appendix.tex:261-267`, Lang. column) and
  in limitations (`paper/sections/limitations.tex:31-32`).

**Weaknesses.**
- The clean-side frontier claim needs the pair to lead all nine faster
  tools; the paper shows per-tool leads only for the four that dominated
  the student.
- The unpunctuated path is the student re-thresholded to 0.15, while the
  released student (and the main table) uses 0.20 in seeds 0 and 2; the
  paper never gives these numbers, so the corrupted-side comparison
  mixes re-thresholding with routing.
- One pre-registration sentence claims more than STATUS supports.
- The contribution itself is a modest resource paper built on a
  negative result; the frontier framing is a fallback claim, openly said.

**Soundness: 4.** All claims check out against the logs; the gaps are of
presentation (evidence shown vs evidence held), not of computation.

**Excitement: 2.5.** A useful, honest negative-result-adjacent resource
paper; the routed pair is a competent fix, not a new idea.

**Overall: 3** (accept with minor revisions). Every number verified;
the disclosure standard is well above the norm; the required fixes are
sentences, not experiments.

**Confidence: 4.** I recomputed every routed macro from the JSONs and
read all the code and rule files. I did not run the test suite, any
model, or anything touching `data/sateval/`, and I did not read
`results/final/TEST_LOG.jsonl` (outside my reading list), so the "one
logged evaluation per seed" claim rests on TEST_ACCESS A14 and D50.

**Reproducibility: 4.** `final_config.json` records sha256 of every
seed's `routed.json` and gate summary and was committed before the test
run (TEST_ACCESS A14); macros cite exact JSON fields; the router and
decision procedure are executable (`src/microsplit/routed.py`,
`scripts/final_eval/punct_decide.py`). Deductions: the paper omits the
router's punctuation character set, the empty-input default, and the
unpunct threshold numbers.

## Major issues

1. **The clean-text frontier claim is not verifiable from the paper
   alone.** The abstract (`paper/sections/abstract.tex:20-21`) and
   conclusion (`paper/sections/conclusion.tex:5`) claim the pair is on
   the frontier on clean text, which under the pre-registered rule
   (STATUS D45 item 2) requires leading *all nine* faster tools in every
   seed. The paper's clean-side evidence is the four tools that beat the
   student (results.tex:47-49, `tab:routed`, appendix:239-241). The other
   five faster tools (blingfire, segtok, syntok, spaCy sentencizer,
   spaCy xx_sent_ud) have clean leads of +13.81 to +20.48 in the gate
   JSONs but appear nowhere; the macros that cover them
   (`RoutedCleanLeadMin` +1.63, `RoutedCleanLeadMax` +20.48,
   `RoutedSeedsCleanFrontier` 3, `RoutedFasterCount` 9;
   `paper/numbers.tex:334,337,339-340`) are defined and unused. I verified
   the claim holds (all nine clean points positive in all three seeds,
   minimum +1.63), but a reader cannot. **Fix:** one sentence in
   `app:routed`, e.g. "in every seed the pair also leads the other five
   faster tools on clean text, by +13.81 to +20.48 points
   (`RoutedCleanLeadMin`/`RoutedCleanLeadMax`)". Keep the four-tool table.

2. **The unpunctuated path's threshold is not given, and the
   corrupted-side comparison conflates re-thresholding with routing.**
   The pair's unpunct model is the student at 0.15 in every seed
   (`results/punct/final_models/final-cleanonly48k-s0/routed/routed.json`,
   `models.unpunct.threshold`; TEST_ACCESS A14), while the released
   student runs at 0.20 / 0.15 / 0.20 (TEST_ACCESS A13). The appendix says
   only "thresholded for development text without punctuation"
   (`paper/sections/appendix.tex:215-216`) with no numbers, and
   results.tex:51-52 reports "differs by −0.19 to +0.77 without
   punctuation" against "the student" — but the comparison file
   (`results/final/compare/final-cleanonly48k-s0__vs__current_student.json`,
   provenance: `threshold: 0.2`) is against the released student, so in
   seeds 0 and 2 the difference includes the 0.20→0.15 threshold change,
   not just routing. Only seed 1 (−0.19, identical model and threshold)
   isolates the router's effect. **Fix:** in `app:routed`, state both
   thresholds numerically ("the student at 0.15 in every seed, against
   its released 0.20/0.15/0.20") and label the −0.19/+0.77 range as
   measured against the released student.

3. **One pre-registration sentence claims more than the log supports.**
   "The rule was fixed before any candidate was trained"
   (`paper/sections/appendix.tex:225`) is true for the D45 item 3 gate
   (08:54, before clean48k started ~11:00), but the *candidate set* was
   adaptive: the third candidate (clean views only) was added in D48
   (STATUS:139-163) after the first two candidates' dev results were
   seen, and the choose-among-passers criterion was recorded in D47
   (STATUS:164) while the first candidate was mid-training with dev
   diagnostics in hand (STATUS:166-178: "what dev has shown so far, on
   clean48k at step 12,000"). The paper presents the three candidates as
   a fixed set. All of this stayed on dev data, so test validity is
   unaffected — but for a paper whose credibility rests on this kind of
   disclosure, the sentence overstates. **Fix:** add one clause, e.g.
   "the third candidate was added after the first two missed the rule on
   development data; every choice stayed on development data."

## Minor issues

1. `paper/sections/results.tex:45-46`: "a router sends every punctuated
   or cased input" overstates the rule. Text whose sentence-final
   punctuation density is below the cutoff (1.3% released seed) goes to
   the unpunct model even though it is punctuated; the appendix wording
   (appendix:217-220) is exact, the main-text gloss is not. Rephrase to
   "input with enough punctuation or casing".
2. The empty / all-whitespace input routes to the clean model
   (`src/microsplit/routed.py:159-162`, `routed.json` rule text); the
   paper does not say so. Half a sentence in `app:routed`.
3. The router's sentence-final punctuation set (`.!?…。！？؟۔।॥։።။។།`;
   `src/microsplit/routed.py:67-82`) appears only in the repo, not the
   paper. A footnote would make the router reproducible from the paper.
4. Seed 2's router cutoff 0.03 is the top of the D46 search grid
   (STATUS:66-68), i.e. a boundary optimum that may lie outside the
   searched range; the paper says only "the cutoff is chosen per seed"
   (appendix:219-220). Worth a parenthetical.
5. The lead range in results.tex:48-49 is assembled from two per-tool
   macros (`\RoutedPunktLeadMin`, `\RoutedAnysegLeadMax`). It is correct
   (min over the four tools and seeds = +1.63, max = +3.13) but fragile —
   a dedicated four-tool min/max macro pair would be safer against
   future number regeneration.
6. Appendix:232, "the clean-only one passed with the highest routed
   clean macro": deep48k also passed (D49, STATUS:101-108); reword to
   "passed, and had the highest routed clean macro of the two".
7. Unused macros (`RoutedSeedsCleanFrontier`, `RoutedSeedsCorrFrontier`,
   `RoutedFasterCount`, `RoutedCleanLeadMin/Max`, the
   `RoutedVsStudent*` CI macros) are fine as provenance, but see major
   issue 1 — several of them are exactly what the missing sentence needs.

## Questions

1. Seed 2's cutoff sits at the top of the router grid (0.03). Was any
   sensitivity check run beyond that boundary, and would a larger grid
   change the routed dev macro materially?
2. I could not read `results/final/TEST_LOG.jsonl` (outside my assigned
   files). Can the authors confirm it contains exactly one start/done
   pair per cell for the A14 routed run, as TEST_ACCESS A14 states?
3. All 12 timing slices in `timing_punct` route to the clean model
   (`per_slice_model` in the routed timing JSON). Throughput on input
   routed to the unpunct model is asserted equal by shared architecture —
   is that confirmed anywhere (e.g. the D47 untrained-shape timings)?
4. The dev sacrene allowance is −0.2 on the point estimate (STATUS D45
   item 3). Seed 1's test point is −0.19 with CI low −0.203
   (`final-cleanonly48k-s1__vs__current_student.json`). Confirm the
   allowance was always meant as point-estimate-only, as the wording
   suggests.

## What is correct

Recomputed by hand from the JSONs; every item matches the macro in
`paper/numbers.tex`.

- **`RoutedSeedsCleanFrontier` = 3** (numbers.tex:337). The nine faster
  tools (timing_d31 1-thread speed above the routed 111,262.98 chars/s:
  anySeg, blingfire, Punkt, razdel, segtok, sentencizer, senter, syntok,
  xx_sent_ud; from `paper/figures/pareto_clean.json` speeds) all have
  `clean.point >= 0` in
  `results/final/compare/tools/final-cleanonly48k-s{0,1,2}__tools_gate.json`
  (in fact all 14 tools are positive in all seeds; minimum +1.628, Punkt
  seed 1). `RoutedSeedsCorrFrontier` = 3 likewise (minimum corrupted
  point +35.89, razdel seed 0; NNSplit's −6.8 to −7.1 does not count, it
  is slower at 47,826 chars/s).
- **The four per-tool clean lead ranges** (routed minus tool, over the
  three seeds; gate JSONs): Punkt +1.628/+1.667/+1.684 → **+1.63 to
  +1.68**; senter +1.801/+1.857/+1.847 → **+1.80 to +1.86**; anySeg
  +3.101/+2.999/+3.127 → **+3.00 to +3.13**; razdel
  +2.327/+2.166/+2.424 → **+2.17 to +2.42** (numbers.tex:344-345,
  348-349, 352-353, 356-357). CI-low mins +1.42, +1.46, +2.31, +0.83 —
  all match (numbers.tex:346, 350, 354, 358). Language counts 19, 7, 2,
  1 match the gate rows.
- **`RoutedVsStudentCorrMin` = −0.19, `Max` = +0.77**
  (numbers.tex:368-369): corrupted points vs the current student
  +0.500 / −0.190 / +0.768 in
  `results/final/compare/final-cleanonly48k-s{0,1,2}__vs__current_student.json`.
  Clean +2.917/+3.448/+3.003 → +2.92/+3.45 (numbers.tex:364-365) also
  match, as do the CI macros (−0.20, +0.90, +2.79, +3.57).
- **`RouterCostPctOne` = 0.8** (numbers.tex:376): (1 −
  111,262.98/112,198.95) × 100 = 0.834, from
  `results/speed2/timing_punct/routed__final-cleanonly48k-s0__fp32__t1.json`
  and `bytestudent__p2-hash-t3l-s0__fp32__t1.json`. `RouterCostPctFour`
  = (1 − 222,436.36/225,164.50) × 100 = 1.21 → 1.2. Speeds 111,263 /
  222,436 / 112,199 / 225,165 and RSS 703 / 574 MiB all match the
  timing JSONs.
- **Other routed macros verified:** `RoutedCleanMean` 85.15, mean of
  85.22/85.09/85.14; `RoutedCorrMean` 45.08, mean of 45.25/44.74/45.25;
  `RoutedSatCleanDiffMean` −6.32 and `RoutedSatCorrDiffMean` −20.25
  (means of the vs-sat points); `RoutedCorrLeadMin` +35.89 and
  `RoutedCorrCiLowMin` +34.79 (razdel seed 0); `RoutedCleanCiLowMin`
  +0.83 (razdel seed 1); `RoutedFasterCount` 9;
  `RoutedFasterMinRatio` 2.1 (senter 238,138/111,263 = 2.14);
  `RoutedSlowerMaxRatio` 0.73 (UDPipe 80,856/111,263 = 0.727).
- **Dev macros verified** from `results/punct/final_config.json` and the
  s0 `routed.json`: lead min +1.16 (anySeg seed 0), CI-low min +0.25,
  mean-lead min +1.29 (anySeg), sacrene min −0.02 (seed 1), 9 faster
  tools, cutoff 1.3%, upper_min 0.1%, clean threshold 0.30;
  `pretest_rule: PASS` is consistent with the D45 item 3 rule as
  implemented in `scripts/final_eval/punct_decide.py:83-112`.
- **Router description matches the implementation.**
  `paper/sections/appendix.tex:216-222` states both conditions
  (uppercase >= 0.1% of cased letters, or sentence-final punctuation >=
  1.3% of non-space characters, cutoff per seed) exactly as
  `src/microsplit/routed.py:158-168` (`route_text`) and `routed.json`
  implement them; seed 2's cutoff is indeed 0.03.
- **The cased-without-punctuation consequence is stated**
  (`paper/sections/limitations.tex:26-29`), together with the
  mixed-input caveat and the anySeg/razdel language counts (lines
  31-32), and the "not always at least as accurate as the student it
  contains" admission (lines 33-35), which matches the recomputed range.
- **Order of events disclosed:** abstract (lines 22-23), intro
  (lines 52-55), limitations (lines 20-23), appendix (lines 225-236,
  239). The rule quoted in the appendix matches D45 item 3 and
  `punct_decide.py` verbatim in substance.
- **Speed fairness:** `tab:routed-speed`'s caption says "timed together
  in one block" and the text says the block "ran separately from
  Table 3" with the 2.1x / 0.73x margins
  (`paper/sections/appendix.tex:288-293`). The student appears in both
  blocks (106,628 in timing_d31 vs 112,199 in timing_punct, ~5% session
  spread), and the nearest boundary (UDPipe at 0.73x) is far outside
  that spread, so the faster/slower split is robust. `make_numbers.py`
  refuses any tool within 10% of the routed speed.
- **Statistics:** the frontier claim uses point estimates per the
  pre-registered D45 item 2 rule, with CIs reported beside; the CIs
  also exclude zero on both text kinds (min clean +0.83, min corrupted
  +34.79), so the claims hold under the stricter reading too. anySeg
  (2 languages) and razdel (1) are flagged in `tab:routed` and
  limitations; I found no statement that generalizes them beyond their
  languages.
- **Page limit:** main text ends on page 4 (line 326 in the PDF);
  Limitations starts at the top of page 5 (line 327). 14 pages total
  with references and appendices.
- **Anonymity:** the submission is anonymized ("Anonymous ACL
  submission", `paper/main.tex:4,28-30`); none of the new routed text
  contains names, paths, or identifying details (the `% Source:` comments
  in the appendix are LaTeX comments, not rendered).


## Lead's response (01:15 UTC, 12 December 2026)

Each major issue was checked against the code and STATUS before it was
acted on. The fixes are in the commit that files this review; after the
last edit: latexmk exit 0, 0 undefined references, the main text ends on
page 4 (Limitations starts page 5), `check_numbers.py` exit 0, the
anonymity check exit 0, and 95 paper tests pass.

| Issue | Checked | Action |
|---|---|---|
| M1: the clean frontier is shown only for four of the nine faster tools | `final-cleanonly48k__test_rule.json`: every one of the nine clean points is ≥ +1.63; the other five are ≥ +13.81 | Appendix G says the pair leads all `\RoutedFasterCount` faster tools in every seed, and that the other `\RoutedOtherCount` trail by at least `\RoutedOtherLeadMin` (new macros). |
| M2: the unpunctuated threshold is not given, and the student comparison mixes in a change of threshold | `routed.json` of every seed: unpunct 0.15; released student 0.20/0.15/0.20 (A13); the compare files' `b` is the released export | New macro `RoutedUnpunctThr` (checked equal across the seeds). Appendix G states both thresholds and that the difference includes the change of threshold where they differ. Results and Limitations now say "released student". |
| M3: "the rule was fixed before any candidate was trained" overstates | STATUS D45 (08:54, before clean48k), D47 (written while clean48k trained), D48 (after clean48k missed) | Reworded: the pass rule came first, the choice among passing candidates was fixed while the first trained, and the third candidate was added after the first narrowly missed; development data only. |
| m1: "every punctuated or cased input" | `routed.py` route rule | Results: "input with enough punctuation or any capitals". |
| m2: empty input | `routed.py` | Appendix G: empty input goes to the clean-text student. |
| m3: punctuation set | `routed.json` `router.punctuation` | Appendix G names it as a fixed set listed in the released `routed.json`. The non-Latin marks are not typeset (pdfLaTeX). |
| m4: seed 2's cutoff at the top of the grid | `routed.json` s2 cutoff 0.03 = grid maximum | Appendix G: "one seed's lies at the top of the grid". |
| m5: the four-tool range is built from two per-tool macros | — | New macros `RoutedFourLeadMin` and `RoutedFourLeadMax` (min and max over the four tools and the seeds), with tests. |
| m6: "passed with the highest" | D49: deep48k also passed | "the last two passed, and the clean-only one had the higher routed clean macro". |

Answers:
- **Q1.** No search beyond the grid's top cutoff was run. The cutoff was
  chosen on development data, and the boundary optimum is now disclosed.
- **Q2.** Yes. `TEST_LOG.jsonl` has 1,896 cells for the three routed
  seeds (632 each), each with exactly one `start` and one `done` event,
  counted from the log.
- **Q3.** The timing text is punctuated, so `timing_punct` measures the
  clean-text path. The unpunctuated path is the student itself, timed in
  the same block (112,199 chars/s). Appendix G now says so.
- **Q4.** Yes. D45 item 3 states the −0.2 allowance as a point
  difference on development data. On test, the difference is reported,
  not tested.

<!-- Filed by the lead. Confirmation round r6 on the routed-pair fixes: reviewer A (GLM-5.3, zai-glm-5-3, thinking high) through Vibe, run r6glm (started 2026-12-12T01:16:25.572913Z, USD 0.70, 56 steps), on a git-archive export of commit aafc5a6c. Two reviewers ran in parallel (reviewer B: Mistral Large 4 filed beside this file). The review text below is unedited; the lead's response follows it. -->

# Review r6: confirmation round on the routed-pair fixes (commit aafc5a6c)

Scope and method: I re-derived every number the fixes introduced
(`RoutedUnpunctThr`, `RoutedFourLeadMin/Max`, `RoutedOtherLeadMin`,
`RoutedOtherCount`, the released thresholds in Appendix G, and the
router facts around them) from the three
`results/final/compare/tools/final-cleanonly48k-s*__tools_gate.json`,
the three `results/punct/final_models/final-cleanonly48k-s*/routed/routed.json`,
the three `final-cleanonly48k-s*__vs__current_student.json`,
`docs/TEST_ACCESS.md` A13/A14 and `docs/STATUS.md` D45–D50, and read the
fixed sections against `src/microsplit/routed.py` and
`scripts/paper/make_numbers.py`. I did not run the test suite, any
model, or anything reading `data/sateval/`.

## Verdicts on the r5 issues

### Reviewer A (GLM-5.3)

**M1 (clean frontier shown for only four of nine faster tools) —
resolved.** Appendix G now carries the missing evidence:
"In every seed the pair leads all \RoutedFasterCount{} faster tools on
clean text: Table~\ref{tab:routed} gives the four that are more
accurate than the student, and the other \RoutedOtherCount{} trail by
at least \RoutedOtherLeadMin{} points."
(`paper/sections/appendix.tex:248-251`). Both sides verify against the
gate JSONs (see number checks). The claim is now checkable from the
paper alone, which is what M1 asked for.

**M2 (unpunctuated threshold not given; student comparison conflates
re-thresholding with routing) — resolved.** "The unpunctuated path is
the student itself at \RoutedUnpunctThr{} in every seed, its optimum on
development text without punctuation; the released student uses
\TestSeedZeroThr, \TestSeedOneThr{} and \TestSeedTwoThr{}" 
(`appendix.tex:215-218`), and "The comparison with the student uses its
released thresholds, so where these differ from \RoutedUnpunctThr{} the
difference without punctuation includes the change of threshold"
(`appendix.tex:252-254`). The comparison is now labelled correctly in
the results ("Against the released student it gains …", 
`paper/sections/results.tex:50-51`) and in the limitations ("its
difference to the released student ranges from … partly through a
different threshold", `paper/sections/limitations.tex:33-36`).

**M3 (pre-registration sentence overstates) — resolved.** The sentence
is now: "The pass rule was fixed before any candidate was trained; how
to choose among passing candidates was fixed while the first one
trained, and the third candidate was added after the first narrowly
missed the rule. Every choice used development data only."
(`appendix.tex:230-233`). This matches the record: the D45 pilot rule
precedes clean48k; D47 ("Choosing the final clean model … Recorded
before any deep-model accuracy exists") was written while clean48k
trained; D48 added cleanonly48k after clean48k's dev miss against
anySeg (+0.92 [−0.01, +1.92]).

**m1 ("every punctuated or cased input") — partly.** The flagged
sentence is now "a router sends input with enough punctuation or any
capitals" (`results.tex:45-46`). The punctuation side is fixed, but
"any capitals" overstates in the opposite direction: the rule is
upper_share ≥ 0.1% of cased letters (`appendix.tex:220-221`,
`routed.py:158-168`, `upper_min` 0.001), so one capital in a long
lowercased text does *not* route to the clean model. The fix moved the
imprecision rather than removing it (new minor 1). The abstract's gloss
"behind a router that sends it punctuated or cased input"
(`paper/sections/abstract.tex:19-20`) still carries the original
looseness.

**m2 (empty input not mentioned) — resolved, with a nit.** "empty
input goes to the clean-text student" (`appendix.tex:224`) is true and
is the requested half-sentence. The implementation routes *any* input
with no non-whitespace characters there, not only the empty string
(`routed.py:108-118,163-164`); see new minor 3.

**m3 (punctuation set not in the paper) — resolved.** "sentence-final
punctuation (a fixed set of marks across scripts, listed in the
released \texttt{routed.json})" (`appendix.tex:221-223`). The set is in
`router.punctuation` of every seed's routed.json; not typesetting the
non-Latin marks is the option the Mistral review explicitly allowed.

**m4 (seed 2 cutoff at the grid top) — resolved in substance, with a
new grammar bug.** "the cutoff is chosen per seed (\RouterCutoffPct{}\%
for the released seed; one seed's lies at the top of the grid)"
(`appendix.tex:226-227`). The fact verifies: seed 2's cutoff is 0.03
and the D46 grid runs "on a 0.0005 grid up to 0.03". But "one seed's
lies" is missing its noun and renders that way in the PDF (p. 12); see
new minor 2.

**m5 (range assembled from two per-tool macros) — resolved.**
`results.tex:47-48` now uses the dedicated
`\RoutedFourLeadMin{}`/`\RoutedFourLeadMax{}` (+1.63/+3.13, both
recomputed), generated as min/max over the four named tools and the
seeds (`make_numbers.py:901-908`) with tests
(`tests/test_paper_routed_macros.py:132-134`; not run, per the rules).

**m6 ("passed with the highest") — resolved.** "Of three candidates
(mixed clean and lowercased views, a deeper and narrower network,
clean views only), the last two passed, and the clean-only one had the
higher routed clean macro." (`appendix.tex:238-241`). Matches D49:
cleanonly48k (85.15) and deep48k (84.85) both pass; clean48k fails.

**m7 (unused macros)** — no action was required, as the issue itself
said; several of them (`RoutedFasterCount`, `RoutedOtherLeadMin/Count`)
are now used by the M1 sentence.

### Reviewer B (Mistral Large 4)

**m1 ("non-space" vs "non-whitespace") — resolved.** "at least
\RouterCutoffPct{}\% of its non-whitespace characters"
(`appendix.tex:222`), matching `routed.py`'s `text.split()`-based
count.

**m2 (punctuation set) — resolved.** Same sentence as GLM m3
(`appendix.tex:221-223`), the fix option this review proposed.

**m3 (empty input) — resolved**, same sentence as GLM m2
(`appendix.tex:224`), same whitespace nit (new minor 3).

**m4 (0.8% cost stated as a point fact) — partly.** The results now say
"is \RouterCostPctOne{}\% slower timed with it" (`results.tex:53`) and
Appendix G states the condition fully: "This block ran separately from
Table~\ref{tab:speed}, and the same student configuration runs at
different speeds in the two blocks, so the router's cost is meaningful
only as the paired difference within one block"
(`appendix.tex:301-304`). The abstract keeps the bare "at
\RouterCostPctOne{}\% lower speed" (`abstract.tex:21`) — the one place
this review's fix pointed at. The response says this is deliberate; I
still think it is worth five words (new minor 4), because against the
student's speed in the main timing block (106,628 chars/s) the pair is
*faster*, not 0.8% slower, so the unqualified abstract number is true
only under the paired reading.

**m5 (student not counted as a competitor) — resolved.** "The student
is one of the pair's two models and is not counted among the systems it
is compared with." (`appendix.tex:304-305`). Matches the D50 addendum.

**m6 (fragile envelope macros) — resolved.** Same dedicated macros as
GLM m5.

**m7 (anySeg/razdel language base) — resolved by its own "none
required".** Table 7 (`appendix.tex:259-262`) and the limitations
(`limitations.tex:31-32`) still give the 2- and 1-language bases, and
the abstract keeps "each system compared on the languages it supports"
(`abstract.tex:9`).

## Number checks

All recomputed by hand from the files cited in `paper/numbers.tex`;
every one matches.

| Number | Paper | Recomputed | Verdict |
|---|---|---|---|
| `RoutedUnpunctThr` (numbers.tex:388) | 0.15 | `models.unpunct.threshold` = 0.15 in all three seeds' routed.json; A14 records "the current student p2-hash-t3l-s\<s\> (threshold 0.15)"; `make_numbers.py:1046-1050` refuses to emit the macro if the seeds differ | match |
| `RoutedFourLeadMin` (344) | +1.63 | min clean.point×100 over {Punkt, senter, anySeg, razdel} × 3 seeds = 1.6276 (Punkt, s1) | match |
| `RoutedFourLeadMax` (345) | +3.13 | max of the same = 3.1274 (anySeg, s2) | match |
| `RoutedOtherLeadMin` (346) | +13.81 | min over the other five faster tools × seeds = 13.8126 (spaCy sentencizer, s1); "at least +13.81" holds, 13.8126 ≥ 13.81 | match |
| `RoutedOtherCount` (347) | 5 | blingfire, segtok, spaCy sentencizer, syntok, spaCy xx_sent_ud | match |
| Released thresholds, Appendix G (appendix.tex:216-218) | 0.20, 0.15, 0.20 | A13: "s0 0.20, s1 0.15, s2 0.20"; the three `vs__current_student.json` provenance blocks record `bytestudent:...p2-hash-t3l-s{0,1,2}` at threshold 0.2/0.15/0.2 | match |
| Frontier sentence built on them (appendix.tex:248-251) | leads all 9 in every seed | all 27 clean points (9 tools × 3 seeds) positive; minimum +1.6276 (Punkt, s1); four in Table 7 lead +1.63…+3.13; other five ≥ +13.81 | match |
| Router facts in the same paragraph | upper 0.1%, cutoff 1.3%, clean thr 0.30, grid-top cutoff | `upper_min` 0.001 and `models.clean.threshold` 0.30 in all routed.json; cutoff 0.013 (s0/s1); s2 cutoff 0.03 = top of the D46 grid | match |

Spot-checks of numbers the fixes did not touch (regenerated but
expected unchanged): Table 7 rows — Punkt +1.63 to +1.68, CI +1.42, 19
langs; senter +1.80 to +1.86, +1.46, 7; anySeg +3.00 to +3.13, +2.31,
2; razdel +2.17 to +2.42, +0.83, 1; `RoutedVsStudentCleanMin/Max`
+2.92/+3.45 and `CorrMin/Max` −0.19/+0.77 with CI macros +2.79/+3.57/
−0.20/+0.90; `RoutedCleanCiLowMin` +0.83; `RoutedCorrLeadMin` +35.89;
`RoutedFasterCount` 9. All match the JSONs to the digit. The appendix's
"its optimum on development text without punctuation" for the 0.15
matches D50/D45 item 5 ("at its sacrene dev optimum, 0.15 in every seed
… not at its released threshold").

Two observations from the imprecision sweep (question 3):

- **Different bases:** none found in the rendered text. The one
  candidate is `results.tex:48-49`, where "every CI at or above
  \RoutedCleanCiLowMin{}" in a sentence about the four dominators uses
  a macro defined over all nine faster tools (`numbers.tex:341`). The
  values coincide (both minima are razdel seed 1, +0.83), so the
  sentence is true today; the macro is defined over a wider set than
  the sentence's subject, which is only a regeneration-robustness
  nit of the kind m5/m6 were about.
- **"At least X" where the minimum rounds to X:** the two
  fix-introduced instances are safe (+13.81 ≤ 13.8126; +35.89 ≤
  35.8917). The one place the pattern fails is pre-existing (minor 5
  below).

## New issues

### Major

None.

### Minor

1. **"Any capitals" overstates the casing rule** (introduced by the m1
   fix). `results.tex:46`: the router sends text to the clean student
   when capitals make up at least 0.1% of its cased letters
   (`appendix.tex:220-221`, `routed.py:158-168`); one capital letter in
   a long lowercased text does not. Fix: "a router sends input with
   enough punctuation or enough capitals", and optionally align the
   abstract's "punctuated or cased input" (`abstract.tex:19-20`).
2. **Grammar bug in the m4 fix.** `appendix.tex:227`: "one seed's lies
   at the top of the grid" — the possessive has no head noun, and it
   renders that way in the PDF (p. 12). Fix: "one seed's cutoff lies at
   the top of the grid".
3. **"Empty input" is narrower than the implementation** (residue of
   GLM m2 / Mistral m3). `routed.py` routes any input with no
   non-whitespace characters, not just the empty string, to the clean
   model (`ROUTER_RULE_DOC`; `_counts` returns (0, 0)). Fix:
   `appendix.tex:224` "empty input" → "input with no non-whitespace
   characters, including the empty string".
4. **The abstract keeps the unqualified 0.8%** (residue of Mistral m4,
   a deliberate choice per the response). `abstract.tex:21` "at
   \RouterCostPctOne{}\% lower speed" is true only as the same-block
   paired difference; against the student's main-block speed (106,628
   chars/s) the pair is faster, not slower. Fix: "at 0.8% lower speed
   in the same timing block", or drop the phrase from the abstract.
5. **Pre-existing, not introduced by this commit, but it is the one
   live case of "at least X" undercut by rounding.**
   `appendix.tex:241-243`: "it led the \RoutedDevToolsCount{} faster
   tools by at least \RoutedDevLeadMin{} points" — the dev minimum in
   `final_config.json` is 1.15989, which rounds to +1.16 but is below
   it. Fix: floor the emitted value (+1.15) or reword to "by +1.16
   points (rounded minimum)".

## Overall verdict

**Accept.** With these fixes the routed pair is fully verifiable from
the paper alone: every number recomputes from its cited JSON to the
digit (I re-derived all of the new macros myself), the router
description now matches `routed.py` condition by condition including
the degenerate-input case and the boundary-optimum cutoff, the
candidate-selection story matches STATUS D45–D49 including its
adaptive parts, and the clean-text frontier claim is now backed by an
in-paper sentence covering all nine faster tools rather than four. The
routed additions read as an honest, well-instrumented repair of a
failed original claim, with the order of events disclosed everywhere
it matters. What remains is four word-level imprecisions and one
rounding nit — all one-line edits, none touching a number or a claim's
substance.

Page limit: still met. In `paper/main.pdf` (built after the last edit,
01:14:33 UTC) the main text ends on page 4 (pdftotext line 326),
Limitations starts at the top of page 5 (line 327), 14 pages total.


## Lead's response (12 December 2026)

Both reviewers confirm that all r5 issues are resolved and find no new
major issue. The new minor issues were checked against the code and the
JSONs. The fixes are in the commit that files this review; after the
last edit: latexmk exit 0, 0 undefined references, the main text ends on
page 4, `check_numbers.py` exit 0, the anonymity check exit 0.

| Issue (GLM / Mistral) | Checked | Action |
|---|---|---|
| "any capitals" overstates the rule; the abstract's "punctuated or cased input" (GLM 1, Mistral N1) | `routed.py`: upper_share must reach upper_min (0.1%) | Results and abstract: "input with enough punctuation or capitals". |
| "one seed's lies" has no noun (GLM 2) | — | "one seed's cutoff lies at the top of the searched range". |
| "empty input" is narrower than the code (GLM 3) | `routed.py`: input with no non-whitespace characters goes to the clean model | "input without non-whitespace characters goes to the clean-text student". |
| The abstract's bare 0.8% (GLM 4, Mistral N4) | `timing_d31` student 106,628 against `timing_punct` 112,199 | Removed from the abstract. Results ("timed with it") and Appendix G give it as the same-block difference. |
| "at least" rounded up (GLM 5, Mistral N3) | `final_config.json`: 1.159891 and 1.286607 | Reworded to "smallest lead … was". Every other "at least" in the new text was checked: 13.8126 → 13.81, 35.8917 → 35.89, 0.8319 → 0.83, 34.7942 → 34.79. The same check on the README and the model card found "35.9" and "+14.1", now 35.8 and +14.0. |
| Mixed bases in the CI floor (Mistral N2) | `RoutedCleanCiLowMin` is over all nine tools | New macro `RoutedFourCiLowMin` over the four tools, used in Results; test added. |
| "on a grid" (Mistral N5) | STATUS D46: the cutoff on a 0.0005 grid; upper_min from four values | "over a small search set". |

<!-- Filed by the lead. Confirmation round r6 on the routed-pair fixes: reviewer B (Mistral Large 4, mistral-large-4-0, thinking high) through Vibe, run r6mistral (started 2026-12-12T01:16:25.643042Z, USD 0.35, 39 steps), on a git-archive export of commit aafc5a6c. Two reviewers ran in parallel (reviewer A: GLM-5.3 filed beside this file). The review text below is unedited; the lead's response follows it. -->

# Review r6: confirmation round on the routed-pair fixes (commit `aafc5a6c`)

Scope: commit `aafc5a6c` (the fixes to r5) on a git-archive snapshot.
I re-read both r5 reviews and the lead's responses, the changed sections
(`paper/sections/{abstract,intro,results,conclusion,limitations,appendix}.tex`),
`scripts/paper/make_numbers.py` and `paper/numbers.tex`, and recomputed every
new number from the cited result files. I did not run the test suite, any
model, or anything that reads `data/sateval/`.

## Verdicts per earlier r5 issue

### GLM r5 (2026-12-12_P5_routed_glm.md)

- **M1 (clean frontier shown only for 4 of 9 faster tools): resolved.**
  `paper/sections/appendix.tex:248-251`: "In every seed the pair leads all
  \RoutedFasterCount{} faster tools on clean text: Table~\ref{tab:routed}
  gives the four that are more accurate than the student, and the other
  \RoutedOtherCount{} trail by at least \RoutedOtherLeadMin{} points."
  Verified: 9 faster tools, other 5, minimum lead +13.81 (see number checks).
- **M2 (unpunctuated threshold not given; comparison conflates
  re-thresholding with routing): resolved.** `appendix.tex:215-218` now gives
  "the student itself at \RoutedUnpunctThr{} in every seed ... the released
  student uses \TestSeedZeroThr, \TestSeedOneThr{} and \TestSeedTwoThr{}";
  `appendix.tex:252-254`: "The comparison with the student uses its released
  thresholds, so where these differ from \RoutedUnpunctThr{} the difference
  without punctuation includes the change of threshold"; `results.tex:49`
  and `limitations.tex:34-36` now say "released student". Thresholds verified
  (below): routed unpunct 0.15 in all seeds, released 0.20/0.15/0.20, so the
  caveat applies to seeds 0 and 2 exactly as the `vs__current_student.json`
  provenance shows.
- **M3 ("the rule was fixed before any candidate was trained" overstates):
  resolved.** `appendix.tex:230-233`: "The pass rule was fixed before any
  candidate was trained; how to choose among passing candidates was fixed
  while the first one trained, and the third candidate was added after the
  first narrowly missed the rule. Every choice used development data only."
  Matches STATUS D45 (08:54, before any candidate), D47 (11:49, while
  `clean48k` was at step 12,000), D48 (`clean48k` fails only against anySeg,
  +0.92 [−0.01, +1.92] — "narrowly missed").
- **m1 ("a router sends every punctuated or cased input"): partly.**
  `results.tex:45-46` is fixed ("a router sends input with enough
  punctuation or any capitals"), but `abstract.tex:19-21` still says "behind
  a router that sends it punctuated or cased input" — the same overstatement
  in the abstract (see new issue N1).
- **m2 (empty input): resolved.** `appendix.tex:224`: "empty input goes to
  the clean-text student", matching `routed.py:158-168` (`nws == 0 → clean`)
  and the rule text in every seed's `routed.json`.
- **m3 (punctuation set): resolved.** `appendix.tex:221-222`: "sentence-final
  punctuation (a fixed set of marks across scripts, listed in the released
  \texttt{routed.json})"; `router.punctuation` is present in all three seeds'
  `routed.json` and equals `SENTENCE_FINAL_PUNCT` in `src/microsplit/routed.py:82-97`.
- **m4 (seed 2's cutoff at the top of the grid): resolved.**
  `appendix.tex:226-227`: "one seed's lies at the top of the grid". Verified:
  seed 2's `routed.json` has `router.cutoff` 0.03 and STATUS D46's grid runs
  "up to 0.03".
- **m5 (fragile envelope macros): resolved.** New macros
  `RoutedFourLeadMin`/`RoutedFourLeadMax` (`make_numbers.py:901-910`,
  `paper/numbers.tex:344-345`), now used at `results.tex:48` in place of the
  `\RoutedPunktLeadMin`–`\RoutedAnysegLeadMax` pair.
- **m6 ("passed with the highest routed clean macro"): resolved.**
  `appendix.tex:238-241`: "the last two passed, and the clean-only one had
  the higher routed clean macro" — matches D49 (`deep48k` 84.85 also passes;
  `cleanonly48k` 85.15).
- **m7 (unused macros): resolved where it mattered.** `RoutedFasterCount`,
  `RoutedOtherCount`, `RoutedOtherLeadMin`, `RoutedFourLeadMin/Max` are now
  used; `RoutedCleanLeadMin/Max`, `RoutedSeeds{Clean,Corr}Frontier` remain
  defined-but-unused, which r5 already accepted as provenance.

### Mistral r5 (2026-12-12_P5_routed_mistral.md)

- **m1 ("non-space" vs "non-whitespace"): resolved.** `appendix.tex:222`:
  "at least \RouterCutoffPct{}\% of its non-whitespace characters"
  (`routed.py` counts non-whitespace).
- **m2 (punctuation set not in the paper): resolved.** Same fix as GLM m3
  (`appendix.tex:221-222`).
- **m3 (empty input): resolved.** Same fix as GLM m2 (`appendix.tex:224`).
- **m4 (0.8% cost is a same-block paired difference): resolved.**
  `results.tex:53`: "is \RouterCostPctOne{}\% slower timed with it";
  `appendix.tex:305-309`: "the same student configuration runs at different
  speeds in the two blocks, so the router's cost is meaningful only as the
  paired difference within one block". The abstract keeps the bare number
  (`abstract.tex:21`) — see new issue N4.
- **m5 (student not counted as a competitor): resolved.**
  `appendix.tex:304-305`: "The student is one of the pair's two models and
  is not counted among the systems it is compared with."
- **m6 (fragile envelope macros): resolved.** Same fix as GLM m5.
- **m7 (anySeg/razdel language base): resolved (no change needed).**
  `abstract.tex:10-11` ("each system compared on the languages it supports"),
  Table 7's Lang. column, and `limitations.tex:31-32` all still carry the
  2/1-language disclosure.

## Number checks (every number the fixes introduced, recomputed from source)

- **`RoutedUnpunctThr` = 0.15** (`numbers.tex:388`). `models.unpunct.threshold`
  is 0.15 in all three of
  `results/punct/final_models/final-cleanonly48k-s{0,1,2}/routed/routed.json`;
  `make_numbers.py:1043-1052` hard-fails if the seeds differ. Also matches the
  `threshold.unpunct: 0.15` in each `final-cleanonly48k-s*__vs__current_student.json`
  provenance and STATUS D50. Correct.
- **`RoutedFourLeadMin` = +1.63, `RoutedFourLeadMax` = +3.13**
  (`numbers.tex:344-345`; `make_numbers.py:901-910`, min/max of
  `clean.point × 100` over Punkt, spaCy senter, anySeg, razdel × 3 seeds in the
  three `results/final/compare/tools/final-cleanonly48k-s*__tools_gate.json`).
  Recomputed: min = 1.627639 (Punkt, seed 1) → +1.63; max = 3.127363 (anySeg,
  seed 2) → +3.13. Correct.
- **`RoutedOtherLeadMin` = +13.81, `RoutedOtherCount` = 5**
  (`numbers.tex:346-347`; `make_numbers.py:911-919`). The faster set (tools of
  `figures.pareto` with `timing_d31` 1-thread `chars_per_s_median` above the
  routed 111,262.98) is 9 tools; minus the 4 named = 5 (blingfire, segtok,
  syntok, spaCy sentencizer, spaCy xx_sent_ud). Min clean lead over those 5 ×
  3 seeds = 13.812577 (spaCy sentencizer, seed 1) → +13.81. Correct; and the
  "at least +13.81" wording in `appendix.tex:251` is strictly true
  (13.8126 ≥ 13.81).
- **Released thresholds cited in Appendix G** (`appendix.tex:217-218` →
  `\TestSeedZeroThr`/`\TestSeedOneThr`/`\TestSeedTwoThr` =
  0.20/0.15/0.20 at `numbers.tex:409,418,427`). `docs/TEST_ACCESS.md` A13:
  "s0 0.20, s1 0.15, s2 0.20"; `results/phase2/exports/p2-hash-t3l-s{0,1,2}/student.json`
  record `threshold` 0.2/0.15/0.2; the `bytestudent` provenance in each
  `vs__current_student.json` shows 0.2/0.15/0.2. Correct.
- Supporting facts re-verified while at it: `RouterCutoffPct` 1.3% = seed-0
  `router.cutoff` 0.013 (seeds 0/1/2: 0.013/0.013/0.03); `RouterUpperMinPct`
  0.1% = `upper_min` 0.001 in all seeds; `RoutedCleanThr` 0.30 in all seeds;
  "top of the grid" = STATUS D46 "c ... up to 0.03" with seed 2 at 0.03;
  `RouterCostPctOne` 0.8 = 100·(1 − 111,262.98/112,198.95) = 0.834;
  `RoutedCorrLeadMin` +35.89 (exact 35.8917, so "at least +35.89" at
  `appendix.tex:254-255` is true); `RoutedCleanCiLowMin` +0.83 (exact 0.8319).

## New issues introduced or left by the fixes

**Major: none.** Every number the fixes introduced recomputes exactly from
its cited source, and the three r5 majors are verifiably closed.

**Minor:**

- **N1 — the abstract still carries the imprecise router gloss that GLM m1
  flagged** (`abstract.tex:19-21`: "a router that sends it punctuated or
  cased input"), now inconsistent with the fixed `results.tex:45-46`
  ("input with enough punctuation or any capitals"). Punctuated text below
  the 1.3% density cutoff and cased text below 0.1% capitals go to the
  unpunct model. *Fix:* use the results wording in the abstract too, or drop
  the gloss ("behind a punctuation/casing router").
- **N2 — mixed bases in one sentence** (`results.tex:47-49`): the lead range
  +1.63 to +3.13 comes from the four-tool macros `RoutedFourLeadMin/Max`, but
  the CI floor +0.83 is `RoutedCleanCiLowMin`, the minimum over all *nine*
  faster tools. The sentence is true today only because razdel seed 1 attains
  both minima (0.8319). *Fix:* emit a four-tool CI-low-min macro next to
  `RoutedFourLeadMin/Max` (`make_numbers.py:901-910`) and use it at
  `results.tex:49`.
- **N3 — "at least X" where the minimum rounds up to X** (`appendix.tex:242-245`):
  "led the \RoutedDevToolsCount{} faster tools by at least \RoutedDevLeadMin{}
  ... mean leads at least \RoutedDevMeanLeadMin{}" prints +1.16 and +1.29, but
  the exact minima in `results/punct/final_config.json` are 1.159891 and
  1.286607, both below the printed values, so the two "at least" claims are
  strictly false at the fourth decimal. (This sentence predates the fix but
  sits in the paragraph M3 rewrote; the *new* "at least" claims, +13.81 and
  +35.89, are fine — exact 13.8126 and 35.8917.) *Fix:* floor-round the two
  dev macros under "at least" ("+1.15", "+1.28") or rephrase to "its lowest
  lead was +1.16".
- **N4 — the abstract's bare "0.8% lower speed"** (`abstract.tex:21`) remains
  unqualified; the same student configuration ran 5.0% slower in
  `timing_d31` (106,628.30 vs 112,198.95 chars/s in `timing_punct`), so 0.8%
  is only the same-block paired difference — now stated at `results.tex:53`
  and `appendix.tex:305-309`, but not where the number first appears.
  *Fix:* "at 0.8% lower speed in the same timing block" in the abstract, or
  accept the appendix qualifier explicitly.
- **N5 — "on a grid" slightly overstates the router search**
  (`appendix.tex:224-226`: "Both settings maximize the mean ... on a grid").
  STATUS D46: the cutoff was searched on a 0.0005 grid up to 0.03, but
  `upper_min` was chosen from a four-value set {disabled, 0.001, 0.005, 0.01}.
  *Fix:* "Both settings are the D46 argmax on development data" or "on the
  D46 search set".

## Overall verdict

The routed pair as it now stands is **acceptable with the minor fixes above**.
All three r5 majors are closed with sentences that check out against STATUS
and the JSONs: the clean-side frontier is now verifiable from the paper alone
(all nine faster tools, other five trailing by at least +13.81 — verified), the
unpunctuated path's 0.15 threshold and the released 0.20/0.15/0.20 are stated
numerically with the re-thresholding confound labeled, and the pre-registration
sentence matches D45/D47/D48. Every new number (`RoutedUnpunctThr`,
`RoutedFourLeadMin/Max`, `RoutedOtherLeadMin/Count`, the released thresholds)
recomputes exactly from its cited source file. The remaining items are
wording: the abstract's stale router gloss (N1), a mixed-base CI floor (N2),
two round-up "at least" claims in the dev paragraph (N3), the unqualified 0.8%
in the abstract (N4), and one "grid" gloss (N5) — all one-line fixes, none
touching a number. Page limit holds: `paper/main.pdf` is 14 pages, the
Conclusion is the last main-text content on page 4, and Limitations starts at
the top of page 5.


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

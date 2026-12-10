<!-- Filed by the lead. Reviewer B of round 4, the confirmation round
on the revised reframed draft: Mistral Large 4 (mistral-large-4-0) through Vibe, run p4-paper-review-mistral
(started 2026-12-10T20:25:03Z, USD 0.50, 54 steps), on a git-archive
export of commit 89b2052 (round-3 fixes eda251b and 9bd6ac5 applied).
Round 4 had two reviewers in parallel (reviewer A: GLM-5.3 filed beside this file).
The review text below is unedited; the lead's response follows it. -->

# ARR review, round 4 (confirmation) — "A Byte-Level Sentence Segmenter on the Speed–Accuracy Frontier for Text without Punctuation"

Review of `paper/main.pdf` (content pp. 1–4, Limitations/Ethics p. 5, references/appendix pp. 6–13) and its TeX source against `paper/numbers.tex`, `paper/figures/pareto_{corrupted,clean}.json`, `results/final/compare/p2-hash-t3l-s{0,1,2}__vs__*.json`, `results/final/compare/tools/p2-hash-t3l-s{0,1,2}__tools_gate.json`, `results/speed2/timing_d31/*__t1.json`, `results/final/TEST_LOG.jsonl`, `docs/STATUS.md` (D43). I ran `scripts/paper/check_numbers.py` from this directory with the project venv: exit 0 — 356 macros match a fresh regeneration, all source files exist, all figures and 13 tables regenerate. `results/final/test` is present in this snapshot, so even the usefulness precision/recall macros (numbers.tex:328–329) resolved; the checker passed in full, not partially.

## Paper summary

SaT's sat-3l-sm is distilled into a byte-level dilated-CNN student whose extra capacity is a 67.1 MB table of hashed byte n-gram embeddings. The original goal (SaT-level accuracy at 10x optimized speed) failed and is reported with numbers and CIs: test macro F1 44.72 vs SaT's 65.33 without punctuation, 82.03 vs 91.47 clean (Table 1, p. 4). The adopted claim (owner decision D43, post hoc, disclosed): on the corrupted variant of SaT's 81-language benchmark, each system compared on the languages it supports, the student (106,628 chars/s on one thread, 15.5x the optimized int8 SaT) lies on the speed–accuracy Pareto frontier of the 18 measured systems in each of three seeds — 9 faster systems are 36.89–45.97 F1 points worse, every more accurate one (SaT, NNSplit on 9 languages) at least 2.2x slower. On clean text the claim explicitly fails: anySeg, Punkt, Razdel and spaCy senter are faster and more accurate on their languages.

## Summary of strengths

- All seven round-3 majors are verifiably fixed (details below); every new number the fixes introduced regenerates from the cited JSON fields and recomputes by hand.
- The negative results are stated plainly with deciding numbers in the abstract (p. 1), intro "Two things do not hold" (p. 1), Results with CIs against the −1.0/−0.5 margins (p. 3), and the conclusion (p. 4).
- The post-hoc framing is disclosed in three places with the exact mitigation (configurations fixed on dev, one logged test run per cell, nothing selected on test); TEST_LOG.jsonl shows 5,392 start/done pairs, last entry 2026-12-10T11:44:53Z, before D43 at 16:21 UTC.
- Test hygiene, the paired-difference figure, per-seed replication, the matched-slice speed check and the full speed protocol (Appendix C) are all present and auditable.

## Summary of weaknesses

- The headline claim is post hoc (disclosed) and describes a thin region of a self-selected comparison set: between the slowest faster tool (spaCy senter, 238,138 chars/s) and the fastest more-accurate system (NNSplit, 47,826 chars/s) the frontier contains only the student and sat-1l-sm, and the 9 faster tools score 0.10–3.41 F1 themselves on corrupted text. Almost any model trained on corrupted views would land there.
- The operating point is far from where boundaries matter: 44.72 corrupted F1, precision 45.58 / recall 46.86 (seed 0); the paper itself says "no substitute for SaT".
- Only one seed was timed; "in each of three seeds" reuses seed 0's throughput for seeds 1/2 (disclosed, but still an assumption). The title leads with the unqualified frontier claim; the abstract bounds it on the same page.

## Comments, suggestions and typos

- Recomputed two frontier points by hand: speed ratio 106,628.2978 / 6,860.0640 = 15.54x (timing_d31 `bytestudent__p2-hash-t3l-s0__fp32__t1.json` vs `fastsat__sat-3l-sm__s256b1int8pc__t1.json`); paired difference, seed 0 vs sat-3l-sm fp32, corrupted: −20.579 [−20.826, −20.329] (`p2-hash-t3l-s0__vs__sat-3l-sm_fp32.json` `variants.corrupted`), matching Table 1. Also: NNSplit 2.23x slower, diff −5.67 [−6.26, −5.07]; spaCy senter 2.23x as fast; Razdel seed 1 gap 36.89, ci_low 35.65. All match.
- Shaded region and seed statement: `pareto_corrupted.json` `region.faster_and_more_accurate = []`, `faster_ci_reaches_above_zero = []`, `student_on_frontier: true`; in each of the three `__tools_gate.json` seeds exactly 9 faster tools, corrupted points 36.89–45.97, minimum ci_low 35.65 > 0, own F1 0.10–3.41 — "in each of three seeds" holds, and the CI-based region agrees with the point-estimate one. `pareto_clean.json` lists exactly anySeg, Punkt, Razdel, spaCy senter as faster-and-more-accurate (gaps 0.78–5.11), `student_on_frontier: false`.
- No typos; no typeset TODO/placeholder text (the two `% TODO(owner)` comments in `ethics.tex` are source comments, not in the PDF).

## Soundness (1-5)

4 — every number I checked regenerates and recomputes; methodology, CIs and hygiene are sound; held from 5 by the post-hoc, thin-region headline claim and minor base-mixing (below).

## Excitement (1-5)

2.5 — a genuinely fast, fully verified system and an exemplary negative-result disclosure, but the student stays 20.6 points below SaT without punctuation, is dominated on clean text by common tools, and the claim was chosen after seeing the test results.

## Overall assessment (1-5)

3.5 — a rigorous, verifiable short paper whose round-3 issues are all fixed; the reframed claim is now stated exactly as the evidence supports, but adds limited substance beyond a fast model plus an honest failure report.

## Reviewer confidence (1-5)

5 — I reran the number checker (full pass), recomputed frontier points, per-seed gates, speed ratios and the new fix numbers from the JSONs, and checked PDF metadata and the test log.

## Reproducibility

Strong. `check_numbers.py` exits 0 on this export (356 macros; figures and all 13 tables regenerate); prose numbers are generated macros with committed sources; the speed protocol is documented to batch sizes and power gates (Appendix C); one logged test run per cell; model/inference package promised on publication.

## Round-3 majors

- GLM M1 (§6 credited design for frontier membership): **resolved** — §6 retitled "What Moves the Student along the Frontier" (p. 4): "Without the table, the student's 36.6 is still far above the faster tools' development F1 (at most 3.74); the table moves it along the frontier". 36.6 = `DevBaseNoisy` (numbers.tex:116; `results/phase1/g1/byte-4x-t3l-d35__vs__sat-3l-sm_fp32.json` `variants.sacrene.macro_a` = 36.581), 3.74 = `DevFasterToolsCorrFoneMax` (numbers.tex:313; segtok 3.736 in `results/phase1/tools_gate/p2-hash-t3l-s0-dev20__tools_gate.json`).
- GLM M2 (WtP omitted; unqualified conclusion): **resolved** — Limitations p. 5: "We did not measure WtP … SaT's authors report SaT as about three times faster on a GPU (Frohmann et al., 2024), but we have no CPU measurement of it"; conclusion p. 4 opens "Among the systems we measured". The GPU/3x claim traces to SaT paper §6 (`research_notes/.../sota_landscape_and_novelty.md:12,16`); no CPU claim about WtP is made, so the cited source supports the sentence.
- GLM M3 / Mistral M1 ("across all 81 languages" overstatement): **resolved** — abstract p. 1 and intro p. 1 now say "On SaT's 81-language benchmark … each system compared on the languages it supports"; the conclusion drops the count. `pareto_corrupted.json` `points[].n_langs` confirms 10 of 18 systems cover subsets.
- GLM M4 (table's runtime cost undisclosed): **resolved** — §6 p. 4: "0.8% more computation and 6.4% lower throughput (115,553 characters per second without it)"; abstract says "costs memory more than computation". Recomputed: 1 − 108,163.80/115,552.70 = 6.39% (`bytestudent__byte-4x-hash-t3l__fp32__t1.json` vs `bytestudent__byte-4x-t3l__fp32__t1.json`), matching `\TableThroughputCostPct`/`\NoTableOneThreadCps` (numbers.tex:311–312).
- GLM M5 / Mistral M2 ("7 of 14" counts a † tool): **resolved** — Results p. 4: "beats 7 of the 14 tools on clean text in every seed (6 of the 10 not trained on the test treebanks)". Verified: each seed's gate has exactly 7 tools with clean ci_low > 0; spaCy xx_sent_ud among them is dagger-marked (Table 5; `results/baselines/AUDIT.md`), leaving 6 of 10 comparable (numbers.tex:385–386).

## Major issues

none

## Minor issues

- m1: §6's "6.4% lower throughput (115,553 chars/s without it)" is the first-round pair (108,164 vs 115,553 chars/s); the final student runs at 106,628 chars/s (Table 6), so its table costs ~7.7% against the same no-table run. Consistent within §6 (the F1 gains there are also first-round), but one clause naming the pair would prevent misreading next to Table 6.
- m2: Results p. 3 says "every CI above 35.65"; the smallest lower bound is exactly 35.65 (Razdel, seed 1; numbers.tex:289). Limitations states it correctly; say "at or above".
- m3: The title leads with the unqualified "on the Speed–Accuracy Frontier"; the abstract bounds it on the same page, so this is headline convention, but "among measured systems" in the title would be safer.
- m4: The dev comparison "36.6 … at most 3.74" mixes the student's 20-language dev macro with each tool's own-language subset macro; the gap is enormous, but state the bases.
- m5: `ethics.tex` still carries two `% TODO(owner)` source comments (licence, AI-assistance wording) — not typeset; resolve before camera-ready (owner items in `OWNER_ACTION_NEEDED.md`).

## What is correct

- All round-3 fixes verified against sources: 6.4% table throughput cost, 115,553 chars/s no-table, dev 36.6 vs ≤3.74 faster-tool F1, lowest faster-system CI bound 35.65, 6-of-10 comparable tools (numbers.tex:311–313, 116, 289, 385–386 and the JSON fields named there).
- Table 1 matches the compare JSONs exactly (seeds 82.30/81.64/82.14 clean, 44.75/44.93/44.49 corrupted vs sat-3l-sm fp32 91.47/65.33; mean diffs −9.44/−20.61; CI spans −9.98..−9.01 and −21.12..−20.17).
- Frontier arithmetic: 15.5x (1 thread) / 17.9x (4 threads), 9 faster systems per seed at 36.89–45.97 points worse with all CI lower bounds ≥ 35.65, NNSplit 2.23x slower and 5.67–6.86 points better on 9 languages, sat-1l-sm dominated (+2.47..+2.91, CIs +2.16..+3.21), empty dominance region on point estimates and on CIs in all three seeds; clean-text dominators exactly anySeg, Punkt, Razdel, spaCy senter.
- What does not hold is stated plainly in abstract (p. 1), intro (p. 1), Results (p. 3) and conclusion (p. 4); the post-hoc disclosure appears in all three plus Limitations (p. 5); "without punctuation and casing" is defined as the benchmark's corruption of written text, not speech output, in intro (p. 1), Setup (p. 3) and Limitations (p. 5).
- Presentation: anonymous (empty PDF author metadata), content ends p. 4 with Limitations on p. 5, Limitations and Ethics present, references complete, Fig. 1 clear with the shaded region; the full speed protocol survives in Appendix C — nothing a reader needs was cut for the page limit.


## Lead's response (20:45 UTC, 10 December 2026)

No new major issues. The reviewer confirms that all round-3 majors are
resolved. The minors are fixed in `dfc7dc9`, together with reviewer A's
(GLM-5.3). The checks after the last edit are as in reviewer A's
response.

| Issue | What was checked | Action |
|---|---|---|
| m1 6.4% is the first-round pair | 108,164 vs 115,553 chars/s; the final student, at 106,628, costs 7.7% against the same no-table run. | The sentence now names the pair: "(first-round pair: 108,164 against 115,553 characters per second)". The paragraph's F1 gains are first-round as well, so the pair is the consistent one. |
| m2 "every CI above 35.65" | The minimum lower bound rounds to 35.65 (Razdel, seed 1). | "every CI at or above 35.65". |
| m3 Title without "of the systems we measured" | The title is the owner's wording (D43: "make this the title"). The abstract's first statement of the claim, on the same page, carries the scope ("of the 18 systems we measured"), and so do the introduction and conclusion. | Kept. The scope is in the abstract, introduction, conclusion and Limitations. |
| m4 bases of "36.6 ... at most 3.74" | 36.6 is the student's dev macro over the first-round languages. Each tool's value is over its own languages, and only 8 faster tools have dev cells. | Stated: "(development, first-round languages) ... the 8 faster tools with development cells (at most 3.74, each on its own languages)". |
| m5 owner TODOs in `ethics.tex` | Not typeset. | Owner items (`OWNER_ACTION_NEEDED.md` item 3). |

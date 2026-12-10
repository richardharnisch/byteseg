# STATUS: ledger of the lead orchestrator

Re-read `BRIEF.md` and this file after every reboot, resume or context
compression. Newest entry first.

## D44 (21:05 UTC, 10 Dec): owner accepts G0a (item 5); hand-off

The owner answered item 5 at 22:10 CET and wrote the answer into BRIEF
Section 9 item 2, copied into the repository's `BRIEF.md`. The answer:
accepted. The clean half meets item 2: it is within tolerance for all
three models (largest macro difference 0.05; 10 of 10 languages within
0.5). The corrupted half cannot be reproduced, because the authors'
tokenizer version is not recorded. It is met by documenting the rebuild
and the gap, with every system scored on the same rebuilt files. The
paper already does exactly this:
- Setup claims the clean-half reproduction only;
- Appendix B and Limitations document the corrupted rebuild and its
  gap.

No paper change is needed. With this every item of BRIEF Section 9
holds (the entry below, with item 2 now met). The final report has been
given, and `~/sat-cascade-staging/HANDOFF_DONE` is set. Nothing new is
started.

## Final state: BRIEF Section 9 checked (21:00 UTC, 10 Dec; items 2 and 8 updated by D44)

Under the owner's decisions D43 and D44, the paper, the reviews, the
release checks and the tests are done, and every item of BRIEF Section 9
holds.

1. **Claim** (D43), met. The paper makes the frontier claim with the
   logged test numbers, CIs and the speed table (Figure 1, Table 1,
   Table 5, Table 6; `paper/figures/pareto_corrupted.json`). Without
   punctuation, in every seed:
   - the 9 faster systems are 36.89 to 45.97 points less accurate, every
     CI at or above 35.65;
   - NNSplit is +5.67 to +6.86 on its 9 languages but 2.2 times slower;
   - sat-3l-sm int8 is +20.19 to +20.63 and 15.5 times slower;
   - sat-1l-sm int8 is dominated (student +2.47 to +2.91, CIs +2.16 to
     +3.21).

   What does not hold is stated: SaT's accuracy (-20.61 without
   punctuation, -9.44 clean, means of the seeds), and clean text, where
   anySeg, Punkt, razdel and spaCy senter are faster and more accurate.
2. **Reproduction (G0a)**, met by owner decision D44. The clean half
   passes. The corrupted half misses the tolerances (D16, D19); it is
   documented as not reproducible in Setup, Appendix B and Limitations.
3. **Rigour**, met: three seeds with per-seed CIs, a per-language
   appendix, the Section 4 baselines (SaT frontier and 14 tools), the
   speed records with raw timing JSONs (`results/speed2/timing_d31/`),
   the ablations (`results/phase1/g1/`), and the test-access log
   (`docs/TEST_ACCESS.md`, `results/final/TEST_LOG.jsonl`; last test run
   11:44:53Z, before D43).
4. **Paper**, met:
   - `paper/main.pdf` is committed; latexmk exits 0 with 0 undefined
     references;
   - 13 pages, with the content ending on page 4 and Limitations on page
     5;
   - anonymous (`check_anonymity` PASS);
   - `check_numbers.py` exits 0;
   - review rounds 1 and 2 cover the earlier framing; rounds 3 and 4
     cover the reframed draft, with two reviewers each (GLM-5.3 and
     Mistral Large 4);
   - every major issue is resolved, which round 4 confirmed with no new
     major issue;
   - all reviews are in `docs/reviews/paper/`.
5. **Artefacts**, met:
   - Section 8 artefacts are complete (ONNX and PyTorch weights, model
     card, package with API and CLI, MIT licence);
   - `pip install .` passes in a fresh clone of `2b06667`
     (`results/release/fresh_clone_check_2026-12-10_2b06667.out`);
   - the reproduction command in that clone passes: 8 of 8 dev cells
     identical to 4 decimals, 16.2x at 1 thread and 17.9x at 4 threads
     (`results/release/reproduce_fresh_clone_dev_2026-12-10_2b06667.md`).
6. **Repository**, met:
   - `scripts/run_all_tests.sh`: overall PASS (main venv 977 passed with
     4 skipped, the same environment-conditional skips as before; the
     five other stages pass);
   - `check_all.sh` PASS (secrets 0 findings, anonymity 0, private,
     numbers);
   - pushed to origin main;
   - STATUS and HANDOFF describe this state.
7. **Final report**: given in the session's final response.
8. **Hand-off marker**: set after D44
   (`~/sat-cascade-staging/HANDOFF_DONE`).

Vibe December total 136.75 USD, under the 200 cap.

## D43 carried out: reframed paper and review round 3 (16:54 UTC, 10 Dec)

- **Paper** (`970f07d`, then `9058695`, `eda251b`, `9bd6ac5`):
  - new title, abstract, introduction, results, analysis, conclusion and
    a Limitations paragraph on the post-hoc claim;
  - the main figure is `make_figures` figure `pareto`, with the clean
    panel and the absolute-F1 figure in the appendix;
  - `pareto_macros` reads the three seeds' gate and compare files and
    `timing_d31`;
  - the post-hoc compare against sat-3l-sm int8 comes from the logged
    cells (`compare_frontier2.sh`; seeds -20.36, -20.19 and -20.63
    without punctuation).
- **Matched-slice check** (no new timing): the student's throughput was
  taken on each tool's own slices, from the per-slice times of the same
  runs. No tool changes side; NNSplit is 2.5 times slower and spaCy
  senter 1.6 times faster.
- **Review round 3.** Two reviewers ran in parallel on `970f07d`, both of
  families other than the lead's:
  - GLM-5.3: soundness 4, excitement 2, overall 2.5, five major issues;
  - Mistral Large 4: soundness 4, excitement 3, overall 3.5, two major
    issues, both also raised by GLM.

  Both verified the frontier points and the test hygiene from the files.
  Every major issue was confirmed and fixed, and none needed a new
  experiment:
  - "81 languages" reworded;
  - the comparable-tools count restored (round-2 M3 had regressed);
  - §6 retitled "What Moves the Student along the Frontier", with the
    no-table dev comparison;
  - the table's throughput cost reported (6.4%);
  - WtP named in Limitations as not measured.

  Filed under `docs/reviews/paper/2026-12-10_P3_round3_{glm,mistral}.md`
  with the lead's responses.
- **Optional, before camera-ready, not blocking:** a CPU measurement of
  WtP (speed and test cells). This would be a new logged test evaluation
  of a new baseline, with nothing selected.
- **Release docs** (README, model-card sections, the staged release
  README) restate the frontier claim, the clean-text caveat and the
  definition of "without punctuation".

## D43 (16:21 UTC, 10 Dec): owner decision on item 8, the Pareto-frontier paper

The owner answered item 8 at 16:00 CET and wrote the answer into BRIEF
Section 9 item 1 (committed as `fa68add`). The answer is option 1: the
paper claims that the final student lies on the speed-accuracy Pareto
frontier for text without punctuation, across all 81 languages. Nothing
new is evaluated on test. The claim rests on the logged test cells
(TEST_ACCESS A10, A11, A13) and the speed table (`timing_d31`). The
framing was chosen after the test results, from configurations fixed in
advance, and the paper says so.

The owner's evidence, checked by the lead against the logged files
(`results/final/compare/tools/p2-hash-t3l-s*__tools_gate.json`,
`results/final/compare/p2-hash-t3l-s*__vs__*.json`,
`results/speed2/timing_d31/*__t1.json`). Student minus system, without
punctuation, over seeds 0, 1 and 2:
- Faster than the student on 1 thread (106,628 chars/s): anySeg,
  razdel, blingfire, Punkt, spaCy xx_sent_ud, the spaCy sentencizer,
  segtok, syntok and spaCy senter. The student is better by 36.89 to
  45.97 points, and every CI is above zero (seed 0: 37.57 to 45.97).
  Corrections to the owner's summary, as the paper will state them:
  - the range is 37 to 46 points, not 38 to 48; the 48 is PySBD, which
    is slower than the student (0.44 times its speed);
  - two of the faster systems are statistical models (spaCy senter at
    2.2 times and xx_sent_ud at 21 times the student's speed), so the
    faster systems are not all rule-based.
- More accurate without punctuation: sat-3l-sm fp32 (+20.41 to +20.85;
  39.9 times slower), sat-3l int8 (+12.26 to +12.70; 17.6 times slower)
  and nnsplit on its 9 languages (+5.67 to +6.86; 2.23 times slower).
  All are slower; the claim holds.
- sat-3l-sm int8, the speed reference, has logged test cells but no
  paired comparison with the student yet. It is added from the logged
  cells by `compare_frontier2.sh` (compare.py; no model run, nothing
  selected) and is expected to be more accurate and 15.5 times slower.
- sat-1l-sm int8 (5.3 times slower): the student is better without
  punctuation by +2.47 to +2.91, every CI above zero, so it dominates
  sat-1l-sm on unpunctuated text. On clean text the differences are
  -0.63 to +0.03, and seed 1's CI lies below zero, so the paper says
  "within 0.7 points", not "dominates", for clean text.
- On clean text, Punkt, anySeg, razdel and spaCy senter are both faster
  and more accurate than the student on their languages (by 0.78 to
  5.11 over the seeds). The paper says so; spaCy senter is a statistical
  model, not rule-based.

How the paper carries this out:
- Title, abstract and introduction state the frontier claim. The lookup
  table is the analysis of why the student reaches the frontier. The
  paper states plainly what does not hold: SaT's accuracy, and clean
  text.
- The main figure is new: `make_figures.py` figure `pareto`, one panel
  without punctuation in the body and the clean panel in the appendix.
  - x: chars/s on 1 thread (log scale), the speed table's records.
  - y: each system's macro F1 minus the released student's (seed 0), on
    that system's languages, paired, with the 95% CI.
  - Paired differences rather than absolute F1, because the tools cover
    different subsets of the 81 languages, so their absolute macros are
    not comparable with the student's 81-language macro.
  - The region "faster and more accurate than the student" is shaded.
    It is empty without punctuation and holds 4 tools on clean text.
- Seeds 1 and 2 share the timed seed's architecture and size. Their
  paired differences are given as ranges in the text.
- "Without punctuation" is defined as the benchmark's corruption of
  written text (punctuation and casing removed by the sacremoses build).
  It is not speech-transcript output.
- The question whether 44.7 F1 is useful is answered from the logged
  numbers: SaT's smallest released model scores 42.0, and the faster
  systems score 0.1 to 3.4. The per-language distribution comes from
  the compare JSON's `per_language` field.
- Then a third review round (fresh reviewer, ARR form) on the reframed
  draft, the release checks, and BRIEF Section 9.

## State before the decision (14:52 UTC, Thu 10 Dec): blocked on owner decision (OWNER_ACTION_NEEDED item 8)

Every unblocked workstream is done or running:
- Final students: all three seeds have their one logged test evaluation
  (TEST_ACCESS A13).
- Speed: the released seed is timed at 1 and 4 threads (15.5x and 17.9x
  the optimized SaT), and the frontier sweeps are complete (D39, at
  batch 1).
- Paper: frozen from `tables_config_final.json`, 4 content pages,
  `check_numbers` 0 (also on a `git archive` export). Review rounds 1
  and 2 are filed and every major point is resolved.
- D29 stride check: done.
- Release: the seed-0 package (ONNX, PyTorch weights, model card) is in
  `~/sat-cascade-staging/release/p2-hash-t3l-s0-fp32`. The fresh-clone
  install and reproduction pass (`results/release/`), and the release
  checks (secrets, anonymity, privacy, numbers) pass.
- Ablations: complete. abl-data50v, the last D42 rerun, entered the table
  in freeze 3.
- Blocked: the final student does not clearly beat Punkt, on which the
  owner's option-A condition rested (item 8). The owner chooses between
  submitting the reframed paper (recommended), a technical report, or
  more compute.
- Owner-only besides item 8: the ARR account and service contributor
  (item 2), the licence and the AI-assistance wording (item 3), and
  publication.

## Plan of 22:30 UTC, Wed 9 Dec (carried out on 10 Dec): option A (owner decision, OWNER_ACTION_NEEDED item 7)

**D38 (owner decision, 9 Dec 23:20 CET = 22:20 UTC): option A with the
67 MB lookup-table student (hash, as D36 chose).** The claim is now the
owner's fallback (BRIEF Section 9 item 1). It is a speed-accuracy result
against optimized SaT and the fast common tools, with CIs. It states that
10x at SaT's accuracy was not reached, and that lookup memory moved
accuracy (+2.6 clean, +22 noisy on dev at equal compute) while a larger
teacher, a wider network and a larger table did not. The test tables
report every tool with its CI, the anySeg tie included. Lead's factual
note in item 7: anySeg is rule based, not neural; the decision rests on
the best tool by clean macro (Punkt), so it is unaffected.

Plan, no further owner questions:
1. Desktop (wakes 07:00 UTC 10 Dec): the remaining 38 phase-2 label units
   (about 2.5 h), then `seq_p2.sh` trains three seeds of `hash` on 81
   languages (two at a time), exports them, and applies the D35
   threshold on dev.
2. Codeserver: `scripts/final_eval/final_student_eval.sh hash 0 1 2`, the
   one logged test evaluation per seed (main cells, SEPP, tweets, pairs),
   compared with SaT fp32 and with every tool on test.
3. Speed tables: the final seed-0 export timed at 1 and 4 threads in a
   timing window (D31), against the optimized SaT frontier at the same
   thread counts; the tool speeds (D37) in the morning window; the
   model-share profile (`profile_bytestudent.py`).
4. Paper reframed around the evidence; review rounds 1 and 2 (Vibe,
   mistral-large-4-0, thinking high) as soon as each draft exists; release
   checks; BRIEF Section 9.

**Timing overlap (07:20 UTC, 10 Dec).** Between 07:09:48 and 07:09:51
UTC the lead ran two short `package_model.py` commands (testing
`--card-sections`). They overlapped the third timed repetition of
`tool__blingfire__default__t1` in the tools timing block (D39, started
07:05 UTC). An 11-second pytest run at about 07:10:30 UTC overlapped
Punkt's untimed three-minute warm-up. The blingfire repetitions were
0.03754, 0.03807 and 0.03803 s per pass, a spread of 1.4%. Even so, the
record does not meet the idle-machine rule, so
`retime_blingfire.sh` moves it aside as `*.invalid-<time>` and times
blingfire again, alone, after the tools block and `frontier_t4`. No
other CPU work of the lead runs during a timing block.

**Paper freeze 3: every ablation in (15:28 UTC, 10 Dec).** abl-data50v (D42
rerun) against the table student: clean -0.52 [-0.69, -0.36], sacrene
-3.12. The ablations table now has every planned D40/D41 row, and no row
is "not run":
- the no-table student, a larger teacher, a wider network and a larger
  table;
- clean views only;
- 25% and 50% of the data (corrected);
- hard targets and depth for width;
- four seed replicates;
- the final seed's 81-language and int8 rows.

The paper is regenerated: latexmk 0, no undefined references,
Conclusion ends on page 4, `check_numbers` 0, 88 paper tests. The
desktop driver logged "all ablations finished" at 15:16, so nothing
runs there.

**Stride check (D29) and the first D42 rerun (14:51 UTC, 10 Dec).**
- Stride check: `stride_dev6.sh` finished at 14:48; `stride_compare.sh`
  ran the paired comparison
  (`results/final/compare/dev/sat-3l-sm_s64_int8pc__vs__s256_int8pc.json`).
  On dev (20 languages), sat-3l-sm int8 at SaT's default stride of 64,
  minus stride 256:
  - clean: +0.07 [-0.01, +0.14];
  - sacrene: +0.97 [+0.78, +1.16].

  Stride 256 therefore costs SaT about a point without punctuation. The
  paper says so in Appendix C (macros `StrideSixtyFour*`) and in
  Limitations: the gap to SaT's defaults is about that much larger
  without punctuation. This resolves round 2's M2 and round 1's M5.
- abl-data25v (per-view fraction), against the table student:
  - clean: -1.68 [-1.88, -1.50];
  - sacrene: -5.87 [-6.28, -5.52].

  It enters the ablations table as "25% of the training data".
  abl-data50v is training.

**D42 (14:04 UTC, 10 Dec): the data-size ablations were invalid; rerun
with a fixed `--data-fraction`.**
- Finding: the D40 data-size ablations dropped views, not data.
  `keep_data_fraction` kept the first ceil(F*n) entries per (language,
  source), but the corpus cache lists a language's entries grouped by
  view, all clean pieces first.
- Evidence:
  - abl-data25 kept 2,672 of en's 10,683 entries, against 3,633 clean
    entries, so it trained on clean pieces only (corpus manifest and
    training log, `results/compute/desktop_logs/phase1/train_abl-data25.log`);
  - its result, -1.19 clean and -32.89 sacrene, matches the clean-view
    ablation (-0.44 / -32.30).
- The spec of Vibe run q36 fixed the per-(language, source) rule, and
  the run's test pinned it; nobody checked it against the cache's order.
- Decision:
  - abl-data25 is not a data-size result; it is listed under its real
    meaning (clean views, a quarter of them) or dropped from the table;
  - abl-data50 (running) was stopped at 14:01;
  - `keep_data_fraction` now keys on (language, source, view). The
    tests pin it: a view-grouped corpus keeps every view's share, and
    the view filter and the fraction commute. 40 tests pass;
  - `abl_train.sh` version 2 (version 1 kept as `abl_train_v1.sh`) runs
    abl-data25v and abl-data50v on the desktop from this commit. They
    enter the ablation table if they finish before the evening freeze,
    and are listed as not run otherwise.

**Stride check stalled; fixed (13:24 UTC, 10 Dec).** `stride_dev5.sh`'s
two workers waited from 12:58 to 13:23 with no timing running.
- Cause: each worker polled `pgrep -f 'cache/scratch/paper_timing.sh'`
  in lockstep, and each one's pgrep matched the other's pgrep command
  line. Nothing ran in that window.
- Fix: `stride_dev6.sh` uses bracketed patterns
  (`'[c]ache/...'`), which still match the real process but not a
  command line containing the pattern. `final_student_eval.sh`'s
  `pause()` gets the same hardening.
- Review round 2 (`p2-paper-review`, Vibe, zai-glm-5-3, thinking high)
  started at 13:20 on an export of `5854d13`.

**Paper freeze 1 and the SaT smallest-model comparison (13:17 UTC, 10 Dec).**
- Frontier at one thread: the 1-thread edge extension
  (`frontier_t1_edge2.sh`, 12:01 to 12:58) found both models fastest at
  batch 1, the smallest batch, so the sweep is complete:
  - sat-1l-sm int8pc: 20,029 chars/s, against 18,918 at batch 4;
  - sat-3l int8pc: 6,042 chars/s, against 5,574 at batch 16.

  The final tables config names these records.
- Comparison with SaT's smallest model (post hoc, after the test
  results; it reads the logged cells only and selects nothing):
  `compare_frontier.sh` compared each seed with sat-1l-sm int8pc and
  sat-3l int8pc (`results/final/compare/p2-hash-t3l-s<k>__vs__sat-*_int8pc.json`).
  Against sat-1l-sm:
  - clean: +0.03 [-0.15, +0.22], -0.63 [-0.81, -0.44] and -0.13
    [-0.31, +0.06];
  - corrupted: +2.74, +2.91 and +2.47, every CI above zero.

  The student runs at 5.3 times sat-1l-sm's speed on 1 thread and 5.6
  times on 4 threads. sat-1l-sm's accuracy row was already in the
  pre-registered main table; the paired intervals are new. The abstract
  and results state this comparison through macros (`onel_macros`),
  and the paper does not call it pre-registered.
- Freeze 1: the paper is generated from `tables_config_final.json`
  (`paper_freeze.sh`), with the main table in the body. The result:
  - latexmk 0, no undefined references, 4 content pages (Limitations
    starts on page 4);
  - `check_numbers` exit 0 (check 8 included);
  - the paper-generator tests pass (86).
- Edits that came with the freeze:
  - text cut for the page budget;
  - F1 macros use fixed decimals (`fmt_fixed`);
  - the tool-name macros are LaTeX-escaped;
  - the clean losses are reported with unsigned gap macros;
  - the ablations table reads its own split (dev, sacrene);
  - the figure height is 2.2 in, down from 2.45.
- Not run before this freeze: abl-data50 and the seed-2 replicates
  (rep-base-s2, rep-hash-s2). They are still training on the desktop,
  and the macros list them as "not run".

**Int8 student speed (12:02 UTC, 10 Dec).** `int8_speed.sh` timed the
dynamic int8 model of seed 0 (11:48 to 11:57; D31 protocol):
- 1 thread: 34,308 chars/s, against 106,628 for fp32;
- 4 threads: 73,864 chars/s, against 225,340 for fp32.

ONNX Runtime's dynamic quantization of the convolutions makes the model
about three times slower, while dev accuracy is unchanged (-0.04). As
fixed in advance (11:05 entry), the headline stays fp32. The int8
model is an extra row of the speed table, and the model card says to
use it only when memory is the constraint.

**Final test evaluation complete (11:49 UTC, 10 Dec).** `final_chain.sh`
finished all three seeds by 11:46 (TEST_ACCESS A13, 632 logged cells per
seed, each run once). Against SaT, 81 languages:

| Seed | Clean | Corrupted |
|---|---|---|
| s0 | -9.17 [-9.32, -9.01] | -20.58 [-20.83, -20.33] |
| s1 | -9.83 [-9.98, -9.67] | -20.41 [-20.64, -20.17] |
| s2 | -9.33 [-9.48, -9.18] | -20.85 [-21.12, -20.58] |

Seed means: 82.03 clean and 44.72 corrupted, against SaT's 91.47 and
65.33. In every seed, on clean text, the student beats 7 of the 14
tools (blingfire, nnsplit, PySBD, segtok, spaCy sentencizer, spaCy
xx_sent_ud, syntok) and loses to 6 (Ersatz, Punkt, razdel, spaCy senter,
Stanza, UDPipe). anySeg is a loss in s0 and s1 and a tie in s2
([-1.54, +0.03]). On corrupted text it beats all 14 tools except
nnsplit. Owner item 8 is updated.

Next:
- timing: `int8_speed.sh`, then `frontier_t1_edge2.sh`;
- the paper freeze: final tables, figure and macros (final config), the
  three-seed text, a compile, the number check and the tests;
- then review round 2 (Vibe, GLM: a model family different from round
  1's Mistral and from the lead);
- the stride check and the remaining D40/D41 ablations run meanwhile.

**Option-A condition fails for the final student; owner asked (11:20 UTC, 10 Dec).**
- The finding: the owner's option-A rule (item 7: clearly more accurate
  on clean text than the best fast tool, Punkt) was met by the
  20-language student (+3.64 [+3.19, +4.11], dev). It is not met by the
  final 81-language student:
  - dev, checked after the test result (`results/phase1/tools_gate/
    p2-hash-t3l-s0-dev20__tools_gate.md`; 20 dev languages, Punkt's
    10): +0.34 [-0.25, +0.97];
  - test, seed 0: -0.97 [-1.20, -0.73] on Punkt's 19 languages.
- Lead's error: the rule was not rerun on the final student's dev cells
  before its test evaluation. The check would have shown the tie before
  any test access.
- Cost of 81 languages: on the 20 dev languages, the 81-language model
  loses about 1.6 points of clean F1. The D35 threshold costs a further
  0.34 against the clean-best threshold of the dev sweep (0.25: 82.27
  against 81.93 on 81 languages).
- Owner question: `OWNER_ACTION_NEEDED.md` item 8 asks for a decision.
  The recommended option is a reframed paper. The alternatives are a
  technical report, or more compute. Switching to the 20-language
  student is not offered, because that would be selection after the
  test result.
- Meanwhile: the paper, reviews and release continue under the
  recommended framing. Seeds 1 and 2 run their pre-registered test
  evaluations.
- Released seed-0 speed: 106,628 chars/s on 1 thread and 225,340 on 4
  threads (15.5x and 17.9x the optimized SaT); latency 1.46 ms per 100
  characters. On 1 thread the model takes 97.9% of the time
  (`results/speed2/profile/`). The prose now quotes these
  (`STUDENT_TIMING`).

**Int8 check and the cost of 81 languages on dev (11:05 UTC, 10 Dec).**
`int8_dev3.sh` finished at 10:35 (D40 ablation 4, dev, 20 Phase-1
languages, at seed 0's threshold of 0.20).

The 81-language cost on dev:

| Model (20 dev languages) | Clean (vs SaT) | Sacrene (vs SaT) |
|---|---|---|
| Final seed-0 student | 83.45 (-6.11 [-6.37, -5.79]) | 48.71 (-15.88 [-16.31, -15.41]) |
| 20-language hash student | 85.04 (-4.51) | 52.92 (-11.67) |

On these 20 languages, training one model of the same size on 81
languages costs about 1.6 points clean and 4.2 sacrene. The rest of the
test gap (-9.17 clean over 81 languages) comes from the other 61
languages and the change of split.

Int8 against fp32, paired: clean -0.04 [-0.08, -0.01], sacrene -0.04
[-0.10, +0.02]. The int8 model is 17.0 MB, against 68.0 MB for fp32.

Int8 speed: the int8 model has never been timed, because the running
seed-0 block times fp32 only. `int8_speed.sh` times it at 1 and 4
threads plus latency, after the final test evaluation or at 17:30 UTC.
The paper's headline stays the fp32 student, fixed now, before any
int8 timing. Int8 is an extra row in the speed table, whichever is
faster.

Depth for width (`abl-deep`, dev): 11 blocks of width 96 against
`byte-w120-t3l-d35` give clean +2.03 [1.82, 2.24] and sacrene +0.37
[0.03, 0.72]. The hash table remains the largest change (+3.96 clean,
+16.34 sacrene), so the abstract's claim stands.

**Seed 0 test result (10:50 UTC, 10 Dec; logged evaluation, nothing selected).**
`final_chain.sh` finished seed 0's one test evaluation at 10:45. The
comparison is on 81 languages, at the seed's D35 threshold of 0.20:

| Text | Student | SaT | Difference [95% CI] |
|---|---|---|---|
| Clean | 82.30 | 91.47 | -9.17 [-9.32, -9.01] |
| Corrupted | 44.75 | 65.33 | -20.58 [-20.83, -20.33] |

Against the 14 tools (tools gate), each compared on the languages it
supports:
- Clean text, wins: the student beats blingfire, segtok, syntok,
  spaCy's xx_sent_ud (each on 81 languages), spaCy's sentencizer (55),
  PySBD (23) and nnsplit (9).
- Clean text, losses: it loses to Stanza (-2.76), razdel (-3.42),
  spaCy senter (-1.43), anySeg (-1.07), Punkt (-0.97), UDPipe (-0.96)
  and Ersatz (-0.92). These cover 1 to 19 languages, and several were
  trained on UD treebanks.
- Corrupted text: it beats every tool by 38 to 48 points except nnsplit
  (-5.67). Corrected 11:20: razdel is +37.57; the first version of this
  entry said 39.

What this means:
- Dev to test: the 20-language dev picture (D41: hash student -4.51 on
  clean text against SaT, +3.64 against Punkt) does not carry over to
  81 languages. The final student is one model of the same size trained
  on 81 languages. Its dev macro F1 over all 81 languages (81.9 clean)
  was already below the 20-language student's 85.0 on its 20 languages.
- How this will be measured: `int8_dev3.sh` writes
  `p2-hash-t3l-s0-dev20__vs__sat-3l-sm_fp32.json`, the final student on
  the 20 dev languages. That gives the cost of covering 81 languages on
  dev, and the paper will report it.
- Nothing changes the evaluation: the configuration, thresholds and
  seeds were fixed on dev before this result. The paper reports the
  test numbers as they are, under option A (owner, 9 Dec), which
  expected the student to beat most fast tools but not SaT.
- Paper changes: the results text names the tools the student loses to
  on clean text. New macros `TestToolsBeatCleanNames`,
  `TestToolsLoseCleanNames`, `TestToolsLoseCleanDiffMin`,
  `TestToolsLoseCleanDiffMax` and `TestToolsBeatCorrDiffMin` replace
  the dev-era wording ("Punkt the strongest; nine clear wins"). These
  macros are computed over all three seeds once seeds 1 and 2 are done.

**Correction: duplicated launchers and a timing deadlock (10:25 UTC, 10 Dec).**
- Duplicated launchers: the 09:40 entry's `final_eval_go.sh` and the
  10:00 `final_speed.sh` duplicated launchers the lead had already
  queued on 9 Dec, 23:16 UTC. `final_chain.sh` runs
  `final_student_eval.sh hash <s>` per seed after the seed's `dev eval
  exit` line. After seed 0 it queues `timing_final_student.sh`, which
  times the seed-0 export at 1 and 4 threads plus its latency, then
  profiles the model's share of the time.
- What actually ran: `final_chain.sh` started seed 0's test evaluation
  at 09:40:41. The cells began at 10:06 and paused at the timing stop
  file. `final_eval_go.sh` started a second `final_student_eval.sh`
  at 10:12:32; it was stopped at 10:17, still waiting in `pause()`,
  before running any cell. `final_speed.sh` was stopped while it
  waited. `TEST_LOG.jsonl` has one run per cell. Each seed still gets
  exactly one test evaluation, through `final_chain.sh`.
- Effect on the launch rule: the 09:40 sanity floor was checked anyway
  by `final_eval_go.sh` before it stopped, and all three seeds pass it
  (see `results/final/final_eval_go.log`). `frontier_t1_edge2.sh` now
  waits for `final_chain.log`'s `done` line.
- Deadlock: from 10:08:53 to about 10:21 the blingfire block
  (`paper_timing.sh`) waited for any process whose command line names
  `scripts/final_eval/run_eval.py`. `int8_dev2.sh`'s queued `cpu_job.sh`
  named it while waiting for timing to end, so each waited for the
  other. `int8_dev3.sh` runs `run_eval` through `run_eval_job.sh`, whose
  waiting command line does not name the script. Nothing was measured
  during the deadlock.

**Frontier at one thread: edge extension (10:15 UTC, 10 Dec, before any
of its timing).**
- 4-thread result: the 4-thread edge extension (D39) is done. At batch 1,
  sat-1l-sm int8pc segments 40,570 chars/s and sat-3l 13,003, against
  38,564 and 12,588 at batch 2 (bench12clean). Batch 1 is the smallest
  batch there is, so the 4-thread sweep is complete. The final tables
  config now names the batch-1 records explicitly instead of a glob. The
  batch-2 records stay in `timing_d31`, superseded.
- 1-thread problem: the same check at one thread finds the frontier
  models' optima at the edge too. The pre-D31 1-thread sweeps
  (`timing_final`) put sat-1l-sm at batch 4 (22,744 chars/s on
  bench10clean) and sat-3l at batch 16 (6,624). Each is the smallest
  batch of its grid.
- Extension: `frontier_t1_edge.sh` reruns both sweeps in the D31
  protocol, from batch 1 up to the old optimum (sat-1l-sm 1, 2, 4, 8;
  sat-3l 1, 2, 4, 8, 16; preset `frontier-t1sweep`). Batch rankings are
  compared within one directory only. It then times the best batch on
  bench12clean (`frontier-t1`). It runs after the final test evaluation
  and the final student's speed block, or at 17:30 UTC at the latest.
- Claim reference: unaffected. sat-3l-sm at one thread was already swept
  from batch 1 in this protocol (best batch 1), and at four threads from
  batch 2 (best batch 4, inside its grid).

**Released seed; stride check scope (09:55 UTC, 10 Dec).**
- Released seed: the release package (ONNX and PyTorch weights, model
  card) is seed 0, `p2-hash-t3l-s0`. This is fixed now, before the dev
  cells of seeds 1 and 2 or any test result exist. It is not a
  selection: seed 0 is the seed that the int8 check (D40 ablation 4) and
  the dev-20 comparison also use. The paper reports all three seeds.
- Stride check scope (D29): only stride 64 is run against our 256;
  stride 128 is dropped. At one thread beside the final test evaluation,
  s64 alone takes most of a day, and the paper needs only SaT's default.
  `stride_dev4.sh` replaces `stride_dev3.sh`; that script was stopped
  while both of its workers waited for timing, with no run in progress.
- Final student's speed: `final_speed.sh` times the released export
  (`results/phase2/exports/p2-hash-t3l-s0`) at 1 and 4 threads, plus its
  latency (preset `paper --bytestudent`). It runs after the queued
  blocks. The prose and the speed table then quote this export instead
  of the Phase-1 student of the same architecture
  (`make_numbers.STUDENT_TIMING`). Whatever the measurement shows, the
  final export is the one the paper quotes; nothing is chosen between
  the two.
- Gold sentences: the three seeds' corpus manifests are committed under
  `results/phase2/runs/`. They give the gold-sentence decontamination
  counts that the appendix cites through macros.

**Final seeds trained; test-evaluation launch rule (09:40 UTC, 10 Dec,
before any seed's dev threshold or dev cells are seen).** All three seeds
of the final student are trained and exported (`p2_train2 exit 0`,
09:27:06Z). `seq_p2.sh` now fixes each seed's threshold on dev (D35
rule, all benchmark languages) and runs its dev cells.
`final_eval_go.sh` (codeserver) then starts the one logged test
evaluation, `final_student_eval.sh hash 0 1 2`, only when all of the
following hold:
1. `seq_p2.log` shows `dev eval exit 0` for s0, s1 and s2, and no FAILED
   line;
2. each seed's `student.json` has the D35 threshold record, its
   threshold equals the selected one, and its selected dev macros pass a
   sanity floor: clean at least 0.75 and sacrene at least 0.35. The floor
   catches a broken export; it selects nothing, because all three seeds
   are evaluated;
3. `scripts/` and `src/` are committed.

If any check fails, the script stops for the lead and retries nothing.
Timing blocks keep precedence through the `STOP_ACCURACY` stop file.

**First ablation (dev, D40).** `abl-views-clean` trains on the clean view
of each window only. At its D35 threshold (0.10), its macro F1 against
SaT over the 20 Phase-1 languages is 84.60 clean and 20.62 sacrene. The
hash student it ablates scores 85.04 and 52.92, so the corrupted views
carry almost all of the accuracy without punctuation. The paired
comparison with `byte-4x-hash-t3l-d35` is queued (`compare.py` through
`cpu_job.sh`). The desktop-to-codeserver copy of single files was broken
because `dpull` copies directories only. `fpull.sh` now copies files as a
base64 tar and checks their sha256; `abl_pull_compare2.sh` uses it.

**Frontier edge (08:55 UTC, 10 Dec, before any batch-1 timing).** The
4-thread batch sweep (D39, 08:00 to 08:50 UTC, bench10clean) put
sat-1l-sm and sat-3l int8pc at their best with batch 2, the sweep's
smallest batch: 45,176 and 15,064 chars/s, against 44,799 and 14,532 at
batch 4. D39 says an edge optimum extends the sweep, so
`frontier_edge.sh` sweeps batch 1 at 4 threads (preset
`frontier-t4sweep-edge`). `frontier-t4` then times the best batch on
bench12clean if the best batch changes. The ablation macros
(`make_numbers.ablation_macros`) are added now, before any ablation
result. They emit only the comparisons whose files exist, so a run that
does not finish is "not run" (D41).

**Ablations restarted; tool re-timing (08:20 UTC, 10 Dec).**
- Ablation failures: `abl-views-clean`, `abl-deep` and `rep-base-s1`
  failed at start (07:58 to 08:04 UTC). The ablation worktree
  `/home/richard/sat-cascade-abl` lacked the untracked data directories
  `data/sateval/wtpsplit_repo` and `external`, and the trainer reads
  `language_info.csv` relative to its code. Both are now symlinks to
  `sat-cascade-src`'s copies, and the loop was relaunched at 08:05 UTC.
- Memory: beside seed 2, `abl-views-clean` reached about 4.2 GB
  resident while building its dev packs. That left 600 MiB of 7.8 GB
  free, with swap full. `abl_train.sh` (`f524c87e`) now requires these
  before a run starts:
  - 4,600 MiB available (was 3,000);
  - the time is outside 21:30 to 07:00 UTC (BRIEF Section 3).

  It also changes how runs behave:
  - each ablation gets `oom_score_adj` 1000, so under memory pressure
    the kernel kills an ablation, not a final seed;
  - a run that an earlier loop is still handling is skipped.

  In effect, ablations run one at a time.
- Relaunch slips: while installing the new script, the lead twice
  relaunched the OLD script for a few seconds, because `dpush` copies
  directories, not files, and the copy failed. Both loops were stopped
  within a minute, before starting anything. The new script was then
  installed after a hash check and relaunched at 08:15 UTC.
  `abl-views-clean` continues in its original subshell.
- Tool re-timing: the tools block (D37) failed for spaCy senter, UDPipe,
  Stanza and Ersatz. They have test coverage files only, so each was
  timed on all twelve bench languages and failed on one it does not
  support. `run_timing.tool_bench_langs` now falls back to the test
  coverage file (`9a562a9`). `retime_tools.sh` times the four after
  `frontier_t4`.

**Codeserver jobs queued (08:05 UTC, 10 Dec; dev data only, before any
of their results).**
- `cpu_job.sh` (scratch) runs a command of the lead or a subagent only
  outside timing blocks and registers its PID. `paper_timing.sh` (swapped
  atomically; the running tools block keeps its old copy) sets its stop
  file under the same lock, waits for registered commands before
  measuring, and runs one block at a time (`timing.lock`), because
  several queued launchers start blocks today.
- `stride_dev3.sh`: D29's stride check (sat-3l-sm int8pc at strides 64
  and 128, 20 Phase-1 dev languages) now runs beside the SaT secondary
  test references instead of after them (accuracy jobs may share the
  machine, BRIEF Section 6). It pauses during timing.
- `abl_pull_compare.sh`: as each D40/D41 desktop run finishes, it copies
  the run's dev cells and runs the paired comparison with its reference
  at the D35 threshold. The references:
  - `abl-views-clean`, `abl-data25`, `abl-data50` and `abl-hard`
    against byte-4x-hash-t3l-d35;
  - `abl-deep` against byte-w120-t3l-d35;
  - `rep-hash-s<k>` against `rep-base-s<k>`;
  - each replicate against its seed-0 student.
- `int8_dev.sh` (D40 item 4, D39): the seed-0 checkpoint is re-exported
  with `--int8`, and int8 and fp32 dev cells are compared on the 20
  Phase-1 languages at the final export's threshold. Per D39, the int8
  student is timed only if its dev F1 stays within 0.1 of fp32.
  Otherwise fp32 is the reported student. The checkpoint is kept in
  `~/sat-cascade-staging/ckpt/` for the release's PyTorch weights.
- The ablation table's final config will name the D35-rule compare
  files (`*-d35__vs__*`, D41) instead of the exported-threshold ones. It
  will be edited when those files exist, because `--check-inputs` needs
  them.

**Correction and new desktop rule (07:55 UTC, 10 Dec; owner note of
09:55 CET).** The 07:15 entry below was wrong about the night. Windows
Update woke the desktop at 00:08 UTC (01:08 CET), inside its sleep
window. At 00:43 to 00:45 UTC the lead relaunched the labeller,
`seq_p2.sh` and `abl_train.sh` on it (the "Desktop restart" entry
below), so its GPU ran loudly next to the sleeping owner until the
owner's assistant put it back to sleep at 03:45 UTC (04:45 CET). It
slept from then until about 07:00 UTC, when its wake timer resumed the
frozen jobs. Lesson and rule, now in BRIEF Section 3 ("Availability"):
nothing is started or relaunched on the desktop between 23:00 and 08:00
CET (22:00 to 07:00 UTC), even if it answers; frozen jobs stay frozen
until 08:00. Outside 08:00 to 22:55 CET it also sleeps after 30 minutes
without user input. Applied now: the launchers that start desktop work
(`seq_p2.sh`, `abl_train.sh`) are stopped by `desk_night_guard.sh` on
codeserver at 21:50 UTC if they are still running, so that no new step
starts in the window; the lead relaunches whatever remains after 07:00
UTC. The codeserver watchers only read the desktop's logs.

**Final seeds (07:15 UTC, 10 Dec).** The desktop slept from about
03:45 to 07:00 UTC (see the correction above: it had been woken at
00:08 UTC by Windows Update, not restarted by itself). Progress:
- Seed 0 was trained and exported at 07:01 UTC; its best clean dev
  criterion was 0.9513, at step 11,000.
- Seed 1 is training.
- Seed 2 started at 07:07 UTC.

`seq_p2.sh` sweeps the thresholds and runs the dev cells only after all
three seeds are trained, which is expected around 10:30 to 11:00 UTC.
After that, each seed gets its one logged test evaluation on codeserver
(`final_chain.sh`). The ablations (`abl_train.sh`) take a GPU slot once
fewer than two trainers run. On codeserver, the full test suite passes
(`c9c78b8`, `docs/TESTING.md`); the fresh-clone `pip install .` check
passes again (`docs/RELEASE.md`); and the tools timing (D39) started at
07:07 UTC.

**D41 results (01:16 UTC, 10 Dec; dev, 20 Phase-1 languages, each student at
its D35-rule threshold, paired block bootstrap).** Files:
`results/phase1/g1/*-d35__vs__*.json`.

| Student | Threshold (exported) | Clean | Sacrene |
|---|---|---|---|
| byte-4x-t3l | 0.15 (0.55) | 81.08 | 36.58 |
| byte-4x-t12l | 0.15 (0.60) | 81.38 | 36.43 |
| byte-4x-hash-t3l | 0.25 (0.60) | 85.04 | 52.92 |
| byte-w120-t3l | 0.15 (0.60) | 80.86 | 39.00 |
| byte-4x-hash2-t3l | 0.25 (0.65) | 85.25 | 53.22 |

SaT fp32 scores 89.56 clean and 64.59 sacrene. Paired differences:

| Comparison | Clean [95% CI] | Sacrene [95% CI] |
|---|---|---|
| hash − base | +3.96 [+3.70, +4.22] | +16.34 [+15.92, +16.87] |
| t12l − base | +0.30 [+0.18, +0.43] | −0.15 [−0.39, +0.10] |
| w120 − base | −0.22 [−0.41, −0.03] | +2.42 [+2.10, +2.74] |
| hash2 − hash | +0.21 [+0.04, +0.37] | +0.29 [−0.02, +0.59] |

Against SaT, hash is −4.51 [−4.74, −4.24] clean and −11.67 [−12.09,
−11.21] sacrene.

The framing holds with corrected magnitudes. The table's gain is more
than ten times any other change on clean text and almost seven times on
sacrene. The other changes are not zero, though, so the paper says "moved
F1 far more" rather than "the only change". The abstract, intro, analysis
and conclusion were rewritten accordingly (macros from these files;
`make_numbers.py` D41 section). The t12l D35 files were computed on the
desktop and copied here; the sha256 of all 86 files are identical. The
t12l−base comparison ran on codeserver.

**Desktop restart (00:45 UTC, 10 Dec).** (Corrected 07:55 UTC: this was
a Windows Update wake at 00:08 UTC inside the desktop's sleep window; the
relaunches below should not have been made before 07:00 UTC, see the
correction entry above.) The desktop's WSL restarted at
about 00:13 UTC. That was not sleep: the uptime reset. The labeller
(`p2_label_t.sh`, 55 of 81 languages done) and `seq_p2.sh` were gone. The
lead relaunched both at 00:43 UTC with the same arguments; labelling is
resumable per unit. The relaunch lines are logged in
`results/phase1/logs/seq_after_leg2.log` and
`results/phase2/logs/seq_p2.log`. The D40/D41 driver `abl_train.sh` was
deployed at 00:38 UTC to the worktree `/home/richard/sat-cascade-abl`
(`64e58d5`; committed as `scripts/desktop/drivers/abl_train.sh`). Its first
byte-4x-t12l part scored the D35 copy at the exported threshold 0.6:
apply_threshold.py refused the copy, but the script went on. Those cells
and that compare were moved aside as `*.invalid-<time>` on the desktop.
The script was fixed to use rethreshold_copy.py (threshold 0.15) and
relaunched at 00:45 UTC.

**D41 (23:25 UTC, 9 Dec, after paper review P1 and before any of the
results it names): how the Phase-1 evidence is reported.** Review P1
(`docs/reviews/paper/2026-12-09_P1_round1.md`) found that the Phase-1
comparisons use each student's exported threshold, chosen on clean UD
dev only, whereas the final students use D35's rule. Under the exported
thresholds the hash student's noisy dev F1 is 40.6; at 0.20 it is 53.0.
The review also noted that all Phase-1 runs use one seed, and that
"equal compute" holds for the table and the teacher but not for the
wider network (304,440 against 196,704 MACs/byte).
- Every Phase-1 comparison in the paper is reported at each student's
  D35-rule threshold: the grid value that maximizes the mean of the clean
  and sacrene dev macro, from `threshold_sweep.py`. Paired CIs come from
  run_eval dev cells at that threshold (a copy of the export with only
  `threshold` changed, under `results/phase1/diag/exports/`). The
  exported-threshold numbers stay in the appendix. Sweeps for
  byte-4x-t3l, byte-w120-t3l and byte-4x-hash2-t3l started 23:23 UTC on
  codeserver (1 thread, nice 19, beside the SaT SEPP run); byte-4x-t12l's
  export is only on the desktop, so its sweep runs there.
- Seed replicates for the table comparison: byte-4x-t3l and
  byte-4x-hash-t3l with `--train-seed 1` and `2` (q36b: initialization
  and window sampling vary; corpus and view draw stay those of seed 0,
  because only that cache holds the sat-3l-sm targets, D34). The paper
  reports the gain per seed pair and its mean.
- `abl-deep` (receptive field 285, pure compute) also controls the
  receptive-field difference between hash (269 declared; the n-grams
  reach 7 bytes further left) and base (255).
- Desktop GPU order after the three final seeds: abl-views-clean,
  abl-deep, base-s1 and hash-s1, abl-data25, abl-hard, base-s2 and
  hash-s2, abl-data50. Runs that do not finish before the paper freeze
  are reported as not run.
- Wording: "at equal compute" refers only to the table (+0.8% MACs) and
  the teacher (same network). The wider network and the larger table are
  described as "within the tenfold speed target".

**D40 (23:03 UTC, 9 Dec, before any ablation result): the D18 ablations
under option A.** BRIEF Section 9 item 3 requires the ablations of Section
4. D18 fixed them on 8 Dec; they now run around the hash student.
- Setting: the 20 Phase-1 languages and dev cells, seed 0, the recipe of
  byte-4x-hash-t3l (same data spec `sat-3l-sm.data.d34copy.json`, steps,
  batch, window, lr, views, threshold rule). Each run is compared with
  that student by compare.py on the same dev cells (clean and sacrene,
  paired bootstrap).
- The runs:
  1. `abl-views-clean`: hash, trained only on the clean-view pieces of
     the same cache (`--view-filter clean`, Vibe q36b; about 34% of the
     pieces), against the view mix. This tests whether the corrupted
     views, carrying clean-text targets, give the noisy-text accuracy.
     The data-size effect alone is measured by run 2. (Amended 23:12
     UTC, before any run: `--views clean:1.0` would rebuild the cache
     from the Phase-1 cut targets, which hold sat-12l-sm labels since
     leg 2 (D34); only byte-4x-t3l's cache still holds the sat-3l-sm
     targets.) BRIEF Section 4 also names "clean-view against
     corrupted-view targets", i.e. targets from the teacher reading the
     corrupted text. Training on those would need sat-3l-sm labels for
     every corrupted view. Their quality is bounded by SaT's own F1 on
     corrupted dev text, 64.6 against 89.6 on clean (`DevSatNoisy`,
     `DevSatClean`), so they are not run. The paper states the 25-point
     drop as the reason for mapping clean-text targets.
  2. `abl-data25`, `abl-data50`: hash, 25% and 50% of each language's
     training pieces (per language and source, the first pieces in cache
     order), with the same 12,000 steps. This is the data-size curve,
     which tells whether the gap is data-limited.
  3. `abl-deep`: res, width 96, 11 blocks (dilations 1..64,1,2,4,8), with
     305,760 MACs/byte. It is compared with byte-w120-t3l (304,440): depth
     against width at equal compute.
  4. int8 against fp32 of the final seed-0 student: dev accuracy on the
     20 languages and speed. No training.
  5. `abl-hard`: hash, teacher targets thresholded at 0.25 (the -sm
     library threshold) to 0/1, against soft targets. D18's replacement
     for "embedding initialization", which has no counterpart in a byte
     model.
- Trainer flags `--target-mode {soft,hard}` and `--data-fraction` come
  from Vibe run q36 and are reviewed before any run.
- Order on the desktop GPU, never delaying a final seed: 1 and 5 first,
  then 2 (25%), 3, 2 (50%). Each starts only in a free slot after
  `seq_p2.sh` has started seed 2 (at most 2 trainers; free GPU memory at
  least 3,000 MiB; RAM available at least 3,000 MiB).
- None of these runs selects anything for the final students; they are
  reported as ablations, in the appendix table and in one analysis
  sentence.

**D39 (22:40 UTC, 9 Dec, before any of these timings): the speed table
under option A.** It contains:
- the final student (seed 0 export, hash, fp32) at 1 and 4 threads, with
  latency;
- the optimized SaT frontier at both thread counts: sat-3l-sm int8pc
  (done: 6,860 and 12,575 chars/s) and fp32 (done), plus sat-1l-sm and
  sat-3l int8pc at 4 threads, which D29 had at 1 thread only. These two
  are added because BRIEF Section 9 asks for the frontier on all cores.
  Batch at 4 threads: a mini-sweep of 2, 4 and 8 per model; the fastest
  batch is used, and an edge optimum extends the sweep;
- the library default (1 thread);
- the tool speeds (D37).

All of it runs in one timing block per window, alone on codeserver. The
student's int8 export (D29) is timed only if quantization keeps its dev
F1 within 0.1 of fp32 on the 20 Phase-1 languages; otherwise fp32 is the
reported student.

**Paper reframed for option A (22:35 UTC).**
- Title: "Memory, Not Compute: Distilling SaT into a Fast Byte-Level
  Sentence Segmenter".
- The abstract, intro and conclusion are drafted around the evidence. The
  test numbers are TODOs, written as comments, so the PDF states no
  unverified result.
- Method and setup were compressed by about 470 words; the protocol
  details moved to the appendix. Limitations now starts on page 4, which
  leaves about half a page for the results table and the Pareto figure.
- Student speed macros (`StudentSpeedup*`) point at the Phase-1 hash
  export, which has the same architecture. They are re-pointed to the
  final seed-0 export once it is timed.

## Plan now (21:30 UTC, Wed 9 Dec): Phase-1 decision is "report to owner" (OWNER_ACTION_NEEDED item 7)

**byte-4x-hash2-t3l (D36 candidate) finished.** It was trained at
`8502772` from 19:19:06 to 21:26:30 UTC, 12,000 of 12,000 steps; best
training criterion 0.9570 at step 11500, threshold 0.65. The ONNX export
is 135 MB. g1_fast finished at 21:27:41 UTC, and the dev cells (84),
the G1 files and the tools gate are in `results/phase1/`.
- G1: FAIL. Clean 85.33 vs 89.56, -4.23 [-4.53, -4.00]; sacrene 38.43 vs
  64.59, -26.16 [-26.92, -25.64].
- Tools gate, clean: beats Punkt (the best tool) +3.96 [+3.52, +4.43],
  and 8 more tools clearly; against anySeg +1.49 [-0.36, +3.62], so not
  every tool.
- D36: the hash variant stays. hash2 fails all three conditions: clean
  is not 0.3 above hash's 85.38, sacrene is 2.20 below hash's 40.63, and
  its speed is not timed. `p2_variant.txt` on the desktop is set to
  `hash` explicitly (it was absent, which also defaulted to hash).

**Timing block 5b** (`timing_block5b.sh` -> `paper_timing.sh`, 21:29:36
to 21:48:32 UTC, codeserver alone, CPU not capped; D31 fp32, bench12clean,
3 reps; `results/speed2/timing_d31/bytestudent__byte-{w120-t3l,4x-hash2-t3l}__*`):

| student | 1 thread chars/s | x optimized SaT (6,860) | 4 threads | x (12,575) |
|---|---|---|---|---|
| byte-w120-t3l | 80,213 | 11.7x | 170,102 | 13.5x |
| byte-4x-hash2-t3l | 107,349 | 15.6x | 216,263 | 17.2x |

w120 also misses D36's speed condition (80,213 < 82,321). Neither result
changes D34 or D36. Afterwards, block 5b's built-in resume restarted the
A11 tool loop, although A11 was complete; the loop only skipped cells
(TEST_LOG.jsonl unchanged at 6,352 lines). The lead stopped it at
21:49 UTC (own PIDs). `paper_timing.sh` now resumes the SaT test
references only if they are incomplete (324 of 324 done).
`secondary_refs3.sh` counted the idle waiters `timing_block5b.sh` and
`tools_timing.sh` as timing, which would have kept it idle until
tomorrow's timing ended. It was stopped while waiting (nothing had
started) and replaced by `secondary_refs4.sh`, which counts only
`paper_timing.sh`, `run_timing.py`, the stop file and A11 workers. Its
SEPP run started at 21:50 UTC. `stride_dev.sh` waited on the old PID; it
was stopped likewise and relaunched as `stride_dev2.sh`, after
secondary_refs4.

**D34 outcome** (`scripts/final_eval/phase1_decision.py`,
`results/phase1/decision.json`, all five Phase-1 students): no student
passes G1. The best student, byte-4x-hash-t3l, clearly beats the best
tool (Punkt) but not every tool (anySeg +0.26 [-1.86, +2.64]), so the
outcome under the rule fixed at 13:50 UTC is `report_to_owner`.
OWNER_ACTION_NEEDED.md item 7 states the numbers and recommends option
A. This is BRIEF's stop condition for the primary claim, which now
waits for the owner. Everything not blocked continues:
- phase-2 labels, then 3 seeds of the hash variant (`seq_p2.sh`), which
  every option needs;
- the SaT and tool test references (A11, A12), and the D29 stride check
  on dev;
- timing block 5b and the D37 tool timing on 10 Dec;
- release checks, and the paper parts common to all options.

No test evaluation of any student runs before the owner answers.
`scripts/final_eval/final_student_eval.sh` is written but has not been
run.

## Plan now (09:51 UTC, Wed 9 Dec): BRIEF Section 9 done today if G1 passes, Thu 10 at the latest

Owner, 9 Dec 11:00 CET (BRIEF Section 3 "Time" and Section 6 "Compute",
`ae22df3`): done today if the first Phase-1 student passes G1, at the
latest Thursday; size the protocol to the paper (D29); GPU jobs in
parallel where they fit; accuracy runs in parallel anywhere, timing runs
alone on their machine; each review round as soon as its draft exists
(about 20 min). Superseded: the 15 Dec plan of 09:43 and the schedules
of 8 Dec below. (m) measured, (e) estimate to be replaced by a
measurement.

Night schedule (owner 11:40 CET, BRIEF Section 3, `70f34a1`): every day
22:00 to 07:00 UTC codeserver is capped (no timing) and the desktop
sleeps (S3), waking itself at 07:00 UTC; sleep freezes WSL jobs, so
desktop jobs may run through the night frozen (still resumable). Both of
the owner's tests (hibernation 10:03 to 10:15, sleep 10:21 to 10:25 UTC)
left the leg-1 driver, the GPU labeller and the CPU evaluation running.
Timing block 1 (`paper_timing.sh`, since 10:28:54 UTC): `paper-t4sweep`
then `paper`, both at 3 repetitions (as the batch sweep; the setup
section's "five" changes to three), accuracy workers paused by the stop
file.

Owner test, 9 Dec 10:03 to about 10:11 UTC: the desktop hibernates
(scheduled wake at 10:09 UTC) to test the new night schedule (desktop
hibernates daily 22:00 to 07:00 UTC and wakes by itself; codeserver capped
daily 22:00 to 07:00 UTC, no timing then; BRIEF details follow). Running
on the desktop at 10:03: leg-1 labelling (10 of 20 units done at 09:58),
the refs61b dev-reference worker, `mem_watchdog.sh`. After the wake the
lead checks each and resumes whatever died (labels resume per unit,
dev cells per cell).

Critical path: leg-1 training -> G1 (dev + speed) -> all-language
student (D26; labels for the other languages can start before G1) ->
dev check on 81 languages -> one logged test evaluation -> student timing
-> paper numbers -> reviews 1 and 2 -> final checks.

Desktop GPU: leg-1 labels finish about 10:20 (m: 20M chars per 150 s per
unit). Training speed is measured in the first minutes of byte-4x-t3l
and the rest of this plan is re-timed on it. Then: the all-language
labels (sat-3l-sm, about 59 more languages x 20M, about 2.5 h (m-based))
as soon as Q35 lands, in parallel with leg-1 training if GPU memory
allows (labeller about 4.8 GB of 6 GB (m)), else right after it; the
all-language student, seeds 0 to 2 (in parallel if memory allows); the
D18 ablations on the Phase-1 languages in parallel slots. Leg 2
(sat-12l-sm teacher) only if G1 fails.

Desktop CPU (spare cores while the GPU trains): parity check of fastsat
dev cells against codeserver's (running), then the SaT dev references
for the 61 other languages (sat-3l-sm fp32, 3 workers), then the stride
check on dev (sat-3l-sm int8pc s64 and s128, 20 Phase-1 languages), and
the students' dev evaluations.

Codeserver: since 09:50 the SaT test references in 3 parallel workers
(sat-3l-sm fp32 remainder, then int8pc, sat-1l-sm int8pc, sat-3l
int8pc; about 2,400 chars/s per worker for fp32 (m), about 4 h for all
four (e)), beside Q35 (Vibe, D26 plumbing, dispatched 09:5x). Timing
block 1 when the leg-1 students are exported (accuracy workers paused
by the stop file): `paper-t4sweep`, `paper` (SaT side, about 1.4 h by
the G0b-based estimate) and the leg-1 students (G1's speed half). Then
tool baselines on test (parallel shards). Timing block 2: the final
student. Full test suite and paper build in the gaps.

Paper: sections with dev numbers now; full draft when the test numbers
exist; review round 1 (Vibe, Mistral Large 4) at once, fixes, round 2,
fixes; final checks; HANDOFF.

Estimate (re-done when training speed is measured): G1 about 12:30 if a
leg-1 run takes under an hour; all-language student about 2 h after the
labels; finish today about 21:00 to 23:00 UTC if both hold, otherwise
Thursday.
Re-timed 11:11 UTC on measurements: byte-4x trains at 6.2 steps/s (m: step
1,100 at 176.9 s), so 12,000 steps plus dev checks take about 40 min
(ends about 11:47); its corpus cache took 31 s per language (m), about
42 min for 81 languages; GPU memory 2.35 GB for training (m) vs 4.6 GB for
the labeller (m), so they cannot share the 6 GB GPU, but two trainings
can. Queue (all scripted, running): `g1_fast.sh` (4x dev cells + compare
when exported), `p2_switch.sh` (stops the leg-1 driver, starts the
all-language labels: 61 new languages at about 2.7 min each (m), about
2.75 h, to about 14:35), `timing_block2.sh` on codeserver (pulls the 4x
export; after block 1: small batches, paper preset, student speed). Then
`p2_train.sh 4x 12000 1e-3 0 1 2` (seeds in parallel: caches about 42 min
on CPU, training about 40 to 60 min on the shared GPU): about 16:30.
Dev check, test evaluation, student timing by about 18:30 (before the
22:00 cap); paper and both reviews by about 21:30 UTC.

## Plan (07:52 UTC, under the owner's revised BRIEF of 07:41)

The BRIEF no longer prescribes how to work: no blanket no-code rule;
implementation goes to the cheapest subagent that does it well, the lead
keeps judgement, review and the paper prose. Changes to gates or claims are
recorded here, with reasons, before any test result they could affect.

Subagent routing:
- Vibe, GLM-5.3 `max`: implementation tasks (bounded specs in
  `~/sat-cascade-staging/vibe/specs/`). Flash models only for mechanical
  tasks with a test that decides correctness.
- Codex (`codex exec`, ChatGPT subscription, read-only sandbox): independent
  reviewer for the statistics code, the views alignment, and the paper's
  two review rounds (a different model family from the implementer).
- Claude Code: not used (it draws on the lead's own subscription).
- `delegate_task`: not used (Mistral API exhausted; OpenRouter is
  pay-per-token and needs owner approval).

Schedule to the ARR deadline (written 13:11 UTC on Tue 8 Dec; 26 days to
Mon 4 Jan 2027). Two machines, one heavy job each (D11: the desktop is
exclusive to its job). Dates are targets; each line names what decides it.

| When | Codeserver (CPU, 4 cores) | Desktop (GPU, 12 threads, 7.6 GB) | Decides |
|---|---|---|---|
| Tue 8 Dec | G0b timing (since 11:30, to about 16:00) | G0c attempt 2 (since 13:05, to about 15:30); then `bench_gpu.sh` (20 min, Q17b) | G0b and G0c verdicts; GPU rates for teacher fp32 and student training |
| Tue 8 to Wed 9 | G0a corrupted-half referee or int8 sat-12l-sm (point-B reference) | full 85-language corpus, 9.6B characters, parallel samplers (Q21; estimate from its check build) | |
| Wed 9 to Fri 11 | SaT frontier accuracy on dev; tool baselines on dev | sat-12l-sm targets (fp32 on the GPU), the Phase-1 prefix first; Phase-1 students (2 families x 2 sizes at most) | G1 on dev by Fri 11 |
| Sat 12 to Fri 18 | P3 speed protocol rehearsal | targets for the rest of the corpus; main student, 3 seeds; 2 ablations at most | final configuration chosen on dev by Fri 18 |
| Sat 19 to Mon 21 | P3 speed protocol (idle machine); the one logged test evaluation of each final configuration | idle during P3 (D7) | the claim |
| Wed 9 to Sat 2 Jan | paper: sections drafted as results land; review round 1 by Wed 23 Dec, round 2 by Wed 30 Dec | | |
| Sun 3 Jan | final checks (definition of done), HANDOFF | | |

Schedule revision (23:43 UTC, Tue 8 Dec; owner notes of 22:35 and 22:55
UTC, BRIEF Section 3 "Availability" and "Quiet hours"): the desktop is
off at night (from about 22:35 UTC until the owner switches it on, usually
the next morning), so GPU work runs in daytime only and every desktop job
resumes after a shutdown (labels: one done marker per language unit;
training: `last.pt` every 500 steps, `--resume` by default; the driver is
re-run when `dsh <<< true` answers). Codeserver's CPU is capped from
22:49 to 07:00 UTC on quiet nights, so its nights carry accuracy jobs
only (the SaT references on test, D22/A10; then the SaT secondary
references on test with `run_secondary.py`: pairs, sr/sl tweets, SEPP-NLG
surprise test, each logged in TEST_ACCESS first; then the tool baselines on
test; then the SaT stride frontier on dev, which also justifies stride
256 on dev) and its days carry timing first (the final presets, about
15 h, then the student timing). Phase 1 resumes on Wed 9 when the desktop
answers; G1 stays Fri 11 (the sat-3l-sm labels take under an hour once
the GPU memory leak is fixed, D21). If the GPU is short by Fri 18, the
SaT test references may move to it only if its outputs equal the CPU
pipeline's on every cell (D15 measured boundary agreement 1.000 on six
scripts, not cell-for-cell identity).
Capacity estimate (00:53 UTC, 9 Dec, from the dev-refs log's own cell
times): under the cap fastsat sat-3l-sm s256 fp32 ran about 5,000
chars/s, int8pc about 11,000, sat-12l-sm fp32 about 850 (1,850 on its
first cells before the cap). The test sets hold about 1.1 times the
bytes of the full dev sets (29.5 vs 26.9 MB clean, 161 vs 137 files) and
the test references run all 81 languages, so roughly 2 h (3l-sm fp32),
1 h (int8pc) and 13 h (12l-sm) capped: 3l-sm complete tonight or on
Wednesday night, 12l-sm by Friday morning. On Thursday, after the
timing, the 12l-sm remainder may run in daytime (uncapped, about twice
as fast), paused for the student's quick speed check.
Correction (04:39 UTC, 9 Dec, measured): the estimate above is wrong by a
factor of about five. Since 22:58 UTC the cap is tighter (max_perf_pct 20,
PL1 4 W, about 400 MHz per quiet.sh status), and the first six test cells
of sat-3l-sm s256 fp32 ran at 1,037 chars/s (510,912 characters in 493 s).
At that rate sat-3l-sm fp32 on test (about 58 MB clean plus corrupted)
needs about 15 capped hours, int8pc about half, sat-12l-sm several nights.
Revised order: nights keep running the test references in the queue
order (they are free); every uncapped day after the timing is done (from
Thu 10 or Fri 11) runs the remaining test references first, one heavy job
at a time, where sat-3l-sm runs several times faster. The claim needs only
the point-A references (sat-3l-sm fp32, int8pc) before the student's
test run; sat-12l-sm (frontier context, point B) may finish later.

Compute check: the research plan budgets 50 to 100 A100-hours for about
25 training runs; the GTX 1660 SUPER is several times slower, so the run
count is cut to what `bench_gpu.sh`'s measured steps/s allow (at most
about 10 runs). If the main student's 3 seeds do not fit by Fri 18, the
Snellius request (owner item 1) becomes blocking and goes to the owner
the same day.

Light queue (Vibe, at most 3 at once; updated 17:21 UTC). Done: Q6, Q10,
Q11, Q12, Q15, Q16, Q18, Q19, Q20b, R2, Q22 (`31fbb3c`), Q17c (`67e3850`,
with Q17 and Q17b's work), Q23 (`db92cd0`). Stopped: Q17, Q20 (D11);
Q17b, Q21 (price limits; continued by Q17c, Q22). Running: none. Desktop
sequence: index v2 copied (17:02 to 17:19 UTC); `bench_gpu.sh` running
since 17:19:51 UTC (at most 20 min; run first so that a broken GPU path
can be fixed during the corpus build); then the full 85-language corpus
build (launcher prepared, provenance and pin checks inside); then GPU
teacher labelling of the Phase-1 prefix and byte-student training. Next:
- Phase-1 driver on the desktop: labels (GPU engine, both teachers),
  byte-student training (Q23 trainer), dev evaluation of students and of
  SaT references through one scorer with paired-bootstrap CIs on dev,
  resumable, exclusive-machine checks;
- inference candidates for scripts without spaces: `triggers.candidate_positions`
  (used by `MicroSplit.predict_proba`) proposes boundaries only after
  terminal punctuation and at whitespace, so on unpunctuated zh, ja, th,
  km and my text no position is a candidate and noisy recall is zero by
  construction (found 17:09 UTC while reviewing Q23). The trainer
  supervises every character, so the fix is inference-side: every
  position between two characters of those scripts becomes a candidate.
  Measure candidate recall per language on clean and noisy dev (counts
  only) before and after, in the Phase-1 driver;
- figure follow-up when real results exist: y-limits with a margin (the
  lowest marker sits on the panel's bottom edge in the placeholder);
- SaT frontier and tool baselines through `final_eval` on the full
  benchmark (heavy, behind the gates);
- model-size reduction (the point-A student is 207 MB fp32 / 52 MB int8,
  almost all of it the 250k-entry XLM-R embedding table);
- review R2: training data pipeline and decontamination (after Q17).

## Decisions recorded before the results they affect

**D1 (07:54 UTC, before any G0c arm has been evaluated; `results/distill0/eval/` does not exist): G0c is judged on
dev data, not on test splits.** `scripts/distill0/eval_arm.py` scores the
arms on the UD 2.19 *test* splits (bench cuts of `results/speed/bench_text.json`).
Those splits largely contain the same sentences as the UD 2.13 test sets
of SaT's main benchmark, and G0c decides which claim the project pursues;
judging it on them would let test data steer the claim (BRIEF Sections 1,
6, 9.3). New rule:
- G0c evaluates on the UD 2.19 *dev* splits of the same ten treebanks
  (same variants `clean` and `nopunct_all_lower`, same protocol,
  threshold 0.25, strides 256 and 64), plus the existing web-dev agreement
  with teacher clean-view boundaries.
- Criterion, relative because the plan's "53 -> 63" were test-cut numbers:
  PASS if A1's noisy dev F1 is at least A0's + 10 points with A1's clean
  dev F1 at least A0's - 0.3 (A0 = unmodified sat-1l-sm, A1 = fine-tuned
  on corrupted views with clean-view targets); FAIL if the noisy gain is
  below 5 points (the noisy half of claim A is then out of reach for this
  recipe at this scale); 5 to 10 points: continue to P1a, with the kill
  rule decided on P1a's dev curve.
- The test-split evaluation phases are not run for G0c. Any later test
  evaluation of these arms goes through the logged final evaluation.
- Implementation: Vibe run q13-g0c-dev; G0c is relaunched only after it
  is reviewed (bash reads a running script incrementally, so the driver
  must not be edited while it runs). Done 08:02 (`27ef994`): 20 dev records
  (10 treebanks x clean / nopunct_all_lower), cuts of the test-cut length,
  395,747 characters; G0c relaunches when G0a ends.
- For the no-test-influence log (now kept in full in `docs/TEST_ACCESS.md`,
  12:15 UTC): before D1, the previous phase evaluated
  on UD 2.19 test cuts in the speed study (`results/speed/tables.md`,
  which set the operating points' reference numbers 98.8 / 71.0 and the
  53.4 of sat-1l-sm) and in the distill0 smoke run. The speed-study
  numbers are SaT-model numbers that defined the targets. Whether the smoke
  results informed any distill0 setting is not documented; from D1 on, G0c
  and every student choice use dev data only.

**D2 (07:54 UTC): G0b thread settings.** The plan's "1 and 12 laptop
threads" referred to the previous 12-thread laptop. Here: 1 thread and 4
threads (the 4 physical cores) for the gate; the final speed protocol
adds 8 threads (all hardware threads) as a secondary line.

**D3 (07:55 UTC): corrupted-benchmark variant and the G0a corrupted
referee.** Q10 (`results/sateval/ted_check/TED_CHECK.md`, `3ee65ae`) found
that the TED-2020 corrupted column only corroborates (with ko excluded,
sat-3l-sm is still +0.58 over five languages) and that Korean and Hindi
corrupted texts depend on the Moses wrapper: our `mosesne` build glues
Korean words (Moses CJK detokenization; split-at-every-space already gives
F1 0.845 on TED-ko), and the TED evidence points to the authors' text
keeping more spaces (an escaped-like build), against the Ersatz evidence
behind `mosesne` in `SATEVAL.md` Section 4. Rule:
- The referee for the corrupted half of G0a is the base models' released
  ud/opus100/ersatz corrupted cells. Run `run_repro.py --models sat-3l`
  (then `sat-1l` if needed) on the ten languages, corrupted datasets only,
  once with `--corrupt-suffix mosesne` and once with `moses`, into separate
  result files. Heavy job; queued after G0c.
- The variant whose numbers match the released cells (per corpus) defines
  the corrupted benchmark; if the corpora disagree, each corpus takes its
  matching variant and the paper says so. The training views follow the
  decided variant. This is decided from SaT models against SaT's released
  numbers only, before any student is evaluated on a test set.

**D4 (08:03 UTC): G0a drops the TED-2020 cells for the remaining
sat-12l-sm languages.** TED-2020 is not in the benchmark of BRIEF Section 4,
and Q10 showed its corrupted column only corroborates G0a. Each TED cell
costs about 22 min of the one heavy-job slot at sat-12l-sm speed (en
1,376 s, de 1,329 s); keeping them would delay G0c by about 2.6 h. The run
is stopped after the fr TED cell completes (PID 53571, started by this
session) and resumed per cell with
`--datasets ud opus100 ersatz ud-corrupted-asr opus100-corrupted-asr ersatz-corrupted-asr`.
sat-12l-sm TED results stay as computed (en, de, fr).

**D5 (11:17 UTC): two machines.** The owner added `desktop` (i5-12400,
12 threads, 7.6 GB RAM, GTX 1660 SUPER 6 GB, CUDA in WSL; BRIEF Section 3).
One heavy job per machine. G0c moves to the desktop (training on the GPU in
fp32 with unchanged hyperparameters; teacher on CPU or GPU, whichever
works without system packages); its arms A0/A1/A2 are all evaluated there,
so the comparison stays within one machine. Codeserver takes G0b (timing,
the paper's speed hardware) as soon as G0a ends. Student training (P1a and
later) and large-scale teacher labelling go to the desktop GPU. Setup:
Vibe run q15-desktop-g0c. Paused runs reviewed after the usage-window
gap: Q12 `cf34c81`, Q6 `b2af17d`, Q14 `9be331e`.

**D37 (19:35 UTC, 9 Dec, before any tool timing): tool speeds for the
Pareto figure.** BRIEF Section 8 asks for the speed-accuracy plot against
the SaT frontier and the other tools. This holds whatever the D34 outcome.
- What is timed: the 14 tools of the test baselines (A11), each in its
  evaluated configuration.
- How: `run_timing.py --preset tools`, D31 protocol, 1 thread only (the
  tools are single-threaded), on the bench12clean slices of the languages
  each tool supports (its coverage file).
- What counts: the adapter call alone, timed inside the tool's own worker
  (`tool_worker.py` now reports `adapter_s`), so pipe and JSON costs are
  not charged to the tools.
- Comparing tools with SaT and the students: on the same slices, using
  those systems' per-slice medians from their timing files.
- Scheduling: `tools_timing.sh`, one block in the next timing window
  after timing block 5b (07:00 UTC on 10 Dec at the latest).
- Nothing is selected on these numbers.
- Smoke (no timing, first pass, codeserver under load): Punkt about 1.8M
  chars/s, blingfire 3.0M, nnsplit 61k; the worker's own time matches the
  pass's wall time within 3%.

`secondary_refs2.sh` (A12) was stopped while it waited and replaced by
`secondary_refs3.sh`. The old wait could start the SaT secondary test
references in the seconds between the end of a timing block and the
restart of the A11 tool test workers, which would have broken "one CPU
job at a time". The new one waits until every (tool, language) pair has
its done line, or until there have been 10 idle minutes in a row. Before
each step it also waits for any timing script or A11 worker. At 19:35 UTC
A11 had 1,101 of 1,134 done lines (only Ersatz left).

D29's stride check is queued as `stride_dev.sh`, on dev only: fastsat
sat-3l-sm int8pc at strides 64 and 128 on the 20 Phase-1 dev languages,
clean and sacrene, 2 workers on codeserver. It starts after
`secondary_refs3.sh` and pauses for timing. Its result is what the intro
says stride 256 costs against SaT's default stride of 64. The paper's
Baselines paragraph now describes the D29 frontier (stride 256 only), not
the dropped stride grid.

Full suite 18:05-18:21 UTC at `dd0aae2`: 1,003 passed, 4 skipped, 0
failed (`full_suite_d36.log`). The A11 tool test evaluations appended to
`TEST_LOG.jsonl` throughout, and the new fixture told them apart from
test-session writes. Timing block 5 (D36's speed condition: byte-w120-t3l
and byte-4x-hash2-t3l, fp32 at 1 and 4 threads, latency) is queued
(`timing_block5.sh`). It starts when both exports exist or have failed,
and refuses to start after 21:30 UTC. `paper_timing.sh` now also waits
for `run_secondary.py` processes before timing.

Final-student data checks (18:30 UTC, 9 Dec, before the 81-language data
phase has run; these change what the final students train on):
- The desktop held only the 19 UD v2.13 treebanks of Phase 1. The 35
  other benchmark treebanks are now staged:
  - all 4,448 files are sha256-identical to codeserver's;
  - without them, the 81-language data phase would have given 34
    languages no gold sentences, silently (it warns and goes web-only),
    and the UD dev languages used for checkpoint selection would have
    stayed at the 19.
  My first copy unpacked the 35 treebanks loose into `v2.13/`, because
  `dpush` copies a directory's contents. None of the 109 misplaced
  entries existed before 18:16 UTC, and codeserver has no loose entries
  at that level. They are in `/home/richard/ud_misplaced_20261209T1816`
  on the desktop, and the treebanks were re-copied into their own
  directories.
- `phase1_data.py` (and `phase1_required_data.py`) looked for gold with
  `*-ud-train.conllu`. That misses Czech PDT, whose v2.13 train set is
  split into 7 files (`cs_pdt-ud-train-ca.conllu`, ...). Czech would
  have trained without gold. The pattern is now `*-ud-train*.conllu`:
  - in all 54 benchmark treebanks this adds only Czech's 7 files;
  - the trainer scales gold to a fixed gold:web character ratio per
    language, so Czech's size does not shift the mix;
  - new test `tests/test_phase1_data_split_train.py`.
  Phase 1's languages are unaffected; their data spec was written
  earlier and contains no Czech.
- The 81-language labeller started at 17:05 at `dfb682a`, because the
  sequencer's fast-forward had failed (see above). Its first units ran
  without the ORT arena cap. Units started after the clone moved to
  `0f96aa5` at 17:14 run the new code. The difference is a memory
  setting of ONNX Runtime only; labels are identical. The GPU held both
  jobs throughout (about 4.9 of 6 GB).
- `p2_train2.sh` gained the `hash2` preset, which D36 may select; it
  had only 4x, hash and w120.

**D36 (17:19 UTC, 9 Dec, before the results it refers to): the hash
student's speed, one more lookup run, and the final variant rule.**

Speed: timing block 4, D31 protocol, codeserver, bench12clean,
`results/speed2/timing_d31/`. byte-4x-hash-t3l fp32 at 1 thread runs at
108,164 chars/s (repetitions 2.21 / 2.21 / 2.21 s), 6.4% below
byte-4x-t3l's 115,553, and 15.8x the optimized SaT (sat-3l-sm int8pc,
6,860). The four lookups cost little, so lookup memory has room left
under the 10x bar (68,601).

Run `byte-4x-hash2-t3l` (`hash2_train.sh`, desktop, after byte-w120-t3l,
beside the labeller):
- byte n-gram orders 2, 3, 4, 5, 6, 8 and 12 (7 lookups per byte);
- 2^21 buckets x 16, i.e. 33.6M table parameters, 134 MB fp32;
- everything else as byte-4x-hash-t3l: same corpus cache, recipe, seed,
  dev languages and selection.

Final variant for the 81-language students (`/home/richard/p2_variant.txt`,
read by `seq_p2.sh` when the labels end):
- Candidates: hash, hash2, and w120 (res, width 120).
- The variant with the highest clean dev macro on the 20-language G1
  cells (exported thresholds) wins, provided it meets both conditions:
  - its fp32 throughput at 1 thread on bench12clean is at least
    1.2 x 68,601 = 82,321 chars/s;
  - its sacrene dev macro is no more than 1.0 point below the hash
    student's 40.63.
- A candidate must beat hash's 85.38 by at least 0.3 clean points to
  replace it; otherwise the variant is hash.
- hash2 and w120 are timed in one block as soon as both exports exist.

D34 results so far (17:08 UTC, 9 Dec; dev, 20 languages, each student at
its exported threshold, paired block bootstrap, 10,000 resamples).

G1 against fastsat sat-3l-sm s256 fp32 (89.56 clean / 64.59 sacrene):

| student | threshold | clean macro, diff [95% CI] | sacrene macro, diff [95% CI] |
|---|---|---|---|
| byte-4x-t3l | 0.55 | 82.74, -6.82 [-7.20, -6.55] | 18.47, -46.12 |
| byte-4x-t12l (leg 2) | 0.60 | 82.53, -7.03 [-7.40, -6.76] | 17.28, -47.31 [-48.13, -46.82] |
| byte-4x-hash-t3l (c) | 0.60 | 85.38, -4.18 [-4.48, -3.93] | 40.63, -23.96 [-24.71, -23.45] |

- None passes G1.
- The larger teacher does not help: -0.21 clean. By the teacher rule
  (STATUS, before the result), the 81-language labels use sat-3l-sm; the
  sequencer applied it at 17:05 and started the labels.
- Lookup capacity helps on both kinds of text: +2.64 clean, +22.16
  sacrene over the same student without the table. On UD dev, the
  trainer's criterion reached 0.9547 vs 0.9463.
- leg 2's first dev evaluation collided with the driver's own dev phase
  (run_eval refused on its PID file). I reran it at 17:05; cells were
  reused and nothing was recomputed differently.

Tools gate (b), student minus tool, clean, over the tool's languages:

| tool | langs | byte-4x-t12l | byte-4x-hash-t3l |
|---|---|---|---|
| Punkt (best by clean macro) | 10 | +1.82 [1.48, 2.18] | +3.64 [3.19, 4.11] |
| spaCy sentencizer | 16 | +4.14 [3.73, 4.61] | +5.46 [5.01, 6.02] |
| nnsplit | 6 | +4.66 [3.96, 5.30] | +6.54 [5.86, 7.17] |
| blingfire | 20 | +5.34 [5.10, 5.64] | +8.20 [7.91, 8.56] |
| syntok / spaCy xx_sent_ud | 20 | +12.60 / +12.62 | +15.45 / +15.47 |
| segtok | 20 | +14.81 | +17.66 |
| razdel (ru) | 1 | +10.41 | +15.43 [11.26, 20.07] |
| PySBD | 13 | +17.69 | +19.43 [18.49, 20.53] |
| anySeg (es, ru) | 2 | -2.60 [-4.83, -0.18] | +0.26 [-1.86, 2.64] |

The hash student beats 9 of the 10 tools clearly. Against anySeg it is
level:
- es +0.77 [0.18, 1.35];
- ru -0.25 [-4.46, 4.44] (one cell, Russian UD dev: anySeg 63.8, hash
  student 63.6, SaT 70.2).
On noisy text the hash student beats every tool except nnsplit:
nnsplit 49.91 vs the student's 36.34 on nnsplit's 6 languages, -13.57
[-14.77, -12.43]; this was -41.98 for byte-4x-t3l.
Outstanding: byte-w120-t3l (training since 17:04) and the hash student's
speed (timing block 4 on codeserver from 17:08 UTC; the hash lookups add
memory traffic, so the 10x bar must be measured, not assumed).

Threshold diagnostic for byte-4x-hash-t3l (17:20 UTC; desktop CPU,
`threshold_sweep.py` at `849c66f`; 84 cells equal to run_eval at the
exported 0.60; `results/phase1/diag/threshold_sweep_byte-4x-hash-t3l.json`;
selects nothing for D34):
- clean macro: 85.38 at 0.60, best 85.89 at 0.40;
- sacrene macro: 40.63 at 0.60, best 53.01 at 0.20;
- D35's rule (max of the clean/sacrene mean) would pick 0.25: 85.04
  clean, 52.92 sacrene (SaT fp32 89.56 / 64.59). Thai OPUS100 clean:
  48.7 at 0.60, 68.0 at 0.25.
So for this student, the exported threshold costs about 12 sacrene
points and almost nothing on clean text, and the noisy gap to SaT is
about half calibration and half signal.

byte-w120-t3l (19:19 UTC; trained 17:04-19:18 at `dfb682a`, threshold
0.60, criterion best 0.9486):
- G1 clean: 82.86, -6.70 [-7.09, -6.43]; sacrene: 18.06, -46.53
  [-47.37, -46.02]. It fails G1.
- Width 120 instead of 96 gains +0.12 clean over byte-4x-t3l and loses
  0.41 sacrene, so the wider convolution does not help. Under D36 it
  cannot be the final variant: it is 2.52 below hash on clean and 22.57
  below on sacrene.
- Tools gate, clean: it beats 9 of 10 tools (Punkt +2.23 [1.86, 2.62]);
  anySeg -2.30 [-4.74, 0.28].
- The D34 decision now waits only on byte-4x-hash2-t3l. It started at
  19:19 UTC; result about 20:45 UTC.
- `tools_gate.py` wrote both spaCy tools to the same `__vs__spacy.*`
  file, so the sentencizer's comparison file was overwritten. The
  summary rows were unaffected, since they are kept in memory.
  - Fix: a tool that shares its name with another is written as
    `<tool>-<config>` (test added).
  - All four gates were rerun into the same directory (deterministic,
    seed 0), and their summaries were compared with the committed ones.
  - The old `__vs__spacy.*` files stay; they hold xx_sent_ud.

**D35 (16:31 UTC, 9 Dec, before any 81-language student exists): the
final student's decision threshold.**

The decisive runs (D34) keep the threshold their trainer exported. It is
chosen on clean UD dev text of the UD languages, which under-calibrates
OPUS100-style text and the languages without UD: byte-4x-t3l's Thai
OPUS100 F1 is 24.0 at its 0.55 and 65.8 at 0.1. For every final
(81-language) student the threshold is chosen instead as follows.
- Per seed, `scripts/final_eval/threshold_sweep.py` runs on the dev cells
  of all benchmark languages (ud, opus100, ersatz; clean and sacrene).
  The sweep computes the probabilities once per cell and scores every
  threshold with the official scorer. At the exported threshold it
  equals run_eval exactly: checked on 6 cells of byte-4x-t3l, and the
  test does the same on its synthetic cells at every threshold.
- The threshold is the one on the grid 0.05, 0.10, ..., 0.95 that
  maximizes the mean of the clean and sacrene dev macro F1; ties go to
  the higher threshold. One threshold serves both kinds of text, as SaT
  uses one per model (0.25 for its -sm models, chosen by its authors on
  their own data).
- It is written into the student's `student.json` before the student's
  single test evaluation, and it is never chosen or changed on test data.
The paper states that the student's threshold is chosen on our dev split
while SaT's is its published default. The decisive runs' G1 and tools
results stay on their exported thresholds, as D34 fixed.

**D34 (13:50 UTC, 9 Dec, before any of these results): the owner's
decisive runs (BRIEF Section 9 item 1, owner 14:30 CET) and the decision
rule.** All on dev.
(a) leg 2 (byte-4x-t12l; sat-12l-sm labels at 10 of 20 languages at
13:50, about 12 min each, so training about 15:50 to 16:50) and
byte-w120-t3l (after leg 2's driver ends).
(b) the fast common tools on the same 20-language dev cells (ud,
opus100, ersatz; clean and sacrene), `tools_dev.sh` on codeserver after
timing block 3: blingfire, Punkt (NLTK pretrained), PySBD, nnsplit,
segtok, syntok, anyseg, razdel, spaCy sentencizer, spaCy xx_sent_ud. These
are the tools within about 4x of the student's speed or faster in the
smoke runs (rough chars/s from `results/baselines/smoke_*.json`, load
included: blingfire about 2.8M, Punkt 400k, segtok/syntok over 1M, PySBD
60k, spaCy sentencizer 60k, spaCy xx_sent_ud 35k, nnsplit 34k); stanza
and UDPipe (about 9k, SaT's speed class, UD-trained) and ersatz (about
2k) are not "comparable speed". Comparison: `compare.py` student minus
tool, per tool over the languages the tool covers (block bootstrap,
10,000 resamples), clean is decisive; the best tool is the one with the
highest clean macro on its covered languages, and the student must beat
EVERY tool in this set with the lower CI bound above zero.
(c) byte-4x-hash-t3l (`hash_train.sh`, code `d9a203b` in a desktop
worktree): byte-4x-t3l plus hashed byte n-gram embeddings, orders
3/4/6/8, one shared table of 2^20 x 16 (16.8M parameters, 67 MB fp32,
about 8% of SaT sat-3l-sm's fp32 size), 1,536 extra MACs per byte;
starts when leg 2's labels end (GPU memory), trains beside byte-4x-t12l.
Thai: not a data-volume problem. The Thai training text is the full
20M-character cap (5,479 documents; no Thai UD treebank, so no gold), and
candidate recall on Thai OPUS100 dev is 1.0. The student predicts 321
boundaries where gold has 1,939 (precision 0.84, recall 0.14; SaT 2,862
predictions, recall 0.94). The same pattern, high precision and low
recall, holds on OPUS100 ja/ta/hi/ko. A threshold sweep of byte-4x-t3l on
the dev cells (`diag_thr.sh`, 0.05 to 0.55) runs as a DIAGNOSTIC only. It
says whether the gap is calibration (a threshold chosen on punctuated UD
text) or missing signal. It selects nothing: any change of the selection
rule would come from a selection set, never from these cells.
Decision (owner's rule, fixed now): a student passes G1 -> primary claim
continues; else the best student clearly beats every tool in (b) on
clean dev -> option A; else -> report to the owner with the numbers.

Threshold diagnostic (byte-4x-t3l, 13:57 UTC; dev cells of G1, scratch
only, selects nothing). Macro over the 20 languages, F1 x 100:

| threshold | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.55 (selected) |
|---|---|---|---|---|---|---|
| clean | 71.55 | 78.26 | 82.51 | 83.55 | 83.31 | 82.74 |
| sacrene | 30.97 | 36.72 | 33.93 | 28.18 | 23.18 | 18.47 |
| Thai OPUS100 clean | 64.7 | 65.8 | 65.0 | 55.2 | 38.2 | 24.0 |

0.55 reproduces the G1 cells exactly. Best threshold per cell (an
optimistic upper bound): clean 85.33 vs SaT fp32 89.56 (-4.23), sacrene
38.59 vs 64.59 (-26.00). Reading:
- The clean gap is mostly missing signal. Calibration accounts for at
  most 2.6 of 6.8 points, and no threshold passes G1 for this student.
- The noisy gap is missing signal.
- Thai's -50 is mostly calibration: the threshold is selected on UD dev
  text, and Thai has no UD treebank, so Thai is not among the
  `--dev-langs`. At 0.1 Thai reaches 65.8, and its best-cell gap to SaT
  is -8.2.

The decisive comparisons use each student's exported threshold, as
D34 fixed. A threshold selected on a set with unpunctuated text and
no-UD languages is a change for a final student. It is recorded, with
its selection set, before that student's test evaluation, never chosen
on these cells.

Label-path collision (found 14:44 UTC, 9 Dec). The label tool writes a
teacher's targets to `<cut>.targets`, a path with no teacher in it. So
leg 2 (sat-12l-sm) has been overwriting leg 1's sat-3l-sm targets in
`results/phase1/cuts/` in place: 14 of 20 languages at 14:40 UTC, all 20
by the end of its label phase. The sat-3l-sm done markers stayed. That
was my oversight in D32. Leg 1's sat-3l-sm labels survive only in
byte-4x-t3l's corpus cache (`runs/byte-4x-t3l/corpus_cache`,
`tbytes.npy` per language, written 10:58 UTC, before leg 2 started); the
label files can be regenerated by rerunning the labeller. Consequences:
- byte-4x-t3l's result stands (trained from that cache).
- byte-4x-hash-t3l and byte-w120-t3l still train on the sat-3l-sm
  labels: they load that cache, whose identity (data_sha256 of the data
  spec, views, seed, decontamination) matches. `hash_train.sh` had a
  fallback that rebuilt the corpus from the cuts on a cache error, which
  would now read sat-12l-sm labels. It was stopped at 14:43 while still
  waiting and replaced by `hash_train2.sh`, which checks the cache
  identity and has no fallback.
- Phase 2 (81 languages) no longer links Phase 1's cut directories.
  Each P1 language has its own directory with links to the text shards
  only (`p2_fixcuts.sh`). A Phase-1 targets directory is reused only
  when its `meta.json` names the requested teacher (`p2_label_t.sh`).
  Otherwise the language is labelled again: 20 x about 4 min with
  sat-3l-sm.
- The phase-1 sat-3l-sm markers no longer describe their targets. They
  will be renamed (`*.invalid-d34`) once leg 2's label phase ends.
Tools gate, partial (14:44 UTC, `scripts/final_eval/tools_gate.py`,
`results/phase1/tools_gate/`). byte-4x-t3l minus tool, clean macro F1 x
100 over each tool's languages:
- blingfire (20 languages): +5.56 [5.30, 5.85];
- Punkt (10 languages): +1.95 [1.59, 2.32].
PySBD is slow on the Arabic OPUS100 cell (470 s for 1.17M chars). The
remaining tools run in reverse order in a second runner
(`tools_dev_rev.sh`); `run_eval` reuses existing cells.
Tools gate for byte-4x-t3l, 9 of 10 tools (14:46 UTC; PySBD still
running). nnsplit was rerun after an adapter fix (`5cfe84e`: zh is
cached but was missing from the smoke-era code map). Student minus tool,
macro F1 x 100 over each tool's languages, 95% CI:

| tool | langs | clean: tool / student, diff | sacrene: tool / student, diff |
|---|---|---|---|
| blingfire | 20 | 77.18 / 82.74, +5.56 [5.30, 5.85] | 1.27 / 18.47, +17.20 |
| segtok | 20 | 67.71 / 82.74, +15.02 [14.74, 15.35] | 3.74 / 18.47, +14.73 |
| syntok | 20 | 69.93 / 82.74, +12.81 [12.56, 13.12] | 1.15 / 18.47, +17.32 |
| spaCy xx_sent_ud | 20 | 69.91 / 82.74, +12.83 [12.50, 13.14] | 1.60 / 18.47, +16.86 |
| spaCy sentencizer | 16 | 81.86 / 86.02, +4.16 [3.75, 4.63] | 0.47 / 15.11, +14.64 |
| Punkt | 10 | 87.53 / 89.48, +1.95 [1.59, 2.32] | 0.24 / 6.89, +6.64 |
| nnsplit | 6 | 81.18 / 86.04, +4.86 [4.17, 5.50] | 49.91 / 7.93, -41.98 [-43.13, -40.85] |
| anyseg (es, ru) | 2 | 78.69 / 76.20, -2.49 [-4.78, 0.01] | 0.00 / 5.40, +5.40 |
| razdel (ru) | 1 | 48.15 / 58.60, +10.45 [7.16, 14.00] | 0.00 / 6.95, +6.95 |

Reading against D34's rule (every tool, lower bound above zero, clean):
byte-4x-t3l beats Punkt (the best tool by clean macro) and 7 others, but
not anyseg. The anyseg gap is one cell: Russian UD dev, anyseg 63.8
(precision 0.95, recall 0.48) vs student 58.6 (0.75, 0.48); SaT scores
70.2. On Spanish the student is ahead (+0.3). So byte-4x-t3l does NOT
pass D34's tools gate. The decision uses the best of the four students
(D34); the rule is not changed after this result.
On noisy text nnsplit, a small GRU trained for unpunctuated text, beats
the student by 25 to 62 points per language (en 53.1 vs 2.8). Whatever
the outcome, the paper reports this: at comparable speed, a tool built
for unpunctuated text is far better on noisy input than this student.

byte-4x-hash-t3l start (9 Dec, desktop). Two refusals before the run
started, both caught by guards; nothing trained on wrong data:
- 15:43 UTC: the cache identity differed only in `decontam.index_dir`.
  Leg 1 passed the decontamination index as an absolute path and my
  launcher as a relative one; the index sha256 was identical. The
  launchers now pass the absolute path (`hash_train3.sh`,
  `seq_after_leg2.sh`, `p2_train2.sh`).
- 15:49 UTC: the trainer, running from the worktree, resolves
  `data/sateval/wtpsplit_repo` against its own repo, and the worktree
  lacked the untracked data. Those directories are now symlinked into
  the worktree.
Training since 15:51 UTC, beside leg 2's byte-4x-t12l (training since
15:43). Cache reused ("identity matches": 208,095 entries, 733,838,588
bytes). Desktop RAM is tight but steady: about 880 MiB available, swap
full; trainer RSS is 4.2 GB for leg 2 and 2.3 GB for the hash run.
Early UD-dev criterion (clean F1, monitoring only): hash 0.9381 / 0.9416
at steps 500 / 1,000, vs byte-4x-t3l 0.9227 / 0.9295 at the same steps
(byte-4x-t3l's best: 0.9463 at step 9,000).

Teacher for the 81-language labels (rule fixed 15:04 UTC, before leg 2's
result). sat-12l-sm costs about 12.5 min of GPU per language and
sat-3l-sm about 4.2 min. For the 61 non-P1 languages that is 12.7 h vs
4.3 h; with sat-3l-sm the 20 P1 languages are also relabelled, +1.4 h,
because their files now hold sat-12l-sm labels. The labels use
sat-12l-sm only if byte-4x-t12l's clean dev macro beats byte-4x-t3l's
(82.74) by at least 1.0 point on the same 20-language cells; otherwise
sat-3l-sm.
Sequencing on the desktop (`seq_after_leg2.sh`, replaces
`w120_train.sh`, which was waiting and had started nothing):
1. When leg 2's driver ends, update the main clone to `bd1564a`
   (fast-forward; adds the opt-in ORT arena cap).
2. Start byte-w120-t3l.
3. When byte-4x-t12l's G1 compare exists, apply the teacher rule.
4. Start the 81-language labels with that teacher (ORT batch 16, arena
   capped at 3,000 MiB) once the GPU has 3,300 MiB free and RAM has
   3,000 MiB available, i.e. after the hash run.

Timing block 3 (D33 follow-up, 13:19 to 14:04 UTC, codeserver alone,
D31 steady state, 3 repetitions, 9 configurations ok, no cap events;
`results/speed2/timing_d31/`). bench12clean, chars/s:

| system | 1 thread | 4 threads |
|---|---|---|
| SaT sat-3l-sm s256 fp32 b4 | 2,675 | 5,933 |
| SaT sat-3l-sm s256 int8pc, fastest batch (b1 / b4) | 6,860 | 12,575 |
| SaT sat-1l-sm s256 int8pc b4 | 18,918 | - |
| SaT sat-3l s256 int8pc b16 | 5,574 | - |
| wtpsplit sat-3l-sm (stock, s64 b32; block 1) | 667 | - |
| subword student s1 4L d256 int8 | 16,851 | - |
| byte-4x-t3l fp32 (block 2b) | 115,553 | 242,361 |

Against the optimized SaT frontier at operating point A (sat-3l-sm
int8pc at its fastest batch), byte-4x-t3l runs at 16.8x on 1 thread and
19.3x on 4 threads. The 10x bars are 68,601 and 125,746 chars/s, which
leaves 1.68x and 1.93x of headroom. Latency at 1 thread: student 1.35 ms
(100 chars) and 5.65 ms (1,000 chars); SaT int8pc 5.51 and 46.27 ms.
bench12clean / bench10clean for SaT int8pc b1 at 1 thread: 6,860 /
8,256 = 0.831, the ratio D33 assumed (0.83).

**D33 (12:57 UTC, 9 Dec, before leg 2's or this run's result): first
steady-state speeds (D31), a correction to D32, and the size lever at
its admissible maximum.** `results/speed2/timing_d31/` (block 2b,
11:44 to 12:55 UTC, two thermal PL1 dips voided and rerun per D28):
- byte-4x-t3l fp32 on bench12clean: 115,552 chars/s at 1 thread (15
  passes per repetition), 242,361 at 4 threads; latency 1.35 ms (100
  chars) and 5.65 ms (1,000 chars) at 1 thread; per script at 1 thread
  Latin 181,924, Cyrillic 104,678, Devanagari 74,560, Hangul 77,139, CJK
  67,560.
- SaT speed reference sat-3l-sm int8pc on bench10clean: 1 thread b1
  8,256, b2 8,142, b4 7,945, b8 7,658; 4 threads b4 15,760, b2 14,985,
  b8 15,111, b16 14,860. The SaT `paper` configurations on bench12clean
  were NOT measured in block 2b: `paper` with `--bytestudent` selects the
  student configurations only (my launcher error); they run in block 3,
  queued after the test suite.
- Correction to the D32 addendum ("the size lever is used up", from the
  quick checks on a busy machine): in steady state the 4x clears an
  estimated bench12clean bar (SaT about 0.83 x its bench10 speed, as in
  block 1) by about 1.7x at 1 thread and 1.9x at 4 threads. A student
  with about 1.6x the 4x's compute is admissible.
Full test suite (12:56 to 13:15 UTC, codeserver, `prlimit --as` 8 GB,
2 threads): 987 passed, 4 skipped, 1 ERROR at teardown of the last test:
the session fixture `real_test_log_untouched` (`tests/test_secondary_eval.py`)
saw `results/final/TEST_LOG.jsonl` grow from 248,535 to 266,161 bytes.
All 82 entries written in that window are start/done pairs of the real
SaT test-reference workers (`run_eval.py --system
fastsat:sat-3l-sm:s256:fp32 --langs <one language>`), which ran beside
the suite; none came from a test. The suite is rerun for the record in
a window without test evaluations.
Lever, decided now: byte-w120-t3l (ByteFC width 120, 304,440 MACs per
byte = 1.56x the 4x, everything else as byte-4x-t3l, its corpus cache),
on the desktop GPU after leg 2 (`w120_train.sh`), G1 by `g1_fast.sh`;
its speed in block 3 or 4. Expectation recorded now: clean improves by
at most 1 to 2 points (the 4x curve is flat), so it does not pass G1; it
measures how accuracy grows with compute, which the owner's choice
between A and C needs.

**D32 (11:46 UTC, 9 Dec, dev data only; no student has seen test data):
G1 FAILS for byte-4x-t3l; the pre-registered levers run next and the
owner is asked now.** Dev, 20 Phase-1 languages, ud/opus100/ersatz,
`compare.py` block bootstrap (`results/phase1/g1/`):
- clean: student 82.74 vs fastsat sat-3l-sm s256 fp32 89.56, difference
  -6.82, 95% CI [-7.20, -6.55] (vs int8pc 89.55: -6.81 [-7.19, -6.53]);
  NOT NON-INFERIOR (needs lower bound above -0.5).
- sacrene (reported, not gated since D13): 18.47 vs 64.59, -46.12.
- per corpus (macro over languages, clean): UD 94.5 vs 96.9 (19 langs),
  OPUS100 71.2 vs 81.5 (18; th -50, ja -29, ta -22, hi -15, ko -13),
  Ersatz 90.2 vs 92.3 (5). Noisy: UD 24.2 vs 70.5, OPUS100 14.1 vs 59.4.
- the training dev curve (UD dev) is flat from about step 6,000 on both
  the clean criterion (0.944 to 0.946) and the corrupted views (en
  moses_lower 0.27, de 0.40, zh 0.22; only hi, ko, fa, ta, ja above
  0.6): a capacity limit, not an unfinished schedule.
Decision under D17/D30 ("before any change of claim: the larger
teacher's targets, longer training, the 4x size"; "decided on the 4x dev
curves"): the 4x size is this run; the flat curves rule out a longer
schedule as a lever; the teacher lever runs now: leg 2 (sat-12l-sm
targets for the 20 languages, 20M characters each, ORT batch 32 from
the GPU bench, about 3.1 h; then byte-4x-t12l, same recipe, about 40
min; G1 via `g1_fast.sh`), expected about 16:30 UTC. The all-language
sat-3l-sm labels (`p2_label.sh`, started 11:40) stop: they serve only a
student that has just failed. My expectation, recorded before leg 2's
result: it will not pass (the student is 2.4 points below its teacher on
UD clean and 10 on OPUS100, more than the 2.8-point clean gain from the
larger teacher). The 10x budget does not allow a much larger student
(the 4x is about 4x the pilot's 412,678 chars/s cost against a bar of
about 78,000), and a confidence cascade to SaT cannot recover accuracy
inside 10x (at about 100,000 chars/s for the student and 7,800 for SaT
it may send at most about 2% of the text to SaT). If leg 2 fails, the
goal as written is not reachable with this approach in this time, and
any remaining claim (the research plan's Section 7 router fallback, or a
speed-accuracy trade-off result) changes the goal: an owner decision,
asked in `OWNER_ACTION_NEEDED.md` now so that it does not wait for leg 2.
Size headroom, from the recorded quick speed checks
(`results/student/byte_speedcheck/`, bench10clean, untrained models):
pilot 49,200 MACs/byte 388,279 / 690,148 chars/s (1 / 4 threads), 2x
98,260: 225,964 / 306,880, 4x 195,168: 130,976 / 194,455, against bars
of about 73,000 / 149,000. At 4 threads the 4x clears the bar by only
1.3x (less in steady state, D31), so the largest admissible student has
at most about 1.3x the 4x's compute: the size lever is used up.
Repository privacy (11:55 UTC): anonymous `api.github.com/repos/...` and
the web page both return HTTP 404; origin main = `d92d05b`.

**D31 (11:27 UTC, 9 Dec, before any byte student is timed): steady-state
timing.** Timing block 1 (`paper-t4sweep` + `paper`, 10:28 to 11:23 UTC,
all 10 configurations ok) measured sat-3l-sm int8pc b8 at 4 threads at
12,551 chars/s on bench12clean; on the 10 slices it shares with the sweep
that is 15,153 vs the sweep's 17,080 (-11.3%), while the 1-thread runs
agree (-0.7% for sat-3l-sm b4, -3.8% for sat-1l-sm b16). Repetitions
within each run agree to 0.2%, so this is not noise: the package (PL1
15 W over a 56 s window, PL2 60 W) gives a turbo burst to a measurement
that starts after idle (the sweep configuration ran right after a
cool-down) and not to one after a long run. A fast system's short passes
would sit entirely inside the burst, which favours the student. Rule from
now on (`run_timing.py`): every throughput configuration runs
continuously for PREHEAT_S = 180 s (about 3 windows) before its first
measured repetition, and each repetition repeats whole passes for at
least MIN_REP_S = 30 s; the record holds seconds per pass, the protocol
name, preheat time and passes per repetition. Latency configurations are
unchanged. All claim numbers (SaT and student) come from one directory,
`results/speed2/timing_d31/`, measured under this rule: block 2 re-runs
`paper-t4sweep` (sat-3l-sm int8pc, the speed reference: b2/4/8/16 at 4
threads, b1/2/4/8 at 1 thread, each bracketing the pre-D31 best) and
`paper` there, with byte-4x-t3l. Precisions and models not swept under
D31 (fp32, sat-1l-sm, sat-3l) take their batch from the pre-D31 sweep's
ranking at the same thread count (`best_batch_prec`; a ranking, not an
absolute speed), never the default 32 when a sweep exists. The wtpsplit default line is copied
from block 1 with a note (its single pass takes 357 s, longer than the
preheat and the repetition minimum, so the rule changes nothing for it).
Block-1 and sweep files stay in `timing_final/` as the pre-D31 record.
The test-reference SaT accuracy is not affected.

**D30 (10:57 UTC, 9 Dec, before any leg-1 student is trained): G1 on the
first student, and the GPU order for today.** Leg 1 attempt 3 failed at
10:49:45 UTC building the training corpus (clean->sacrene alignment on
Arabic web text, a comma before a combining mark); fixed in `dfb682a`
(misaligned training pieces dropped and counted; evaluation unchanged),
attempt 4 launched at 10:56:15 UTC on `dfb682a` (labels and data reused).
Rules, fixed now:
- G1 is decided on byte-4x-t3l alone as soon as it is exported
  (`g1_fast.sh`: dev cells on the desktop CPU, compare against fastsat
  sat-3l-sm s256 fp32 (gate: clean lower bound above -0.5) and int8pc;
  its speed in a codeserver timing block: 10x the measured int8pc
  sat-3l-sm at 1 and 4 threads).
- When byte-4x-t3l is exported the GPU goes to the all-language labels
  (D26); the leg-1 driver is stopped before byte-2x-t3l trains, which
  becomes optional (rerun later only if time allows, as the size
  ablation).
- If byte-4x-t3l passes G1, the all-language student uses its recipe
  (size 4x, teacher sat-3l-sm, its schedule) with seeds 0, 1, 2. If it
  fails, the next lever is the teacher (leg 2, sat-12l-sm) or a longer
  schedule, decided on the 4x dev curves; the new estimate goes here.

**D29 (09:48 UTC, 9 Dec, owner's 11:00 CET note; before any of the runs it
names): the protocol is cut to what the paper's claim, tables and Pareto
figure need.** Point B is dropped (owner).
- Timing: the full sweep and `final-reduced` are cancelled (the sweep was
  stopped at 09:47:05 inside a sat-12l-sm configuration, nothing written).
  Kept: the claim pair (fastsat sat-3l-sm s256 fp32 and int8pc vs the
  final student fp32 and int8) at 1 and 4 threads; the Pareto figure's
  1-thread points (sat-1l-sm and sat-3l s256 int8pc, plus the two
  sat-3l-sm points); the wtpsplit default as a 1-thread speed line only;
  latency at 1 thread for sat-3l-sm int8pc and the student; D25's
  subword cost at 1 thread (tokenizer, s1_4L_d256_w128 int8). Batch at 1
  thread: the best of the completed sweep (16/32/64 for every model, 4
  and 8 for the -sm models); at 4 threads a mini-sweep of sat-3l-sm
  int8pc over 8/16/32/64, fp32 at the same batch. No 8-thread line, no
  strides other than 256 in the timing. Text set bench12clean.
- Test accuracy (81 languages, clean and corrupted, one logged run per
  system): fastsat sat-3l-sm s256 fp32 (claim reference; 14 languages
  done) and int8pc, sat-1l-sm s256 int8pc and sat-3l s256 int8pc (the
  Pareto points). No sat-12l-sm test references; its 20-language dev
  references stay as appendix context.
- Stride: 256 for every SaT system; a dev check of sat-3l-sm int8pc at
  strides 64 and 128 on the 20 Phase-1 languages runs on the desktop CPU
  when it has spare cores, so the paper can state what stride 256 costs.
- Tool baselines on test, in parallel language shards; Trankit (about
  240 chars/s on the CPU, measured in the smoke) only on the desktop GPU
  if it fits beside the training, otherwise reported as not run with the
  reason.
- Parallel accuracy runs: `run_eval.py --worker-tag` (this change) gives
  each worker over a disjoint language shard its own PID file; cells and
  both logs are shared (atomic cell writes, one write per log line).
  Accuracy jobs pause (stop file, no new language) while a timing block
  runs on the same machine.
- Addendum (10:46 UTC, from the sweep, speed only): the speed reference's
  fastest batch sits at the edge of every grid so far (sat-3l-sm int8pc:
  batch 4 at 1 thread, 7,862 chars/s vs 7,589 at 8; batch 8 at 4 threads,
  17,080 vs 14,799 at 16). The sweep extends to batches 1 and 2 at 1
  thread and 2 and 4 at 4 threads (int8pc), and every SaT configuration
  in the `paper` preset takes the fastest batch of its OWN precision
  (`best_batch_prec`; an unswept precision takes the other one's), which
  can only make SaT faster. Configurations measured at a batch that turns
  out slower are kept as files but not used.

**D28 (09:06 UTC, 9 Dec, speed protocol): thermal power-limit dips void the
repetition and are retried; they are not the owner's cap.** At 09:01:47
the sweep stopped in its first 4-thread configuration
(`sweep__sat-1l-sm__s256b16fp32__t4`, rep 3) because the package power
limit read 10.5 W instead of 15 W while turbo, max_perf_pct (100) and EPP
(balance_performance) were normal and `quiet.sh status` said NORMAL.
`thermald` is active, the hottest zone reads 91 to 95 C under load, and
the limit was back at 15 W a minute later: this is the laptop's own
thermal control lowering PL1, not the owner's quiet-hours cap. Rule: a
configuration is valid only if every power check (warm-up, before each
repetition, after the last) reads the nominal limits; the guard already
discards a configuration that fails one (nothing written, it stays
pending). The waiter `morning_timing4.sh` (replacing `morning_timing3.sh`,
stopped, not edited) now retries such a stop after a 300 s cool-down, at
most 8 times per preset, and ends the chain only on the owner's cap
(turbo off, max_perf_pct below 100 or EPP "power"). The same rule applies
to SaT and to the student, so a dip cannot favour either. Limitation, for
the paper's speed protocol: the checks are at repetition boundaries, so a
dip shorter than one repetition between two checks would not be seen; the
per-repetition spread (min to max, recorded per configuration) bounds its
effect, so far under 1.5% on every configuration. If the 4-thread
configurations cannot complete under this rule, the fallback (decided
now, before any such result) is a cool-down of 600 s and 2 repetitions;
not relaxing the power check.

**D27 (07:59 UTC, 9 Dec, from the first 14 sweep configurations, speed
only): the batch sweep extends down to batches 4 and 8.** At 1 thread the
fastest swept batch is the smallest in the grid (16) for every -sm model
measured so far (sat-1l-sm fp32 9,861 vs 9,473 chars/s at 32; int8pc
22,338 vs 21,814; sat-3l-sm fp32 3,149 vs 3,098; int8pc 7,545 vs 7,395;
spreads under 1.5%), so the optimum may lie below the grid and the SaT
frontier would be understated by a few percent. `SWEEP_BATCHES` becomes
[4, 8, 16, 32, 64] for every model and thread count; the running sweep
finishes its 48 configurations, then the preset is rerun (only the 32 new
ones run; about 3 h), then `final-reduced` takes the best batch over all
five (`best_batch` already globs every swept batch), then `final-subword`.
The waiter `morning_timing2.sh` is replaced by `morning_timing3.sh`
(stopped, not edited); the sweep's Python process keeps running.

**D26 (07:38 UTC, 9 Dec, before any student exists): the final student
covers every benchmark language; Phase 1's 20 languages select the recipe
only.** The claim (BRIEF Section 9 item 1) is non-inferiority on SaT's
main benchmark, whose macro runs over 81 languages. A student trained on
the 20 Phase-1 languages cannot be scored on the other 61, and narrowing
the claim to 20 languages (the fallback scope `docs/PHASE1_CPU_PLAN.md`
Section 2 allowed) would change the goal, which is the owner's decision.
Plan: (1) G1 decides the recipe (size, teacher, schedule) on the Phase-1
dev cells as D17 says. (2) P2-data on the desktop: sat-3l-sm teacher
labels for the remaining benchmark languages (`phase1_label.py --langs`;
the decontaminated 85-language corpus already exists on the desktop,
finished 85/85 at 21:59:45 UTC on 8 Dec),
characters per language capped by availability (CORPUS.md tiers); at leg
1's labelling rate about 2.5 to 3.5 GPU hours. Languages without a UD
v2.13 train split train on web text only; `phase1_data.py` currently
refuses them and needs that option. (3) P2-main: the G1 recipe retrained
on all languages, seeds 0, 1, 2. (4) Dev check on all 81 languages
against fastsat sat-3l-sm s256 fp32 and int8pc; the dev references so far
cover the 20 Phase-1 languages, the other 61 (32.9 MB of dev files, clean plus sacrene)
run on codeserver after the timing, uncapped days first. (5) Only then
the logged test evaluation. If the all-language student misses clean
non-inferiority on dev while a 20-language one passed, the session does
not narrow the claim: the numbers go to the owner in
OWNER_ACTION_NEEDED.md.

**D25 (03:12 UTC, 9 Dec, before the subword timing runs): the paper
claims only the measured cost of keeping SaT's subword tokenizer.** The
method section and the G0b note below ("tokenizer-bound, below the bar at
any size") said that students keeping SaT's XLM-R tokenizer cannot reach
the 10x bar because tokenization and the token-to-character mapping
dominate. Our own earlier measurement does not support that mechanism:
`results/speed/SPEED_PROFILE.md` section 2 measured the tokenizer alone at
1,973,135 chars/s (1 thread, clean macro), 27 times the 73,000 bar; a
capped smoke shortly after 03:00 UTC today, offset mapping included, ran at
about 0.2M chars/s on a short English string. G0b timed only subword
students of 4 to 8 layers and width 192 to 384 (peak 19,002 chars/s, int8,
1 thread); smaller ones were never built. Decision: the paper states what
was measured: the subword students tried and their throughput against the
bar, and the tokenizer-plus-mapping throughput under the final protocol
(new preset `final-subword` of `run_timing.py`: tokenizer-only, exactly
the call `StudentS1.char_probs` makes, and s1_4L_d256_w128 fp32 and int8,
bench12clean, threads 1 and 4; run after the final SaT presets, about 1 h).
Pre-registered wording rule: the paper says tokenization dominates only if
the tokenizer-only time is at least half of the S1 student's end-to-end
time at the same thread count; otherwise it attributes the subword
students' cost to the transformer over tokens and says that smaller
subword students were not tried. The G0b note's "tokenizer-bound ... at
any size" is superseded by this entry and kept as written.
Addendum (07:10 UTC): Related Work carried the same unsupported sentence
("it has to remove the subword tokenizer as well, whose cost does not
shrink with the model"); replaced by the measured statement, and NNSplit
(BRIEF Section 8 positioning list) added there. PDF rebuild deferred to
the next pause of the timing run (no CPU work beside it).

**D24 (01:27 UTC, 9 Dec, before any student is evaluated): the
development mirror stays as built, including one anomalous Arabic
OPUS100 row.** The SaT dev references show ar/opus100 at F1 0.22
(sat-3l-sm fp32, 6,860 predicted boundaries for 1,968 gold sentences;
sat-12l-sm 0.31). Cause, from the dev file only: one of the 1,968
validation rows of the en-ar pair is 1,069,490 characters long, 91.5% of
the cell's 1,169,000 characters (median row 31 characters); no other dev
file has a row above 5,000 characters except be/opus100 (5,659, 10.7% of
its cell). The row comes from the OPUS-100 validation split itself (the
build applies the authors' filter only), so the dev mirror reproduces
the test construction faithfully, and whether the test split has such
rows is not looked at. Decision: no dev row is removed; threshold
selection and G1 use every dev cell as built, so student and references
are compared on the same text. The paired bootstrap resamples blocks of
10 gold sentences, so the block holding this row carries most of the
cell's variance; the per-language differences of G1 are reported with
ar/opus100 named as this case.

**D23 (00:20 UTC, 9 Dec, before the audit runs): the paper's
decontamination recall comes from a new audit on the v2 index under the
current rules.** The appendix's recall figure (`DecontamRecall*`) came
from CORPUS.md's first self-audit, on the v1 index under the rules of
that time (review R4, lead's response to M2). Q31 added
`scripts/corpus/recall_audit.py`; the lead runs it once (TEST_ACCESS B12:
every file of the index's three sources, up to 20 sentences per file,
seed 0, `results/corpus/recall_audit_v2.json`). The macros take the
`sateval` source's eligible, flagged and recall counts (the benchmark the
paper evaluates on); the v219 and sepp sources and the per-language
counts (th, km, my among them) are reported in the appendix or CORPUS.md
as they come out, whatever they are. The old CORPUS.md audit stays as
history. No rule changes on this number: it describes the corpus that
was built.

**D22 (23:25 UTC, before any test-set evaluation of a final
configuration): the code follows D19, and the SaT references are
evaluated on test at night.** (1) `final_eval`'s variant "corrupted" (the
test-tree default with "clean", and the name `compare.py`'s claim and
`make_tables.py` key on) now reads the sacrene files
(`CORRUPTED_SUFFIX = -corrupted-asr-sacrene`); it read the mosesne files
under D16, but no "corrupted" cell was ever written (`find results -name
'*__corrupted.json'` is empty), so nothing changes meaning. "mosesne",
"moses" and "sacrene" still name a build explicitly; every cell records
its evalset file and sha256. On dev the students and the references use
the explicit name "sacrene" (the dev references already do). (2)
`phase1.sh --corrupt-variant` defaults to sacrene. (3) The owner's quiet
hours make codeserver's nights accuracy-only and its days timing-first,
so the logged test evaluation of the three SaT references fixed by D2,
D13 and D17 (fastsat sat-3l-sm s256 fp32, the same in int8pc, sat-12l-sm
s256 fp32; 81 main-table languages, ud/opus100/ersatz, clean and
corrupted) runs on nights, one language per call, after the dev
references, stopping before 06:40 UTC and resuming the next night
(TEST_ACCESS A10). Nothing is selected on these numbers; they are needed
for the final paired comparison and the main table either way.

**D21 (22:37 UTC, before any Phase-1 label exists): teacher labels at
stride 256; the GPU labeller's slowdown is open.** Phase-1 leg 1 started
on the desktop at 22:17:53 UTC (`bd05996`) and was stopped twice by the
lead (22:24:23, 22:28 UTC) in its first label unit (en, 20M characters):
the label process held 5,841 to 5,890 MiB of the 6 GB card at ort batch
64 and at 32, the GPU was 1 to 28% busy and targets were written at
about 10k to 18k characters per second, against 131k to 136k in the D15
sweep. A diagnostic (one fresh process per setting, the same engine
`FastSatGPU` on the first 300 documents, 1.04M characters, of the same
cut; `~/.hermes-sat-cascade/cache/scratch/gpu_label_diag.py`, 22:28 to
22:29:41 UTC) ran at full speed: stride 128 ort batch 32, 32 documents
per call: 94,084 chars/s, 3,906 MiB; stride 256 ort batch 32: 143,448
chars/s, 3,906 MiB; stride 128 with all 300 documents in one call:
94,333 chars/s, 2,886 MiB; stride 256 ort batch 64, one call: 139,580
chars/s, 4,866 MiB. So the engine is fast on these documents and the
slowdown comes from something in the full run that the diagnostic does
not reproduce (candidates: GPU memory growth over many calls with
varying shapes until WSL pages GPU memory, or very long documents
later in the cut); it is diagnosed when the desktop is back. Decision:
the teacher labels at stride 256, the configuration of the accuracy
reference (fastsat sat-3l-sm s256), instead of `label_shard.py`'s
default 128 that Q24's driver inherited: the student then learns the
outputs of the exact system it is compared with, at 1.5x the label
throughput. `phase1_label.py --stride` (default 256; a done unit
labelled at another stride is refused), `phase1.sh --label-stride`
(default 256). The desktop was switched off by the owner at about 22:35
UTC for the night (BRIEF Section 3, Availability); nothing runs there.

**D20 (21:34 UTC, before any Thai, Khmer or Burmese training text is
used; the build had written about 2,000 Thai and fewer Khmer documents
under the old rule, which are moved aside, not used): the n-gram rule for
th, km and my.** The desktop corpus build had 67/85 languages done but
its th and km samplers ran for 58 and 27 min with almost no output. Lead
probe on codeserver (`scripts/corpus/probe_charlang_drop.py`,
`probe_charlang_runs.py`; `results/corpus/d20_probe/`; FineWeb-2
documents of at least 200 characters, the pinned v2 index): D12's
character 13-gram rule drops 96.7% of Thai documents (99.5% of their
characters), 96.8% of Khmer (98.7%), 54.3% of Burmese (73.1%), against
7.6% of Chinese (14.2%), 13.8% of Japanese (32.3%) and 0.2% of Hindi
(word rule). Cause: in these scripts combining vowels and tone marks are
code points, so 13 characters are about three words and common phrases
match the benchmark. Rule from now on, th, km, my only: a document is
n-gram-contaminated when it contains a run of at least 26 consecutive
13-character windows that are all benchmark n-grams, i.e. a span of at
least 38 characters every 13-gram of which occurs in the benchmark (about
8 to 9 words, comparable to 13 characters of Chinese). Exact-document and
exact-sentence rules unchanged; they cover benchmark sentences shorter
than 38 characters. Measured under the new rule: Thai 0.7% of documents
(1.2% of characters), Khmer 0.4%, Burmese 0.4% dropped. zh and ja keep
the stricter rule (already sampled; the strict side is the safe side).
Before sampling, a self-check: every th, km and my benchmark sentence of
at least 38 normalized characters, embedded in a longer invented
document, must be flagged (TEST_ACCESS B8). Corpus: build attempt 2 is
stopped (th, km samplers and driver, by PID), the partial th and km
outputs are moved aside; attempt 3 builds the 16 remaining word-unit
languages at `c298810`; attempt 4 builds th, km, my at the commit that
implements this rule. Phase-1 (which needs th) starts after attempt 4.
Addendum 21:47 UTC (implemented, before any th/km/my sampling): the B8
self-check showed that benchmark sentences of 13 to 37 characters
embedded inside a longer fragment lost the protection the any-hit rule
gave them, so for th, km and my every space-delimited span of 10 to 37
normalized characters is also an exact-sentence candidate (these scripts
space phrases and sentences; Khmer and Burmese sentence marks are not in
the punctuation split). Drop rates with both channels (probe, same
documents): Thai 4.3% of documents (10.7% of characters), Khmer 0.75%
(3.2%), Burmese 4.5% (8.7%), in the range of zh (7.6%) and ja (13.8%).
B8 (`results/corpus/d20_probe/selfcheck_b8_b9.json`, all th/km/my
benchmark files, every variant): every sentence of at least 38
characters is flagged when embedded between filler (th 31,291/31,291, km
15,888/15,888, my 28,433/28,433); of the shorter ones (th 13,614, km
7,221, my 11,492), those flagged standalone are flagged embedded too,
except 8 in th and 8 in my (th 12,669 of 12,677, km 4,573 of 4,573, my
9,730 of 9,738; corrected 23:49 UTC after review R4, which found the
earlier wording "every sentence ... is also flagged" contradicted by
these counts; the remaining short sentences are not flagged standalone
either, their cause, e.g. the 10-character eligibility, is not counted). B9: the `sacrene` files (built after the v2
index) have 209,955 of 291,717 normalized sentences in the index against
209,910 for `mosesne`; 2,986 sacrene sentences (1.0%, mostly Indic
scripts where the Perl build split viramas) are unindexed while their
aligned clean or mosesne form is indexed. Web and gold training text is
checked in its clean form, so the index is not rebuilt for sacrene; the
dev mirror's sacrene files were checked against the test files' sacrene
forms by q26b's build (0 matches). Code: `src/microsplit/corpus.py`
(`RUN_RULE_LANGS`, `NGRAM_RUN_MIN`, `max_true_run`, the space-delimited
candidates, `DECONTAM_RULES`), test `test_decontam_run_rule_th_km_my`.

**D19 (21:13 UTC, applying the D19 rule below to q26b's SaT-only
numbers; no student has been evaluated on any test cell): `sacrene`
defines the corrupted benchmark and the training views.** sat-3l at
0.025 on the 28 corrupted test cells of the 10 reproduction languages
(`results/sateval/compare/referee_sat3l_{mosesne,sacrene}.json`, mean
|delta| to the released cells computed by the lead from the cell lists):
all 28 cells mosesne 1.79, sacrene 1.17 points (condition 1 holds); the
20 cells of the 7 languages other than hi, ko, ru mosesne 0.58, sacrene
0.55 (condition 2 holds). Macro over the 10 languages: released 60.40,
mosesne 62.20 (+1.79), sacrene 61.18 (+0.78). Per corpus mean |delta|
(within 0.5): ud 1.01 (4/10), opus100 1.92 (4/10), ersatz 0.45 (6/8).
What still does not reproduce: hi ud -3.79, hi opus100 +9.44 (above the
released cell under every variant tried), ko opus100 +3.22, ru opus100
+2.46. Consequences: (1) the corrupted test and dev cells of every system
(SaT references and students alike) are the `-corrupted-asr-sacrene`
files; mosesne results stay on disk as a recorded variant; (2) the
student's corrupted training views use sacremoses
(`train_byte_student.py --moses-backend sacre`, passed by `phase1.sh`
when `--corrupt-variant sacrene`, lead fix in the q26b commit); (3) G0a's
corrupted half stays FAILED as a reproduction (hi, ko and ru OPUS100
cells); the paper claims reproduction for clean text only, reports the
corrupted residual per cell in the appendix and states it in the
Limitations; both systems are always scored on the same rebuilt files, so
the student-vs-SaT comparison does not depend on it. (4) The SaT dev
references are completed with the sacrene dev cells.

**D19 rule (20:38 UTC, written while q26b's SaT runs are in progress and
before their results are read): which corruption build defines the
corrupted benchmark and the training views.** The `sacrene` build
(sacremoses 0.1.0, no escaping) replaces `mosesne` if, on the 28
corrupted test cells of the 10 reproduction languages with base sat-3l
(threshold 0.025), its mean |delta| to the released cells is below
mosesne's (1.79 points over the same 28 cells) AND its mean |delta| on
the 7 languages other than hi, ko and ru is at most 0.3 points above
mosesne's on those languages. Reason for the second condition: the two
builds should agree where the Perl artefacts (Devanagari conjuncts split
at viramas, Korean words joined; `results/sateval/q26/Q26_CORRUPTED.md`)
do not apply, so a larger gap there would point to another difference.
If adopted: the corrupted test and dev cells, the reported noisy numbers
and the student's corrupted training views all use `sacrene`; `mosesne`
stays a recorded variant. If not adopted: `mosesne` stays and the paper
states the artefacts in its Limitations. The outcome is recorded below
as D19 with the numbers.

**D18 (18:53 UTC, before any student exists): the ablations of BRIEF
section 4, mapped to the byte family.** All on the Phase-1 languages and
dev cells, one seed, the Phase-1 winner's size and schedule, each against
the same-seed winner: (1) targets from the clean view only vs clean plus
corrupted views; (2) training data 25% and 50% of the labelled
characters vs 100%; (3) depth vs width at equal MACs per byte (the 2x
size as more layers or as wider channels); (4) int8 vs fp32 of the final
student (accuracy on dev and speed, no training); (5) the BRIEF's
"embedding initialization" has no counterpart in a byte model with a
256-row embedding table and no tokenizer; it is replaced by soft teacher
targets vs hard teacher labels (thresholded at the -sm teacher's library
threshold 0.25),
which tests the distillation choice the paper makes. Reported with
paired-bootstrap CIs on dev; the test set is not used for ablations.

**D17 (18:30 UTC, before any student exists): the Phase-1 plan and G1 on
dev.** Driver `scripts/desktop/phase1.sh` (Q24, `d2e818d`) on the desktop
after the corpus build, the 20 Phase-1 languages, 20M labelled characters
per language and teacher. Leg 1: sat-3l-sm targets (about 50 min), runs
`results/phase1/runs_leg1_t3l.txt` (byte 4x and 2x MACs of the pilot,
12,000 steps of 16 x 4,096 bytes). Leg 2: sat-12l-sm targets (about 3.1
h) and the 4x run on them (`results/phase1/runs.txt`), the teacher
comparison of D13 (5). Dev evaluation on `data/sateval/devsets` (Q25)
through `run_eval.py --split dev`, clean and the mosesne build (D16).
References on the same dev cells, run on codeserver: fastsat sat-3l-sm
stride 256 fp32 (the clean claim's accuracy reference), the same in int8
per-channel (the speed reference), and sat-12l-sm stride 256 fp32. G1 on
dev, by Fri 11 Dec: a student whose dev clean macro difference to fastsat
sat-3l-sm s256 fp32 has a 95% paired-bootstrap lower bound above -0.5
over the Phase-1 languages, at a size that clears 10x int8 sat-3l-sm at 1
and 4 threads in the quick speed check; the noisy-text difference with
its CI is reported, not gated (D13). If no Phase-1 student passes, Phase 2
first tries the larger teacher's targets, longer training and the 4x size
before any change of claim, and the decision is recorded here.

**D16 (18:20 UTC, from SaT models against SaT's released numbers only;
no student has been evaluated on test data): the corrupted benchmark and
the training views use the `mosesne` build; G0a's corrupted half does not
pass yet.** Referee (D3, `results/sateval/repro/referee_sat3l_{mosesne,moses}.json`,
16:30:33 to 18:13:30 UTC, base sat-3l, threshold 0.025, 10 languages,
`compare_released.py`): per corpus, mean |delta| to the released cells
and cells within 0.5 points, mosesne vs moses: UD 1.28 / 3 of 10 vs
2.21 / 1 of 10; OPUS100 2.66 / 4 of 10 vs 2.82 / 2 of 10; Ersatz 1.34 / 5
of 8 vs 2.36 / 0 of 8. mosesne is closer on every corpus, so by D3's rule
it defines the corrupted benchmark for all three corpora (as SATEVAL.md
section 4 had chosen from sat-1l). But neither build reproduces the
released numbers: mosesne macro 62.20 vs 60.40 (+1.79), 4 of 10
languages within 0.5; the excess sits in hi (+6.46) and ko (+7.24, all
of it OPUS100: +14.6, UD -0.07), then ru (+1.52); the other seven
languages are within +0.09 to +0.58 (8-language mean without hi and ko
+0.53). Both systems of every comparison are scored on the same rebuilt
files, so paired differences stay valid, but G0a's corrupted half
(within 0.3 macro, 90% of languages within 0.5) fails as measured. Next
(Q26): explain hi, ko and ru from the authors' code (the per-language
fallback to character removal when `MosesTokenizer(lang)` fails to
construct, `extract_all_data.py:94-101`, is the first hypothesis), with
SaT models only; if the cause is found and fixed, the corrupted files are
rebuilt and the referee rerun before any student test evaluation.

**D15 (17:50 UTC): teacher labelling runs on the desktop GPU in fp32,
one model per process; the desktop order is bench, corpus, labels,
training.** Evidence: `results/gpu_bench_desktop2/README.md`. The fp32
CUDA engine reproduces the CPU teacher (6 scripts, boundary agreement
1.000); sat-3l-sm fp32 labels 131,000 to 136,000 chars/s (ort batch 32
or 64; fp16 25,000), sat-12l-sm fp32 about 36,000 (batch 32; fp16 6,200).
At 20M characters for each of the 20 Phase-1 languages (400M), sat-3l-sm
targets take about 50 minutes and sat-12l-sm targets about 3.1 hours, so
the Phase-1 teacher comparison (D13 (5)) is affordable with both teachers
on the full Phase-1 cut. The full 85-language corpus build started on the
desktop at 17:49:26 UTC (tmux `corpus`, clone at `c298810`, index pins
verified, `--jobs 4`); labels and training follow it (Q24 builds the
Phase-1 driver meanwhile).

**D14 (16:25 UTC): selection sets are filtered against the benchmark; the
pilot corpus is retired.** Review R2 (`docs/reviews/code/2026-12-08_R2_data_decontam.md`)
M2: UD 2.19 dev was never checked against the benchmark; measured 12
eligible and 140 short overlaps among its 27,654 sentences (German-GSD 8,
Polish-PDB 2, French-GSD 1, Turkish-BOUN 1). From now on every selection
set (UD 2.13 and 2.19 dev, web dev, `data/sateval/devsets`) has every
sentence whose normalized form occurs in any benchmark file of its
language removed (eligible or short; clean, corrupted, code-switching),
with an assertion where it is loaded (Q22). M3: the distill0 pilot corpus
(`data/distill_pilot`) was decontaminated only by a raw substring match
against UD 2.19; it is retired from the main line. G0c's FAIL is
unaffected: leaked test text could only have raised A1's dev scores.

**D13 (16:24 UTC, before any student has been evaluated on test data):
G0c FAIL and G0b's numbers move the main line to byte-level students and
to BRIEF Section 9.1's fallback claim.**

- G0c (`results/distill0_desktop/tables_dev.md`, desktop run of 13:05 to
  15:17 UTC, exit 0): FAIL under D1 on every cut. Noisy dev F1 A0 -> A1:
  bench s256 53.08 -> 54.08 (+1.00), bench s64 53.61 -> 54.07 (+0.46),
  full s256 50.91 -> 53.79 (+2.88), full s64 51.21 -> 54.07 (+2.86); all
  below +5. Clean: 97.14 -> 96.91 (bench s256). A2 is no better. The run
  was the specified one (50,552 blocks, one epoch, 1,579 steps, batch 32,
  lr 3e-5, 7.5M trainable parameters, fp32 on the GPU), and its noisy dev
  curve is flat after step 250 (51.9, peak 52.9, end 52.2): a capacity
  limit, matching the previous phase's pilot (`results/pilot/PILOT.md`,
  "context-or-knowledge framing"). Noisy-text non-inferiority is no longer
  the primary target.
- G0b (`results/speed2/timing/summary.json`, 64 configurations, no
  failures, 15:39:56 UTC): SaT's best matching configuration at point A is
  int8 per-channel sat-3l-sm, which keeps the accuracy (clean 98.66,
  noisy 71.06 against fp32 98.75 / 71.02 on the 10-set cut,
  `results/speed2/int8_accuracy.json`): 7,303 chars/s at 1 thread, 14,946
  at 4 threads; the 10x bar is therefore about 73,000 and 149,000
  chars/s. Subword students (XLM-R tokenizer; families s1, s2) peak at
  19,002 and 38,097 chars/s (s1 4L d256 w128 int8): tokenizer-bound,
  below the bar at any size [not shown: see D25]. The byte-level ByteFC pilot (54k parameters,
  0.23 MB) runs at 412,678 and 977,549 chars/s, 5.6x and 6.5x above the
  bar. G0b passes only through the byte-level family.
- Accuracy evidence for that family: the pilot, trained on gold data only
  without teacher targets, scored clean 97.05 against SaT-3L-sm 98.33 on
  10 UD dev sets, paired difference -1.49 [-1.76, -1.25]; noisy -47.17.
- Decisions: (1) the main student is byte-level (no tokenizer), sized
  within the 10x bar at both thread counts, distilled from SaT teacher
  targets on the web corpus plus gold UD, with corrupted views in
  training; subword students are kept only as an ablation ("why bytes").
  (2) The claim pursued is the BRIEF Section 9.1 fallback: at least 10x
  the end-to-end throughput of int8 sat-3l-sm, clean-text non-inferiority
  against fp32 sat-3l-sm at stride 256 (the stricter accuracy reference),
  and the noisy-text gap measured and reported with paired-bootstrap CIs,
  with the paper explaining why the primary claim failed (G0c, the pilot).
  If a student also passes on noisy text, the primary claim is reported.
  (3) Point B is not pursued (clean target 99.2, noisy 83 to 85). (4) The
  section 7 router (unpunctuated spans to SaT) is optional, decided on dev
  after Phase 1. (5) Phase 1 compares byte-level sizes and teacher
  (sat-3l-sm vs sat-12l-sm targets) on dev only.
- G0b timing note: configuration 20 (`teacher__sat-12l-sm__s256b64__t1`,
  a point-B reference) ran from 12:59 to about 13:30 while codeserver had
  repeated OOM kills of subagent processes and the lead's index rebuild
  (D12); its number is not used for any verdict here, and the paper's
  speed table comes only from P3 (D7).

**D12 (13:16 UTC, before any Thai training text has been sampled or
labelled): Thai is decontaminated at character level; the index is rebuilt
before the full corpus build.** The index's 13-gram and exact-sentence
rules treat only ja, km, my, zh as languages without spaces between words
(`src/microsplit/corpus.py:81` `NO_WHITESPACE`, used at lines 355 and
738). Thai writes no spaces between words, only between phrases and
sentences, so most Thai test sentences are unprotected. Measured by the
lead on the Thai benchmark files with the code's own normalization (13:15):
clean UD test 22.5% of sentences eligible for the exact-sentence hash and
0.7% long enough for one word 13-gram; OPUS100 4.7% and 0.4%; TED-2020
31.6% and 2.1%. Under the character rule: UD 99.9% and 99.9%, OPUS100
93.0% and 88.9%, TED-2020 99.3% and 97.7%. Thai is the only one of the 85
languages affected (Lao and Tibetan are not among them; Javanese and
Sinhala use spaces). Fix: a separate set `CHAR_GRAM_LANGS = NO_WHITESPACE |
{th}` for the two decontamination rules only; `NO_WHITESPACE` keeps its
other use (sentences are joined with a space in Thai, as in SaT's
evaluation, `sateval.py:105`). The index records the set and `load()`
refuses an index built with a different set, so the old index cannot be
used silently with the new rule (Thai character 13-grams would never
match it). The old index directory is kept as
`data/corpus/decontam_v1_th_wordlevel/`. Nothing trained so far used Thai
(G0c: en de fr es ru pl it tr hi ko; Q20b check build: en, ru).
Rebuild: a first attempt at 13:17 was OOM-killed at 10 GB while
codeserver was shared (D11's lesson again, on the other machine: the lead
started a large process without checking free memory); rebuilt alone at
16:21 to 16:27 UTC (357 s): 93,866,731 n-grams, 4,001,562 sentences,
12,513 documents, identical to the index Q21 assembled independently in
`data/corpus/q21_check/decontam_index`; Thai self-check: UD 999 of 999
eligible sentences flagged, OPUS100 1,842 of 1,843 (the miss, checked at
16:34: an 11-character sentence split by two internal periods into
fragments of 4, 1 and 4 characters, so neither fragment nor pair reaches
the 10-character minimum; R2 minor 2, fixed by Q22's fragment triples;
acceptance for the next rebuild: 1,843 of 1,843). Swapped in at 16:27;
the old index is refused by `load()`. Final rebuild after Q22
(normalization version 2: review R2 minors 2, 3, 5): 16:51:54 to
17:01:20 UTC, alone on codeserver (the G0a referee, our own process, was
paused with SIGSTOP for those 9.5 minutes and resumed); peak RSS 10.8 GB
(`/usr/bin/time -v`; Q22's estimate of 2.5 to 3 GB in `FULL_CORPUS.md`
was wrong, so the index can only be built on codeserver, never on the
7.6 GB desktop): 93,945,351 n-grams, 4,001,587 sentences, 12,518
documents; builder self-check 32/32; Thai self-check UD 999 of 999,
OPUS100 1,843 of 1,843 (acceptance met). Pins in
`data/corpus/decontam/PINS.sha256` (n-grams `6ee4de23...29479`); the
normalization-v1 D12 index is kept as `data/corpus/decontam_v1norm_d12/`.

**D11 (13:05 UTC): the desktop is exclusive to its one heavy job; D10's
"light job next to G0c" is withdrawn.** G0c attempt 1 (launched 12:29:19)
was lost at 12:54:32 UTC: the kernel OOM killer killed its teacher (python
PID 11097, 4.8 GB resident, while labelling `it`) because another python
process (PID 11983, 2.45 GB) was resident at the same time, and systemd
then stopped the whole tmux scope ("Failed with result 'oom-kill'"; the
scope's memory peak was 7.1 GB of 7.6 GB). The second process belonged to
a Vibe run working on the desktop under my specs: Q17's spec allowed GPU
smoke tests during G0c's teacher phases, and Q20b's allowed a check build
whose memory guard pauses with SIGSTOP (a paused process keeps its
memory). At 13:04 Q17 was running exactly such a process
(`profile_teacher_gpu.py`, 2.2 GB). Confirmed by Q17's own transcript
(read 13:07): "the kernel OOM-killer killed G0c's teacher process (pid
11097, 5.0 GB RSS) at 12:54:31 UTC - during my first smoke test's model
load"; it then continued with further desktop runs. Q20b's guard log rules Q20b out: its
guard refused to start the sampler while G0c held 5.8 to 7.0 GB, and its
first sampler started at 12:54:36, after the kill (`results/corpus/P1_CORPUS.md`
section 6). The error is the lead's: both specs let
other work share a 7.6 GB machine with a job that peaks at 6.3 GB.
Rule from now on: while a heavy job runs on the desktop, nothing else of
this project runs there (no smoke tests, samplers, profilers or builds);
specs with desktop access are dispatched only when the desktop has no
heavy job, and otherwise say "codeserver only". Lost: 25 minutes of G0c
(es, ru and pl targets were completed and kept; `it` was empty and is
redone). Q17 was stopped at 13:04:17 (it was the only run still on the
desktop; Q20b had finished). G0c attempt 2 started at 13:05:10 UTC with
the same reviewed scripts (hashes re-checked) and a memory log
(`results/distill0/mem_desktop.log` on the desktop, every 30 s).

**D10 (12:09 UTC): Phase-1 corpus on the desktop.** The research plan's
Phase 1 (20 typologically diverse languages, 2 billion characters, sat-12l-sm
targets) runs on the desktop instead of Snellius. Languages: the 10 G0a
languages (en de fr es ru pl it tr hi ko) plus zh ja th ar fa he el vi fi ta,
covering Latin, Cyrillic, Devanagari, Hangul, Han, Kana, Thai, Arabic,
Hebrew, Greek and Tamil scripts, isolating (zh vi th), agglutinative (tr fi
ko ta ja) and fusional languages, and three languages written without
spaces between words (zh ja th). 19 of the 20 have a UD v2.13 training split
for gold sentences (not th). Budget 100M characters per language (FineWeb
`sample-10BT` for en, FineWeb-2 otherwise), decontaminated with the index
(`--on-contaminated drop`), dataset revisions pinned and recorded. The
desktop downloads at about 9.6 MB/s (measured about 12:08, 50 MB range request to
Hugging Face) against 1.8 MB/s over the link, so it downloads the corpus
itself; only the decontamination index (2.1 GB, hashes only, no test text)
is copied from here (done 12:08:45 to 12:26:04 UTC; 2,209,022,671 bytes on
both machines, `merged.sent.npy` and `merged.doc.npy` sha256 identical;
the start time "12:07" in commit `a1eb9eb`'s message is wrong). Under "one heavy job per machine", the build runs as a
light job next to G0c: one process, one thread, `nice -n 19`, languages in
sequence, pausing while available RAM is below 2 GB. (Withdrawn by D11:
the build runs after G0c, alone on the desktop.)

**D9 (12:00 UTC): seeds and the scope of the CI, fixed before any test
evaluation.** The main student is trained with three seeds; each seed is
compared with SaT separately (paired bootstrap, `compare.py`); the
non-inferiority claim holds only if all three seeds pass on both clean and
noisy text. The paper reports all three intervals and their mean. The CI
is conditional on the benchmark (languages and corpora fixed, blocks
resampled within each cell); the paper states this and calls it a paired
bootstrap with a percentile interval (one-sided test at 2.5%), not SaT's
permutation test. Source: review R1
(`docs/reviews/code/2026-12-08_R1_stats_eval_integrity.md`).

**D8 (11:52 UTC): reviewers.** Codex's ChatGPT sign-in expired (11:50,
token refresh refused; owner item 4, not blocking). Independent reviews go
to Vibe with Mistral Large 4 at `--thinking high`, a different model
family from the implementer GLM-5.3, run in an export of the reviewed
commit under `$TMPDIR` so a review cannot touch the live tree. Review
files are copied to `docs/reviews/` with the commit and model recorded.
First: R1, the statistics and evaluation-integrity code (`final_eval`,
`compare`, scorer), at `d6ab210`.

**D7 (11:50 UTC): which timings count.** G0b runs while light subagent
work (reviews, tests at `nice -n 19`) shares codeserver; its idle gate
waits on load before each repetition, but a single-thread neighbour can
still shift a 1-thread timing by a few percent. G0b is a go/no-go gate
with a 15x bar, so this does not change its verdict. The paper's speed
table comes only from the final speed protocol (P3), run with no other
process of this project on codeserver, the desktop idle or unused, and
the activity log committed.

**D6 (11:36 UTC): gold UD source and dev overlap rule.** Gold supervision
uses the UD **v2.13** train splits (`data/sateval/external/ud/v2.13`,
`build_blocks.py --gold-ud`), the same release as the benchmark's UD test
sets: UD re-splits some treebanks between releases, so another release's
train split can contain v2.13 test sentences (`data/ud` holds a different
GUM release: 11,314 vs 8,548 train sentences). Gold text is decontaminated
on top (Q11: en drops 24 + 7 short generic sentences, ko none). The UD-dev
overlap assertion fires on sentences eligible under the index's own rule
(at least 5 words, or 10 characters for zh/ja/km/my); en GUM dev shares 40
fragments such as "Oh." and "No." with the test files, none eligible.
The desktop environment needs `xxhash==4.1.0` as well (added to
`requirements/main.txt` after Q15 started).

## Machine

`codeserver`: Intel Core i7-1195G7 (Tiger Lake, 4 cores, 8 threads,
AVX-512 VNNI), 15 GB RAM, no GPU, about 385 GB free disk, Ubuntu. Repository
clone at `~/sat-cascade`; staging at `~/sat-cascade-staging`.
Copied verbatim from BRIEF Section 3 (owner's addition, 8 December 2026):

> - Quiet hours: codeserver's fans are loud, so the owner may cap its CPU at
>   night (turbo off, lower frequency ceiling) with
>   `~/sat-cascade-staging/quiet.sh`; a scheduled job lifts the cap in the
>   morning, and a reboot lifts it too. `~/sat-cascade-staging/quiet.sh status`
>   shows what is in effect. While the CPU is capped, jobs run slower and
>   accuracy results are unaffected, but **no speed measurement is valid**:
>   do not run timing for the paper then, and discard any taken under the cap.
>   Do not change the power settings yourself.

Enforced in code: `scripts/speed2/run_timing.py` reads the same sysfs
settings (read-only) and refuses to start, or stops and writes nothing for
the configuration in progress, when turbo is off, `max_perf_pct` is below
100 or EPP is `power`; every timing record stores the state in
`cpu_power`. The first quiet period began 2026-12-08 22:49:30 UTC
(`quiet.log`); no earlier cap is logged, so G0b and all earlier timing ran
uncapped.

`desktop` (BRIEF Section 3): i5-12400, 7.6 GB RAM in WSL2, GTX 1660 SUPER
6 GB; clone at `/home/richard/sat-cascade-src`; reached through `dsh`,
`dpush`, `dpull`. Copied verbatim from BRIEF Section 3 (owner's addition,
8 December 2026):

> **Availability.** The desktop stands in the owner's bedroom. The owner
> switches it off at night and whenever it is in the way, without warning, and
> switches it on again later (usually the next morning). It is not available
> while it is off, and nothing can wake it remotely. Consequences:
>
> - Before using it, check that it answers: `dsh <<< true` fails within about
>   10 seconds when it is off.
> - A shutdown kills everything running in WSL. Anything you run there must
>   checkpoint and resume, as on codeserver after a reboot. tmux sessions do
>   not survive either.
> - When it is off, do not wait for it: continue with work on codeserver
>   (CPU jobs, evaluation, writing, reviews), and resume the desktop work once
>   `dsh` reaches it again.

## Gates

| Gate | Item | Pass criterion (research plan Section 5) | Status |
|---|---|---|---|
| G1 | Phase-1 byte student on dev (D17), due Fri 11 Dec | lower bound of the paired 95% CI of student minus fastsat sat-3l-sm s256 fp32 on clean dev above -0.5 points (20 Phase-1 languages, ud/opus100/ersatz, block bootstrap, `compare.py`), at a size whose 1-thread and 4-thread throughput clears 10x int8pc SaT; the sacrene difference and its CI reported, not gated (D13) | **PENDING** (Phase-1 leg 1 waits for the desktop). Reference known since 04:32 UTC 9 Dec (`9d3b7c9`): sat-3l-sm s256 fp32 clean 89.56, sacrene 64.59; int8pc 89.55 / 64.40 (int8pc minus fp32 clean [-0.07, +0.04]); sat-12l-sm 92.32 / 79.30. G1 runs on the desktop with `g1_run.sh` |
| G0c | decisive experiment (sat-1l-sm, corrupted views, clean-view targets) | on UD 2.19 dev (D1): PASS if A1 noisy >= A0 + 10 points with A1 clean >= A0 - 0.3; FAIL if the noisy gain < 5; otherwise continue to P1a | **FAIL** (D13): noisy gain +1.00 (bench s256), +0.46 (bench s64), +2.88 / +2.86 (full); clean -0.23 (bench s256). Attempt 2, 13:05:10 to 15:17:19 UTC on the desktop, exit 0, scripts = `a9efbb2`; attempt 1 lost to an OOM kill (D11). Results `results/distill0_desktop/` |
| G0b | timing of students against optimized SaT | at least one student >= 15x SaT at point A, same optimized pipeline, 1 thread and all cores (4 here, D2) | **PASS only through the byte-level family** (D13): ByteFC pilot 412,678 / 977,549 chars/s (1 / 4 threads) against int8 sat-3l-sm 7,303 / 14,946 (56x / 65x) and fp32 2,866 / 6,737; best subword student 19,002 / 38,097 (2.6x / 2.5x int8 SaT). 11:30 to 15:39:56 UTC, 64 configurations, no failures; `results/speed2/timing/summary.json` |
| G0a | SaT reproduction, 10-language subset | every claimed table within 0.3 macro F1 points, >= 90% of languages within 0.5, clean and corrupted | **Clean half PASS (11:29 UTC, `results/sateval/repro/subset10_main.json`, `compare_released.py`):** sat-1l-sm 90.18 vs 90.19 (-0.01), sat-3l-sm 94.64 vs 94.60 (+0.05), sat-12l-sm 96.16 vs 96.12 (+0.05); 10/10 languages within 0.5 for each; cells within 0.5: 28/28, 25/28, 27/28 (max 0.57, en/ru/tr UD). **Corrupted half FAILS as measured (D16, 18:20 UTC):** base sat-3l with the closest build (mosesne) 62.20 vs 60.40 macro (+1.79), 4 of 10 languages within 0.5; hi +6.46, ko +7.24, ru +1.52, the other seven +0.09 to +0.58. Investigation Q26, Q26b. **Still FAILED with the adopted build (D19, 21:13 UTC):** sacrene 61.18 vs 60.40 (+0.78), 4 of 10 within 0.5 (en +0.50 and de +0.51 just over); residual hi ud -3.79 / opus100 +9.44, ko opus100 +3.22, ru opus100 +2.46. The paper claims clean reproduction only. **Accepted by the owner (D44, 10 Dec, 22:10 CET): met by the clean half, the corrupted half documented as not reproducible.** |

## Blockers

- ~~Delegation provider out of credits~~ **Resolved 07:30 UTC by owner
  decision:** subagents are headless Vibe Code runs (BRIEF Section 1,
  committed `ecceab5`); `delegate_task` is no longer used. Specs in
  `~/sat-cascade-staging/vibe/specs/`, runs in `.../vibe/runs/`.
- **FIXED 07:31 (`450b363`, reviewed: 5 new tests + 22 distill0 tests
  pass; stray `.tmp.npz` deleted). G0c relaunches with `D0_THREADS=4`
  when G0a ends.** Original entry: G0c stopped on a bug in `scripts/distill0/_common.py:savez_atomic`
  (01:47 UTC, teacher phase, language es). It passes
  `corr_train_map.npz.tmp` to `np.savez_compressed`, which appends `.npz`
  and writes `corr_train_map.npz.tmp.npz`; the following rename of
  `...npz.tmp` then fails (FileNotFoundError). `blocks.py` uses the same
  function, so every later phase would fail too. The laptop's en/de/fr maps
  must have been written by an earlier version of this helper. Fix (first
  delegation once the provider is back): save through an open file handle
  or a temp name ending in `.npz`, add a regression test, delete the stray
  `data/distill_pilot/targets/es/corr_train_map.npz.tmp.npz`, then relaunch
  G0c with `D0_THREADS=4` (es is recomputed: no `done_clean.json` yet). Not
  patched by the orchestrator (no code; no filesystem workaround).

## Running jobs

| Job | Started | PID / handle | Command | Log |
|---|---|---|---|---|
| G0b gate timing (codeserver, heavy): FINISHED 15:39:56 UTC | 2026-12-08 11:30 UTC (queued 11:18; started when G0a finished) | `run_timing.py` PID 106303 (its own PID file `results/speed2/timing/PID`), chain Hermes proc_17c8a0f56589 | `nice -n 10 .venv/bin/python scripts/speed2/run_timing.py --preset headline --threads 1 4 --reps 5` (64 configs, resumable per config, idle gate) | `results/speed2/timing_g0b.log`, per-config JSON in `results/speed2/timing/` |
| SaT references on TEST (codeserver, heavy, nights only; D22, TEST_ACCESS A10): fastsat sat-3l-sm s256 fp32, then int8pc, then sat-12l-sm s256 fp32; 81 languages, ud/opus100/ersatz, clean + corrupted (= sacrene); one language per `run_eval.py --split test` call; no new language after 06:40 UTC; resumes on later nights (done cells are skipped) RUNNING since 04:29:09 UTC 9 Dec (first system fastsat sat-3l-sm s256 fp32, from af; wrapper logs commit 939d902) | queued 23:40 UTC behind the dev references | Hermes proc_fbff8c57d272 (`test_refs_night.sh`, PIDs 307408/307504) | `run_eval.py --system <sys> --langs <l> --variants clean corrupted --split test --threads 4`, OMP 4, `nice -n 10`, offline | `results/final/test_refs.log`, `results/final/test/`, `results/final/TEST_LOG.jsonl` |
| SaT-frontier timing (codeserver, heavy; Q30 harness, B11): NOT overnight - the owner's quiet hours cap the CPU from 22:49:30 to 07:00 UTC, so `night_timing.sh` (queued 22:44) was stopped at 22:53 before it timed anything (no configuration written). Now waits for 07:00 UTC, an uncapped CPU and the end of the SaT dev references, then `run_timing.py --preset final-batchsweep --reps 3` (48 configs, estimate about 7 h at 5 reps) and `--preset final-reduced` (71 configs, about 8.6 h); both resume per configuration RUNNING since 07:02:20 UTC 9 Dec (commit 077ef4e, power 0/100/balance_performance, PL1 15/200 W, load 0.41): final-batchsweep 48 configs, then final-reduced. If the owner's cap returns at 22:49 the harness stops before the next repetition and writes nothing for that configuration; the remainder and the `final-subword` preset (D25) are requeued for Thu 10 after 07:00 UTC. No other CPU job on codeserver while it runs. | requeued 01:31 UTC (9 Dec) for 07:00 UTC | Hermes proc_1a224757148f (`morning_timing2.sh`, PID 335752), waits for 07:00 UTC, an uncapped CPU (turbo, max_perf_pct, EPP and since 01:31 the package power limit PL1: the owner's cap set PL1 to 4 W at 22:58 UTC) and PIDs 261880 (dev refs) and 307408 (test refs) | `nice -n 10 .venv/bin/python scripts/speed2/run_timing.py ...`, `HF_HUB_OFFLINE=1` | `results/speed2/timing_final.log`, `results/speed2/timing_final/` |
| Phase-1 leg 1 (DESKTOP, exclusive per D11; D17, D19, D20): RUNNING, attempt 3 since 09:28:09 UTC 9 Dec (desktop on 09:25:49, owner: available for the day). Before it: clone fast-forwarded bd05996 -> a541455 (0 local diff lines), `gpu_leak_check.py` PASS (100 calls, GPU memory growth 9 MiB from call 10 to 100, 144,748 chars/s; the D21 fix holds), partial label store of attempts 1-2 moved aside (`cuts/en/...targets.partial-attempt1-2-*`). Attempts 1 and 2 (8 Dec 22:17:53 to about 22:28) were stopped by the lead (GPU labeller far below the D15 rate, D21). Plan: sat-3l-sm GPU labels for the 20 Phase-1 languages x 20M chars (about 50 min at the leak-check rate), then byte-4x-t3l and byte-2x-t3l (12,000 steps each), export, dev evaluation on clean + sacrene; G1 by Fri 11 | 2026-12-09 09:28:09 UTC, commit `a541455` | tmux `phase1`, PID in `results/phase1/leg1.pid`; codeserver watcher proc_b7fa8225786e (the first, proc_d7d2756513bd, matched attempt 2's old EXIT line and ended at once) | `results/phase1/launch_leg1.sh` = `phase1.sh results/phase1 --commit a541455... --teachers sat-3l-sm --ort-batch sat-3l-sm=32 --label-chars 20000000 --runs-file results/phase1/runs_leg1_t3l.txt --threads 6 --corrupt-variant sacrene` | desktop `results/phase1/{driver.log,logs/,leg1_launcher.log,leg1_mem.log}`; codeserver `~/.hermes-sat-cascade/cache/scratch/morning_desktop.out` |
| Full 85-language corpus build (DESKTOP, exclusive per D11): FINISHED 85/85 at 21:59:45 UTC (attempt 2 stopped 21:34:25 for D20; attempt 3, 16 word-unit languages, 21:35:12 to 21:51:40 exit 0 at `c298810`; attempt 4, th km my under D20, 21:53:47 to 21:59:45 exit 0 at `0518941`: th 100.0M chars 33,671 docs, 1,182 contaminated of 40,005 seen; km 50.0M, 248; my 50.0M, 1,159) | attempt 2 since 2026-12-08 17:53:57 UTC (attempt 1 17:49:26 to 17:53:04: stopped by the lead, see below) | tmux session `corpus` on the desktop; launcher PID file `data/corpus/full/launcher_driver.pid` in the clone | `bash /home/richard/p1_driver/build_p1_corpus.sh --root <clone> --plan full --jobs 2 --out <clone>/data/corpus/full --p1-view <clone>/data/corpus/p1_view` (clone at `c298810`, staged driver sha256 checked against it, index pins checked). Attempt 1 ran `--jobs 4`: each sampler reached 2.0 to 2.5 GB RSS within 3 minutes (Q22 had estimated 1.1 GB from invented documents), the desktop had 77 MiB free and 1.6 GB of swap in use when the lead sent TERM to the driver and the 8 sampler processes (17:53:04; all exited, launcher EXIT 143). Attempt 2 resumed the partial languages; its samplers level off at 3.0 to 3.2 GB (5.2 GB used). Measured: ar 200M chars done 17:58 (47,915 docs kept of 52,580 seen; dup 12,966, short 4,631, contaminated 9); expected about 3.5 h in total | desktop `data/corpus/full/{launch.log,build.log,MANIFEST.json,mem_desktop.log}` |
| GPU bench (DESKTOP, exclusive per D11): FINISHED; run 1 17:19:51 to 17:25:33 (fp32 failed on `import onnx`), run 2 17:27:27 to 17:36:08 UTC exit 0, sweep 17:48:21 to 17:49:13 | 2026-12-08 17:19:51 UTC | tmux session `bench` on the desktop | `bash scripts/desktop/bench_gpu.sh results/gpu_bench_desktop --inputs results/gpu` in the clone at `db92cd0` (fast-forwarded from a git bundle 17:19; its earlier local changes saved under `/home/richard/desktop_localmods/`) | desktop `results/gpu_bench_desktop/bench_gpu.{log,json}`, `/tmp/bench_launch.log` |
| SaT dev references (codeserver, heavy; D17, D19): FINISHED 04:28:55 UTC 9 Dec, wrapper exit 0: sat-3l-sm s256 fp32 clean + mosesne + sacrene (126 cells), int8pc clean + sacrene (84), sat-12l-sm s256 fp32 clean + sacrene (84); cells and the rebuilt `dev_refs.log` committed `62be290`; dev comparisons `9d3b7c9` (results/final/dev_compare/) | 2026-12-08 19:41 UTC | run_eval PID 235098 (its wrapper script stopped by the lead at 19:41: launched with a stale argument list) | `run_eval.py --system fastsat:sat-3l-sm:s256:fp32 --langs <20 Phase-1> --datasets ud opus100 ersatz --variants clean mosesne --split dev --threads 4`, `OMP_NUM_THREADS=4 nice -n 10` | `results/final/dev_refs.log`, cells under `results/final/dev/`. Log incident (22:43 UTC): a `git stash` replaced the tracked log while run_eval PID 272978 kept writing to the old, now deleted inode; since 00:50 UTC 9 Dec `tail -f --pid=272978` holds that inode and copies it to `~/.hermes-sat-cascade/cache/scratch/dev_refs_inode_tail.log` (the visible 255 lines are a byte prefix of it); when the wrapper ends, the log is rebuilt as that copy plus the lines the wrapper appended to the visible file afterwards |
| G0a corrupted-half referee (codeserver, heavy; D3): FINISHED 18:13:30 UTC | 2026-12-08 16:30:33 UTC | Hermes proc_bc82150c884e; `run_repro.py` writes its own PID file (`results/sateval/repro/referee_sat3l_<variant>.pid`) | `run_repro.py --models sat-3l --langs <10> --datasets ud/opus100/ersatz-corrupted-asr --corrupt-suffix mosesne`, then `moses`; 4 threads, `nice -n 10`, offline | `results/sateval/repro/referee_sat3l.log`, `referee_sat3l_{mosesne,moses}.json` |
| G0c decisive experiment (DESKTOP, heavy, exclusive per D11): FINISHED 15:17:19 UTC | 2026-12-08 13:05:10 UTC (attempt 2; attempt 1 12:29:19 to 12:54:32, OOM kill) | desktop driver PID 12669 (its own `results/distill0/driver.pid` in `/home/richard/sat-cascade-src`), tmux session `g0c` | `/tmp/launch_g0c2.sh` on the desktop: `D0_THREADS=12 D0_DEVICE=cuda bash scripts/distill0/run_full.sh`, appending to the driver log, memory logged every 30 s (scripts identical to `a9efbb2`; resumable per phase) | desktop `results/distill0/driver_desktop.log` (attempt 1 kept as `.attempt1-oom`), `results/distill0/mem_desktop.log`; pull back per `scripts/desktop/G0C_LAUNCH.md` into a new `results/distill0_desktop/` |
| G0a reproduction (heavy, 4 threads): FINISHED about 11:29 UTC, 185 cells | 2026-12-08 01:52 UTC, relaunched 04:55, stopped gracefully 08:15 after es/ud, resumed 08:16 without TED-2020 (D4) | PID 84823 (`results/sateval/repro/subset10_main.pid`, written by `run_repro.py` itself: never write it from the launcher), Hermes proc_70f5c9262a74 | 08:16 command: same as below with `HF_HUB_OFFLINE=1` and `--datasets ud opus100 ersatz ud-corrupted-asr opus100-corrupted-asr ersatz-corrupted-asr`. Earlier: (relaunch without HF_HUB_OFFLINE) `HF_HOME=~/.cache/huggingface OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python scripts/sateval/run_repro.py --models sat-1l-sm sat-3l-sm sat-12l-sm --langs en de fr es ru pl it tr hi ko --corrupt-suffix mosesne --threads 4 --results results/sateval/repro/subset10_main.json` (resumable per cell) | `results/sateval/repro/subset10_main.log` |

## Vibe spend

Estimated cost per run (`cost_usd` from `runs/<id>/export.json`, Mistral
list prices for GLM-5.3). Stop rule: no new runs once the calendar-month
total reaches USD 200; then ask the owner.

| Run | Started (UTC) | Task | Outcome | cost_usd |
|---|---|---|---|---:|
| smoke-1, smoke-2 | 2026-12-08 07:26 | owner's smoke tests | finished | (owner) |
| q1-savez | 2026-12-08 07:28 | Q1 fix `savez_atomic` (unblocks G0c) | finished, accepted (`450b363`) | 0.23 |
| q2-compare-released | 2026-12-08 07:28 | Q2 `compare_released.py` stems + corrupted cells (G0a) | finished, accepted (`ded9306`) | 0.75 |
| q3-assets | 2026-12-08 07:34 | Q3 `refs/main` after pinned downloads; LINDAT URLs; Polish UDPipe model | finished, accepted (`4d382cf`; refs equal pins, Polish model sha256 matches manifest, checked by me) | 0.99 |
| q10-ted-check | 2026-12-08 07:43 | Q10 TED-2020 corrupted column as G0a referee for -sm models; ko +0.067 | finished, accepted (`3ee65ae`): corroborating only; see D3 | 1.22 |
| q4-bib | 2026-12-08 07:28 | Q4 enable the bibliography | finished, accepted (`eca59ab`) | 0.13 |
| q5-views-text | 2026-12-08 07:32 | Q5 views part (a): view text via the benchmark's Moses functions | finished, accepted (`9b938f2`; 94 tests re-run; ko spot check 200/200 by me; pyarrow stub to be removed in Q6) | 1.00 |
| q6-views-map | 2026-12-08 07:46 | Q6+Q8 alignment for every view kind; lazy pyarrow import; student-data glue, provenance, no silent fallback; toy block build (max-price 8) | finished, accepted (`b2af17d`; 287 tests re-run) | 3.45 |
| q7-final-eval | 2026-12-08 07:32 | Q7 final-eval review fixes 1 to 7 | finished, accepted (`dc8ffd0`; 27 tests; 81-language set and int8 paths checked by me) | 0.96 |
| q9-paper-numbers | 2026-12-08 07:38 | Q9 `make_numbers.py` / `check_numbers.py`, allowlist policy, hardware record | finished, accepted (`9ee77ae`; checker exit 0 and 25 tests re-run; section diffs are number-to-macro only) | 1.78 |
| q12-package | 2026-12-08 07:52 | Q12 inference package: `pyproject.toml`, `Segmenter` API, CLI, model directory, fresh-clone install (max-price 8) | finished, accepted (`cf34c81`; config parses, inference-only deps, 10 fast tests re-run; parity test 12/12 in the run) | 1.90 |
| q15-desktop-g0c | 2026-12-08 11:17 | Q15 desktop env + data staging + `--device` for distill0 training + smoke + launch file (max-price 10) | finished, accepted (`a9efbb2`; 34 tests re-run; all `torch.load` use `map_location="cpu"`) | 3.16 |
| q11-gold-decontam-uddev | 2026-12-08 11:17 | Q11 gold UD decontamination, UD dev in selection, batched views (max-price 8) | finished, accepted (`0d813ef`; 275 tests re-run; xxhash added to `.venv` and `requirements/main.txt` by the lead, `9d0dd9e`) | 3.56 |
| q13-g0c-dev | 2026-12-08 07:54 | Q13 G0c evaluation on UD dev splits (decision D1); verdict in `analyze.py` | finished, accepted (`27ef994`; 34 tests re-run; only eval phases of `run_full.sh` changed) | 1.01 |
| q14-tool-baselines | 2026-12-08 08:19 | Q14 `tool:<adapter>:<variant>` systems in `final_eval` (14 adapters, own envs, coverage, contamination flags); dev and synthetic checks only (max-price 8) | finished, accepted (`9be331e`; 47 tests re-run) | 6.34 |
| q16-tables-figures | 2026-12-08 11:39 | Q16 `make_tables.py`, `make_figures.py` (Pareto), checker regenerates tables/figures; synthetic inputs only (max-price 8) | finished, accepted (`ed8e34f`; 48 tests and checker re-run; lead fixed an inverted Pareto front and its test; layout follow-ups in Q19) | 6.06 |
| r1-stats-review | 2026-12-08 11:52 | R1 review of statistics and evaluation integrity, Mistral Large 4 high, export of `d6ab210` (max-price 5) | finished: 4 major issues, all confirmed by the lead; filed `docs/reviews/code/2026-12-08_R1_stats_eval_integrity.md`; fixes in Q18 | 0.26 |
| q18-eval-integrity | 2026-12-08 12:01 | Q18 fixes for review R1: one real test log, start/done lines, provenance checks in skip and `compare.py`, honest language count, both variants for a claim (max-price 6) | finished, accepted (`e37e886`; 101 tests re-run; lead fix: reruns keep the earlier cell JSON) | 1.65 |
| q20-p1-corpus | 2026-12-08 12:10 | Q20 Phase-1 corpus on the desktop (D10): driver with memory guard, tmux, manifest; verify en and one non-Latin language, then hand over (max-price 6) | stopped by the lead 12:29:56 (SIGTERM to its vibe PID 122221) before it sampled anything, because G0c took the desktop at 12:29; its driver script is continued by Q20b | 1.31 |
| q20b-p1-corpus-check | 2026-12-08 12:30 | Q20b finish the corpus driver; small check build (en, ru, 3M chars) next to G0c; full-build command for after G0c (max-price 5) | finished, accepted (driver, test and `P1_CORPUS.md` committed with the lead's note; 14 tests re-run; check build en 3.00M chars / 911 docs, ru 3.00M / 649 docs, zero newlines, decontamination drops logged; full build about 4 h alone on the desktop) | 2.11 |
| q17-gpu-train-label | 2026-12-08 12:31 | Q17 GPU paths for student training and teacher labelling (profile the 1.4%-of-peak ONNX CUDA teacher), parity on codeserver, `bench_gpu.sh` for after G0c (max-price 8) | stopped by the lead 13:04:17 (SIGTERM to vibe PID 129160; its desktop profiler PIDs 12552/12553 killed) to keep the desktop exclusive for G0c (D11); uncommitted work kept for a follow-up run | 4.73 |
| q19-tables-followup | 2026-12-08 12:16 | Q19 tables read `n_compared_langs` and `claim` from the new compare output (real `compare.py` output in a test); figure at `\columnwidth`, no overlapping text (max-price 4) | finished, accepted (`15a8c84`; 86 tests and checker re-run; figure rendered and inspected; Pareto fix of `ed8e34f` intact) | 2.70 |
| q17b-gpu-finish | 2026-12-08 13:08 | Q17b finish Q17's GPU training and labelling paths, CODESERVER ONLY (no desktop access, D11); fp32 conversion of the fp16 SaT ONNX (Q17's finding: all 55 initializers FLOAT16, teacher at 96% of the 1660's fp16 ceiling); `bench_gpu.sh` for the lead after G0c (max-price 6) | stopped at its price limit (190 steps), work uncommitted, review pending; at 13:26 the lead capped its processes' address space at 4 GiB (`prlimit`) after repeated OOM kills of 2 to 10 GB python processes on codeserver from 12:51 on (likely Q17's and Q17b's CPU reference runs); finished by Q17c and committed in `67e3850` | 6.03 |
| q21-full-corpus-driver | 2026-12-08 13:10 | Q21 one corpus build for all 85 languages: `--plan full` (tier budgets), `--jobs N` with a start-only memory guard, Phase-1 prefix view, 3-language check build on codeserver; no desktop access (max-price 5) | stopped at its price limit (124 steps); finished by Q22 and committed in `31fbb3c` | 5.04 |
| r2-data-decontam-review | 2026-12-08 13:14 | R2 review of the training-data pipeline and decontamination, Mistral Large 4 high, export of `af9d52c` (max-price 5) | finished: 3 major issues (Thai, UD 2.19 dev overlap, pilot corpus), all confirmed; filed `docs/reviews/code/2026-12-08_R2_data_decontam.md` with the lead's response; D12, D14 | 0.69 |
| q22-r2-fixes-driver | 2026-12-08 16:28 | Q22 R2 minor fixes in the decontamination code (candidate triples, newline policy at build, U+02BC, pins, unmapped UD dirs, normalization version in the index), D14 selection-set filter (`devsets.py`), finish Q21's parallel driver; codeserver only, 4 GiB per process (max-price 7) | finished; accepted `31fbb3c` (35 + 51 tests re-run); its index-memory estimate was wrong (2.5 to 3 GB stated, 10.8 GB measured), corrected in `8a7dedf` | 3.21 |
| q17c-gpu-teacher-finish | 2026-12-08 16:28 | Q17c finish the GPU teacher path left by Q17/Q17b (fp16-to-fp32 converter, `label_shard.py` GPU engine, `bench_gpu.sh`); subword-student CUDA training kept only if tested (D13); codeserver only, 4 GiB per process (max-price 6) | finished; accepted `67e3850` (converter bug fixed: streamed tensors kept the fp16 type; parity 63/63 and 1,993/1,993 boundaries on CPU) | 2.53 |
| q23-byte-student-trainer | 2026-12-08 16:29 | Q23 byte-level student trainer (D13): ByteFC family with teacher soft targets, gold UD, corrupted views; speed check against the 10x bar before training; D14 dev filter; codeserver only (max-price 8) | finished; accepted `db92cd0` (348 tests with Q17c's, 3 CUDA skips) | 5.57 |
| q25-devsets | 2026-12-08 17:23 | Q25 the development mirror of the benchmark (`data/sateval/devsets`): UD v2.13 dev, OPUS100 validation, Ersatz dev; every corrupted variant; D14 filter aligned across variants; codeserver only, public dataset downloads allowed (max-price 6) | finished; accepted `7f1498b` | 2.66 |
| q24-phase1-driver | 2026-12-08 17:36 | Q24 Phase-1 driver (GPU labels per teacher, byte-student training, export, dev evaluation, staging), `bytestudent:<dir>` system in `final_eval`, candidates for scripts without spaces with dev candidate recall; codeserver only (max-price 9) | finished; accepted `d2e818d` | 7.18 |
| q26-g0a-corrupted | 2026-12-08 18:26 | Q26 investigation: why SaT's corrupted benchmark does not reproduce for hi, ko, ru (D16); SaT base models only, at most 40 cells, 4 threads (max-price 6) | price limit before its report; partial results + lead's summary `5475c81` | 6.02 |
| q27-test-suite-green | 2026-12-08 18:27 | Q27 the full test suite passes in one run (order-dependent failures in test_lexical and test_masked), `scripts/run_all_tests.sh`, `docs/TESTING.md` (max-price 5) | time limit after two full passes; accepted `743fc2c` | 3.40 |
| r3-byte-student-review | 2026-12-08 18:33 | R3 review of the byte student, its trainer and the Phase-1 driver before the first GPU runs (alignment, targets, views, train/inference parity, dev selection, resume), Mistral Large 4 high, export of `8f4686e` (max-price 3) | finished; filed, 1 major fixed `c81dfd2` | 0.80 |
| q28-release-checks | 2026-12-08 19:04 | Q28 release checks: history-wide secret scan with masking and allow-list, paper anonymity (sources, PDF text and metadata), privacy by an unauthenticated request, `check_all.sh`, `docs/RELEASE.md` (max-price 4) | finished; accepted with the lead's decisions `0a163f7` (`check_all.sh` PASS) | 2.18 |
| q26b-sacrene | 2026-12-08 19:40 | Q26b the `sacrene` corruption build (sacremoses, no escaping) for all languages in both trees, a Moses-backend switch for the training views, variant plumbing, sat-3l on the 10 reproduction languages' sacrene cells (TEST_ACCESS A9) (max-price 6) | finished; accepted `1027c7c` (D19: sacrene adopted) | 6.01 |
| q30-speed-final-harness | 2026-12-08 20:51 | Q30 the final speed harness: `--bytestudent` systems in `run_timing.py` with offset parity to `final_eval`, int8 export of byte students (D18 ablation 4), CJK speed slices, a `final` preset over the SaT frontier (1l/3l/12l-sm, 3l; strides; fp32/int8pc; batch sweep; threads 1/4/8) with a duration estimate, `summarize_final.py`; no timing taken on the busy machine (max-price 6) | finished; accepted with a lead fix `9c69c32` | 4.09 |
| q33-secondary-eval | 2026-12-09 02:20 | Q33 secondary evaluations for any final system: short-sequence pairs, sr/sl tweets, SEPP-NLG with the official scorer (`run_secondary.py`, new files only; final_eval.py untouched while the test references run; synthetic tests and dev smokes only) (max-price 6) | deadline 03:50 (no final report; it was waiting on its SEPP dev smoke: SEPP dev is 44-52 MB of text per language, the spec's smoke was mis-sized by the lead). Accepted after the lead's verification: core functions read against `run_repro.py --mode pairs` (same `generate_k_mers` k=2 / 0.5, same per-pair `evaluate_sentences`, exclude 0) and `run_sat_en_ted.py`; label-position-to-segment conversion matches `fe.evaluate_cell`; rerun keeps the old cell as `*.superseded-<UTC>`; dev pairs smoke (pysbd en/ud: u 0.9604, u_acc 0.8947, 266 pairs); test dry run lists task-prefixed cells and the real log; pytest test_secondary_eval + test_final_eval + test_final_eval_tools 65 passed in one process. Its scratch files written to /tmp were moved into the Hermes scratch dir | 3.52 |
| q35-phase2-all-languages | 2026-12-09 09:48 | Q35 D26 plumbing: `benchmark_langs.py` (81 benchmark, 81 training on this tree, 48 with a UD v2.13 dev split), `phase1.sh --langs all` / `--label-chars-file`, train phase passes `--dev-langs` (UD-dev languages), pairs evaluation-only, `phase1_label.py` per-language caps, `phase1_required_data.py` web-only languages | ACCEPTED by the lead 10:20: finished 10:00 in 74 steps; 16 tests passed (test_phase2_langs + test_phase1, 149.66 s); diff reviewed (phase1.sh languages block, label phase on the training languages, --dev-langs). Flag: `run_eval.py` accepts only the 85 SaT codes, so pair cells (es-en, tr-de) would be refused; this devsets tree has none | 1.40 |
| q34-byte-segmenter | 2026-12-09 05:17 | Q34 the byte student in the release package: torch-free `ByteSegmenter` (numpy + ONNX Runtime) with parity to `OnnxByteStudent` (the evaluated path), `package_model.py --byte-student-dir` (fp32/int8), README subsection; the `segmenter.py` dispatch delivered as a patch the lead applies atomically, because the running test references and timing import the package (max-price 4) | finished 06:18 (95 steps). Accepted after review: `ByteSegmenter` (numpy + ONNX Runtime, imports datax/triggers/fastinfer/segmenter only) matches `OnnxByteStudent` bitwise (max abs difference 0.0, identical boundary sets) on 15 edge and multi-byte texts for both variants, thresholds 0.5 and median, threads 1 and 2; `package_model.py --byte-student-dir` (fp32/int8, model card with TODO(lead) placeholders). Lead applied the dispatch patch to `segmenter.py` atomically at 06:44 (plus a clear error when the S1 constructor is given a byte package) and rewrote the dispatch tests to run on the repository package. Lead's runs: test_byte_segmenter + test_segmenter + test_release_checks 43 passed in 33 min (8 GB address limit: test_segmenter's S1 parity test needs more than 4 GB, pre-existing) before the patch; the rewritten dispatch tests 2 passed after it; test_segmenter on the patched file runs with the next full-suite pass | 2.92 |
| q32-repro-table | 2026-12-09 02:14 | Q32 generated appendix table of the corrupted-benchmark reproduction (sat-3l, 28 cells: released, Perl Moses, sacremoses) via `make_tables.py` (max-price 3) | finished 02:52; accepted with a lead fix to the caption (it said 'rebuilds of the segmentation pipeline'; now: rebuilds of the corrupted sets, Perl tokenizer splits Devanagari conjuncts and joins Korean words) and the matching test assertion; make_tables 0, --check 0, check_numbers 0 (8 generated files), latexmk 0, 0 undefined, test_paper_tables + test_paper_numbers 58 passed (57 + the fixed repro test) | 2.08 |
| q31-decontam-hardening | 2026-12-08 23:51 | Q31 after R4: `sample_documents` refuses a resume under other decontamination rules/hash backend/policy and writes `state.json` atomically; `measure_contamination.py` uses `DecontamIndex.measure` and records the rules; new `recall_audit.py` (synthetic tests only; the lead runs it, TEST_ACCESS B12) (max-price 5) | finished, 40 steps; accepted with a lead fix (the refusal also reads the closed shards' sidecars, because a killed run leaves no state file; the run's check only fired after an invocation that had ended); committed with this row | 1.20 |
| r4-d20-decontam-review | 2026-12-08 23:12 | R4 independent review of D20 (run rule and space-delimited candidates for th/km/my, self-check, provenance) and the two small lead fixes of tonight (FastSatGPU persistent ORT thread, run_timing CPU-cap guard), Mistral Large 4 high, export of `bc01db8` (max-price 3) | finished; filed `docs/reviews/code/2026-12-08_R4_d20_decontam.md`: 3 major (2 confirmed -> Q31; 1 partly rejected with evidence, residuals documented) | 0.33 |
| q29-memmap-corpus | 2026-12-08 21:20 | Q29 the byte trainer's corpus on disk (memmapped flat arrays, `lmask` derived from `enc`, cache manifest incl. the Moses backend, atomic writes), bitwise-equal batches to the in-memory corpus, RSS and steps/s measurements; for Phase 2 (81 languages x 20M chars about 8.7 GB of arrays in RAM, desktop 7.6 GB) (max-price 7) | finished; accepted `cf06d83` | 1.94 |
| q36-ablation-flags | 2026-12-09 23:04 | Q36 trainer flags `--target-mode`, `--data-fraction` (D40) | finished, accepted (`9caa0d9`; 85 tests re-run by the lead) | 1.44 |
| p1-paper-review | 2026-12-09 23:07 | P1 paper review round 1 (Mistral Large 4, thinking high) on `8354858` | finished, filed (`bbabd67`, `docs/reviews/paper/2026-12-09_P1_round1.md`) | 0.39 |
| q37-tables-real | 2026-12-09 23:09 | Q37 tables and figure from real result files (preview/final configs) | price limit (155 steps): generator, configs and preview tables done (checked by the lead), 5 new tests failing; continued as q37b; accepted with it (`2c4ce23`) | 6.04 |
| q36b-view-filter | 2026-12-09 23:52 | Q36b trainer flags `--view-filter`, `--train-seed` (D40, D41) | finished, accepted (`64e58d5`; 93 tests re-run by the lead) | 0.98 |
| q38-reproduce | 2026-12-09 23:52 | Q38 one-command reproduction from a released model (`reproduce.sh`), dev-tested | finished, accepted (`ea69a62`; dev smoke 8/8 identical, 29 + 47 tests re-run by the lead) | 3.25 |
| q37b-tables-finish | 2026-12-10 00:15 | Q37b finish q37: 5 failing tests, SYNTHETIC check (P1 M7), secondary and D41 ablation rows | finished, accepted with q37 (`2c4ce23`; 57 tests re-run by the lead; open: main table 114 pt too wide) | 3.95 |
| q39-final-macros | 2026-12-10 01:45 | Q39 paper macros from the final test evaluation (`final_test_macros`) | finished, accepted (`8b66296`; 74 paper tests re-run by the lead) | 0.85 |
| q40-pytorch-weights | 2026-12-10 02:12 | Q40 PyTorch weights in the released byte package (`--byte-checkpoint`, weights-only file, parity check, model card) | finished, accepted (`09202dc`; real checkpoint parity 3.4e-7, 6 tests re-run by the lead) | 1.77 |
| p2-paper-review | 2026-12-10 13:18 | P2 paper review round 2 (GLM-5.3, thinking high) on `5854d13` | finished, filed (`docs/reviews/paper/2026-12-10_P2_round2.md`; M1-M3 confirmed and fixed in `44170a1`, `300c85e`) | 1.56 |
| p3-paper-review-glm | 2026-12-10 16:38 | P3 paper review round 3, reviewer A (GLM-5.3, thinking high) on `970f07d` | finished, filed (`docs/reviews/paper/2026-12-10_P3_round3_glm.md`; M1-M5 confirmed and fixed in `eda251b`, `9bd6ac5`) | 0.92 |
| p3-paper-review-mistral | 2026-12-10 16:38 | P3 paper review round 3, reviewer B (Mistral Large 4) on `970f07d` | finished, filed (`docs/reviews/paper/2026-12-10_P3_round3_mistral.md`; M1-M2 the same as A's M3/M5, fixed in `eda251b`) | 0.35 |
| p4-paper-review-glm | 2026-12-10 20:25 | P4 paper review round 4 (confirmation), reviewer A (GLM-5.3, thinking high) on `89b2052` | finished, filed (`docs/reviews/paper/2026-12-10_P4_round4_glm.md`; no new majors, all round-3 majors resolved; minors fixed in `dfc7dc9`) | 0.64 |
| p4-paper-review-mistral | 2026-12-10 20:25 | P4 paper review round 4 (confirmation), reviewer B (Mistral Large 4) on `89b2052` | finished, filed (`docs/reviews/paper/2026-12-10_P4_round4_mistral.md`; no new majors; minors fixed in `dfc7dc9`) | 0.50 |
| **December total** | | | | **136.75** |

Not listed: Vibe smoke probes `smoke-1` to `smoke-3` (07:25 to 07:40 UTC),
USD 0.006 together. Cross-check 17:21 UTC: the sum of `cost_usd` over all
30 `export.json` files is 68.39 (the table rounds per row; summed by
command).

## Log

### 2026-12-08 07:28 UTC: delegation via Vibe; Wave 1 dispatched

- Owner decision (relayed): subagents are headless Vibe Code runs billed to
  the owner's Vibe allowance. Updated BRIEF copied into the repository
  (`ecceab5`); owner item 0 marked resolved (`81710d7`).
- Checked before dispatch (read-only): `vibe 3.2.1` at `~/.local/bin/vibe`;
  `~/.vibe/config.toml` alias `glm-5-3-max` with thinking `max` and the
  BRIEF's list prices; owner smoke run `smoke-2` finished (outcome
  finished, cost USD 0.004).
- Wave 1 started (3 runs, disjoint files, all light; G0a untouched):
  Q1 `savez_atomic`, Q2 `compare_released.py`, Q4 bibliography. Q3 (assets)
  follows when a slot frees.
- G0a clean half so far (`compare_released.py`, `ded9306`; verified by
  re-running it): sat-1l-sm macro 90.18 vs released 90.19 (-0.01), 10/10
  languages within 0.5, 28/28 cells; sat-3l-sm 94.64 vs 94.60 (+0.05),
  10/10 languages within 0.5, 25/28 cells (en, ru, tr UD +0.51 to +0.57).
  Both pass the clean criterion. Corrupted half: the -sm released files
  have no main-table corrupted cells; they DO have `ted2020-corrupted-asr`
  (76 languages), which gives an -sm referee for corrupted text, but our
  TED-2020 build shows ko +0.067 for sat-1l-sm: check the TED test half
  before using that column. Base-model runs (`sat-1l`, `sat-3l`) remain
  the main corrupted referee.

### 2026-12-08 07:49 UTC: Q9 review notes; gold UD gap

- Paper numbers: measured numbers in the prose are macros from
  `paper/numbers.tex` (generated); `scripts/paper/check_numbers.py` must
  exit 0 before any paper commit. Seven allowlisted literals are facts of
  cited papers (27x, 51x, 41 languages, 95% F1 in `related.tex`; UD 2.5
  and 2.8 for baseline models): verify each against its source in the
  first paper review round. RAM: the record has 16.5 GB (decimal) and
  15.36 GiB; state one unit consistently if the paper mentions RAM.
- Decontamination check (read-only): `sources.json` indexes
  `data/sateval/evalsets/*/*.jsonl` (all benchmark files, clean and
  corrupted), UD 2.19 dev+test and SEPP; 3,990,314 sentences. The web
  corpus is therefore decontaminated against the benchmark.
  `results/corpus/CORPUS.md` Section 3 still describes the earlier
  placeholder state (Section 9 has the extension).
- Gap: the gold UD train text mixed into student training is not passed
  through the index (plan Section 3 requires it), and model selection uses
  only web dev text (plan: also UD dev). Spec Q11 written; it runs after
  Q6, which owns the same files.

### 2026-12-08 06:35 UTC: decontam index fault; reviews; delegation queue

- **Fault (mine): decontamination index built without SEPP-NLG.** I ran
  `rebuild_caches.sh decontam` before `sepp-convert` (04:13), so the
  rebuilt `data/corpus/decontam/index.json` had 0 SEPP documents (the
  committed laptop index has 8,177 documents, 3,215,239 sentences). No
  training data has been filtered with it. Superseded copy kept at
  `results/setup_codeserver/rebuild_records/decontam_index_WITHOUT_SEPP_superseded.json`;
  rebuild rerun started 06:28 (first rerun at 06:17 was killed by my
  tool's 10-minute timeout, nothing written). Acceptance: the new
  `index.json` must equal the committed one except `built_at`.
  **Resolved 06:41:** rerun rc=0, self-check "32/32 eligible eval
  sentences flagged"; `git diff` of `index.json` against the committed
  laptop index: only `built_at` differs. Kept the committed file; the
  `.npy` arrays on disk are the verified rebuild.
- The setup rebuild had rewritten the committed laptop records
  `results/speed2/quantize.json` and `students.json` (paths and timings
  only; sizes and graphs identical; ONNX parity diffs 1e-6 scale).
  Restored the committed versions; codeserver versions kept under
  `results/setup_codeserver/rebuild_records/`.
- Code review of the dead builders' partial work:
  `docs/reviews/code/2026-12-08_partial_builders.md`. Final-eval driver
  17 tests pass, student pipeline 16 tests pass; both "accept with
  changes" (int8 per-channel option, missing-cell refusal, shared-config
  mutation, view-interface glue, view provenance). Committed as reviewed
  WIP (`13cfe31`).
- Paper: all 25 cited keys exist in `references.bib`; citations are
  undefined only because `\bibliography` is still commented out in
  `main.tex` (bibliography tooling = subagent work, queued as Q4). My
  earlier "no undefined references" checks did not cover citations.
- `docs/DELEGATION_QUEUE.md`: dispatch-ready specifications Q1 to Q8 in
  waves, so work resumes within minutes once the provider is back.
- G0b plan: `run_timing.py --preset headline --threads 1 4 --reps 5`
  (58 configurations; 4 threads = all physical cores, the fastest teacher
  setting measured) on the idle machine right after G0a; 8-thread rows go
  into the final speed table.

Next three actions:

1. When G0a ends (ETA about 10:00 UTC): `compare_released.py` for
   sat-1l-sm, hand comparison for sat-3l-sm and sat-12l-sm, commit the
   results, then launch G0b on the idle machine.
2. Probe the provider hourly; on success dispatch Wave 1 of the queue.
3. Verify the decontam rebuild against the committed index.

### 2026-12-08 04:15 UTC: setup downloads complete; verification

- Setup chain 2 (02:52 to 04:04 UTC): sepp, trankit, udpipe, tweets,
  stanza, nltk, home-models, misc all rc=0; eval-ud rc=1 only for
  `UD_Spanish_English-Miami` v2.13 (not in any official UD release, as
  SATEVAL.md says; the code-switching file came via the `git` section).
  NLTK data in `~/.cache/nltk_data`, ersatz models under
  `~/.cache/sat-cascade-home/.ersatz`; nothing written to `~/nltk_data` or
  `~/.ersatz`.
- `fetch_assets.sh verify` (`results/setup_codeserver/verify.log`): 26 OK;
  missing: 76 TED-2020 raw archives (only needed to rebuild evalsets that
  are in git), 2 official UD tarballs (LINDAT 404), 2 SEPP download logs
  (irrelevant), and `results/baselines/udpipe_models/polish-pdb-ud-2.5`
  (needed for the UDPipe baseline on Polish). Subagent task: current
  LINDAT URLs for the UD tarballs and the Polish UDPipe model.
- The `stanza` section downloads whole model repositories (about 34 GB
  for 8 languages instead of the tokenizers only); disk is fine (297 GB
  free). Optional subagent task: restrict to tokenizer files.
- Provider probes 03:21 and 04:13 UTC: still HTTP 402.
- Cache rebuilds done 04:32 (decontam, sepp-convert, speed2-onnx: int8
  sat-1l-sm and sat-3l-sm in four variants; student ONNX fp32 + int8).
  No int8 sat-12l-sm yet (needed for the point-B frontier).
- G0a sat-3l-sm finished (~04:30). Hand spot-check against the released
  `sat-sm-3l.json` (u values), 9 cells: en ud .9724/.9668 (+.0056),
  opus100 .9451/.9456, ersatz .9831/.9827; de ud .9781/.9781, opus100
  .8707/.8694, ersatz .9724/.9724; ru ud .9211/.9243, opus100 .8466/.8412
  (+.0054), ersatz .9883/.9877. Per-language means within 0.2 points
  (en +0.18, ru +0.10, de +0.04); two single cells just above 0.5 points.
  The scripted comparison needs `--released-stem` (pending provider).
- 04:50 G0a crashed at the first sat-12l-sm cell: offline
  (`HF_HUB_OFFLINE=1`) `from_pretrained` needs `refs/main`, which
  `fetch_assets.sh hf` does not write because it downloads by commit hash;
  only sat-1l-sm and sat-3l-sm had refs (from an earlier online load).
  Checked via the Hub API that `main` == the pinned sha for sat-1l, sat-3l,
  sat-12l and sat-12l-sm, then relaunched G0a ONLINE at 04:55 (resumes at
  cell 127; refs/main written, same snapshot, no new download). Any later
  run of sat-1l / sat-3l / sat-12l must also start online once (or a
  subagent makes `fetch_assets.sh hf` write refs/main). ETA of sat-12l-sm
  about 7 h.

### 2026-12-08 02:50 UTC: first G0a evidence; referee gap for corrupted cells

- G0a sat-1l-sm finished (60 cells, ~45 min at 4 threads, machine shared
  with downloads). `compare_released.py --model sat-1l-sm`: 28 clean cells,
  max |delta| 0.0025; 10-language macro ours 90.18 vs released 90.19
  (-0.01).
- Referee gap: the authors' released per-language JSONs for the -sm models
  (`main/sat-1l-sm.json`, `sat-sm-{1l,3l,12l}.json`) contain NO
  ud/opus100/ersatz corrupted cells; only the base models (`sat-1l.json`,
  `sat-3l.json`, `sat-12l.json`) do. `main_table_mean/*_f.tex` are clean
  means only. So G0a's corrupted half must be refereed with base-model
  runs: queue `run_repro.py --models sat-1l sat-3l` (same 10 languages,
  same results file) after the -sm run; the -sm corrupted cells can only be
  compared with aggregate numbers printed in the SaT paper, if any.
- `compare_released.py` uses `--model` both as our result-key prefix and
  as the released file stem, so `sat-3l-sm` / `sat-12l-sm` cannot be
  matched to `sat-sm-3l.json` / `sat-sm-12l.json` without a small change
  (a `--released-stem` option): subagent task once the provider is back.
- Provider probe at 02:25 UTC: still HTTP 402.
- Setup chain 1 (done 02:39): HF models (all six SaT models), environments
  fullpunct/sateval/corpus/trankit (each imports its key packages),
  `git` section (UD clones, ud219, ersatz-test-suite, MultiLegalSBD,
  code-switching). `fetch_assets.sh` then ABORTED in `ud-tarballs`: the
  LINDAT URL for `ud-treebanks-v2.10.tgz` (handle 11234/1-4611) returns
  404, so the later sections never ran. (My chain logged "exit=0" because
  `$?` was read after a `$(date)` substitution; fixed in chain 2.) The
  official tarballs only verify byte-identity of the per-treebank clones;
  no experiment needs them. Subagent task: find the current LINDAT URLs
  and update `fetch_assets.sh` and `check`. Chain 2 runs the skipped
  sections.

### 2026-12-08 01:40 UTC: provider outage; G0c launched

- 01:24 UTC: Mistral returned HTTP 402 "API budget exhausted" for
  `zai-glm-5-3`; every subagent died, a one-word probe failed too. Owner
  item 0 added and pushed (`da4b38a`).
- Results recovered before the outage:
  - Paper skeleton (verified by me: `latexmk` exit 0, no undefined
    references, anonymous): committed `9f1bc82`. ACL template commit
    `d5adc823`; 29 verified bib entries.
  - G0c setup: `.venv`, `scripts/distill0/.venv_data`, sat-1l-sm and
    sat-3l-sm in the HF cache, `corr_train_map.npz` rebuilt for en/de/fr
    (dev maps verified identical), thread override `D0_THREADS` in
    `run_full.sh` (reviewed, committed `da4b38a`). Test suite: 293 passed,
    4 skipped (2 need `zstandard`, only in the corpus env, by design; 1
    needs the ud219 clone, downloading; 1 as in SETUP.md).
  - Teacher thread benchmark (run by me, idle machine, load 0.12;
    `results/distill0/threadbench_codeserver/teacher_threadbench.json`):
    sat-3l-sm predict_proba, 150k es chars: 4 threads 8,904 chars/s,
    6 threads 7,247, 8 threads 7,876. Four physical cores beat
    hyperthreading; G0c runs with `D0_THREADS=4`. (The script needed
    `PYTHONPATH=src`; the training benchmark script was never run.)
  - Student-training throughput probe (2 threads, contended machine;
    `results/student/probe/THROUGHPUT.json`): s1_8L_d192_w128 about
    2,570 tokens/s, s1_6L_d384_w256 about 1,390 tokens/s, batch 16 x 512,
    peak RSS 5.3 GB. Student training on CPU is cheap; teacher labelling
    and Phase 0 dominate the CPU budget.
  - Asset setup: SEPP zip staged at `data/sepp/raw/` (sha256 verified);
    fixes reviewed and kept: `scripts/sepp/download.sh` (`sha256sum .`
    aborted before extraction), `fetch_assets.sh` (NLTK_DATA / ERSATZ
    overrides, verified against `ersatz/utils.py:23`; Janes-Tag temp dir
    via `mktemp -d`), SETUP.md note. Environments ersatz and nnsplit
    import; trankit was half-installed and is being rebuilt.
- Uncommitted, unreviewed partial work of the dead builders (kept on disk,
  not trusted): `src/microsplit/final_eval.py`, `scripts/final_eval/`,
  `tests/test_final_eval.py`, `results/final/validation/`,
  `src/microsplit/student_{data,train}.py`, `scripts/student/`,
  `tests/test_student_train.py`, additive change in
  `src/microsplit/students.py`. The views builder created no file: it
  reported "completed" but its output degenerated into a repetition loop.
  Its analysis before that is the design input for the re-dispatch: SaT's
  Moses-noescape corruption is not a pure character deletion (Korean CJK
  gluing removes spaces inside words; Hindi combining marks are split off
  as tokens; `@-@` is restored to `-`; kept dot runs shift a space to the
  other side; currency symbols not in `punctuation.txt` glue to the next
  token; the final NFKC can expand characters). Re-dispatch design: run the
  REAL Moses pipeline from `build_evalsets.py` to produce the view text,
  then map only its NON-SPACE characters back to the clean text by a
  casefolded greedy subsequence scan (asserting success; NFKC expansions
  map to one clean index); spaces stay unmapped. Split the task in two:
  (a) `make_view` + exactness check against the evalset mosesne files;
  (b) mapping invariants and tests.
- Paper: Related Work drafted (`paper/sections/related.tex`). Citations
  render only after `\bibliography{references}` is enabled in `main.tex`
  (subagent work, pending provider).

Next three actions:

1. Monitor G0c (no polling loops); when the provider returns, re-dispatch
   the three builders, each first reviewing the partial files left on disk.
2. Draft the introduction's problem statement and the method section's
   fixed parts (teacher, clean-view targets, views) in prose.
3. Plan G0b and G0a to run back to back after G0c.

### 2026-12-08 01:05 UTC: Phase 1 pipeline builders dispatched

- Resume check (watchdog relaunch attempt, session alive): no job had died.
- HF downloads run at about 2.2 MB/s; G0c waits for sat-1l-sm and
  sat-3l-sm.
- Three more subagents (light CPU, disjoint new files): training views
  incl. SaT's Moses-noescape corruption with exact clean->view maps
  (`src/microsplit/views.py`); final evaluation driver + paired bootstrap +
  test-access log (`src/microsplit/final_eval.py`, `scripts/final_eval/`);
  student training pipeline (`src/microsplit/student_{data,train}.py`,
  `scripts/student/`).
- Setup subagent found a bug in `scripts/sepp/download.sh` (hashes a
  directory and aborts before extraction); it is fixing it within its
  owned files.

### 2026-12-08 01:00 UTC: setup dispatched, Phase 1 plan written

- Repository confirmed private (unauthenticated GitHub web and API: 404).
- `docs/PHASE1_CPU_PLAN.md`: CPU-only Phase 1 plan (scope, method,
  experiments with CPU-hour estimates, gates). Provisional until G0c/G0b.
- Subagents running: (1) G0c critical path: `.venv`, HF models,
  `corr-maps` (train maps written; dev maps verified identical), thread
  override, tests; (2) remaining environments, SEPP staging, home-cache
  redirection, background asset download job; (3) paper skeleton with the
  official ACL template and a verified bibliography.
- TeX Live packages (`latexmk`, `texlive-fonts-extra`,
  `texlive-bibtex-extra`) installing via apt.

### 2026-12-08 00:45 UTC: takeover

Done:

- Read `BRIEF.md`, `HANDOFF.md`, `SETUP.md`, `PLAN.md`, the research plan,
  `results/distill0/DISTILL0.md`, `results/distill0/SMOKE.md`,
  `results/speed2/SPEED2_READY.md`.
- Cloned the repository through the deploy-key alias; repo-local git
  identity set to the author of the existing commits.
- Committed `BRIEF.md` (copy of the staging file) and
  `OWNER_ACTION_NEEDED.md` (Snellius access; ARR requirements, verified
  against the official ARR and ACL 2027 pages on 8 December 2026).

Facts that shape the plan:

- G0c resumes from markers: `prep_decontam`, `fetch` and `assemble` are
  done; teacher targets for en, de, fr carry `done_clean.json`; the three
  `corr_train_map.npz` files are excluded from git and must be rebuilt
  (`rebuild_caches.sh corr-maps`); es is regenerated by the teacher phase.
- Every distill0 phase defaults to `--threads 10`; this machine has 8
  hardware threads, so the driver needs a thread override before launch.
- `latexmk` is not installed (TeX Live install allowed by the BRIEF).
- Two asset sections write outside the allowed boundaries by default
  (`~/.ersatz`, `~/nltk_data`); they must be redirected under `~/.cache`.

Next three actions:

1. Setup through subagents: main environment, Hugging Face models,
   `corr-maps`, thread override, tests.
2. Launch G0c with `setsid nohup` and a PID file.
3. While G0c runs: the remaining environments and assets, TeX Live, the
   paper skeleton, and the CPU-feasible Phase 1 design.

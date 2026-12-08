<!-- Reviewer: Mistral Large 4 (mistral-large-4-0, thinking high) via Vibe 3.2.1, run r1-stats-review, cost USD 0.26, 22 steps, 11:52-11:58 UTC. Reviewed commit: d6ab210 (export under $TMPDIR; no live-tree access). Spec: ~/sat-cascade-staging/vibe/specs/r1-stats-review.md. The review text below is unedited; the lead's response follows it. -->

# Independent review R1: statistics and evaluation-integrity code (sat-cascade @ d6ab210)

Scope: `src/microsplit/final_eval.py`, `scripts/final_eval/run_eval.py`, `scripts/final_eval/compare.py`, `src/microsplit/sateval.py`, `src/microsplit/paired.py`, `tests/test_final_eval.py`, `tests/test_final_eval_tools.py`, context `results/sateval/SATEVAL.md`, `BRIEF.md` §1/§4/§6. Read-only; `data/sateval/evalsets/` and `data/v219/*/test/` were not read; `results/final/` does not exist in this snapshot, so there are no run artifacts to audit — this is a code review. Tests run here: `tests/test_final_eval.py` 27 passed, `tests/test_sateval.py` 23 passed, `tests/test_final_eval_tools.py` 17 passed / 3 failed — all 3 failures are missing environment data in the snapshot (`envs/ersatz/bin/python`, `envs/nnsplit/bin/python`, stanza/udpipe HF model caches), not code defects.

## Summary verdict

The core statistics are sound: the scorer is a verified port of wtpsplit's `evaluate_sentences`, per-block counts provably sum to the official cell totals, the bootstrap unit (block of 10 gold sentences, stratified per (lang, dataset) cell, paired across the two systems, F1 recomputed from resampled counts) and the SaT macro aggregation are implemented correctly, and the verdict rule matches BRIEF §1. The evaluation-integrity machinery is the weak side: the test-access log is advisory only and has a concrete path bug (the documented validation `--out-root` writes into the *real* log), several flag combinations let the test tree be evaluated with no log entry at all, and `compare.py` never checks provenance (evalset hash, git commit, threshold, block size) of the cell JSONs it consumes — so mixed-version results can be compared silently. Fix the four major issues before quoting any verdict.

## Major issues (must fix before results)

1. **The documented validation path writes into the real test log.** `run_eval.py:31-34` and the comment at `run_eval.py:153-154` promise that `--out-root results/final/validation/` "never touches the real `results/final/TEST_LOG.jsonl`", and the docstring example at `run_eval.py:37-41` uses exactly that path. But the code at `run_eval.py:158` sets `test_log = out_root.parent / "TEST_LOG.jsonl"`; for `out_root = results/final/validation` the parent is `results/final`, so `test_log` *is* `results/final/TEST_LOG.jsonl` (the `if` at line 159-160 is redundant). Consequences: validation runs pollute the real log, and a validation run of the *same* `system_id` on the same cells makes the later real run die with "REFUSING to re-evaluate". Fix: for `--split test` always use `results/final/TEST_LOG.jsonl` unless `--test-log` is given explicitly; add a regression test with `--out-root` under `results/final/`.

2. **The test log is bypassable: a test set can be evaluated twice (or once) without the real log showing it.** (a) `--split dev --evalsets-root data/sateval/evalsets` takes the `--evalsets-root` branch before the dev check (`run_eval.py:130-131`) and then sets `test_log = None` (`run_eval.py:162`) — the real test tree is evaluated with no log at all. (b) `--split test --test-log /any/other.jsonl` (`run_eval.py:155-156`) checks and appends to an attacker-chosen file while reading the default evalsets root (`run_eval.py:140`). (c) `--rerun-reason` is an intentional, logged escape hatch (`final_eval.py:1203-1227`) — fine. Fix: refuse `--evalsets-root` that resolves to `EVALSETS_ROOT` unless `--split test`; hard-wire the log path for `--split test`; record `evalset_sha256` in each log line and verify it on check.

3. **Silent mixing of results across code versions / evalset builds.** `run_eval.py:240-242` skips any existing cell JSON *before* the log check (`run_eval.py:251-254`), and nothing verifies the skipped file's provenance: a cell JSON from an older commit, an older evalset build, a crash between `write_cell_json` (`run_eval.py:289`) and `log_test_access` (`run_eval.py:293`), or a hand-copied file is silently reused and never appears in the log. Downstream, `compare.load_system_cells` (`compare.py:76-107`) asserts only block-sum F1 == stored F1 (line 95); it never checks `doc["system_id"]/lang/dataset/variant` against the path, never compares `evalset_sha256` between A and B (recorded at `final_eval.py:1170`), never checks `exclude_every_k`/`block_size`, never reads `git_commit`/`command_line`/`threshold`/`model_files` hashes, and only asserts equal `n_blocks` (line 147), not equal `n_sentences` — so cells from different code versions or different evalset files can be bootstrapped together with no error and no log trace. Fix: on skip, verify the cell JSON's `git_commit` and `evalset_sha256` and log/warn on mismatch; in `compare.py`, per cell assert `doc["system_id"]==system_id`, lang/dataset/variant match the path, `exclude_every_k==10`, `block_size==10`, and `evalset_sha256` equal across A and B; record the set of `git_commit`s and `threshold`s in the output JSON.

4. **The macro denominator can silently shrink while the report still says "81 languages".** `compare.aggregate` (`compare.py:110-120`) and `_aggregate_batch` (`compare.py:194-204`) skip languages with no common cells, and `render_markdown` prints `{len(doc['langs'])} languages` (`compare.py:370`) regardless of how many languages were actually compared. With `--langs all` over a partially evaluated tree (both systems missing the same languages is *not* treated as partial — see `test_compare_records_langs_set`, `tests/test_final_eval.py:560-581`), the NON-INFERIOR verdict is computed over fewer than 81 languages while the markdown header claims 81. Fix: derive the compared language list from `compared_grid`, hard-error if it differs from `--langs` unless `--allow-partial`, and print the compared count, not `len(doc["langs"])`.

## Minor issues

- **Single seed per run; BRIEF §4 requires three seeds for the main student.** `compare.py` takes one `--seed` (default 0, `compare.py:245`) and records it (`compare.py:268, 183`); nothing enforces or aggregates three seeds. The same seed is also reused for both variants and all per-language bootstraps (`compare.py:322, 339`; rng re-created per call at `compare.py:142`), so clean/corrupted CIs are driven by identical random streams — harmless for separate verdicts, but use `seed + variant_index` for independence.
- **CI method not stated in outputs.** It is plain percentile (`np.percentile(delta, [2.5, 97.5])`, `compare.py:179`), n=10000 default, recorded (`compare.py:268`) — but `render_markdown` (`compare.py:367-370`) says only "Paired bootstrap", not "percentile". The verdict uses the lower bound of a two-sided 95% CI (`compare.py:336-337`), i.e. a one-sided 97.5% non-inferiority test, which matches BRIEF §1's literal wording ("lower bound of the 95% CI above -0.5/-1.0"); state this in the paper.
- **A verdict can be emitted from one variant only** (`--variants clean`, `compare.py:282-338`): the overall claim needs both clean and corrupted; the tool does not require both to be present in `doc["variants"]` before printing NON-INFERIOR.
- **Log/check granularity is (system_id, cell) only.** `check_test_log` (`final_eval.py:1203-1227`) does not record or compare `evalset_sha256`, so "the test set" in the log is just a path. Also `write_cell_json` precedes `log_test_access` (`run_eval.py:289` vs `293`), so a kill in between leaves an evaluated-but-unlogged cell that later runs skip as "existing" (issue 3's crash window).
- **Threshold consistency across cells is unchecked in compare.** The student threshold comes from `student.json` (`final_eval.py:363-375, 476`), SaT's is the constant 0.25 (`final_eval.py:86`); nothing in `final_eval` computes a threshold from test data (good), and `scripts/tune_threshold.py` reads only `results/dev_probs.json` (dev). But a partial `--rerun-reason` rerun after editing `student.json` can leave cells with different thresholds under one `system_id`; `compare.py` never checks `doc["threshold"]` consistency. Code cannot prove the threshold predates test access — that evidence must come from git history plus the log.
- **Per-language CIs for up to 81 languages are emitted with no multiplicity note** (`compare.py:206-225, 399-407`). The verdict is only on the macro, and the claim is a conjunction over clean+corrupted, so family-wise error is not inflated; still, the paper must report the full per-language table, not selected rows.
- **PID file is not written atomically** (`run_eval.py:170-174`): two simultaneous starts can race. Cosmetic.
- **Doc inconsistency on no-whitespace languages:** BRIEF §4 says "the five languages without spaces (zh, ja, th, km, my)", but the code follows wtpsplit's csv with four (`sateval.py:105`, `_NO_WHITESPACE = {ja, km, my, zh}`); the research note also says four per paper Table 15. Reconcile the doc.

## Questions

- **Is the macro really 81 languages excluding `yo`?** `sateval.py:99` (`MACRO81_EXCLUDED = ["ceb", "jv", "mn", "yo"]`) and SATEVAL.md §2 claim "verified: `main_table_mean/` holds exactly 81 `*_f.tex` files", but the earlier research note (`research_notes/.../sat_eval_suite_and_recipe.md:142`) says "my count of `main_table_mean/*.tex` yields 82 files incl. kk, excluding ceb/jv/mn; paper says 81 — treat ±1 language as the uncertainty". The wtpsplit clone with `main_table_mean/` is not in this snapshot, so I could not re-enumerate. If `yo` (or `kk`) belongs to the authors' macro, `MAIN_TABLE_LANGS` (`final_eval.py:114-117`) is off by one language. Fix: enumerate `main_table_mean/` from the wtpsplit repo and reconcile the note with SATEVAL.md.
- **Should the bootstrap resample languages as well?** Currently languages/datasets are never resampled — every resample contains all common cells, each cell resampled within itself (`compare.py:142-176`). That conditions on the fixed benchmark (correct for a claim about *this* 81-language benchmark), but if the paper wants to generalize to "languages" as a population, a language-level resampling would be needed. State which interpretation the CI supports.
- **Bootstrap vs SaT's own significance test:** the research note says the authors use paired two-tailed permutation tests, N=10,000, α=0.05. BRIEF §1 specifies a paired bootstrap; the harness implements the bootstrap. Make sure the paper says "paired bootstrap over blocks of 10 gold sentences", not "SaT's permutation test".
- **Seed sensitivity:** with `--seed` fixed (default 0) the CI is fully deterministic; will the paper run the main student with three seeds (BRIEF §4) and report the range or the most conservative verdict?
- **Provenance of the student threshold in `student.json`:** can git history + `TEST_LOG.jsonl` timestamps show it was fixed before the first logged test access? The code records threshold and command line per cell (`final_eval.py:1168`) but cannot enforce this.

## What is correct (briefly)

- **Scorer fidelity.** `sateval.py` ports `get_labels`/`evaluate_sentences`/`exclude_every_k` verbatim (`sateval.py:130-168, 171-230`; mask at 207-212); `tests/test_sateval.py` (23 passed here) checks exact equality with installed wtpsplit and sklearn `zero_division=0`; SATEVAL.md §6 smoke deltas vs the authors' released numbers are ≤ 0.005 F1.
- **Block counts = official counts.** `block_counts` (`final_eval.py:900-970`) assigns each char position to exactly one block (gold-derived, identical for both systems, `sent_idx`/`block_idx` at 936-939), applies the same exclude mask (`_exclude_mask`, 889-897, incl. `mask[-1]=False` at 896), and `evaluate_cell` asserts at write time that block sums equal the official totals and that F1/P/R from the sums equal `evaluate_sentences` (`final_eval.py:988-1026, 1028+`); tests 1, 2, 6 in `tests/test_final_eval.py` pass (27/27).
- **Bootstrap design.** Unit = block of 10 consecutive gold sentences (last may be short; `BLOCK_SIZE=10`, `final_eval.py:83`); resampling is stratified per (lang, dataset, variant) cell, with replacement within the cell, and the **same** index set is applied to A and B (`compare.py:166-170`) — a genuinely paired bootstrap. Each resample recomputes cell F1 from summed resampled counts (`_f1`, `compare.py:188-192`), then applies SaT's aggregation per resample (per-language mean over datasets, macro over languages; `aggregate`/`_aggregate_batch`, 110-120, 194-204) — i.e. F1 is recomputed from counts, not averaged per unit. Percentile 95% CI (`compare.py:179`), n=10000 default, seed fixed and recorded in JSON and markdown. Verdict `ci_low*100 > margin` with margins -0.5/-1.0 (`compare.py:245-249, 333-337`) matches BRIEF §1.
- **Macro definition.** Per-language mean over the *available* datasets (ud/opus100/ersatz), macro over `LANGS_85` minus `{ceb,jv,mn,yo}` (`sateval.py:99, 486-516`; `final_eval.py:114-117`); `--langs all` resolves to the same 81 in both drivers (tested).
- **Grid integrity at compare time.** Cells present for only one system abort the run unless `--allow-partial`, and missing cells are listed in the error, the JSON (`compared_grid`, `missing_cells`) and the markdown warning (`compare.py:276-310, 374-386`); block-sum F1 is re-asserted at load (`compare.py:95`).
- **F1 edge cases.** Zero predictions → predictions only at `len(text)`, masked, F1 = 0 via `zero_division=0` semantics identical in `_binary_prf` (`sateval.py:156-169`), `f1_from_counts` (`final_eval.py:974-977`) and `_f1` (`compare.py:188-192`); zero gold after masking → 0.0 consistently; the final label is always excluded under `exclude_every_k=10` in both the scorer and the block path (`sateval.py:212`, `final_eval.py:896`); separators are `""` for ja/km/my/zh (`sateval.py:105-109`); `exclude_every_k=10` is fixed and recorded per cell (`final_eval.py:84, 1185`).
- **Integrity plumbing that does work.** Per-cell atomic JSON with `evalset_sha256`, model-file sha256, `git_commit`, `command_line`, threshold, tool version and contamination flag (`final_eval.py:1152-1200`); log refusal per (system_id, cell) with logged `--rerun-reason` (`final_eval.py:1203-1246`); tools that don't support a language are skipped, never scored as zero (`run_eval.py:208-225`); thresholds are spec constants, never derived from test output in this code.
- **`paired.py` is not involved** in the final statistics (it is the training-time candidate sampler with IPW weights); no issue there for this claim.

---

## Lead's response (12:00 UTC)

Every major issue was checked against the code at `d6ab210` and holds.
No test-set evaluation of any student or final configuration has run yet,
so none of them affected a result. (Correction, 12:15 UTC: the live tree
does hold `results/final/validation/` from a 01:24 validation run of the
released sat-1l-sm that died in its first cell without writing a result;
it is entry A3 of `docs/TEST_ACCESS.md`. The export the reviewer saw had
no such directory because it is untracked.)

Resolution (12:14 UTC): all four major issues and all minor items fixed in
`e37e886` (Vibe run q18-eval-integrity, reviewed; 101 tests). The lead
added one more fix found while reviewing Q18: `--rerun-reason` overwrote
the earlier cell JSON, against the rule that earlier results are never
deleted; the old file is now kept as `<cell>.json.superseded-<UTC time>`.

| Issue | Checked | Action |
|---|---|---|
| M1 validation out-root writes the real log | `run_eval.py:158`: parent of `results/final/validation` is `results/final` | Q18: for `--split test` the log path is fixed; regression test |
| M2 log bypass (`--evalsets-root` = test tree with `--split dev`; `--test-log` elsewhere) | `run_eval.py:130-131, 155-162` | Q18: refuse the test tree unless `--split test`; no log override for the real tree; `evalset_sha256` in log lines |
| M3 skip before log check, no provenance check, crash window | `run_eval.py:240-254, 289-293`; `compare.py:76-147` | Q18: verify skipped cells; log intent before evaluation; `compare.py` asserts identity, `exclude_every_k`, block size, equal evalset hashes and sentence counts; records commits and thresholds |
| M4 macro over fewer languages labelled as 81 | `compare.py:110-120, 370` | Q18: compared languages from the grid; hard error unless `--allow-partial`; print the compared count |

Minor points: both variants required before an overall verdict; per-variant
bootstrap seeds; "percentile" stated in the report; threshold consistency
per system checked in `compare.py`; atomic PID file. All in Q18.

Questions:
- **81 languages.** Resolved: `wtpsplit/evaluation/stat_tests/main-table-p-values/main_table_mean/`
  holds 81 `*_f.tex` files, and the set equals `MAIN_TABLE_LANGS` exactly
  (no language missing on either side). The research note's "82 files"
  count was wrong.
- **What the CI covers.** Languages and corpora are fixed, not resampled:
  the CI is conditional on this benchmark, which is what the claim is
  about. The paper says so (STATUS decision D9).
- **Bootstrap, not SaT's permutation test.** The paper will say "paired
  bootstrap over blocks of 10 gold sentences, stratified per cell,
  percentile 95% CI; non-inferiority if the lower bound is above the
  margin (a one-sided test at 2.5%)".
- **Three seeds.** These are training seeds, not bootstrap seeds. Rule
  fixed before any test evaluation (D9): each seed is compared with SaT
  separately; the claim holds only if all three pass; the paper reports
  the three intervals and their mean.
- **Threshold provenance.** The student threshold is chosen on dev data,
  written to `student.json` and committed before the first logged test
  access; the commit order and `TEST_LOG.jsonl` timestamps are the
  evidence, cited in the no-test-influence log.
- **Five vs four "no-space" languages.** Two different things: the
  join separator follows wtpsplit (empty for ja, km, my, zh; Thai joins
  with a space), while the paper's reporting block "languages written
  without spaces between words" has five (adds th). Both stay; the paper
  names them precisely.

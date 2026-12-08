# Code review: partial work of the builders that died at 01:24 UTC

Reviewer: lead orchestrator, 8 December 2026, 06:20 to 06:30 UTC.
Scope: uncommitted files left on disk when the provider returned HTTP 402.
Method: read the code, ran the tests in the main `.venv` (nice 15, one
thread, while G0a ran).

## 1. Final evaluation driver

Files: `src/microsplit/final_eval.py` (669 lines),
`scripts/final_eval/compare.py` (321), `scripts/final_eval/run_eval.py`
(218, not yet read), `tests/test_final_eval.py` (278).

Tests: `pytest tests/test_final_eval.py`: 17 passed in 0.34 s.

Verdict: **accept with changes.** The design is right:

- per-block (tp, fp, fn) come from the same label and prediction arrays as
  the official F1, and the `exclude_every_k` mask depends on the gold
  labels only, so the pairing between systems is exact;
- the bootstrap resamples blocks of ten gold sentences within each cell,
  uses the same indices for both systems, recomputes cell F1 from summed
  counts and applies SaT's aggregation (per-language mean over datasets,
  macro over languages) in every resample;
- `compare.py` checks at load time that the block sums reproduce the stored
  official F1 to 1e-12; a test checks block-total F1 against
  `sateval.evaluate_sentences` on random cuts;
- the test-access log refuses a second test evaluation of the same cell
  and system unless a logged rerun reason is given.

Required changes:

1. **int8 variant.** `fastsat:...:int8` is hard-wired to the per-tensor
   export. `SPEED2_READY.md` shows per-channel is the accuracy winner
   (sat-3l-sm -0.09 clean, +0.04 noisy, against -0.10 and -0.49 for
   per-tensor). Accept `int8pc` (per-channel) and `int8pt` (per-tensor)
   explicitly; keep `int8` as an alias only if its meaning is logged in
   the cell JSON.
2. **Shared state.** `system_boundary_segmenter` sets
   `cfg.threshold` on the module-global `S1_CONFIGS[...]` object. Use a
   copy (`dataclasses.replace`).
3. **Missing cells.** `compare.py` silently restricts the comparison to
   the cells both systems have. For the paper claim it must list the
   missing cells and exit non-zero unless `--allow-partial` is passed,
   and the output JSON must record the grid that was compared.
4. **Write-time check.** In `evaluate_cell`, also assert that F1,
   precision and recall from the summed block counts equal the values
   returned by `sateval.evaluate_sentences` (the current assertion
   compares the blocks with the module's own reimplementation).
5. **Outputs.** `compare.py` writes JSON into `<out>.md` and the table into
   `<out>.table.md`; write the table to `<out>.md` only.
6. **Language set.** `--langs all` resolves to `LANGS_85`; the paper
   macro must use the same language set as SaT's main table (81
   languages per `HANDOFF.md`). Make the set explicit and record it.

Minor: the boundary label at the end of sentence i sits at the start of
sentence i+1, so it is counted in the next block at block edges. This is
consistent for both systems and does not bias the paired difference; fix
the docstring, not the code.

## 2. Student data and training

Files: `src/microsplit/student_data.py` (626), `student_train.py` (646),
`scripts/student/{build_blocks,train_student,export_student,probe_throughput}.py`,
`tests/test_student_train.py` (567), additive change to
`src/microsplit/students.py` (+26).

Tests: `pytest tests/test_student_train.py`: 16 passed in 14.6 s (incl.
ONNX export parity on a toy model and resume equivalence).

Verdict: **accept with changes** (design read, not every line):

- soft-target BCE over positions with full local context (edge mask),
  random position offsets so training sees the inference position range,
  AdamW with warm-up and cosine decay, seeded memory-bounded block order,
  resumable state including RNG;
- checkpoint and threshold selection on held-out web dev text, never on
  the benchmark test sets.

Required changes:

7. **View interface.** `_call_module_mapper` guesses the mapper signature
   with `inspect` because `views.py` did not exist. Once `views.py` is
   written, call one fixed interface and delete the guessing.
8. **Provenance.** Record in each block manifest which view
   implementation produced the blocks (`views.py` at commit X, or the
   distill0 fallback), per view kind.
9. **Fallback scope.** The distill0 fallback `nopunct_lower` is the G0c
   corruption, not SaT's Moses corruption. That is acceptable for the G0c
   comparison; for Phase 1 the corrupted views must come from `views.py`,
   and `build_blocks.py` must refuse to run with the fallback unless a
   flag names it.

## 3. Not reviewed yet

`scripts/final_eval/run_eval.py`; `scripts/student/*.py` beyond their
tests; `results/distill0/threadbench_codeserver/train_threadbench.py`
(never run).

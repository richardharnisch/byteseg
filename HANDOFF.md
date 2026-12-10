# Handoff: state of the project

Updated 10 December 2026, 02:20 UTC. This file is rewritten when the final
results exist; until then it describes the run in progress. The previous
hand-off, written 7 December 2026, is in
[docs/archive/HANDOFF_2026-12-07.md](docs/archive/HANDOFF_2026-12-07.md).

Read in this order:
1. This file.
2. [docs/STATUS.md](docs/STATUS.md): the decision log (D1 to D41), the
   gates, and the Vibe spend.
3. [OWNER_ACTION_NEEDED.md](OWNER_ACTION_NEEDED.md): what only the owner
   can do.
4. [SETUP.md](SETUP.md): how to set up a fresh clone.

## 1. Goal and outcome

The goal was a multilingual sentence segmenter at least ten times faster
than SaT on CPU, end to end, at non-inferior accuracy on SaT's benchmark.
It was to be written up as an ACL 2027 short paper (ARR deadline 4
January 2027) with release artefacts.

That goal was not reached. No student is non-inferior to SaT. On 9
December the owner chose option A (OWNER_ACTION_NEEDED items 6 and 7):
the paper reports a speed-accuracy result against the optimized SaT
frontier and the common segmenters, and states plainly why the tenfold
claim failed.

The final model is a byte-level dilated CNN with a 67 MB table of hashed
byte n-gram embeddings (`p2-hash-t3l`). It is distilled from sat-3l-sm
targets on 81 languages and trained with three seeds.

Development evidence, from 20 languages (D41; `results/phase1/g1/`):
- The table student is 4.51 F1 points below SaT on clean text
  [−4.74, −4.24], and 11.67 points below on text without punctuation
  [−12.09, −11.21].
- It is 15.8 times faster than the optimized SaT on 1 thread and 17.6
  times faster on 4 threads.
- On clean development text it beats the best fast tool, Punkt, by +3.64
  [+3.19, +4.11]. That comparison used the student's exported threshold
  (`results/phase1/tools_gate/byte-4x-hash-t3l__tools_gate.json`).

The final test numbers replace these in the paper once the seeds have run
(section 3).

## 2. Machines

- **codeserver** (this machine): evaluation, speed timing, the paper and
  the repository. Timing runs only in the 07:00 to 20:30 UTC window, alone
  on the machine (D31).
- **desktop** (`dsh`, `dpush`, `dpull`; owner's PC, WSL2, GTX 1660 SUPER
  with 6 GB): teacher labelling and training. Its clone is
  `/home/richard/sat-cascade-src`. The ablations run in the worktree
  `/home/richard/sat-cascade-abl`. It may sleep or restart:
  `scripts/desktop/drivers/` holds every driver, and each one resumes.
  It stands in the owner's bedroom and sleeps from 23:00 to 08:00 CET
  (22:00 to 07:00 UTC). Never start or relaunch anything on it in that
  window, even if it answers (BRIEF Section 3); frozen jobs stay frozen
  until 08:00 CET. Outside 08:00 to 22:55 CET it also sleeps after 30
  minutes without user input. `desk_night_guard.sh` (scratch) stops the
  launcher loops at 21:50 UTC.

## 3. What is running (10 Dec)

The chain to the final result has four steps:
1. The desktop labels 81 languages with sat-3l-sm
   (`p2_label_t.sh`).
2. `seq_p2.sh` trains seeds 0, 1 and 2, sweeps each seed's threshold on
   dev (D35) and runs its dev cells.
3. On codeserver, `final_chain.sh` runs the one logged test evaluation
   per seed (`scripts/final_eval/final_student_eval.sh`), then times
   seed 0 (D39).
4. The paper's final tables come from `paper/tables_config_final.json`
   (`make_tables.py`, `make_figures.py`), and its macros from
   `make_numbers.py` (`final_test_macros`).

Also running or queued:
- the SaT secondary references (SEPP, tweets, pairs) on test;
- the stride check (D29);
- the tools' timing and the 4-thread frontier timing (D39);
- on the desktop after seed 2, the D40 ablations and the D41 seed
  replicates (`abl_train.sh`).

Logs are in `results/final/*.log`, `results/speed2/*.log` and the
desktop's `results/phase2/logs/`.

## 4. How to finish

1. When `results/final/compare/p2-hash-t3l-s{0,1,2}__vs__sat-3l-sm_fp32.json`
   and the tools gate files exist, run `make_tables.py` and
   `make_figures.py` with `paper/tables_config_final.json`, then
   `make_numbers.py`.
2. Write `paper/sections/results.tex`. A draft that uses the final
   macros is in `~/sat-cascade-staging/drafts/results_draft.tex`. Put the
   main table before the setup section; the measured page budget is in
   commit `cc9ca19`. Then complete the `% TODO(results)` lines in the
   intro, analysis and conclusion.
3. Run `scripts/paper/check_numbers.py`, then `latexmk`. Check that there
   are at most 4 content pages, run `scripts/release/check_all.sh`, then
   run the second review round under `docs/reviews/paper/`.
4. Package the final seed with `--byte-checkpoint` to include the
   PyTorch weights. Its `best.pt` is on the desktop under
   `results/phase2/runs/p2-hash-t3l-s<k>/`; `dpull` copies directories
   only. Then `pip install .` in a fresh clone
   (`scripts/release/fresh_clone_check.sh`), and run the reproduction
   command (`scripts/release/reproduce.sh`; `docs/RELEASE.md`).
5. Run the full test suite: `scripts/run_all_tests.sh`.

## 5. Working rules

- Select on dev only. Each final configuration gets one logged test
  evaluation: `results/final/TEST_LOG.jsonl`, `docs/TEST_ACCESS.md`.
- Time only on an idle machine, end to end, with warm-up and the median
  of the repetitions.
- Kill only the process IDs you started. Never overwrite or delete
  earlier results: move invalid ones aside as `*.invalid-<time>`.
- The repository stays private. The owner publishes.
- Every number in the paper is a macro generated from a committed result
  file.

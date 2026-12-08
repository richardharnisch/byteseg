# Final evaluation: rules in plain words

Two tools: `run_eval.py` evaluates a segmenter on SaT's benchmark per
(language, dataset, variant) cell and writes one JSON per cell;
`compare.py` runs the paired-bootstrap non-inferiority comparison over two
systems' cells.  The project rule they enforce: **one logged test
evaluation per final configuration, nothing selected on test data.**

## The one real log (run_eval.py)

- The real test tree is `data/sateval/evalsets` (default of `--split
  test`).  The real log is `results/final/TEST_LOG.jsonl`.
- Any run whose `--evalsets-root` resolves to (or inside) the real test
  tree must be `--split test` and always logs to the real log.  `--split
  dev` refuses such a root, and `--test-log` is refused for it: the log
  of the real tree cannot be moved, renamed or bypassed.
- Synthetic trees (validation runs, tests) live outside the real tree,
  carry their own log (`--test-log`, or `<out-root>/../TEST_LOG.jsonl`)
  and never touch the real one.  A synthetic run whose default log would
  be the real `TEST_LOG.jsonl` is refused.
- Every log line records the evalset file's `evalset_sha256` and the git
  commit.  Before evaluating a test cell the run appends an
  `"event": "start"` line (the intent, so an interrupted run leaves a
  trace); after the cell JSON is written it appends `"event": "done"`
  with the F1 and the output path.  A line without `event` (legacy logs)
  counts as `done`.
- A (system, cell) pair already in the log -- finished or not -- is
  refused.  `--rerun-reason "..."` is the only escape hatch; the reason is
  logged on both lines.

## Reusing existing cell JSONs (run_eval.py)

An existing cell JSON is skipped (resumed) only if its `system_id`,
lang/dataset/variant, `evalset_sha256` (equal to the current evalset
file's), `exclude_every_k` (=10) and `block_size` (=10) all match -- and,
on the real test tree, only if the real log holds a `done` entry for it.
Anything else stops with an error naming the field; re-evaluate with
`--rerun-reason` (the rerun is logged; earlier results are never deleted:
the old file is kept as `<cell>.json.superseded-<UTC time>`, a name that
readers globbing `*.json` ignore).

## What compare.py verifies before it bootstraps

- Per cell: the JSON's `system_id`, lang, dataset and variant must equal
  the path it is read from; `exclude_every_k == 10` and `block_size == 10`.
- Across A and B, per common cell: equal `evalset_sha256`, equal
  `n_blocks`, equal gold-sentence count (no mixing evalset builds).
- Per system: one threshold across all its cells (mixed thresholds are an
  error); the output JSON records the sorted set of `git_commit` values
  and the threshold per system.
- The compared (lang, dataset) grid must be identical for both systems
  and cover every requested language.  Cells present for one system
  only, or requested languages without common cells, are an error listing
  each of them, unless `--allow-partial` is given; the output then records
  the compared languages and grid and `partial: true`, and the markdown
  prints the compared language count (never the requested count).

## Statistics and verdicts (compare.py)

- Paired bootstrap over blocks of 10 consecutive gold sentences,
  stratified per (lang, dataset) cell, same resample indices for A and B,
  F1 recomputed from summed counts, SaT aggregation (per-language mean
  over datasets, macro over languages), percentile 95% CI from
  `--n` resamples (default 10000).
- Per-variant bootstrap seed = `--seed` + the variant's index in
  (clean, corrupted), recorded per variant.
- Per-variant verdict: NON-INFERIOR iff the CI's lower bound is above the
  margin (-0.5 points clean, -1.0 corrupted) -- a one-sided test at 2.5%.
- An overall claim (`NON-INFERIOR` / `NOT SHOWN`) is emitted only when
  BOTH the clean and the corrupted variant are compared; otherwise only
  per-variant verdicts are written and `claim` is null.

## Concurrency

One PID file per system per out-root, created atomically
(`O_CREAT|O_EXCL`).  A live process in the file refuses to start; a stale
file (dead process) is replaced, with a line in the run log.

## Layout

- Cells: `<out-root>/<system_id>/<lang>/<dataset>__<variant>.json`
  (atomic writes; default out-root `results/final/<split>/`).
- Tool baselines run one worker subprocess per (tool, language) batch in
  the environment AUDIT.md assigns to the tool
  (`tool_worker.py`); languages a tool does not support are listed and
  never scored as zero.
- Nothing here tunes anything on test data: thresholds are spec constants
  (SaT `-sm`: 0.25; student: from `student.json`, chosen on dev).

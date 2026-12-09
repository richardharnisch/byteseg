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

## Secondary evaluations (run_secondary.py)

`run_secondary.py` runs the paper's three side protocols for ANY
`run_eval.py` system spec, through exactly the segmenter `run_eval.py`
uses (`final_eval.parse_system` +
`final_eval.system_boundary_segmenter`, same thresholds), with the same
test-log discipline.  Library: `microsplit/secondary_eval.py`.

- **pairs** -- SaT's short-sequence protocol (`run_repro.py --mode pairs`):
  per (lang, dataset, variant), the evalset file `run_eval.py` would load
  (`final_eval.evalset_path` / `load_sentences`), scored with
  `sateval.score_pairs(lang, sentences, adapter, k=2, sample_pct=0.5,
  exclude_every_k=0)`; metrics `u` (mean pair F1), `u_acc` (perfectly
  segmented pairs), `n_pairs`.
- **tweets** -- the document-mode `short-sequences` files of `sr` and
  `sl` (one JSON array of sentences per line; both variants through
  `final_eval`'s variant-to-file mapping), scored with
  `sateval.score_documents` (exclude_every_k=0): per-document scoring,
  averaged `f1`/`recall`/`precision`, `acc` = perfectly segmented
  documents, `n_documents`.  Tweets have no dev split (the files exist
  only in the test tree) and the task refuses `--split dev`.
- **sepp** -- SEPP-NLG 2021 subtask 1 for en/de/fr/it on split
  `surprise_test` (`--split test`) or `dev`, following
  `scripts/sepp/run_sat_en_ted.py` exactly: one document per line of
  `text.txt` (`sepp_io.iter_docs`), the predicted segments mapped to
  token-end offsets with `microsplit.ud_text.segments_to_offsets`,
  official TSVs via `sepp_io.offsets_to_tsv` (temporary dir), the OFFICIAL
  scorer script run as a subprocess (label-1 row parsed:
  precision/recall/F1/support, 2-decimal as printed) plus the exact F1
  from the same label lists (`sepp_io.f1_positive` over the zip's gold
  TSVs and the written predictions).  `sepp_io.py` is loaded by file
  path (the SEPP scripts stay byte-identical).

**Segmenter adaptation.**  `run_eval.py`'s segmenter returns official
LABEL positions (cumsum of segment lengths, boundary at the first
character of the next segment, final position included) -- a convention
`sateval.SegmenterAdapter`'s int path does NOT expect (it wants
wtpsplit's last-character indices).  The adapter's wrapped callable
therefore returns the SEGMENTS obtained by cutting the text at the label
positions (`segments_from_label_positions`, with `evaluate_cell`'s own
normalization; the same re-segmentation the official scorer sees in the
main protocol), so the adapter passes them through unchanged and its
repair never fires.

**Cells** -- one JSON per cell, written atomically:
`<out-root>/<system_id>/<task>/<lang>/<dataset>__<variant>.json`
(SEPP: `<out-root>/<system_id>/sepp/<lang>/<split>.json`; default
out-root `results/final/secondary/<split>/`).  Each JSON holds the
system id and spec, task, lang, dataset, variant, split, evalset path
and sha256 (SEPP: `text.txt`'s, plus `sepp_split_dir`, `official_zip`
and its sha256), git commit, threshold, the protocol's metrics,
inference `seconds` (segmenter calls only, like `evaluate_cell`),
`segmenter_calls`/`segmenter_chars`, command line and model-file
provenance.

**Log discipline** -- the same one real log
(`results/final/TEST_LOG.jsonl`) via `final_eval.check_test_log` /
`log_has_event` / `log_test_access`, but the cell name is TASK-PREFIXED
(`en/pairs/ud__clean`, `sr/tweets/short-sequences__corrupted`,
`en/sepp/surprise_test`), so a secondary cell can never collide with a
main-protocol cell.  The real test tree is `data/sateval/evalsets` for
pairs/tweets and (for `--task sepp --split test`) the `surprise_test`
split of `data/sepp`: there `--test-log` is refused and every cell logs
`start` before evaluation and `done` after the cell JSON is written (the
log line's `f1` is the task's headline: `u` for pairs, the documents'
mean F1 for tweets, the official scorer's F1 for SEPP).  A (system,
cell) already in the log is refused; `--rerun-reason` is the only escape
(logged).  Synthetic roots carry their own log (`--test-log`, default
`<out-root>/../TEST_LOG.jsonl`, never the real one).  `--split dev`
never logs; tweets refuses dev.

**Resume** -- an existing cell JSON is skipped only if its system id,
task, cell and evalset sha256 match (and, on the real test tree, only if
the log holds its `done` line); anything else stops with an error naming
the field.  `--rerun-reason` re-evaluates and keeps the earlier file as
`<cell>.json.superseded-<UTC time>`.  `--dry-run` prints the cells and
the files they would read (and the log it would use) and runs nothing.

# PHASE1: the Phase-1 driver (labels, byte students, dev evaluation) (Q24)

One resumable job for the desktop: GPU teacher labels on the Phase-1
prefix view, byte-student training (the Q23 trainer), dev evaluation of
the exported students through the final-eval scorer, the candidate-recall
record, and a staged pull-back directory. Owned files:
`scripts/desktop/phase1.sh`, `scripts/student/phase1_label.py`,
`phase1_data.py`, `phase1_candidate_recall.py`, `phase1_required_data.py`,
`phase1_stage.py`, `export_byte_student.py`, `tests/test_phase1.py`,
`tests/test_triggers.py`, the `bytestudent:` system in
`src/microsplit/final_eval.py` / `scripts/final_eval/run_eval.py` /
`compare.py`, the no-space candidate rule in
`src/microsplit/triggers.py`, and this file.

## 1. The desktop commands

Stage the inputs first (section 4), then run ONE tmux session for the
whole chain (D11: the desktop is exclusive to its one heavy job):

```bash
# in the clone at the reviewed commit:
cd /home/richard/sat-cascade-src
.venv/bin/python scripts/student/phase1_required_data.py --check   # everything present?

tmux new -s phase1
bash scripts/desktop/phase1.sh results/phase1 \
  --commit <the reviewed sha> \
  --teachers "sat-3l-sm sat-12l-sm" \
  --ort-batch "sat-3l-sm=64,sat-12l-sm=<from bench_gpu>" \
  --label-chars 20000000 \
  --runs-file results/phase1/runs.txt \
  --threads 6 --corrupt-variant mosesne
# detach with Ctrl-b d; re-attach with: tmux attach -t phase1
```

Monitoring and resume (any kill, crash or reboot: re-run the same
command; finished units and phases are skipped):

```bash
tail -f results/phase1/driver.log        # phases, refusals, the EXIT line
tail -f results/phase1/mem.log          # every 30 s: ts, tree RSS KiB, RAM MiB, GPU MiB, GPU %
tail -f results/phase1/logs/train.log   # per-run trainer + export output
find results/phase1/state -name '*.done'    # progress markers
```

The runs file (one line per training run; the trainer resumes from
`last.pt` automatically, `--steps` must stay constant across legs):

```
# name size teacher steps batch window lr seed variant
byte-4x-v1   4x sat-3l-sm  12000 16 4096 1e-3   0 res
byte-4x-s1   4x sat-3l-sm  12000 16 4096 1e-3   1 res
byte-2x-v1   2x sat-3l-sm  12000 16 4096 1.5e-3 0 res
byte-4x-t12  4x sat-12l-sm 12000 16 4096 1e-3   0 res
```

Preflight refusals (before any work): more than 1.5 GB RAM in use,
another tmux session, GPU memory in use above 500 MiB, the clone not at
`--commit`, local changes under `src/` or `scripts/`.  `--force` skips
them (logged; not recommended), `--dry-run` prints every command without
running anything, `--smoke` runs the whole chain on tiny inputs in about
a minute on CPU (mock labels; the mechanics test
`tests/test_phase1.py::test_phase1_smoke_chain_end_to_end` runs it).

Per phase the driver writes `state/phase_<name>.done` markers (logs are
appended, so re-runs keep history), a memory line every 30 s
(`mem.log`: ISO time, the driver tree's RSS, RAM in use, GPU memory,
GPU utilisation), and one `EXIT rc=... phases=<last>` line at the end.

The dev phase writes per-student cells under `dev/cells/` (run_eval's
layout, system id = `bytestudent:<export dir>`), the candidate-recall
record `dev/candidate_recall.json` (section 6), and the stage phase
copies everything the lead pulls back into `stage/phase1/` (logs, state
markers, label plan, data JSONs + sha256 manifests, cut sidecars and
target-store `meta.json`, each run's `train_log.jsonl` / `dev_log.jsonl`
/ `best.json` / `best.pt` / export, the dev cell JSONs, the recall
record; NO corpus text, NO `probs.u8`, NO `last.pt`).

Comparing two students (or a student against a reference the lead
evaluated into the same cells root) on dev, with paired-bootstrap CIs:

```bash
.venv/bin/python scripts/final_eval/compare.py \
  --a bytestudent:results/phase1/runs/byte-4x-v1/export \
  --b fastsat:sat-3l-sm:s256:fp32 \
  --split dev --results-root results/phase1/dev/cells \
  --langs en de fr es ru pl it tr hi ko zh ja th ar fa he el vi fi ta \
  --variants clean mosesne --allow-partial \
  --out results/phase1/dev/compare_4x_vs_sat.json
```

(`--langs all` also works; `--variants` accepts `clean corrupted mosesne
moses` - the corrupted builds are named explicitly so both can be
compared.  `corrupted` is and stays the mosesne build, the released
benchmark's decision.)

## 2. Time estimate per phase (assumptions stated)

Numbers given to this task (measured on the desktop, 8 Dec): the fp32 GPU
teacher matches the CPU teacher (6 scripts, boundary agreement 1.0);
sat-3l-sm fp32 at ort batch 64 labels about 125,000 chars/s; batch 128
thrashes (5.8 GB VRAM) and 256 fails; sat-12l-sm fp32 sizing is being
measured by the lead ("expect several times slower").

| phase | estimate | assumptions |
|---|---|---|
| label (sat-3l-sm) | about 1 h | 20 languages x 20M chars = 400M chars at 125k chars/s = 53 min + about 30 s session start per (teacher, shard) process; one unit per language (20M << the 100M shards) |
| label (sat-12l-sm) | 3-6 h | the same chars at "several times" (3-6x) slower; --ort-batch from the lead's bench, NOT 64 |
| data | < 5 min | sha256 of about 0.9 GB inputs |
| train | about 1-3 h per 12k-step run at the 4x size | per step about 25.6 GFLOP (batch 16 x window 4096 x 195k MACs/byte) at an assumed 0.5-2 effective TFLOP/s on the 1660 SUPER's conv stack; the Q23 CPU reference is 12.1 steps/s for the pilot at batch 8 x 2048 on 2 busy cores; 12 dev evaluations (10 langs x 3 views) add about 6 min each at --eval-every 1000.  The GPU steps/s is NOT yet measured - bench_gpu's student step bench is the number to use; if a run does not fit, cut --steps, never edit them mid-run |
| dev | about 2-4 min per student | 20 langs x (ud, opus100, ersatz) x (clean, mosesne) cells, about 130k chars each, ByteFC at several hundred thousand chars/s on CPU with 6 threads |
| stage | seconds | copying about a few hundred MB (best.pt ~1-5 MB each, cells and logs are small) |

Total for 2 teachers + 4 runs: roughly 9-15 h, dominated by the sat-12l-sm
labels (cut to sat-3l-sm only, or lower --label-chars for it, if the
schedule needs it; the per-language char caps in the data JSON follow the
labels).

## 3. Memory per phase

| phase | host RAM | GPU VRAM | notes |
|---|---|---|---|
| label | about 2-3 GB per teacher process | about 1.5-2.5 GB at ort batch 64 (batch 128 thrashes at 5.8 GB; 256 fails) | ONE teacher model per process (GPU memory is NOT released between ONNX sessions in one process); the fp32 conversion is cached in ~/.cache/microsplit-fp32 (about 0.9 GB per model) |
| data | < 1 GB | - | sha256 streaming |
| train (4x, batch 16 x 4096) | about 3-4 GB: 1.4 GB trainer tensors + about 1.2 GB corpus (20 langs x 20M chars x about 3 bytes/char) + torch | about 2-3 GB incl. the CUDA context (BYTE_STUDENT.md section 7: 4x batch 16 x 4096 measured 1.4 GB RSS on CPU) | fp32 only; the trainer holds the viewed corpus in RAM |
| dev | < 1 GB per run_eval (CPU, --threads) | - | the byte student's ONNX is under 1 MB |
| stage | < 1 GB | - | |

The driver's own guard rails: the preflight refusals (section 1) and the
30 s memory log.  On a shared machine the whole driver can additionally
be launched under `prlimit --as=<bytes>` (children inherit it) - the
desktop run does not need it (D11: exclusive).

## 4. What the lead must stage (before preflight passes)

`scripts/student/phase1_required_data.py --check` lists every input with
its path relative to the clone and size, and exits non-zero naming what
is missing:

- the Phase-1 prefix view `data/corpus/p1_view/p1_view.json` and the
  corpus directory it points at (the corpus build writes the view;
  `--p1-view` overrides the location);
- UD v2.13 train + dev conllu of the benchmark treebank per language
  (`--ud-root`, default `data/sateval/external/ud/v2.13`).
  Thai has NO train and NO dev file (Thai-PUD is test-only): th trains
  web-only (the data phase logs it) and its dev evaluation uses the
  opus100 dev cells only;
- the devsets tree `data/sateval/devsets` (run Q25): ud, opus100, ersatz
  cells, clean + the corrupted builds; the dev phase reads clean +
  `--corrupt-variant` of ud and opus100 (ersatz and the other corrupted
  build are optional extras for the recall record);
- `data/sateval/evalsets/<lang>/` per Phase-1 language (plus its
  code-switching dirs): the D14 selection filter's input, read ONLY
  through `microsplit.devsets` (the hash-level filter) - the trainer's
  `--dev-filter require` (default) refuses to select a dev set without
  it;
- the teacher HF snapshots (sat-3l-sm at minimum; sat-12l-sm if used)
  and the clone's `.venv` (torch) - `PHASE1_PY` overrides the
  interpreter path;
- the runs file (section 1).

## 5. The byte student as an evaluated system (`bytestudent:<dir>`)

`export_byte_student.py <best.pt> <out_dir> [--threshold T]` writes
`model.onnx` (through `students.export_bytefc_onnx`, the timing path's
file) and `student.json` (arch, receptive field, threshold - default the
best dev threshold recorded in the checkpoint, variant, source
checkpoint sha256, parity numbers, best criterion/step), after checking
export parity (max |P_onnx - P_torch| < 1e-4 on synthetic byte rows) and
an end-to-end segmentation of invented multi-script text.

`run_eval.py --system bytestudent:<dir> --split dev` evaluates it through
the SAME ONNX inference path as the timing harness
(`students.StudentS3`'s `predict_proba`/`boundary_offsets` via
`byte_student.OnnxByteStudent`; the PyTorch model is rebuilt from arch
ONLY for the window plan - its weights are never run), writes cell JSONs
with the common schema (threshold, evalset sha256, per-block counts,
model file hashes - `tests/test_phase1.py::test_run_eval_dev_cell_schema_and_compare`),
and `compare.py` reads them (`--split dev`, `--variants clean mosesne`).

## 6. Candidate recall before/after the no-space script rule

`triggers.candidate_positions` now additionally proposes every position
between two adjacent characters of a script written without spaces (Han,
Hiragana, Katakana, Thai, Lao, Khmer, Myanmar, Tibetan; a 71-range table
generated from the Unicode script properties and pinned against them by
`tests/test_triggers.py`).  Measured by
`phase1_candidate_recall.py` on the DEVSETS cells (counts only; the
corrupted rows are the cells' own mosesne/moses builds):
`results/student/phase1_candidate_recall.json`.

Gold convention: official label positions (first character of every
sentence but the first); covered = the position itself is a candidate,
or the whitespace run before it starts at a candidate (a word gap maps to
exactly that position through the assembly).  Final text end is free.

| lang | dataset | variant | chars | gold | recall old | recall new | cand/char old | cand/char new |
|---|---|---|---:|---:|---:|---:|---:|---:|
| zh | ud | clean | 20,022 | 499 | 0.9920 | 0.9960 | 0.028 | 0.766 |
| zh | ud | mosesne | 18,346 | 499 | 0.0000 | 0.8437 | 0.008 | 0.896 |
| zh | ud | moses | 18,347 | 499 | 0.0000 | 0.8437 | 0.008 | 0.896 |
| zh | opus100 | clean | 80,466 | 1,990 | 0.7040 | 0.8940 | 0.039 | 0.776 |
| zh | opus100 | mosesne | 74,528 | 1,990 | 0.0106 | 0.7477 | 0.024 | 0.882 |
| ja | ud | clean | 20,148 | 506 | 0.9960 | 0.9980 | 0.026 | 0.820 |
| ja | ud | mosesne | 18,984 | 506 | 0.0000 | 0.8755 | 0.005 | 0.905 |
| ja | ud | moses | 18,995 | 506 | 0.0000 | 0.8755 | 0.005 | 0.904 |
| ja | opus100 | clean | 31,984 | 1,954 | 0.3199 | 0.9140 | 0.075 | 0.838 |
| ja | opus100 | mosesne | 29,561 | 1,954 | 0.0297 | 0.9360 | 0.021 | 0.917 |
| th | opus100 | clean | 68,188 | 1,938 | 1.0000 | 1.0000 | 0.063 | 0.923 |
| th | opus100 | mosesne | 81,432 | 1,938 | 1.0000 | 1.0000 | 0.221 | 0.773 |
| km | opus100 | clean | 76,188 | 1,299 | 0.0654 | 0.5512 | 0.069 | 0.597 |
| km | opus100 | mosesne | 98,060 | 1,299 | 0.0246 | 0.3641 | 0.307 | 0.591 |
| my | opus100 | clean | 45,096 | 563 | 0.0213 | 0.8206 | 0.060 | 0.868 |
| my | opus100 | mosesne | 55,864 | 563 | 0.0018 | 0.8472 | 0.257 | 0.723 |

Reading the table:

- The headline: on the corrupted dev cells the moses builds glue
  punctuation and spaces, so the OLD rule had recall **0.0000 on zh/ja
  ud mosesne/moses** - noisy recall was zero by construction exactly as
  STATUS.md recorded; the new rule makes it 0.84-0.88.  Thai's cells
  keep spaces between sentences (recall 1.0000 before and after), but
  the candidates per character jump from 0.06 to 0.92: the model can now
  also find boundaries INSIDE unpunctuated runs.
- The residual misses (zh/ja clean 0.4-0.2%) are positions whose
  preceding character is neither terminal punctuation nor a no-space
  script char (e.g. after a closing quote; the prolonged sound mark
  U+30FC is script Common and legitimately breaks runs).
- km opus100 clean sits at 0.5512: 45% of its sentence boundaries have a
  NON-Khmer character before them (Latin/digits/brackets - code-switched
  opus100 text).  This is the rule as specified (both neighbours must be
  in a no-space script); the km ersatz dev cells (monolingual) measure
  0.9877 under the same rule.
- Candidates per character rise to about 0.75-0.92 on no-space text
  (about 0.02-0.08 before).  Candidate extraction measured 2.5-3.0
  million chars/s on codeserver (about 13% of the ByteFC end-to-end
  time); the 73k chars/s speed-gate slices are all spaced languages, so
  the recorded speed checks are unaffected.

## 7. Not done / uncertain

- The CUDA paths (onnxgpu labels, --device cuda training) are untested
  on this machine (codeserver has no GPU); the label engine's CUDA path
  is Q17c's (byte-identical to CPU, parity-tested), the trainer's CUDA
  path is Q23's, and `tests/test_gpu_paths.py` covers the engine on the
  CPU provider.  The desktop `--smoke` (or `--label-engine onnx` on CPU)
  re-verifies the wiring in minutes before the real run.
- The training-steps/s on the 1660 SUPER is not yet measured for the
  byte family; the train-phase estimate in section 2 states its
  assumptions and should be replaced with bench_gpu's number.
- sat-12l-sm's `--ort-batch` must come from the lead's bench; the driver
  refuses to label with a teacher that has no explicit entry.
- The devsets tree was still being built by run Q25 when this was
  written (th/km/my have opus100 (+ersatz for km) cells; ersatz is
  optional for the driver).  The recall table used the cells present;
  `--check` names what is still missing for the full grid.
- The km opus100 clean recall (0.55) is a property of the specified
  rule on code-switched text, not a bug; if the lead wants more, the
  next candidate rule could add "position after any character when the
  NEXT character is Khmer/Myanmar script" - decide on dev data.

## Phase 2: all languages (Q35, D26)

D26: the final student covers every language of SaT's main benchmark.
The language set comes from the DEV tree `data/sateval/devsets` (one
directory per benchmark language, run Q25's build), never from the test
tree; the driver now drives all of them (the recipe still comes from the
Phase-1 runs).

- `scripts/student/benchmark_langs.py` is the one source of the three
  lists.  `benchmark_languages(devsets_root)`: the devsets directories
  holding at least one `*.jsonl`.  `training_languages(langs)`: the same
  minus the code-switching pairs - any name containing `-` (es-en,
  tr-de) is evaluation-only in SaT's benchmark: no corpus, no labels.
  `ud_dev_languages(langs, ud_root)`: the languages whose benchmark
  treebank (language_info.csv `ud`) has a `*-ud-dev.conllu`; a language
  WITHOUT a treebank is skipped, not an error (D26: web-only).  CLI:
  `--what all|train|uddev [--devsets-root DIR] [--ud-root DIR]
  [--langs ...]`, one space-separated line per list.
  Measured on this clone's trees (9 Dec): 81 benchmark languages, 81
  training (this devsets tree has no pair directories), 48 UD-dev; the
  other 33 have no UD dev split - 27 without a treebank at all (am az eo
  fy gu ha ig ka km kn ku ky mg mk ml ms my ne pa ps si te tg uz xh yi
  zu) and 6 with a treebank but no dev conllu (bn gl id kk sq th).
- `phase1.sh --langs all` expands through that CLI; the label phase (and
  through its plan the data phase) runs on the TRAINING languages, the
  train phase passes `--dev-langs` = the UD-dev languages computed over
  `--ud-root` (never hard-coded: the trainer's default, the data spec's
  languages, would crash building dev packs for the treebank-less
  languages), and the dev phase evaluates EVERY language (the pairs
  included whenever the dev tree holds their cells).  The driver logs
  `languages (D26): N benchmark, N training (pairs excluded), N UD-dev
  selection: ...` and refuses when the training or the UD-dev list is
  empty (no selection set means best.pt cannot be picked).
  `--label-chars-file <tsv>` is forwarded to the label phase.
- `phase1_label.py --label-chars-file <tsv>` (`lang<TAB>chars`, positive
  integers): a per-language budget overriding `--label-chars` for the
  languages it names (D26: caps by corpus availability, CORPUS.md
  tiers).  The phase labels min(cap, available corpus chars) and records
  what it got: a language with less text than its cap is not an error,
  an EMPTY one (0 chars in the view) refuses.  The cap is recorded per
  unit (`label_chars_cap` in the plan's units and the done markers) and
  per language (`label_chars_per_lang`, `chars_per_lang` in
  `label_plan.json`).
- `phase1_required_data.py`: a language without a treebank is reported
  `no UD treebank (web-only)` as an OPTIONAL item and never fails
  `--check` (its ud devsets cells are optional too, exactly like
  Thai-PUD's); genuinely missing inputs still fail the check.
- Tests: `tests/test_phase2_langs.py` (the three functions and the CLI
  on a synthetic devsets/UD tree: treebank+dev, treebank without dev,
  no treebank, a pair, a cell-less directory, a root-level manifest
  file), plus in `tests/test_phase1.py`:
  `test_phase1_required_data_webonly_language`,
  `test_phase1_dry_run_langs_all` (the pair gets no corpus/label work
  but is evaluated in the dev phase; `--dev-langs` is exactly the UD-dev
  set), `test_phase1_smoke_webonly_lang_and_label_chars_file` (the whole
  chain on CPU, mock labels, a web-only language and a caps file) and
  `test_phase1_label_refuses_empty_language`.

Uncertain / not done here: this clone's devsets tree holds the 81
main-table languages, so the pairs do not enter `--langs all` yet;
when a tree with pair cells is used, the dev phase hands them to
run_eval.py, whose language gate (`resolve_langs`, the 85 SaT codes)
currently refuses a code-switching name - extending LANGS_85 (or
evaluating the pairs separately) is the lead's call, since src/ and
scripts/final_eval/ are byte-identical in Q35.

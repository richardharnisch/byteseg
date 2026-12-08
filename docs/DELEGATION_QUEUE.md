# Delegation queue (ready to dispatch)

Written by the lead orchestrator on 8 December 2026 while the delegation
provider returned HTTP 402. Each entry is a complete specification for one
GLM-5.3 subagent. Dispatch in this order; entries in the same wave touch
disjoint files and may run in parallel. Tick an entry off in
`docs/STATUS.md` when its result has been reviewed.

Shared rules for every entry (paste into each delegation):

- Repository: `~/sat-cascade` (branch `main`). Read `BRIEF.md` Sections 6,
  7 and 9, `PLAN.md`, and the files named in the entry before editing.
- Python: `.venv/bin/python` (main env). Run tests with
  `OMP_NUM_THREADS=1 nice -n 15 .venv/bin/python -m pytest -q <files>`.
  Another CPU-heavy job may be running: never start long or heavy
  processes, never kill processes you did not start, never kill by name.
- Forbidden: `git push`, `git commit`, `git reset`, `git checkout` of
  other files, deleting or overwriting files under `results/` or `data/`
  (except where the entry says so), changes outside the owned files,
  network calls except where the entry says so, remote model APIs.
- Report: files changed (with a one-line purpose each), the exact
  commands run and their real output (test summary lines), and anything
  not done or uncertain.

## Wave 1 (critical path; parallel)

### Q1. Fix `savez_atomic` (unblocks G0c)

Objective: G0c (the decisive experiment) stops in the teacher phase for
`es` because `scripts/distill0/_common.py:savez_atomic` passes a temp name
ending in `.tmp` to `np.savez_compressed`, which appends `.npz`; the
following `os.replace` of the `.tmp` path raises FileNotFoundError.
`scripts/distill0/blocks.py` uses the same helper.

Read: `scripts/distill0/_common.py`, `scripts/distill0/teacher.py`,
`scripts/distill0/blocks.py`, `results/distill0/logs/teacher_clean.log`
(the traceback), `results/distill0/DISTILL0.md`.

Owns: `scripts/distill0/_common.py`, a new test file
`tests/test_distill0_savez_atomic.py`.

Do: write through an open binary file handle (or a temp name that ends in
`.npz`), keep the atomic replace, keep the function signature; check
every other atomic-save helper in `scripts/distill0/` and
`src/microsplit/distill0.py` for the same pattern and list them (fix only
those in owned files; report the others). Delete the stray file
`data/distill_pilot/targets/es/corr_train_map.npz.tmp.npz` (the only
deletion allowed).

Accept: the new test writes and reloads an npz through `savez_atomic`
(compressed and uncompressed if both are supported), checks that no
`*.tmp*` file remains, and checks that an exception during writing leaves
no partial target file; `pytest tests/test_distill0_savez_atomic.py
tests/ -k distill0` passes. Do NOT launch G0c; the orchestrator launches
it.

### Q2. `compare_released.py`: released-file stem and base models

Objective: gate G0a compares our reproduction with the authors' released
per-language results. The released files for the -sm models are named
`sat-sm-3l.json` and `sat-sm-12l.json` (and `sat-1l-sm.json`); our result
keys use `sat-3l-sm` etc. Corrupted cells exist only in the base-model
files (`sat-1l.json`, `sat-3l.json`, `sat-12l.json`).

Read: `scripts/sateval/compare_released.py`, `results/sateval/SATEVAL.md`,
`data/sateval/wtpsplit_repo/wtpsplit/evaluation/evaluation_results/main/`
(list the files and their key structure), `results/sateval/repro/subset10_main.json`
(read only; a job is appending to it).

Owns: `scripts/sateval/compare_released.py`, its test (new file
`tests/test_compare_released.py`).

Do: add `--released-stem` (default: a documented mapping from our model
names to the released file stems), support the corrupted dataset keys of
the base-model files (find their exact key names in the JSON), and print
per-model: number of cells compared, max |delta|, the share of cells
within 0.5 F1 points, and the 10-language macro ours vs released, per
variant (clean, corrupted). Write a machine-readable JSON summary with
`--out`.

Accept: test on a small synthetic released file; then run
`.venv/bin/python scripts/sateval/compare_released.py --results
results/sateval/repro/subset10_main.json --model sat-3l-sm` and paste the
output.

### Q3. Asset fixes: `refs/main`, LINDAT URLs

Objective: offline model loading (`HF_HUB_OFFLINE=1`) fails for models
downloaded by commit hash because `refs/main` is missing; two LINDAT
downloads return 404 (`ud-treebanks-v2.10.tgz`, handle 11234/1-4611, and
the UDPipe 2.5 model `polish-pdb-ud-2.5-191206.udpipe`).

Read: `scripts/setup/fetch_assets.sh`, `SETUP.md`,
`results/setup_codeserver/setup_chain.log` (the 404),
`results/setup_codeserver/verify.log`.

Owns: `scripts/setup/fetch_assets.sh`, `SETUP.md` (asset section only),
the checksum manifests it reads.

Do: after a pinned `hf_snapshot` download, write `refs/main` with the
pinned sha only if the Hub's current `main` equals it, otherwise write
nothing and print a warning; find the current LINDAT URLs (network allowed
for this) and update them; download the Polish UDPipe model and verify its
checksum against the manifest (if the manifest has no entry, add it and
say so).

Accept: `HF_HUB_OFFLINE=1` load of `segment-any-text/sat-3l` config works
after the section runs; `fetch_assets.sh verify` shows the UDPipe model
OK; paste both outputs.

### Q4. Paper: enable the bibliography

Objective: `paper/main.tex` keeps `\bibliography{references}` commented
out; 25 cited keys are undefined in the PDF.

Owns: `paper/main.tex` (bibliography lines and the hidden smoke test only).

Do: enable the bibliography; keep `\nocite` smoke test hidden; compile
with `cd paper && latexmk -pdf main.tex`.

Accept: `grep -c 'undefined' paper/main.log` is 0; report the page count
(`pdfinfo paper/main.pdf`) and the content-page count (pages before the
references).

## Wave 2 (after Wave 1)

### Q5. `views.py` part (a): real Moses view text

Objective: Phase 1 trains the student on corrupted views whose
corruption equals SaT's benchmark corruption (Moses punctuation removal
without HTML escaping, plus lowercasing), with targets mapped from the
clean view.

Read: `scripts/sateval/build_evalsets.py` (the corruption pipeline that
produced `data/sateval/evalsets/*/*-corrupted-asr-mosesne.jsonl`),
`src/microsplit/student_data.py` (the consumer and its expected
interface), `docs/reviews/code/2026-12-08_partial_builders.md` items 7 to
9, `docs/STATUS.md` (the 01:40 entry: the Moses corruption is not a pure
character deletion: Korean CJK gluing, Hindi combining marks, `@-@`
restored to `-`, dot runs shifting a space, currency symbols gluing to the
next token, NFKC expansions, apostrophe tokens surviving in en, fr, it).

Owns: new `src/microsplit/views.py`, new `tests/test_views.py`.

Do: `make_view(text, kind, lang)` for kinds `clean`, `nopunct_lower`,
`moses_lower`, `lower`, `moses_nopunct`, where the Moses kinds call the
exact same functions as `build_evalsets.py` (import them, do not
reimplement). Return the view text and nothing else in this part.

Accept: for 5 languages including ko and hi, `make_view` on the clean
evalset sentences reproduces the corresponding `-corrupted-asr-mosesne`
evalset sentences exactly (test); paste the counts.

### Q6. `views.py` part (b): clean-to-view mapping

After Q5. Owns the same two files. Map every NON-SPACE character of the
view text back to a clean-text index by a casefolded greedy subsequence
scan (assert success; NFKC expansions map to one clean index; spaces stay
unmapped); provide `map_clean_probs_view(clean_probs, view_text,
clean_text)` returning per-view-character targets, taking the maximum over
the clean positions that fold into one view character. Tests: monotone
mapping, every mapped character casefolds to its source, sentence-final
targets land on the last kept character, the ko and hi cases above.

### Q7. Final-eval driver changes

Items 1 to 6 of `docs/reviews/code/2026-12-08_partial_builders.md`.
Owns `src/microsplit/final_eval.py`, `scripts/final_eval/*`,
`tests/test_final_eval.py`.

### Q8. Student data changes

Items 7 to 9 of the same review, after Q6. Owns
`src/microsplit/student_data.py`, `scripts/student/build_blocks.py`,
`tests/test_student_train.py`.

## Wave 3 (CPU work, one at a time, after G0a and G0b)

- int8 per-channel export of sat-12l-sm (`scripts/speed2/quantize_sat.py`)
  for the point-B frontier; dev-set accuracy check against fp32.
- G0a base-model referee run (`run_repro.py --models sat-1l sat-3l`, same
  10 languages, corrupted cells): no code needed once Q2 is done.

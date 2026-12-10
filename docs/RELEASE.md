# RELEASE: pre-release checks and checklist (Q28)

Written 8 December 2026 (Q28). The definition of done (BRIEF section 9)
requires that the repository stays private, that no secret is committed
in any commit of the history (not only the tip), and that the paper is
anonymous for ARR review. This document describes the four checks that
make those properties checkable by one command, their current results
on the real repository, and the release checklist.

## One command before release and before submission

```bash
bash scripts/release/check_all.sh
```

It prints one summary line per check and exits non-zero if any fails.
The full reports go to the terminal (JSON on stdout, human summary on
stderr) and, for a failing check, to a log file whose path is printed.
Heavy commands run under `nice -n 19`; expect roughly 3.5 to 8 minutes,
almost all of it in the secrets scan (5.4k blobs, 1.85 GB of content).

## A. `scripts/release/check_secrets.py`

Scans every blob reachable from any ref (`git rev-list --objects
--all`, each blob once) for credential patterns, in every commit of
the history, not only the tip. Blobs larger than 20 MB are skipped but
listed. The rules:

| rule | what it matches |
|---|---|
| `private_key` | `-----BEGIN ... PRIVATE KEY-----` blocks |
| `github_token` | `ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`, `github_pat_` tokens |
| `hf_token` | `hf_` + 30+ alphanumerics |
| `sk_key` | `sk-`, `sk-ant-`, `sk-proj-` style keys |
| `assigned_secret` | long base62 values in `*_API_KEY` / `*_TOKEN` / `*_SECRET` / `password`-style variables (OpenAI/Anthropic/Mistral-style keys, also the "config.toml with keys" case) |
| `aws_key` | `AKIA`/`ASIA`/`ABIA`/`ACCA` + 16 |
| `url_credentials` | a URL whose authority holds `user:password` before `@` |
| `filename:...` | login files by name: `.env`, `.netrc`, `id_rsa*`, `*.pem`, `*.p12`, `auth.json`, `credentials.json`, `.credentials.json` |
| `corpus_text` | tracked files under `data/corpus/` that contain corpus text (JSON `text`/`content`/`body` records or raw natural-language text, raw or zstd/gzip/xz/bzip2-compressed); the corpus is not redistributed, and a corpus file that cannot be decoded is reported as well (fail closed) |

Secret values are never printed: every excerpt is the first 4
characters of the matched value followed by `***`. Each finding shows
the rule, the path, the line, the blob sha, the commit that introduced
it, and whether the blob is in HEAD. Informational sections (never
affect the exit code): the 20 largest blobs, files over 50 MB in HEAD,
and the skipped large blobs.

```bash
.venv/bin/python scripts/release/check_secrets.py            # JSON to stdout
.venv/bin/python scripts/release/check_secrets.py --json r.json
.venv/bin/python scripts/release/check_secrets.py --repo DIR  # e.g. a clone
.venv/bin/python scripts/release/check_secrets.py --no-commits  # faster
```

Exit status: 0 clean, 1 non-allow-listed findings, 2 operational
error. Runtime on this repository: about 210 s (5,375 blobs, 5,371
scanned, 1.85 GB).

### Allow-list

`scripts/release/secrets_allowlist.json` is a JSON array; each entry
needs the blob sha, the rule name and a reason:

```json
[{"blob": "<40/64-hex sha>", "rule": "github_token",
  "reason": "reviewed: fake token in a test fixture"}]
```

A finding is suppressed only when both blob and rule match an entry;
stale entries are reported. The list is empty: nothing has been
reviewed yet. Only the lead adds entries after reviewing the finding
(the report's masked excerpt plus the file and line are enough to
decide; never paste the full value into the reason).

## B. `scripts/release/check_anonymity.py`

Scans every `.tex`, `.bib` and `.sty` file under `paper/` (recursive)
and `paper/main.pdf` for:

- the owner's names and handles (`Richard`, `Harnisch`,
  `richardharnisch`), case-insensitive, word-bounded (`Richardson`
  does not match `Richard`);
- e-mail addresses (masked in the report);
- the GitHub repository URL (github.com URLs naming the owner's
  handle or the repository);
- `/home/` paths (and `/Users/`, the same leak on macOS);
- machine names (`codeserver`, `DESKTOP-<id>`);
- "our previous work"-style self-citation phrasing, flagged for
  review;
- `\author` content other than the ACL anonymous default (empty,
  "Anonymous ...", or the template's placeholder block that acl.sty
  replaces in review mode);
- an acknowledgements section;
- the PDF metadata (Author, Creator, Producer, Title, ... via
  `pdfinfo`, falling back to `pypdf`): a non-anonymous Author or any
  identifying value is a finding;
- the PDF text (`pdftotext`, falling back to `pypdf`), page by page.

```bash
.venv/bin/python scripts/release/check_anonymity.py
.venv/bin/python scripts/release/check_anonymity.py --paper-dir DIR
```

Every finding is printed as `file:line` (for the PDF text,
`file:p<page>`). Exit status: 0 clean, 1 findings, 2 operational
error. There is no allow-list: anything it reports must be resolved in
the paper or explicitly accepted by the lead (record the decision
under "Open findings" below). Runtime: under 1 s.

## C. `scripts/release/check_private.py`

Makes exactly the two unauthenticated HTTPS requests the release
process allows (`https://github.com/richardharnisch/sat-cascade` and
`https://api.github.com/repos/richardharnisch/sat-cascade`; no token,
no cookie, no git credentials). GitHub answers 404 to an anonymous
request for a private repository and 200 for a public one. Prints
`PRIVATE (404 to anonymous)` or `PUBLIC` and exits 1 if public (2 if
the answer could not be determined). Runtime: about 1 s.

## D. `scripts/release/check_all.sh`

Runs A, B, C and the paper number check
(`scripts/paper/check_numbers.py`), one summary line each, and exits
non-zero if any fails. The log of a failing check is kept and its path
printed.

## Current results (8 December 2026, HEAD `0830a271ee`)

A snapshot: the paper and results were being edited by other tasks on
the same day, so re-run the gate before relying on these numbers.
`scripts/release/secrets_allowlist.json` is empty, so every finding
below is live. Nothing was fixed or rewritten; the findings are listed
for the lead.

### A. check_secrets: FAIL, 8 findings (0 allow-listed)

Scanned 5,375 blobs (5,371; 4 skipped over 20 MB), 208.2 s.

| # | rule | where | blob | commit | in HEAD | excerpt |
|---|---|---|---|---|---|---|
| 1 | `assigned_secret` | `data/distill_pilot/corpus/ko/train.txt:1` | `8b293fdd47da` | `a585c2202d` | yes | `f5a2***` |
| 2 | `assigned_secret` | `data/distill_pilot/raw/ko.jsonl:874` | `c276d768b01b` | `a585c2202d` | yes | `f5a2***` |
| 3 | `corpus_text` | `data/corpus/samples/smoke1/ru.fw2-00000.jsonl.zst:1` | `efbdeed4ad6c` | `286d36640b` | yes | `Добр***` |
| 4 | `corpus_text` | `data/corpus/samples/smoke1/ru.fw2-00001.jsonl.zst:1` | `81be938c2253` | `286d36640b` | yes | `- Вы***` |
| 5 | `corpus_text` | `data/corpus/samples/smoke1/tr.fw2-00000.jsonl.zst:1` | `dff93e2efd5b` | `286d36640b` | yes | `Epil***` |
| 6 | `corpus_text` | `data/corpus/samples/smoke1/tr.fw2-00001.jsonl.zst:1` | `3a8d276e93d4` | `286d36640b` | yes | `EPDK***` |
| 7 | `corpus_text` | `data/corpus/samples/smoke1/xh.fw2-00000.jsonl.zst:1` | `78ea4da8fa84` | `286d36640b` | yes | `INKC***` |
| 8 | `corpus_text` | `data/corpus/samples/smoke1/xh.fw2-00001.jsonl.zst:1` | `e757a1160f9e` | `286d36640b` | yes | `D'An***` |

Informational: no file over 50 MB in HEAD; the 20 largest blobs are 15
to 23 MiB (results JSONs and the Russian-Taiga training views); the 4
skipped blobs are `results/runs/pilot-aug/dev_probs.json` (23.2 MiB),
`results/pilot/eval/micro_cnn.json` (22.7 MiB),
`results/runs/pilot-aug-smoke/dev_probs.json` (22.5 MiB) and
`results/pilot/eval/aug.json` (22.3 MiB), all in HEAD.

### B. check_anonymity: FAIL, 15 findings

Scanned 21 source files (19 tex, 1 bib, 1 sty) and `main.pdf` (7
pages; metadata: Author and Title empty, Creator `LaTeX with
hyperref`, Producer `pdfTeX-1.40.25`). No GitHub URL, no e-mail, no
`/home/` path, no self-citation phrasing, and the PDF metadata is
clean.

| rule | where | excerpt |
|---|---|---|
| `acknowledgements` | `paper/acl_latex_example.tex:343` | `\section*{Acknowledgments}` |
| `author_field` | `paper/acl_latex_example.tex:69` | template placeholder tokens (commented example block) |
| `machine_name` | `paper/numbers.tex:29`-`39` (11 lines) | `codeserver` |
| `identity` | `paper/references.bib:403` | `Richard` (cited author "Richard Zens", Moses toolkit paper) |
| `identity` | `paper/main.pdf:p4` | `Richard` (the same "Richard Zens" citation rendered in the references) |

### C. check_private: PASS

```
github.com status: 404  api.github.com status: 404
PRIVATE (404 to anonymous)
```

### D. check_all: FAIL (A and B red, C and the number check green)

```
[check_secrets] FAIL 8 finding(s) (0 allow-listed)
       details: /home/richard/.hermes-sat-cascade/cache/scratch/release_check_check_secrets_taqQQN.log
[check_anonymity] FAIL 15 finding(s)
       details: /home/richard/.hermes-sat-cascade/cache/scratch/release_check_check_anonymity_PV9lAM.log
[check_private] PASS the repository is private
[check_numbers] PASS All paper numbers match the committed result files.
RESULT: FAIL at least one release check failed
```

Exit status 1 (A and B have findings). Wall time of the whole gate:
136 s with a warm page cache (the standalone cold secrets scan took
208 s; runtimes are indicative, the machine is shared).

## Lead's decisions on the findings below (8 Dec 2026, 19:50 UTC)

1. and 2. **Allow-listed with reasons** in
   `scripts/release/secrets_allowlist.json` (8 blobs). The two
   `assigned_secret` hits are a sample key printed in a public Korean
   Rails tutorial (Copycopter initializer) inside the pilot's scraped web
   text: not a credential of this project, and never tested (found
   credentials are never used). The six `corpus_text` hits are FineWeb-2
   (ODC-By) smoke fixtures. Nothing is deleted (BRIEF section 6: no
   deletion of earlier results, no history rewrite). **For the owner
   before any public release:** decide whether `data/distill_pilot/` and
   `data/corpus/samples/` are published; the history keeps them either
   way, so a public release would be a fresh export of the tree, not the
   private repository itself.
3. **Rule refined:** machine names are checked outside TeX comments (the
   rendered paper is what reviewers see; `codeserver` is a generic host
   name in the provenance comments of `numbers.tex`).
4. **Rule refined:** the identity rule checks the full name, the surname
   and the handle; the first name alone matched a cited author.
5. **Scope refined:** TeX sources are `main.tex` and the files it inputs;
   the template example file is not part of the submission.

After these changes `check_anonymity.py` reports 0 findings (19:42 UTC).

## Open findings (as reported by Q28 before the lead's decisions)

From check A (all in HEAD, so a `git rm` + release note would remove
them from the tip, but the history keeps them; the release is a
private hand-over, not a public archive):

1. `data/distill_pilot/{corpus/ko/train.txt,raw/ko.jsonl}` contain a
   quoted Ruby configuration snippet inside scraped Korean web text:
   `config.api_key = "f5a2..."` (32 characters, masked above). It is a
   tutorial-style key in public web text, almost certainly not a live
   credential, but it IS a secret-shaped string committed in two
   tracked files. Decide: remove the quoted snippet from the corpus
   files and re-derive, or verify the key is dead (e.g. against the
   service's docs) and allow-list both blobs with the reason.
2. The six `data/corpus/samples/smoke1/*.jsonl.zst` files contain real
   FineWeb-2 document text (about 100 k characters per language,
   Russian, Turkish, Xhosa). The corpus is not redistributed, so
   tracked corpus text is a release-policy question, not a licensing
   hole per se (FineWeb-2 is ODC-By). Decide: keep the smoke samples
   as committed test fixtures and allow-list the six blobs, or stop
   tracking them. They are also reachable in the history regardless.

From check B (the paper itself is anonymous; the PDF author block
renders "Anonymous ACL submission", metadata is clean, and no finding
names the owner):

3. `paper/numbers.tex:29`-`39` mention the machine name `codeserver`
   in the provenance comments of the hardware macros
   (`% results/hardware/codeserver.json: ...`). The rendered PDF does
   not contain the string (the macros' values are used, the comments
   are not), but ARR gets the source. `numbers.tex` is generated by
   `scripts/paper/make_numbers.py`, so the fix, if wanted, belongs
   there (e.g. record the hardware file without the hostname) or the
   finding is accepted as a non-identifying generic host name.
4. `paper/references.bib:403` and `paper/main.pdf:p4`: the cited author
   "Richard Zens" (Koehn et al. 2007, Moses) matches the owner's first
   name. This is a third-party citation, not an identity leak. The
   check flags any `Richard` by design (the owner's first name is the
   specified pattern); either accept the finding as reviewed noise or
   have the check refined (e.g. skip author fields in `.bib` and
   reference pages) with the decision recorded here.
5. `paper/acl_latex_example.tex` is the official ACL template example
   file, not part of the compiled paper (`main.tex` does not input
   it). It contains the template's `\section*{Acknowledgments}`
   example (line 343) and a commented multi-author block (line 69)
   whose placeholder tokens ("ninth tenth ...") the author rule does
   not know. Decide: exclude the template files from the submission
   source tarball (they are documented in `paper/TEMPLATE_SOURCE.md`),
   or refine the check's file scope, or accept the two findings.

The two `assigned_secret` findings and the six corpus findings are
allow-listable in `scripts/release/secrets_allowlist.json` once
reviewed; check B has no allow-list by design.

## One-command reproduction (Q38)

`scripts/release/reproduce.sh` reproduces the paper's main table and
the speed table from a RELEASED model directory (a `package_model.py
--byte-student-dir` output), with no access to training data or
checkpoints.  Five steps, each one a committed tool; the script only
wires them together:

```bash
OMP_NUM_THREADS=1 nice -n 15 bash scripts/release/reproduce.sh MODEL_DIR \
    --out "$TMPDIR/repro" \
    [--langs all | en de ...] [--threads-list 1 4] \
    [--evalsets-root PATH] [--split test|dev] [--skip-speed]
```

1. `run_eval.py` evaluates the model on the benchmark (all 81
   main-table languages by default; ud, opus100, ersatz; clean and
   corrupted) into `<out>/cells`, single-threaded.  On the test split
   the evalsets are read through a per-file symlink alias
   `<out>/evalsets` of `--evalsets-root` (same files, same sha256), so
   the run keeps its OWN test-access log `<out>/TEST_LOG.jsonl` and
   never appends to the repository's one real log
   `results/final/TEST_LOG.jsonl`.  `--split dev` reads the devsets
   tree instead (variants clean + sacrene, the name the committed dev
   cells use for the adopted corrupted build), reads no test data and
   writes no log.
2. the reproduced cells are compared with the committed cells of the
   same student, looked up by the packaged model.onnx's sha256 among
   the committed exports (`results/phase2/exports/*` for the test
   split; `results/phase1/runs/*/export`, the diag exports and
   `results/speed2/bytestudents/*` for dev) and the committed cell
   trees whose model sha and threshold match: per-cell F1 difference,
   the number of cells identical to 4 decimals, macro difference.  No
   matching export is reported honestly ("compared with NOTHING"),
   it is not a failure.
3. `compare.py` compares the reproduced cells with the committed
   `fastsat:sat-3l-sm:s256:fp32` cells of
   `results/final/<split>` (claim margins -0.5 clean / -1.0 corrupted)
   and the report prints the clean and corrupted main-table rows
   (student, SaT, difference with 95% CI).
4. unless `--skip-speed`: `run_timing.py --preset paper --bytestudent`
   times the model into `<out>/timing` (threads 1 and 4 by default) and
   the report prints the speed-table rows - student chars/s at each
   thread count and the speed-up over the committed optimized SaT
   records of `results/speed2/timing_d31` at the same thread counts -
   with a WARNING: the SaT records were measured on the paper's
   machine; both records' `machine` fields are printed side by side.
5. `<out>/REPRODUCTION.md` holds all of the above; the exit code is 0
   only if every step ran.

Guards (reproduce_report.py `preflight`, before anything runs): `--out`
inside `results/final` or inside the real test tree is refused; a
release directory whose student.json sha256 map disagrees with its
model.onnx is refused; `--split dev` refuses an evalsets root inside
`data/sateval/evalsets`.

Run times (measured on the source machine, 2026-12-10, single-threaded
evaluation): the dev smoke below took 87 s wall for 2 languages
(8 cells, no ersatz on the dev tree) including the comparison; the
81-language test split evaluates about 40 M characters, roughly
50-60 min, plus 2-5 min of bootstrap in step 3.  The speed step adds
roughly 15 min under run_timing's steady-state protocol (a 3-minute
preheat per configuration) and must run on an idle machine (its own
load gate waits, and no timing under the owner's quiet-hours cap is
valid).  Plan for 1 to 1.5 hours without `--skip-speed`.

Benchmark data: the reproduction does NOT rebuild the benchmark.  Pass
`--evalsets-root` pointing at an existing build of the SaT evaluation
suite (SETUP.md): a fresh clone already carries
`data/sateval/evalsets` in git (per-file sha256 in
`data/sateval/evalsets/MANIFEST.json`; the OPUS100/TED-2020 sources
are re-acquired by `scripts/sateval/build_evalsets.py` if the tree must
be rebuilt), and `data/sateval/devsets` for `--split dev`.  An external
build works too - any tree with the benchmark layout
`<root>/<lang>/<dataset>__...` files is accepted, and on the test split
it is evaluated through the alias, so its provenance (the evalset
sha256 recorded in every cell) is checked against the committed cells
by steps 2 and 3.

Dev smoke (verified 10 Dec 2026, HEAD `bae79fe0`, the Phase-1 hash
student as a stand-in - the final students do not exist yet):

```bash
OMP_NUM_THREADS=1 nice -n 15 bash scripts/release/reproduce.sh \
    "$TMPDIR/q38/model" --out "$TMPDIR/q38/out" --split dev \
    --langs en de --evalsets-root data/sateval/devsets --skip-speed
```

Result: 8 cells evaluated (4 missing evalsets: no ersatz on the dev
tree), all 8 reproduced cells equal to the committed Phase-1 dev cells
to 4 decimals (in fact identical F1s, max |difference| 0.0000 points),
the clean and sacrene main-table rows against the committed SaT dev
cells, `REPRODUCTION.md` written, exit 0.

PyTorch weights (Q40): the brief ships the student "as ONNX and
PyTorch weights with a model card", so the byte mode takes an optional
`--byte-checkpoint best.pt` - the trainer's `best.pt` the export was
made from.  The packager verifies it BEFORE writing anything (the
sha256 the export's student.json records under `source_checkpoint`; an
export without that record is verified by parity instead: the checkpoint
rebuilt through `byte_student.load_checkpoint` vs the packaged
`model.onnx` on a fixed multilingual text, at the export's own
tolerance of max |sigmoid difference| < 1e-4 - a mismatch refuses) and
ships it as `pytorch_model.pt`: the state dict, the `ByteStudentConfig`
fields as a plain dict and the threshold matching the release's
`student.json`, nothing else, so it loads with
`torch.load(..., weights_only=True)` via
`byte_student.load_release_weights(path) -> (model, threshold)` (needs
torch, i.e. the `[research]` extra; the model card gains a "PyTorch
weights" section with a loading example).  `config.json` records its
sha256 + size under `"files"` like the other files, but the torch-free
inference package never reads it: `Segmenter.load` verifies only
`model.onnx` (and `student.json` when present), so a release without
the file - a package built without the flag - is byte-identical to
today's.  Tests: `tests/test_release_weights.py` (6 tests).

## Release checklist (BRIEF section 9 item 5, plus the items these
checks gate)

Section 9 item 5 (Artefacts): Section 8 complete; `pip install .` and
the reproduction command tested in a fresh clone.

- [ ] Model packaged with `scripts/release/package_model.py` (fp32
      and int8 students with config, tokenizer and model card),
      written OUTSIDE the repository (e.g. `$TMPDIR/models`).
- [ ] Model card TODO fields (training data, results, licence) filled.
- [ ] Licence decided (compatible with SaT's MIT and the training
      data terms; `docs/ARR_CHECKLIST.md` B2 TODO).
- [ ] `pip install .` works in a fresh clone of the released tree.
      `scripts/release/fresh_clone_check.sh MODEL_DIR` does the whole
      check and exits 0 on PASS. It clones origin, makes a new venv
      without the research extras, runs `pip install .`, then runs the
      installed `microsplit split --offsets` on a multilingual sample.
      The output must equal the in-tree segmenter's byte for byte.
      - PASS on 9 Dec 2026, 19:27 UTC, clone `0b32c2f`, with the
        Phase-1 hash student packaged by `package_model.py` (67.9 MB;
        13 sentences; numpy 2.5.5, onnxruntime 1.32.0, tokenizers
        0.23.3).
      - PASS again on 10 Dec 2026, 06:35 UTC, clone `c9c78b8`, with the
        same student packaged with `--byte-checkpoint` (PyTorch weights
        included; 13 output lines). Log:
        `~/sat-cascade-staging/drafts/fresh_clone_2026-12-10.out`.
      - Repeat it with the final packaged model.
- [ ] The one-command reproduction ("One-command reproduction (Q38)"
      above) passes in that clone on the final packaged model: run
      `scripts/release/reproduce.sh MODEL_DIR --out DIR` (test split,
      `--evalsets-root` at the clone's benchmark build, see the section
      for the run time) and require exit 0 with every reproduced cell
      equal to its committed cell to 4 decimals, the clean and corrupted
      main-table rows, and the speed-table rows with the machine
      warning, all in `<out>/REPRODUCTION.md`.  Verified on DEV data
      with the Phase-1 hash student as a stand-in (10 Dec 2026, 8 of 8
      cells identical to 4 decimals, exit 0); repeat on the test split
      with the final students.
- [ ] Release checks green: `bash scripts/release/check_all.sh`
      (A secrets, B anonymity, C private, paper numbers). PASS on
      10 Dec 2026, 02:04 UTC (0 secrets findings, 22 allow-listed;
      anonymity 0; private; numbers match); repeat on the final tree.
- [ ] BRIEF section 9 item 6: all tests pass; everything committed and
      pushed; repository still private (C); `docs/STATUS.md` and
      `HANDOFF.md` describe the final state; no secrets committed (A)
      with every finding allow-listed with a reason or removed from
      the tip.

## Notes and uncertainties

- The 20 MB scan cap means the four 22-23 MiB results JSONs were not
  pattern-scanned (they are listed). If the release should be
  paranoid about them, inspect them manually or lower
  `MAX_SCAN_BYTES`.
- The secrets scan reads 1.85 GB of blob content; expect ~210 s idle,
  more under load (it runs at `nice -n 19`).
- `check_private.py` reports INDETERMINATE (exit 2) on network errors
  or unexpected statuses (e.g. API rate limiting): re-run before
  treating that as a result.
- Tests: `tests/test_release_checks.py` (16 tests) plants fake
  secrets in old commits of synthetic repositories and checks the
  masking, the allow-list, the filename rules, the size reporting and
  the corpus-text rules; the anonymity tests use synthetic LaTeX and
  hand-crafted PDFs; check C is tested offline through its
  status-to-verdict mapping. No test touches the network.

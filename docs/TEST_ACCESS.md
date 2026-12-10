# Test-set access log (no-test-influence record)

Every time any test text was read by this project: what read it, why,
which systems were involved, and whether anything we trained or selected
could have been influenced. The rule (BRIEF Section 6): model, threshold
and checkpoint selection on dev data only; each final configuration is
evaluated on the test sets once, logged.

From the first final evaluation on, `results/final/TEST_LOG.jsonl` is the
machine log (one `start` and one `done` line per system and cell, with git
commit, command line and evalset sha256; `scripts/final_eval/README.md`).
This file records everything before that, and any test access outside
`run_eval.py`.

Started 8 December 2026, 12:15 UTC, from the repository history, run logs
and `docs/STATUS.md`.

## A. Model evaluations on test data

| # | When (UTC) | What | Systems | Test data | Used for | Influence on our models |
|---|---|---|---|---|---|---|
| A1 | before 7 Dec (previous phase) | speed study | released SaT models (sat-1l/3l/12l-sm, several strides and precisions) | UD 2.19 test cuts (`results/speed/bench_text.json`, 10 treebanks, clean and `nopunct_all_lower`) | defined the operating points' reference F1 (98.8 / 71.0 at point A) and sat-1l-sm's noisy 53.4 (`results/speed/tables.md`) | reference numbers only; they describe SaT, not a model we train |
| A2 | 7 Dec, previous phase | distill0 smoke run | A0 = released sat-1l-sm; A1 = a smoke-scale fine-tune of it (20 training steps; `results/distill0/SMOKE.md`) | the same UD 2.19 test cuts (`results/distill0/smoke/eval/`) | checked that the harness reproduces the speed study's numbers (A0: 97.59 / 53.41, equal to `results/speed/tables.md`); A1 was scored once by the same smoke run | no later setting is documented as following from the A1 smoke numbers. From D1 (8 Dec 07:54) G0c and every student choice use dev data only (`docs/STATUS.md` D1); the G0c test phases run only behind `D0_EVAL_TEST=1` and are not run |
| A3 | 8 Dec 01:24 | `run_eval.py` validation run, `--out-root results/final/validation/` | released sat-1l-sm (`wtpsplit:sat-1l-sm`) | started on `data/sateval/evalsets/en/ud.jsonl` (clean); the process died during the first cell | pipeline check | none: no result was written (`results/final/validation/wtpsplit_sat-1l-sm.run.log`), SaT model only. This path is what review R1 M1 found; since `e37e886` the real test tree always logs to the real log |
| A4 | 8 Dec 01:52 to 11:29 | gate G0a, reproduction of SaT's published numbers | released sat-1l-sm, sat-3l-sm, sat-12l-sm | SaT benchmark test sets for 10 languages: UD v2.13, OPUS100, Ersatz, clean and corrupted; TED-2020 corrupted cells before D4 dropped TED (7 languages each for sat-1l-sm and sat-3l-sm, 3 for sat-12l-sm) (`results/sateval/repro/subset10_main.json`, 185 cells) | harness validation against the authors' released numbers (G0a) | SaT models only; compared with published numbers, not used to choose anything of ours |
| A6 | 8 Dec from 16:30:33 UTC (`results/sateval/repro/referee_sat3l.log`) | G0a corrupted-half referee (D3) | released base model sat-3l (not -sm) | SaT benchmark corrupted test sets (ud, opus100, ersatz `-corrupted-asr`) for the 10 G0a languages, once with the `mosesne` and once with the `moses` corruption build (`results/sateval/repro/referee_sat3l_{mosesne,moses}.json`) | decides which corruption build matches SaT's released base-model cells (D3) | SaT model only, compared with SaT's published numbers; no student is involved; the decided variant defines the corrupted benchmark and the training views before any student is evaluated on test data |
| A7 | 8 Dec 11:30 to 15:40 UTC (G0b, `results/speed2/timing/`) and 8 Dec about 16:40 to 17:00 UTC (Vibe run q23 `--speed-check`, `results/student/byte_speedcheck/`) | speed timing only | G0b: released SaT models, our fast SaT pipeline and the subword and byte students; q23: three untrained byte students | the 10 frozen clean timing slices (`results/speed/bench_texts`, about 200k characters of UD 2.19 test cuts, as in A1) | characters per second | no accuracy is computed on these texts; only throughput, which does not depend on the content's labels |
| A10 | nights from 9 Dec about 01:00 UTC (after the SaT dev references; no new language after 06:40 UTC; resumes the next night), lead, codeserver (`test_refs_night.sh`, log `results/final/test_refs.log`) | final, logged test evaluation of the SaT references (D22) | fastsat sat-3l-sm s256 fp32 (accuracy reference of operating point A), fastsat sat-3l-sm s256 int8pc (speed reference), fastsat sat-12l-sm s256 fp32 (operating point B); configurations fixed by D2, D13 and D17 before any student exists | all 81 main-table languages, ud/opus100/ersatz test files, clean and corrupted (= the sacrene files, D19/D22), through `run_eval.py --split test` (one TEST_LOG.jsonl start/done entry per cell) | the paper's main table and the final paired comparison with the student; nothing is selected on them |
| A9 | 8 Dec from 19:40 UTC (dispatch), Vibe run q26b | G0a corrupted half under the `sacrene` build (sacremoses, no escaping), after A8 used 26 cells | released base model sat-3l only, threshold 0.025 | the corrupted test cells of the 10 reproduction languages (ud, opus100, ersatz; 28 cells) in the new `-corrupted-asr-sacrene` files | which corruption build defines the benchmark (D19) | SaT model only, compared with SaT's published numbers; no student is involved |
| A8 | 8 Dec from about 18:30 UTC, Vibe run q26 | G0a corrupted-half investigation (D16) | released base models sat-3l and sat-1l only, threshold 0.025 | corrupted test cells of hi, ko, ru (and others as needed, at most 40 cells) of ud, opus100, ersatz, in the existing `-char`/`-moses`/`-mosesne` files and in experimental rebuilds (`results/sateval/q26/`) | which corruption rule reproduces SaT's released corrupted cells | SaT models only, compared with SaT's published numbers; no student is involved |
| A11 | 9 Dec from 16:32 UTC, lead, codeserver (`par_eval.sh test ... toolstest`, log `results/final/tools_test.log`; pauses during timing blocks) | final, logged test evaluation of the common tools (BRIEF Section 4 baselines) | blingfire, Punkt (pretrained), syntok, segtok, razdel, anySeg, nnsplit, spaCy sentencizer / xx_sent_ud / senter, PySBD, UDPipe 1, Stanza, Ersatz: each with its fixed released configuration, over the languages it supports (coverage files) | all 81 main-table languages, ud/opus100/ersatz test files, clean and corrupted, through `run_eval.py --split test` (one TEST_LOG.jsonl start/done entry per cell) | the paper's baseline rows and the student-vs-tool comparisons on test | none: tools are fixed baselines; no student setting is chosen on them (the decision of BRIEF Section 9 item 1 uses dev cells only, D34) |
| A12 | 9 Dec, queued behind A11 on codeserver (`secondary_refs3.sh`; the earlier launchers `secondary_refs.sh` and `secondary_refs2.sh` were stopped while waiting, before any cell; log `results/final/secondary_refs.log`) | final, logged secondary evaluations of the SaT accuracy reference | fastsat sat-3l-sm s256 fp32 (configuration fixed by D2/D13/D22) | SEPP-NLG 2021 surprise test (en/de/fr/it, official scorer), the sr/sl short-sequence (tweet) files, sentence pairs of the 81 main-table languages (`run_secondary.py --split test`, one TEST_LOG.jsonl start/done entry per cell) | the paper's secondary results (short sequences, SEPP) | none: SaT reference only; no student setting is chosen on them |
| A5 | 8 Dec, Vibe run q10 | TED-2020 referee check | released SaT -sm models (earlier G0a cells and released files) | TED-2020 corrupted test cells | whether the corrupted benchmark variant matches the authors' (D3) | SaT models only |

## B. Test text read without any model

| # | When | What | Why | Influence |
|---|---|---|---|---|
| B1 | built 27 Nov 2026 20:26 (previous phase; `built_at` in `index.json`) | decontamination index (`data/corpus/decontam/`, hashes of every evaluation sentence, document and 13-gram; sources in `sources.json`) | to remove evaluation text from all training data | test text is only excluded; the index holds hashes, no text |
| B2 | 8 Dec, Vibe runs q5 and q6 | the corruption and view code was checked against the benchmark's own corrupted files (40,463 test sentences, 20 files) | to prove our training-time corruption is SaT's exactly | text processing only; no model was run, no setting chosen from scores |
| B3 | 8 Dec, Vibe run q11 | UD dev vs test overlap assertion (hash comparison) | to guarantee dev selection data contains no eligible test sentence | hashes only |
| B4 | 8 Dec 13:15 UTC, lead | Thai test files (ud, opus100, ted2020, clean and corrupted): counts of sentences eligible for the exact-sentence hash and long enough for a 13-gram, under the word and the character rule | decontamination coverage (D12) | counts only; no text printed or stored |
| B5 | 8 Dec 16:21 to 16:27 UTC, lead | decontamination index rebuilt from all benchmark files (D12); Thai self-check (every eligible Thai ud and opus100 test sentence measured as a document) | rebuild with Thai at character level | hashes and counts only |
| B6 | 8 Dec about 16:24 UTC, lead | normalized exact-sentence overlap of UD 2.19 dev (14 treebanks) with every benchmark file of the 10 G0a languages | review R2 M2 (D14) | counts per treebank; the first 60 characters of up to 2 overlapping sentences per treebank were printed to the lead's session (dev sentences that are also test sentences) and are not used for any choice |
| B10 | 8 Dec 20:51 to 21:11 UTC, Vibe run q30 (logged afterwards by the lead, 22:45 UTC: the dispatch did not log it) | Chinese-GSDSimp and Japanese-GSD UD v2.13 test conllu read to cut two speed slices (`results/speed/bench_texts/{Chinese-GSDSimp,Japanese-GSD}__clean.txt`, same cut rule as the 10 existing slices) | CJK throughput for the speed table (BRIEF Section 4) | timing input only; no model output on them was scored or used for any choice |
| B11 | 9 Dec from 07:00 UTC at the earliest (planned for the night of 8 Dec; postponed before it read anything because of the owner's quiet hours), lead (codeserver) | the 12 speed slices (`bench12clean`) and the latency prefixes timed through the SaT frontier (`run_timing.py --preset final-batchsweep`, then `--preset final-reduced`; `results/speed2/timing_final/`) | the paper's speed table and the tuned batch per model and thread count | timing only: offsets are produced and discarded, nothing is scored |
| B8 | 8 Dec from 21:38 UTC, lead | D20 self-check: every th, km and my benchmark sentence (all files of `data/sateval/evalsets/{th,km,my}`) measured with the v2 index under the run rule, embedded between invented filler, plus the standalone measure for sentences shorter than 38 normalized characters | prove the D20 run rule still flags copied benchmark sentences before any th/km/my text is sampled | counts per file and length class only, no text |
| B9 | 8 Dec from 21:38 UTC, lead | coverage of the new `-corrupted-asr-sacrene` files (D19, built after the v2 index) by the v2 index: share of their normalized sentences whose exact-sentence hash is already in the index, per language | decide whether the index needs a rebuild for the sacrene variant | counts per language only, no text |
| B12 | 9 Dec from about 00:30 UTC, lead (codeserver, `envs/corpus`, one thread, `nice -n 19`) | recall self-audit of the v2 decontamination index under the current rules (D12 + D20, `DECONTAM_RULES`): `scripts/corpus/recall_audit.py --files-per-source 2000 --sents-per-file 20 --seed 0 --out results/corpus/recall_audit_v2.json`; reads every file of the index's three sources (`data/v219/*/{dev,test}`, `data/sepp/*/{dev,test,surprise_test}`, `data/sateval/evalsets/*/*.jsonl`), samples up to 20 sentences per file and measures each as a standalone document | the paper's decontamination recall figure (appendix), replacing the audit on the v1 index under older rules (R4, lead's response to M2); the macros take the `sateval` source (the benchmark), fixed before the run | counts only (the output holds no text); no model, no selection |
| B7 | 8 Dec 16:34 UTC, lead | structure of the one unflagged eligible Thai opus100 sentence after B5 (fragment and pair lengths only, no text) | explain the self-check miss (R2 minor 2) | none |

## C. Rules from here on

- Student selection, thresholds, checkpoints, arms and hyperparameters:
  dev data only (UD dev splits, held-out web dev text).
- The gates' and the claim's decision rules were fixed before the results
  they decide (`docs/STATUS.md` D1, D9, and the gate table).
- Each final configuration (three seeds of the main student, the SaT
  references, the tool baselines) is evaluated on the test sets once
  through `scripts/final_eval/run_eval.py`; reruns need a logged reason
  and keep the earlier result.
- Any other test access is added to this file the same day.
- `scripts/release/reproduce.sh --split test` (Q38) evaluates a released
  model on the test sets through a symlink alias of the evalsets and logs
  to `<out>/TEST_LOG.jsonl`, not to `results/final/TEST_LOG.jsonl`. It
  exists to reproduce an already-logged final configuration in a fresh
  clone, never to select anything. Each such run is added to section A,
  with its `<out>/TEST_LOG.jsonl` committed under `results/release/`, the
  same day. Its test runs on 9 December used synthetic evalsets only
  (`tests/test_reproduce.py`); the dev smoke read dev data only.

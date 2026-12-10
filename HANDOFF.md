# Handoff: state of the project

Updated 10 December 2026, 21:00 UTC. The owner decided item 8 (option 1,
the Pareto-frontier paper). The paper has been reframed and has had two
review rounds on the new framing (rounds 3 and 4, two reviewers each).
The release checks pass. One owner decision remains open: item 5, on
G0a's corrupted half, which BRIEF Section 9 item 2 needs.
The previous hand-off, written 7 December 2026, is in
[docs/archive/HANDOFF_2026-12-07.md](docs/archive/HANDOFF_2026-12-07.md).

Read in this order:
1. This file.
2. [OWNER_ACTION_NEEDED.md](OWNER_ACTION_NEEDED.md): what only the owner
   can do. Item 5 (G0a) is the open decision; item 8 is answered.
3. [docs/STATUS.md](docs/STATUS.md): the decision log (D1 to D43 and the
   dated entries of 10 December), the gates, and the Vibe spend.
4. [SETUP.md](SETUP.md) and [docs/RELEASE.md](docs/RELEASE.md): a fresh
   clone, the package and the reproduction command.

## 1. Goal and outcome

The goal was a multilingual sentence segmenter at least ten times faster
than SaT on CPU, end to end, at non-inferior accuracy on SaT's benchmark,
written up as an ACL 2027 short paper (ARR deadline 4 January 2027) with
release artefacts.

That goal was not reached. On 9 December the owner chose option A
(OWNER_ACTION_NEEDED items 6 and 7): a speed-accuracy paper. Option A
rested on a 20-language student that clearly beat Punkt on clean dev
text. The final 81-language student ties Punkt on dev and loses to it on
test by 1.0 to 1.7 points.

On 10 December the owner answered item 8 with option 1, recorded in BRIEF
Section 9 item 1 and STATUS D43. The paper claims that the student lies
on the speed-accuracy Pareto frontier for text without punctuation, on
the 81-language benchmark, with each system compared on the languages it
supports. The paper says that this framing was adopted after the test
results. Title: "A Byte-Level Sentence Segmenter on the Speed-Accuracy
Frontier for Text without Punctuation".

## 2. Final results

The final model is a byte-level dilated CNN with a 67 MB table of hashed
byte n-gram embeddings (`p2-hash-t3l`), distilled from sat-3l-sm targets
on 81 languages and trained with three seeds. Each seed got one logged
test evaluation (`docs/TEST_ACCESS.md` A13, `results/final/TEST_LOG.jsonl`).

Test, 81 languages, student minus SaT sat-3l-sm (fp32), macro F1 points
with 95% CIs (`results/final/compare/p2-hash-t3l-s<k>__vs__sat-3l-sm_fp32.json`):

| Seed | Clean | Without punctuation and casing |
|---|---|---|
| 0 | -9.17 [-9.32, -9.01] | -20.58 [-20.83, -20.33] |
| 1 | -9.83 [-9.98, -9.67] | -20.41 [-20.64, -20.17] |
| 2 | -9.33 [-9.48, -9.18] | -20.85 [-21.12, -20.58] |

The seed means are 82.03 clean and 44.72 without punctuation, against
SaT's 91.47 and 65.33.

Against the 14 common segmenters, each compared on the languages it
supports (`results/final/compare/tools/`):
- Clean text: the student beats 7 in every seed (blingfire, nnsplit,
  PySBD, segtok, spaCy sentencizer, spaCy xx_sent_ud, syntok). It loses
  to 6 (Ersatz, Punkt, razdel, spaCy senter, Stanza, UDPipe). anySeg is
  a loss in seeds 0 and 1 and a tie in seed 2.
- Without punctuation: it beats every tool except nnsplit.

Speed of the released seed 0 (`results/speed2/timing_d31/`, D31
protocol, Intel Core i7-1195G7):
- 1 thread: 106,628 characters per second, 15.5 times the optimized SaT
  (sat-3l-sm, stride 256, int8, best batch; 6,860 chars/s);
- 4 threads: 225,340 characters per second, 17.9 times (SaT 12,575);
- the int8 student is as accurate on dev (-0.04) but about three times
  slower, so fp32 is the headline.

**The frontier** (`paper/figures/pareto_corrupted.json`,
`paper/numbers.tex`, Pareto section). Without punctuation, on 1 thread,
in every seed:
- the 9 faster systems (7 rule-based tools, spaCy senter and
  xx_sent_ud) are 36.89 to 45.97 points less accurate, with every CI
  above 35.65;
- the more accurate ones are all slower: sat-3l-sm with 8-bit weights
  (+20.19 to +20.63 points, 15.5 times slower), sat-3l with 8-bit
  weights (+12.26 to +12.70, 17.6 times) and NNSplit (+5.67 to +6.86 on its 9 languages, 2.2 times;
  2.5 times when the student is timed on NNSplit's own slices);
- sat-1l-sm is slower and less accurate.

On clean text the claim does not hold: anySeg, Punkt, razdel and spaCy
senter are both faster and more accurate on their languages.

Against SaT's smallest model, sat-1l-sm with 8-bit weights (a post-hoc
comparison of the logged cells), the student's clean F1 differs by -0.63
to +0.03 over the seeds. Without punctuation it is 2.5 to 2.9 points
better, at 5.3 times the speed on 1 thread (5.6 on 4).

Stride check (D29, dev): SaT's default stride 64 against our 256 gives
+0.07 clean and +0.97 without punctuation. The paper reports this in
Appendix C and Limitations.

Development ablations are in `results/phase1/g1/` and the paper's
appendix:
- the hashed table is the largest effect: +3.96 clean and +16.34 without
  punctuation, and +3.71 to +4.53 and +15.13 to +16.72 over three seeds;
- the corrupted views carry the accuracy without punctuation (-32.30
  without them);
- depth for width (+2.03 clean) and a quarter of the data (-1.68 clean,
  -5.87 without punctuation).

D42: the first data-size runs dropped views instead of data. They are
not cited; the corrected reruns are abl-data25v and abl-data50v.

## 3. Machines

- **codeserver** (this machine): evaluation, speed timing, the paper and
  the repository. Timing runs only in the 07:00 to 20:30 UTC window, alone
  on the machine (D31).
- **desktop** (`dsh`, `dpush`, `dpull`; the owner's PC, WSL2, GTX 1660
  SUPER with 6 GB): teacher labelling and training. Its clone is
  `/home/richard/sat-cascade-src`; the ablations run in the worktree
  `/home/richard/sat-cascade-abl`. It sleeps from 22:00 to 07:00 UTC:
  never start anything there in that window. `dpull` copies directories
  only; single files go through `fpull.sh` (scratch), which checks
  sha256.

## 4. Where things are

- Paper: `paper/main.pdf`, built from `paper/main.tex`. Generated
  tables, figure and macros come from `paper/tables_config_final.json`
  (`scripts/paper/make_tables.py`, `make_figures.py`, `make_numbers.py`);
  `scripts/paper/check_numbers.py` checks every number.
- Reviews: `docs/reviews/paper/` (rounds 1 and 2 on the earlier
  framing; rounds 3 and 4 on the reframed draft, with two reviewers each,
  GLM-5.3 and Mistral Large 4; each review has the lead's response).
  Round 4 found no new major issues and confirmed every round-3 major as
  resolved.
- Release package (prepared, not published):
  `~/sat-cascade-staging/release/p2-hash-t3l-s0-fp32/`, holding the ONNX
  model, the PyTorch weights (`pytorch_model.pt`), `config.json` and the
  model card `README.md`. Built by `scripts/release/package_model.py`
  from `results/phase2/exports/p2-hash-t3l-s0` and the checkpoint in
  `~/sat-cascade-staging/ckpt/`.
- ARR checklist answers: `docs/ARR_CHECKLIST.md`.
- Release checks: `scripts/release/check_all.sh` (secrets, anonymity,
  privacy, numbers). The fresh-clone `pip install .` and the reproduction
  command are recorded in `results/release/` (both PASS, 10 Dec).

## 4b. Checks at hand-off

The paper builds with latexmk with no undefined references, in 4
content pages (Limitations starts on page 5). `check_numbers.py` passes,
also on a `git archive` export. The full suite `scripts/run_all_tests.sh`
passes. Review rounds 1 to 4 are filed under `docs/reviews/paper/`,
with every major point resolved. The release checks pass (secrets,
anonymity, privacy, numbers). The fresh-clone install and the
reproduction command were rerun on the final tree (`results/release/`).

BRIEF Section 9 holds except item 2. G0a's clean half passes, but its
corrupted half misses the tolerances: the authors' corruption build
cannot be rebuilt exactly (OWNER_ACTION_NEEDED item 5). For that reason
the hand-off marker `~/sat-cascade-staging/HANDOFF_DONE` has not been
created; it waits for the owner's answer to item 5.

Optional before camera-ready: a CPU measurement of WtP, which round 3
asked for and which the paper names as not measured.

## 5. What the owner must still do

See `OWNER_ACTION_NEEDED.md`:
- item 5: accept G0a as met by the clean half plus the documented
  corrupted discrepancy (recommended), or ask SaT's authors for their
  corrupted files;
- item 2: OpenReview profiles, the service contributor and the ARR
  submission itself;
- item 3: confirm the licence (MIT) and the AI-assistance wording (two
  `% TODO(owner)` comments in `paper/sections/ethics.tex`, not typeset);
- publish the repository and the model if and when the paper is
  accepted.

## 6. Working rules

- Select on dev only. Each final configuration gets one logged test
  evaluation: `results/final/TEST_LOG.jsonl`, `docs/TEST_ACCESS.md`.
- Time only on an idle machine, end to end, with warm-up and the median
  of the repetitions.
- Kill only the process IDs you started. Never overwrite or delete
  earlier results: move invalid ones aside as `*.invalid-<time>`.
- The repository stays private. The owner publishes.
- Every number in the paper is a macro generated from a committed result
  file.

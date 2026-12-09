# Owner action needed

Written 8 December 2026 by the lead orchestrator. Item 6 (added 9
December) is answered (decisive runs first). Item 0 is resolved.
Item 1 is no longer needed (update below). Item 2 is needed before the
submission on 4 January 2027 and does not block the work before it.

## 0. RESOLVED (owner decision, 8 December 2026): delegation provider out of credits

**Resolution.** The owner decided that subagents run as headless Mistral
Vibe Code runs (Vibe 3.2.1, alias `glm-5-3-max` = GLM-5.3 at maximum
thinking), billed against the owner's Vibe allowance, instead of Hermes
`delegate_task`, whose traffic Mistral bills against the exhausted API
allowance since 1 December. `BRIEF.md` Section 1 was updated accordingly
(command template, spec and run directories, budget rule: stop and ask at
an estimated USD 200 per calendar month; at most 3 runs at once). The
orchestrator records every run's estimated cost in the "Vibe spend" table
of `docs/STATUS.md`. No owner action is left for this item.

The original request follows for the record.

**What.** Credits on the Mistral account that serves the subagent model
`zai-glm-5-3` (Hermes `delegation.provider: mistral`). Every subagent call
now fails with:

    HTTP 402: API budget exhausted. Mistral reported that billing, credits,
    or account entitlement is exhausted for zai-glm-5-3.

A one-word probe delegation at 01:25 UTC failed the same way, so this is
not a transient error of one task.

**Why it blocks.** The orchestrator does not write code; all implementation
goes to these subagents, and the BRIEF forbids changing the delegation
model or provider. Three pipeline builders died mid-task (final evaluation
driver, training views, asset setup); their partial files are on disk,
uncommitted and unreviewed.

**Steps.**

1. Add credits or raise the budget limit at https://console.mistral.ai/billing
   for the account whose key Hermes uses in `~/.hermes-sat-cascade`.
2. Nothing else is needed: the session retries delegation periodically and
   resumes on its own once a probe succeeds. If you prefer a different
   provider or model for subagents, that is your decision (it changes the
   BRIEF); write it here.

**Meanwhile.** Work that needs no new code continues. Update 01:55 UTC:
the decisive experiment (gate G0c) stopped on a one-line bug in a
committed helper (`savez_atomic`, details in `docs/STATUS.md`); fixing it
needs a subagent, so G0c also waits for the credits. The SaT reproduction
(gate G0a) runs instead from committed scripts; setup scripts download
the remaining assets; the orchestrator writes the paper's prose sections
that do not depend on results.

## 1. Snellius access (GPU and CPU)

**Update 8 December, 20:22 UTC: no longer needed for the paper's claim;
nothing to do unless you want it for later work.** The main line is now
a byte-level student (`docs/STATUS.md` D13) of about 0.2 million
parameters, far smaller than the subword students this request was sized
for. On the desktop's GTX 1660 SUPER the fp32 teachers label 131,000
(sat-3l-sm) and 36,000 (sat-12l-sm) characters per second with outputs
identical to the CPU teacher (D15). Labelling 20 million characters for
each of the 81 benchmark languages therefore takes about 3.5 hours with
sat-3l-sm and about 12.5 hours with sat-12l-sm, and one training run of
the student takes a few hours, so three seeds fit easily before 18
December. If you already filed the SURF request, it can stay open or be
withdrawn as you prefer. The original request follows for the record.

**What.** A Snellius project with GPU and CPU access: about 50,000 SBU and
500 GB of project space.

**Why.** The full-scale version of the paper's claim (85 languages, about
10 billion characters of teacher labels from sat-12l-sm, student training,
three seeds) needs a GPU. This machine has none. Without access, the paper
can still make a CPU-trained claim, but on fewer languages and less data,
and it must say so.

**Steps.**

1. Open the SURF servicedesk form "Direct institute contract" and log in
   with your UvA credentials.
2. Tick both "Snellius GPU" and "Snellius CPU" (GPU access is not given by
   default).
3. Request 50,000 SBU and 500 GB of project space. The budget and its
   justification are in `reports/Tenfold faster sentence segmentation.md`,
   Section 6 (estimate: 14,000 to 26,000 SBU).
4. The UvA ICT coordinator approves the request.
5. Once access exists, give this machine a way to reach Snellius: an SSH key
   for this machine registered on your SURF account, and the machine's
   network whitelisted if SURF requires it. Tell the session where the key
   is; it will not use any other credentials it finds.

## 2. ARR submission requirements (deadline 4 January 2027, AoE)

Checked against the official pages on 8 December 2026
(aclrollingreview.org/cfp, /sustainable-reviewing-2026, /qualifications;
2027.aclweb.org/calls/main).

**What.**

1. **OpenReview profiles for every author**, complete, with ORCiD (and DBLP
   or ACL Anthology links if available). Since October 2026, adding a
   co-author by email only is no longer accepted.
2. **A qualified service contributor** for the submission. Since October
   2026, ARR guarantees review only for submissions that name one;
   others enter a lottery and may be desk rejected. The contributor:
   - must qualify under ARR's rules: PhD holders or postdocs/faculty with
     at least 2 publications in major CL venues (ACL, EMNLP, NAACL, EACL,
     COLING, CoNLL, TACL, CL, LREC, ...) or Findings; doctoral students or
     industry researchers with at least a Master's degree with at least 3;
   - may be an author or a non-author, and vouches that the paper is ready
     for a top-tier venue (acts as nominator);
   - agrees to review five papers (or meta-review eight) per nominated
     paper, and may serve for at most two submissions per cycle;
   - must submit the registration form within 48 hours after the
     submission deadline.
3. **The submission itself.** The session prepares the PDF, the
   Responsible NLP checklist answers and the metadata. You submit them.
   Nothing is uploaded or published by the session.

**Why.** Without the service contributor, the paper may not be reviewed at
all, whatever its quality. Arranging one takes time; please start early.

**Steps.**

1. Create or complete your OpenReview profile (ORCiD included), and decide
   the author list.
2. Choose the service contributor (for example your supervisor or a
   qualified co-author) and confirm that they will not be named on more
   than two submissions in the January 2027 cycle.
3. Let the session know the decision by adding a note to this file; the
   paper stays anonymous either way.

## 3. Later (no action now)

Publishing the model, the package, the code or a preprint is yours to do
once the paper is ready; the session only prepares these artefacts.

Before submission (added 9 December, 07:08 UTC; none of these blocks the
work, the session continues with the defaults in brackets):

- **Licence of the released model and code.** The repository's `LICENSE`
  is MIT (as SaT). The student is trained on FineWeb/FineWeb-2 (ODC-By
  1.0) and UD training splits, some of whose treebank licences exclude
  commercial use. Decide the model licence and whether the non-commercial
  treebanks stay in the final training mix. [Default: MIT for code and
  model; the model card lists the data terms; the paper's ethics section
  keeps a `TODO(owner)` until you decide.]
- **AI-assistance statement.** `paper/sections/ethics.tex` ("AI
  assistance") and `paper/ARR_CHECKLIST.md` (item E1) say that AI
  assistants wrote most of the code and drafted the text under the
  authors' direction. Confirm or edit against ACL's current policy.
- **Public export of samples.** Whether `data/distill_pilot/` and
  `data/corpus/samples/` (short web-text excerpts) go into any public
  release. [Default: excluded.]
- **ARR checklist.** `paper/ARR_CHECKLIST.md` holds draft answers with
  section pointers; the session fills its `TODO(results)` items as results
  arrive.

## 4. Codex sign-in expired (does not block; added 8 December, 11:52 UTC)

**What.** `codex exec` on codeserver fails with "Your access token could
not be refreshed. Please log out and sign in again." (log:
`~/sat-cascade-staging/codex/runs/r1-stats-review.log`, 11:50 UTC). The
session may not touch login files, so it cannot sign in itself.

**Steps (only if you want Codex back as a reviewer).** On codeserver run
`codex logout` and then `codex login` with your ChatGPT account.
Re-checked 9 December, 08:32 UTC: `codex login status` prints "Logged in
using ChatGPT", but every `codex exec` still fails with the same refresh
error, so a fresh `codex logout` / `codex login` is needed.

**Meanwhile.** Independent reviews run through Vibe on a different model
family than the code's author: Mistral Large 4 reviews code written by
GLM-5.3 (`docs/STATUS.md`, decision D8). If Codex comes back, the paper's
second review round uses it as a third model family.

## 5. Reproduction gate G0a: corrupted half cannot be met (decision; does not block the claim; added 9 December, 04:41 UTC)

**What.** BRIEF Section 9 item 2 asks for SaT's published numbers within
G0a's tolerances (every table within 0.3 macro F1 points, at least 90% of
languages within 0.5, clean and corrupted). The clean half passes for all
three models (largest macro difference 0.05; 10 of 10 languages within
0.5). The corrupted half does not, and cannot be made to by the session:

- The authors built the corrupted ("-corrupted-asr") test files with a
  Moses tokenizer wrapper whose version is not recorded anywhere public.
  We tried the Perl Moses tokenizer with and without HTML escaping and
  sacremoses without escaping. The closest build (sacremoses, no escaping) gives
  sat-3l a corrupted macro of 61.18 against the published 60.40 (+0.78),
  with 4 of 10 languages within 0.5. Most of the gap is three cells:
  Hindi (UD -3.79, OPUS-100 +9.44 points), Korean OPUS-100 (+3.22),
  Russian OPUS-100 (+2.46). Every cell is in the paper's appendix table
  (`paper/tables/repro.tex`); the evidence is in `docs/STATUS.md`
  (G0a row, D16, D19) and `results/sateval/compare/`.
- The project's own comparisons are unaffected: SaT and the student are
  scored on the same rebuilt files, so their paired differences are valid.
  The paper says this and claims reproduction of the clean half only.

**Decision needed (one of):**

1. Accept item 2 as met by the clean half plus the documented,
   cell-by-cell corrupted discrepancy and its cause. (Recommended: nothing
   else the session can do will close it.)
2. Ask the SaT authors (an external contact, so only you can) for their
   corrupted test files or the exact tokenizer wrapper and version. If
   they answer before about 20 December, the session rebuilds the files,
   reruns the 28 corrupted cells (about an hour), and re-checks G0a.
   Options 1 and 2 can run together.

**Meanwhile.** Nothing waits on this. The session proceeds as under
option 1 and switches if you choose option 2.

## 6. DECISION NEEDED: the first student fails G1 by a wide margin (added 9 December, 11:51 UTC; blocks the primary claim if leg 2 also fails, about 16:30 UTC)

**What happened.** The first Phase-1 byte student (byte-4x-t3l: 4x the
pilot's cost, sat-3l-sm targets, 20 languages, 20M characters each,
12,000 steps) was evaluated on dev against fastsat sat-3l-sm stride 256
(20 languages, UD/OPUS100/Ersatz, paired block bootstrap; D32 in
`docs/STATUS.md`, files in `results/phase1/g1/`):

| text | student | SaT sat-3l-sm | difference | 95% CI | needed |
|---|---:|---:|---:|---|---|
| clean | 82.74 | 89.56 | -6.82 | [-7.20, -6.55] | lower bound above -0.5 |
| noisy (sacrene) | 18.47 | 64.59 | -46.12 | | above -1.0 |

By corpus (clean): UD 94.5 vs 96.9, OPUS100 71.2 vs 81.5, Ersatz 90.2
vs 92.3. The training curves were flat for the last half of training, so
this is the model's capacity, not too little training. No test data has
been touched.

**What I am doing without you.** The last pre-registered lever (D17)
runs now: the same student trained on the larger teacher's targets
(sat-12l-sm), result about 16:30 UTC. I expect it to fail too (recorded in
D32 before the result). The speed measurements of this student, the SaT
test references and the paper material that any claim needs continue.

**Why it is your decision.** Within ten times SaT's speed, the student
can be made at most about 1.6 times larger (measured at 13:00 UTC: the
current student runs at 115,552 characters per second at one thread and
242,361 at four, an estimated 17x and 18x SaT (SaT's figures on the same
texts are measured this afternoon); that larger student is being
trained after leg 2, about 17:30 UTC, D33), and sending uncertain text back to SaT cannot recover the
accuracy inside 10x (SaT may see at most about 2% of the text). If leg 2
fails, the goal as written (10x at non-inferior accuracy) is not
reachable with this approach by 15 December. Every remaining paper
changes the goal:

- **A. Speed-accuracy result (my recommendation).** Report the student
  as a point on SaT's speed-accuracy frontier: its speed against
  optimized SaT (being measured this afternoon under the steady-state
  protocol, D31) at a stated accuracy cost on clean text (-2.4 on UD,
  -6.8 macro over the three corpora), and show that the noisy-text gap
  is a capacity limit of byte models at this cost. An honest short
  paper, weaker than planned.
- **B. The research plan's router fallback (Section 7).** Fast student
  on punctuated text, SaT on spans without punctuation; report the gain
  on realistic corpora and SaT-equal accuracy on the corrupted tables.
  Needs a router, a definition of "realistic corpora", and still fails
  the clean non-inferiority unless the router also defers uncertain
  clean text (which costs most of the speed).
- **C. More time and compute** (Snellius, item 1) for larger students
  and teachers on more data, beyond 15 December.

**Please answer** by editing this section: A, B or C (or another
claim). Until then I finish only work that every option needs.

**ANSWERED (owner, 9 December 14:30 CET; BRIEF Section 9 item 1):** not
A, B or C yet. First three decisive runs on dev: (a) leg 2 and the wider
student; (b) the student against the fast rule-based tools (Punkt,
PySBD, blingfire, nnsplit, any other at comparable speed) on the same
dev cells; (c) at least one student with capacity from lookup tables
(hashed character or byte n-gram embeddings), model size well below
SaT's. Also check whether Thai's -50 is a training-data problem. Then the
lead decides: a student passes G1 -> the primary claim continues; else a
student clearly beats the tools on clean dev (95% CI of the difference
to the best such tool above zero) -> option A (speed-accuracy paper
against optimized SaT and the tools, with CIs, stating plainly that 10x
at SaT's accuracy was not reached and why); else -> report to the owner
with the numbers. No further question to the owner before that.

## What happens meanwhile

Update 11:52 UTC: the desktop GPU (BRIEF Section 3) now takes the GPU work
that waited for Snellius; item 1 stays open until the desktop's measured
throughput shows whether the full-scale claim fits there. The current
state is always in `docs/STATUS.md`. As first written:

The session sets up this machine, runs Phase 0 (gates G0c, G0b, G0a), and
then designs and runs the strongest CPU-feasible student training. It
prepares Snellius job scripts and data staging so that GPU work can start
the day access exists. Progress is recorded in `docs/STATUS.md`.

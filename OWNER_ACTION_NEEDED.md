# Owner action needed

Written 8 December 2026 by the lead orchestrator.

**No open decision (10 December, 22:10 CET).** Item 5 is answered:
accepted, recorded in BRIEF Section 9 item 2. With that every item of
BRIEF Section 9 holds, and the hand-off marker `HANDOFF_DONE` is set
(`docs/STATUS.md`, D44). Still yours before submission: item 2
(OpenReview profiles, the service contributor, the submission) and the
item 3 wording (licence, AI assistance).

Item 8 (added 10 December,
11:20 UTC) is answered: option 1, the paper's claim becomes the student's
place on the speed-accuracy Pareto frontier for text without punctuation
(owner, 10 December, 16:00 CET; BRIEF Section 9 item 1). Item 7 (added
9 December, 21:30 UTC) is answered: option A (owner, 23:20 CET).
Item 6 (added 9 December) is answered (decisive runs first). Item 0 is
resolved.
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
  assistance") and `docs/ARR_CHECKLIST.md` (item E1) say that AI
  assistants wrote most of the code and drafted the text under the
  authors' direction. Confirm or edit against ACL's current policy.
- **Public export of samples.** Whether `data/distill_pilot/` and
  `data/corpus/samples/` (short web-text excerpts) go into any public
  release. [Default: excluded.]
- **ARR checklist.** `docs/ARR_CHECKLIST.md` holds draft answers with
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

## 5. ANSWERED (owner, 10 December, 22:10 CET: accepted; BRIEF Section 9 item 2). Originally: reproduction gate G0a: corrupted half cannot be met (added 9 December, 04:41 UTC)

**Answer.** Option 1, accepted. The clean half, within tolerance for all
three models, meets BRIEF Section 9 item 2. The corrupted half is
documented as not reproducible, with every system scored on the same
rebuilt files. The paper claims the clean-half reproduction only (Setup)
and documents the corrupted rebuild and its gap (Appendix B,
Limitations), as it already did. Recorded in STATUS D44.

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

## 6. ANSWERED (owner, 9 December, 14:30 CET; decisive runs first, then item 7). Originally: the first student fails G1 by a wide margin (added 9 December, 11:51 UTC)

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
242,361 at four, 16.8x and 19.3x the optimized SaT on the same texts
(measured 14:04 UTC); that larger student is being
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

## 7. ANSWERED (owner, 9 December, 23:20 CET): option A with the 67 MB lookup-table student. Originally: no student reaches SaT's accuracy, and option A misses my stricter tools rule by one tool (added 9 December, 21:30 UTC)

**Owner's answer (9 December 2026, 23:20 CET = 22:20 UTC), recorded by
the lead:** option A, with the 67 MB lookup-table student (hash, as D36
chose). The owner's rule compares against the fast tools; the student
clearly beats Punkt, the best tool by clean macro (+3.64 [+3.19, +4.11]),
and the other fast tools except the anySeg tie. Keeping the stricter
pre-registered rule and reporting, instead of overriding it, was
confirmed as right. The anySeg tie is reported in the test tables. The
lead proceeds without further questions: three seeds of the final
student on all 81 languages, the one logged test evaluation per seed,
the speed tables, the paper, two review rounds, release checks, then
BRIEF Section 9. The paper is framed around what the evidence shows:
lookup memory moved accuracy (+2.6 clean, +22 noisy at equal compute);
a larger teacher, a wider network and a larger table did not.

*Lead's factual note (does not change the decision):* the answer calls
anySeg a neural segmenter. anySeg 0.5.0 is rule based: a Rust core with
per-language rules and abbreviation lists, no model files and no Python
dependencies (its PyPI description; `scripts/baselines/adapter_anyseg.py`:
"rules + per-language lists, no model"). The decision does not depend on
this, because the owner's wording names the best tool by clean macro,
which is Punkt. The paper therefore describes anySeg as rule based and
states the tie: the student clearly beats nine of the ten fast tools and
ties anySeg on its two languages.

**Result of your three decisive runs** (dev, 20 languages, paired block
bootstrap with 10,000 resamples; files in `results/phase1/`, decision in
`results/phase1/decision.json` by `scripts/final_eval/phase1_decision.py`).

(a) and (c), against fastsat sat-3l-sm stride 256 fp32 (89.56 clean,
64.59 noisy). G1 needs a clean lower bound above -0.5. Speed is the
multiple of optimized SaT (sat-3l-sm int8, best batch) at 1 and 4 threads.

| student | clean, diff [95% CI] | noisy, diff [95% CI] | speed 1 / 4 threads |
|---|---|---|---|
| byte student, 4x pilot cost | 82.74, -6.82 [-7.20, -6.55] | 18.47, -46.12 | 16.8x / 19.3x |
| same, sat-12l-sm targets | 82.53, -7.03 [-7.40, -6.76] | 17.28, -47.31 [-48.13, -46.82] | same model as row 1 |
| width 120 | 82.86, -6.70 [-7.09, -6.43] | 18.06, -46.53 [-47.37, -46.02] | 11.7x / 13.5x |
| + hashed n-gram table, 67 MB | 85.38, -4.18 [-4.48, -3.93] | 40.63, -23.96 [-24.71, -23.45] | 15.8x / 17.6x |
| + larger table, 7 orders, 135 MB | 85.33, -4.23 [-4.53, -4.00] | 38.43, -26.16 [-26.92, -25.64] | 15.6x / 17.2x |

None passes G1; every lower bound misses -0.5 by 3.9 points or more.
The lookup table is the only lever that moved accuracy much (+2.6
clean, +22 noisy). A larger teacher, a wider network and a table twice
as large did not. Part of the noisy gap is calibration: a threshold
chosen on dev for all languages (D35, 0.25) gives the hash student 52.92
noisy at 85.04 clean. That is still far from SaT.

(b) The best student (hash table, 67 MB) against the ten fast common
tools, on clean text, student minus tool over the languages each tool
supports:
- Punkt, the best tool by clean macro: +3.64 [+3.19, +4.11]. Under your
  wording ("95% CI of the difference to the best such tool above zero"),
  the student clearly beats the tools.
- Eight more tools are beaten clearly as well: blingfire, nnsplit, PySBD,
  segtok, syntok, razdel, and spaCy (sentencizer, xx_sent_ud).
- anySeg covers only Spanish and Russian here: +0.26 [-1.86, +2.64]. That
  is a tie, not a clear win. Spanish is a clear win (+0.77 [+0.18,
  +1.35]); Russian is a single UD cell where the two are level (anySeg
  63.8, student 63.6, SaT 70.2). The larger-table student does no better
  against anySeg: +1.49 [-0.36, +3.62].
- On noisy text the student beats every tool except nnsplit (-13.57
  [-14.77, -12.43] on nnsplit's six languages).

On 9 December at 13:50 UTC, before any tool result, I tightened your rule
to "beats EVERY tool in the set" (D34 in `docs/STATUS.md`), and I keep
the rule I fixed in advance. Under it the outcome is "report to the
owner". Under your own wording it would be option A.

**My recommendation: option A**, as you defined it, with the 67 MB
lookup-table student (D36 keeps it: the larger table is not 0.3 points
better on clean):
- a speed-accuracy paper against optimized SaT and the fast tools, with
  CIs;
- it states plainly that 10x at SaT's accuracy was not reached, and why.
  The student's compute is capped by the 10x bar. More lookup memory,
  a larger teacher and a wider network all fall short. Unpunctuated
  text needs more model than the bar allows.
- The test tables report every tool with its CI, anySeg included, so the
  paper shows the tie instead of hiding it.

**Alternatives:**
- C: more time and compute (Snellius, item 1) for larger students,
  beyond 15 December.
- Stop, with a technical report instead of a paper.

*(Answered above: option A.)*

**What I do meanwhile** (work that every option needs, all on dev or
fixed in advance):
- the 81-language teacher labels (43 of 81 done at 21:30 UTC), then three
  seeds of the final student in the variant chosen by D36 (hash);
- the SaT and tool test references (one logged run each);
- release checks and packaging;
- the paper parts common to all options.

*(After the answer, the one logged test evaluation per final seed runs as soon as each seed exists.)*

## 8. ANSWERED (owner, 10 December, 16:00 CET; added 10 December, 11:20 UTC): the final 81-language student no longer clearly beats Punkt

**Owner's answer (10 December, 16:00 CET; written into BRIEF Section 9
item 1):** option 1, with the paper framed around one claim: the final
student lies on the speed-accuracy Pareto frontier for text without
punctuation, across all 81 benchmark languages. The owner's evidence,
taken from the logged test cells and the speed table:
- every faster system is 38 to 48 F1 points worse without punctuation
  (all rule-based tools);
- every more accurate system is slower: SaT-3L is 15 to 18 times slower,
  and nnsplit is 5.7 points better on its 9 languages but 2.2 times
  slower;
- the student dominates sat-1l-sm int8: 2.5 to 2.9 points better without
  punctuation, about equal on clean text, 5 times faster.

The owner's instructions for the paper:
- The claim goes into the title, the abstract, the introduction and the
  main figure: corrupted-text F1 against chars/s on 1 thread, with the
  clean-text plot beside it or in the appendix.
- The lookup-table result is the analysis of why the student reaches the
  frontier.
- The paper states plainly what does not hold: SaT's accuracy (-20.6
  without punctuation, -9.2 on clean text), and clean text, where Punkt,
  anySeg and similar rule-based tools are both faster and more accurate.
- It states that the frontier framing was adopted after the test
  results, from configurations fixed in advance, with nothing selected
  on test.
- It states that "without punctuation" means the benchmark's corruption
  of written text, not speech transcripts.
- It answers up front whether 44.7 F1 is useful, with what the numbers
  support.

Then: a fresh review round on the reframed draft, the release checks,
and BRIEF Section 9. The lead records how this is carried out in
`docs/STATUS.md` (D43).

The question as first written follows.


**Short version.** Your option-A answer (item 7) relied on the
20-language student, which beat Punkt, the best fast tool, by +3.64
[+3.19, +4.11] on clean dev text. The final student is the same
architecture trained on all 81 languages, as planned. It does not beat
Punkt:
- on test (seed 0, Punkt's 19 languages): -0.97 [-1.20, -0.73];
- on dev (Punkt's 10 of the 20 dev languages): +0.34 [-0.25, +0.97], a
  tie.

The dev comparison was run after the test result, as an explanation
only.

**My error.** I did not rerun your tools rule on the final student's
dev cells before its test evaluation. The cells existed from 09:36 UTC,
and the check would have shown the tie before any test access. The
test evaluation itself followed the rules: a configuration fixed on
dev, one logged run, and nothing selected on test. All three seeds are
done (11:46 UTC); the table below adds seeds 1 and 2.

**All three seeds on test** (81 languages; student minus SaT or tool,
95% CI):

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Clean, vs SaT | -9.17 [-9.32, -9.01] | -9.83 [-9.98, -9.67] | -9.33 [-9.48, -9.18] |
| Corrupted, vs SaT | -20.58 [-20.83, -20.33] | -20.41 [-20.64, -20.17] | -20.85 [-21.12, -20.58] |
| Clean, vs Punkt (19 languages) | -0.97 [-1.20, -0.73] | -1.74 [-1.98, -1.49] | -1.18 [-1.41, -0.94] |
| Clean, vs anySeg (2 languages) | -1.07 [-1.81, -0.29] | -1.87 [-2.66, -1.04] | -0.78 [-1.54, +0.03] |

The mean over the seeds is 82.03 F1 on clean text and 44.72 without
punctuation, against SaT's 91.47 and 65.33. The pattern is the same in
every seed:
- clean text: the student beats 7 of the 14 tools and loses to the
  other 7; against anySeg it is a tie in seed 2;
- without punctuation: it beats every tool except nnsplit.

**Why the gap.** One model of the same size spread over 81 languages
loses about 1.6 points of clean F1 on the 20 dev languages (83.45
against 85.04 for the 20-language student). The threshold rule costs
another 0.3 (dev sweep).

**Test results in detail, seed 0** (81 languages; student minus the
other system, 95% CI):

| Against | Languages | Clean | Without punctuation |
|---|---|---|---|
| SaT sat-3l-sm | 81 | -9.17 [-9.32, -9.01] | -20.58 [-20.83, -20.33] |
| Punkt | 19 | -0.97 [-1.20, -0.73] | +43.90 |
| anySeg (rules) | 2 | -1.07 [-1.81, -0.29] | +39.16 |
| razdel (rules) | 1 | -3.42 [-4.80, -1.97] | +37.57 |
| Stanza, UDPipe, spaCy senter, Ersatz | 7-8 | -0.9 to -2.8 | +39 to +43 |
| nnsplit | 9 | +3.49 [+3.09, +3.89] | -5.67 [-6.26, -5.07] |
| blingfire, segtok, syntok, spaCy xx_sent_ud | 81 | +13.9 to +17.6 | +41 to +44 |
| spaCy sentencizer, PySBD | 55, 23 | +11.18, +19.80 | +46, +48 |

Stanza, UDPipe and spaCy senter were trained on earlier releases of the
UD test treebanks. Speed of the released model, timed today against the
optimized SaT: 106,628 chars/s on 1 thread (15.5x) and 225,340 on 4
threads (17.9x). It is 2.2x as fast as nnsplit, the only tool that
works without punctuation. The int8 model is as accurate (-0.04) at
17 MB.

**A comparison that helps option 1** (made after the test results,
from the logged cells; nothing selected): against SaT's smallest model,
sat-1l-sm with 8-bit weights, the student's clean F1 differs by -0.63
to +0.03 points over the three seeds, and it is 2.5 to 2.9 points more
accurate without punctuation. It runs 5.3 times as fast on 1 thread
(5.6 times on 4). So the student is about as accurate as SaT's smallest
model on clean text and better without punctuation, at five times its
speed. The reframed paper now says this in its abstract.

**What still holds:**
- on text without punctuation, the student is the only fast segmenter
  that works: 38 to 48 points above every tool except nnsplit;
- on clean text it is close to the best rule-based tools: about 1 point
  below Punkt and anySeg, and 3.4 below razdel on Russian;
- it runs 15 to 18 times as fast as the optimized SaT, but 9 points
  below SaT on clean text and 21 points below it without punctuation;
- the lookup-table finding on dev.

**What does not hold:** non-inferiority to SaT, and your option-A
condition ("clearly more accurate than the best fast tool") for the
final model.

**What an independent reviewer thought of the reframed draft** (round 2,
GLM-5.3, `docs/reviews/paper/2026-12-10_P2_round2.md`): soundness 3,
excitement 2, overall 2.5 ("marginally below the acceptance threshold").
The reviewer judged the evaluation rigorous and the reporting honest,
with nothing spun. The weakness named was that the student is not
clearly better than the fast tools on clean text. The three major issues
were all in the artefact, not in the science, and they are fixed.
Realistically, the paper is borderline: expect Findings at best rather
than the main conference.

**Options:**
1. **(Recommended) Submit a paper reframed around what holds:** a fast
   byte-level segmenter for text with and without punctuation. It
   comes close to the best rule-based tools on clean text (about 1
   point below Punkt) and far exceeds them without punctuation, at 15x
   the optimized SaT. The lookup-table result stays as the main analysis.
   The paper states plainly that neither ten times SaT's speed at SaT's
   accuracy nor a clear win over the best rule-based tool holds for the
   final model.
2. **A technical report only;** no ARR submission.
3. **More compute** (Snellius, item 1) for a larger student, past this
   deadline.

Not offered: switching to the 20-language student, because choosing a
model after seeing test results would break the one-test-run rule.

**Meanwhile** I continue with option 1: the paper, the two review
rounds and the release checks. That work also serves option 2, and
nothing is submitted or published without you. Please add your choice
below this item. (Answered above.)

## What happens meanwhile

Update 11:52 UTC: the desktop GPU (BRIEF Section 3) now takes the GPU work
that waited for Snellius; item 1 stays open until the desktop's measured
throughput shows whether the full-scale claim fits there. The current
state is always in `docs/STATUS.md`. As first written:

The session sets up this machine, runs Phase 0 (gates G0c, G0b, G0a), and
then designs and runs the strongest CPU-feasible student training. It
prepares Snellius job scripts and data staging so that GPU work can start
the day access exists. Progress is recorded in `docs/STATUS.md`.

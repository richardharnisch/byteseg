# BRIEF: tenfold faster sentence segmentation

Revised 8 December 2026 at the owner's request. This version describes the
goal, the resources you have, the boundaries, and what "done" means. It does
not tell you how to work. Strategy, tools, delegation, the order of work and
how you manage your own context are your decisions. You make them with the
evidence the work produces; a rule written in advance cannot.

When this file and an older document disagree, this file wins. The current
state of the project is in `docs/STATUS.md`.

---

## 1. Goal

Deliver three things:

1. a multilingual sentence segmenter that is at least ten times faster than
   SaT at non-inferior accuracy;
2. an ACL 2027 short paper about it (ARR deadline **4 January 2027, anywhere
   on earth**);
3. the release artefacts that back the paper.

Why it matters: sentence segmentation is the first step of almost every NLP
pipeline. The state of the art, SaT (Segment any Text, EMNLP 2024), is
accurate in 85 languages but runs an XLM-R encoder over every token. On one
laptop CPU thread, sat-3l-sm segments about 2,200 characters per second at
stride 256 (about 570 at its default stride 64). As of November 2026 we found
no published segmenter that is ten times faster at SaT's accuracy, and no
distilled SaT.

**Target.** "Ten times faster" means end-to-end CPU throughput (input string
in, sentences out), on 1 thread and on all cores, against SaT's optimized
speed-accuracy frontier, not against its library defaults.

| Operating point | SaT reference | Compute budget for a tenfold student |
|---|---|---:|
| A | sat-3l-sm at stride 256 | about 2.6 MFLOPs per character |
| B | sat-12l-sm | about 10.6 MFLOPs per character |

"Non-inferior accuracy": the lower bound of the 95% confidence interval of
(student F1 minus SaT F1), from a paired bootstrap over evaluation units, is
above **-0.5** on clean text and above **-1.0** on noisy text (punctuation
removed, lowercased).

The main known risk is noisy text: sat-1l-sm uses 3.4 times the point-A
budget and still scores 53.4 noisy against 71.0 for sat-3l-sm. Gate G0c tests
whether training on corrupted text with clean-view targets closes that gap.

The research plan (`reports/Tenfold faster sentence segmentation.md`,
Sections 5 and 7) defines decision gates, a kill rule and an ordered list of
fallback claims. They are the previous phase's best judgement, not a fixed
procedure. You may change them when the evidence supports it. Record each
change and its reason in `docs/STATUS.md` before you see the test results it
could affect, so that the claim cannot follow the test data.

---

## 2. Where things are

Repository: `richardharnisch/sat-cascade` (private), cloned at
`~/sat-cascade`.

- `docs/STATUS.md`: current state, gate results, spend.
- `HANDOFF.md`, `SETUP.md`, `PLAN.md`: the previous phase's hand-off, the
  environment rebuild, the engineering rules.
- `reports/Tenfold faster sentence segmentation.md` and
  `research_notes/Tenfold faster sentence segmentation/`: the research plan
  and cited notes (related work, SaT's evaluation suite and training recipe,
  student designs, corpora, Snellius).
- `results/*/`: reports and raw results of all earlier work.

The earlier analysis study (pilot, lexical baselines, masked-context model,
probes) is paused. Its results can support the analysis or the appendix.

---

## 3. Resources

### This machine

`codeserver`: Intel Core i7-1195G7 (4 cores, 8 threads), 15 GB RAM, no GPU,
about 280 GB free disk on 8 December, Ubuntu. The owner authorizes experiments on this
machine (this overrides the sentence in `HANDOFF.md` that requires the
owner's go-ahead). Snellius access is still an open owner item, but a GPU
machine is now available (see below).

- Git: `gh` on this machine belongs to a different GitHub account and cannot
  see the repository. Pull and push through the deploy-key SSH alias
  `git@github-sat-cascade:richardharnisch/sat-cascade.git`.
- `uv` is at `~/.local/bin/uv`.
- Quiet hours: codeserver's fans are loud, so **every day from 23:00 to
  08:00 Europe/Amsterdam** its CPU is capped (turbo off, 20% frequency
  ceiling, 4 W package limit, about 400 MHz). The cap is applied by
  `sat-quiet.timer` (systemd), which runs `~/sat-cascade-staging/quiet.sh
  auto` at 23:00, at 08:00 and 3 minutes after every boot.
  `~/sat-cascade-staging/quiet.sh status` shows what is in effect. While the
  CPU is capped, jobs run at about a fifth of their speed and accuracy
  results are unaffected, but **no speed measurement is valid**: plan timing
  for the paper between 08:00 and 23:00, and discard any timing taken under
  the cap. Do not change the power settings or the timer yourself.

### Second machine: `desktop`

Since 8 December you also have `ssh desktop` (Tailscale). It is the owner's
own desktop: Windows 11 with WSL2 Ubuntu 26.04, user `richard` inside WSL.
Treat it as a shared personal machine: check that it is free before heavy
work, and expect it to be used or to reboot.

**Availability.** The desktop stands in the owner's bedroom.

- **Every day it sleeps (S3) from 23:00 to 08:00 Europe/Amsterdam.**
  Windows scheduled tasks under `\sat-cascade\` put it to sleep at 23:00 and
  a wake timer wakes it at 08:00. It is unreachable while asleep, and
  nothing can wake it remotely.
- **Do not start or relaunch anything on it between 23:00 and 08:00, even
  if it answers.** It can wake at night by accident (Windows Update did on
  10 December at 01:08), and the owner sleeps next to it. A night wake is
  not an opportunity: leave whatever is frozen frozen, and resume at 08:00.
  It now also sleeps after 30 minutes without user input outside
  08:00 to 22:55.
- **Sleep freezes WSL; it does not kill it.** Tested 9 December: tmux, the
  Phase-1 driver, a GPU labeller (ONNX Runtime CUDA) and a CPU evaluation
  all continued after both a hibernation and a sleep, and the label units
  that ran across the gap finished with full output and no errors. Wall
  clocks jump by the length of the night. Long jobs may run through the
  night this way, but keep them resumable: the owner may also switch the
  desktop off by hand, and a full shutdown or power loss kills everything,
  tmux included, and then it stays off until the owner switches it on.
- Before using it, check that it answers: `dsh <<< true` fails within about
  10 seconds when it is asleep or off.
- While it is unavailable, do not wait for it: continue with work on
  codeserver, and resume the desktop work once `dsh` reaches it again.

| | |
|---|---|
| CPU | Intel i5-12400, 6 cores / 12 threads |
| RAM | 7.6 GB (plus 2 GB swap) |
| GPU | NVIDIA GTX 1660 SUPER, 6 GB, Turing (compute 7.5), CUDA works in WSL |
| Disk | 955 GB free |
| Software | python3.14, git, curl, rsync, tmux, `uv` at `~/.local/bin/uv`; no sudo, no Docker, no `nvcc` |

Measured on 8 December with torch 2.5.1+cu121 (4096x4096 matmul): fp32
4.8 TFLOP/s, bf16 2.7, fp16 0.6. The card has no tensor cores, so prefer
fp32 (or bf16) over fp16 for training and inference there.

The Windows login shell is PowerShell, so plain `ssh desktop '<unix command>'`
is parsed by PowerShell. Three helpers are on `PATH` here and avoid that:

- `dsh < script.sh` runs a bash script from stdin inside WSL.
- `dpush SRC_DIR DEST_DIR` copies a local directory tree to the desktop.
- `dpull SRC_DIR DEST_DIR` copies a desktop directory tree here.

A fresh clone of this repository is at `~/sat-cascade-src` on the desktop
(2.1 GB checkout, no `data/`). The link from codeserver runs at about
1.8 MB/s, so stage only what you need, or let the desktop download public
data itself (its internet is about 70 Mbit/s). To update the clone, serve the
repository read-only from here for the duration of the fetch:

    IP=$(tailscale ip -4)
    git daemon --base-path=$HOME --export-all --reuseaddr --listen=$IP --port=9418 & D=$!
    printf 'git -C /home/richard/sat-cascade-src pull git://%s:9418/sat-cascade main\n' "$IP" | dsh
    kill $D

Use it for work that needs a GPU (teacher labelling, student training) and
for CPU-heavy runs that would compete with jobs here (Section 6 says what
may run in parallel). Timing measurements that go into the paper should state
the hardware; this machine is shared, so prefer `codeserver`, or record that
the desktop was idle, when you produce the official numbers.

### Keeping this session alive

Your Claude subscription has a 5-hour window (and a weekly one). When the
window is exhausted, no turn can run. A supervisor,
`~/sat-cascade-staging/supervisor.sh`, runs continuously and from `@reboot`:

- relaunches this session with `--resume latest` if the process dies;
- after a usage-limit pause, sends `/goal resume` once the window reopens;
- if the goal is active but nothing has happened for 20 minutes with no
  background job running, sends one short nudge;
- exits when `~/sat-cascade-staging/HANDOFF_DONE` exists.

Leave it running and do not edit it. A nudge in the transcript comes from it.
Processes do not survive a reboot: make long jobs resumable as before.

### Subagents

You run on Claude Opus 5.5 through the owner's Claude subscription. Your own
tokens are the most expensive resource in this setup. Give implementation
work to cheaper subagents, and spend your own effort on judgement: what to do
next, review, decisions, and the paper prose. Which subagent, which model and
reasoning level, how you split and specify the work, and how you check the
result are your decisions. One general observation: cheaper models tend to do
better with a bounded, clearly specified task, and stronger models do better
when they get the goal and the context.

All of these are installed and signed in:

| Route | Command | Billing |
|---|---|---|
| Mistral Vibe 3.2.1 | `vibe` (headless: `--prompt-file`, `--model`, `--thinking`, `--max-price`, `--output-dir`; see `vibe --help`) | Owner's Vibe allowance: EUR 255 per month, prepaid, resets on the first of the month |
| OpenAI Codex 0.174 | `codex exec` (signed in with ChatGPT) | Owner's ChatGPT subscription (prepaid, with usage limits) |
| Claude Code 2.1 | `claude -p` (signed in with claude.ai) | The same Claude subscription as your own session; its usage reduces what is left for you |
| Hermes `delegate_task` | settings in `~/.hermes-sat-cascade/config.yaml` | Provider `mistral`: API allowance exhausted (HTTP 402). `OPENROUTER_API_KEY` in this Hermes home: pay per token |

Vibe models, at Mistral list prices in USD per million tokens (input /
cached input / output; checked 8 December 2026):

| Model | Prices | Reasoning levels |
|---|---|---|
| GLM-5.3 `zai-glm-5-3` | 1.40 / 0.14 / 4.40 | low, high, max |
| GLM-5.3 Flash `zai-glm-5-3-flash` | 0.15 / 0.03 / 0.50 | low, high, max |
| DeepSeek V4.1 Flash `deepseek-v4-1-flash-1017` | 0.30 / 0.007 / 1.20 | off, low, high, max |
| Mistral Large 4 `mistral-large-4-0` | 0.70 / 0.07 / 2.10 | low, medium, high |

`glm-5-3-max` is an alias for GLM-5.3 with reasoning `max`. These prices are
set in `~/.vibe/config.toml`, so `cost_usd` in a run's `export.json` and
`--max-price` work for every model in the table. The cost estimate was
checked against a hand calculation from token counts.

### Time

**Target: everything in Section 9 done today, Wednesday 9 December, if the
first Phase-1 student passes G1; at the latest Thursday 10 December.**
(Owner, 9 December, 11:00 CET; replaces the earlier 15 December.) The ARR
deadline of 4 January 2027 is the submission date, not the working
schedule.

- Start each step as soon as its inputs exist. A subagent review takes
  about 20 minutes: run each review round as soon as its draft exists.
- Measure durations before planning on them. Do not plan on guesses.
- Size the protocol to the paper. Run only what a claim, a table or a
  figure in the paper needs, and cut everything else. Speed measurements
  need the configurations the claim and the Pareto figure use, not every
  combination. Reference runs for a dropped operating point are not needed.
- Use both machines fully and in parallel. GPU runs that fit in memory
  together can run together. The desktop's spare CPU cores can run
  accuracy evaluations while its GPU trains. The one-heavy-job rule exists
  for timing runs only.
- The quality bar stays (Section 4 and Section 9). If G1 fails and more
  iterations are needed, record the new estimate and its reason in
  `docs/STATUS.md`.

Running until January also costs the owner's Claude weekly limit and the
Vibe allowance.

---

## 4. What a demanding reviewer will check

- **Benchmark and metric:** SaT's own, as rebuilt and validated in
  `results/sateval/SATEVAL.md` (UD v2.13, OPUS100, Ersatz, 81-language macro,
  `exclude_every_k=10`, corrupted variants with Moses punctuation removal
  without HTML escaping, SEPP-NLG surprise test with the official scorer,
  short sequences). One fixed decision threshold per model for all corpora,
  as SaT does. Per-language results in the appendix; the five languages
  without spaces (zh, ja, th, km, my) reported separately. The UD 2.19 harness
  (anySeg protocol) is an independent second check.
- **Baselines:** the full SaT frontier (sat-1l-sm, sat-3l-sm, sat-12l-sm,
  sat-3l; several strides; ONNX fp32 and int8; tuned batch size), run through
  the same optimized pre- and post-processing as the student; and the common
  tools (Punkt, PySBD, spaCy, Stanza, UDPipe 1, nnsplit, Ersatz, blingfire,
  anySeg, MiniSBD if obtainable), with a note on which tools trained on the
  test treebanks (`results/baselines/AUDIT.md`).
- **Statistics:** paired bootstrap 95% CIs; three seeds for the main
  student; every run that informs a claim is reported, failed runs included.
- **Speed:** end to end, on an idle machine, with warm-up and repetitions;
  1 thread and all threads; throughput per script (Latin, Cyrillic,
  Devanagari, Hangul, CJK); short-input latency; peak memory, model size,
  load time; hardware, ONNX Runtime version and thread settings stated. The
  speed-up against SaT's library defaults is a secondary line only.
- **Ablations:** clean-view against corrupted-view targets; training-data
  size; embedding initialization; depth against width; int8 against fp32.
- **Honesty:** every claim scoped to its evidence; negative results
  reported; no "state of the art", "novel" or "significantly" without the
  evidence.

---

## 5. Facts learned in the first phase

- `pkill -f` and `killall` killed the agents' own shells three times.
- Oversubscribed CPUs made every job slow and every timing invalid.
- The laptop suspended for hours; wall-clock gaps then looked like stalls.
- `SaT.split` on a list returns a lazy generator; timing it without
  consuming it measured nothing.
- `transformers` must stay at 4.51.3 for wtpsplit 2.2.2.
- SaT's default stride 64 is not a fair speed baseline; stride 256 is 3.9
  times faster at equal accuracy.
- A seemingly better system was once an artefact of a protocol difference.
  Comparisons against published numbers caught it.

---

## 6. Boundaries

These are the hard limits. They apply to you and to every subagent you
start; you are responsible for what your subagents do.

- **Files.** Work in `~/sat-cascade`, `~/sat-cascade-staging`, caches under
  `~/.cache`, and this Hermes home (`~/.hermes-sat-cascade`). The subagent
  tools keep their own state in `~/.vibe`, `~/.codex` and `~/.claude`; using
  them is fine, and you may edit the `[[models]]` entries in
  `~/.vibe/config.toml`. Do not change any login or credential file
  (`~/.vibe/.env`, the Codex and Claude logins). Do not modify `~/.hermes`
  (the owner's personal assistant, its gateway and its other profiles), other
  projects, or system configuration. On `desktop`, work only under
  `/home/richard`; do not install system packages, change Windows or WSL
  settings, or copy the SSH key in `~/sat-cascade-staging/keys` anywhere else.
- **Money.** Spend only prepaid allowances: Vibe, the ChatGPT subscription,
  the Claude subscription. Any pay-per-token spend (OpenRouter, Mistral API
  credits, anything else) needs the owner's approval first. Keep a running
  Vibe spend total in `docs/STATUS.md`. When the estimated Vibe spend for a
  calendar month reaches USD 200, start no new Vibe runs that month and ask
  the owner.
- **Credentials.** Never use other credentials you find on this machine.
  Never commit secrets, tokens, keys or personal data.
- **Compute.** A timing run that goes into the paper runs alone on its
  machine, because parallel jobs make timings invalid. Other jobs may run in
  parallel as long as no machine swaps (codeserver 15 GB, desktop 7.6 GB).
  Kill only PIDs you started, never by name pattern.
- **Evaluation integrity.** Model, threshold and checkpoint selection on dev
  data only. Evaluate each final configuration on the test sets once, and
  keep the log that shows it. Decontaminate every training corpus against
  every evaluation set (`results/corpus/CORPUS.md`) and pin dataset
  revisions. TED content is evaluation-only.
- **Local inference.** Experiments use local models only. Do not send
  benchmark text to remote model APIs (subagents write and run code; they do
  not segment or label benchmark text).
- **Git.** Push only to `origin` of sat-cascade. No force-push, no history
  rewrite, no deletion of earlier results or data. Commits use the
  repo-local identity of the existing author, with no co-author or
  AI-attribution trailers.
- **Publication.** Nothing public: no PyPI, no public Hugging Face model or
  dataset, no public code archive, no preprint, no social media. The
  repository stays private. Prepare releases; the owner publishes.
- **sudo.** Only `apt-get install` of TeX Live packages and of build
  dependencies the project needs.

---

## 7. The owner

The owner is Richard. Contact the owner only for what only the owner can
give: access, money, signatures, publication, or a decision that changes the
goal. To ask, write `OWNER_ACTION_NEEDED.md` at the repository root (what,
why, exact steps, what you do meanwhile), commit and push it, and say so at
the top of your next response. The open items (Snellius access; ARR
submission account and service contributor) are already in that file.

---

## 8. The paper and the artefacts

- **Paper:** ACL short paper, at most 4 content pages, unlimited references,
  mandatory Limitations section, optional Ethics statement, appendix.
  Official ACL template (github.com/acl-org/acl-style-files). Anonymous: no
  author names, no `richardharnisch` links, no identifying acknowledgements.
- **Contents a reader expects:** the claim and its scope; the method; the
  speed-accuracy Pareto plot against the SaT frontier and the other tools;
  the main table with CIs; noisy-text and short-sequence results; ablations;
  limitations; positioning against SaT, WtP, Ersatz, nnsplit, Punkt and
  distillation for sequence labelling (XtremeDistil; Tsai et al., 2019).
- **Numbers:** every number in the paper comes from a committed result file,
  a committed script checks this, and every figure and table is regenerated
  by a committed script.
- **Prose:** the owner wants you to write the paper prose yourself with the
  skill `scholarly-paper-revision`
  (`~/.hermes-sat-cascade/skills/scholarly-paper-revision/`).
- **ARR checklist:** answered honestly, including compute, artefact licences
  and AI assistance as ACL's policy requires.
- **Artefacts (prepared, not published):** the student as ONNX and PyTorch
  weights with a model card; an inference package (`pip install .`, Python
  API and command-line tool, wtpsplit-like API where sensible); one command
  that reproduces the main table and the speed table from the released
  checkpoints; a licence compatible with SaT (MIT) and the training data.

---

## 9. Definition of done

The goal is complete when all of these hold, with the evidence shown:

1. **Claim.** A student with at least ten times the end-to-end CPU throughput
   (1 thread and all cores) of SaT's best matching configuration, at
   non-inferior accuracy on SaT's main benchmark, at operating point A or B.
   A fallback claim is acceptable only if the paper documents why the
   primary claim failed, clean-text non-inferiority holds, and the noisy-text
   gap is measured and reported with CIs.
   **Owner decision, 9 December 2026 (answers `OWNER_ACTION_NEEDED.md` item
   6):** if no student passes G1 after the decisive runs below, the paper
   becomes a speed-accuracy result (option A), but only if the best student
   is clearly more accurate on clean dev text than the fast rule-based
   tools at a similar or higher speed. "Clearly" means the 95% CI of the
   difference to the best such tool lies above zero. That result then
   replaces the claim of item 1. It is reported against the optimized SaT
   frontier and the tools, with CIs. The paper states plainly that ten
   times faster at SaT's accuracy was not reached, and why. The decisive
   runs, all on dev:
   (a) leg 2 and the wider student, already running;
   (b) the student against Punkt, PySBD, blingfire and nnsplit (and any
   other tool at a comparable speed) on the same dev cells;
   (c) at least one student that adds capacity through lookup tables
   rather than compute, for example hashed character or byte n-gram
   embeddings. Parameters cost memory, not multiply-accumulates, so this
   can stay inside the 10x speed bar. Its model size must stay well below
   SaT's.
   If (b) shows that no student clearly beats the tools, option A is not a
   paper: report to the owner with the numbers.
   **Owner decision, 10 December 2026 (answers `OWNER_ACTION_NEEDED.md`
   item 8; replaces the option-A claim above):** option 1. The paper's
   claim is that the final student lies on the speed-accuracy Pareto
   frontier for text without punctuation, across all 81 benchmark
   languages. Every faster system is far less accurate there, and every
   more accurate system (SaT, and nnsplit on its 9 languages) is slower.
   It also dominates SaT's smallest model, sat-1l-sm. The lookup-table
   result is the analysis. The paper states plainly what does not hold:
   SaT's accuracy, and clean text in the languages where Punkt and other
   rule-based tools are faster and more accurate. It also says the
   frontier framing was adopted after the test results, from
   configurations fixed in advance. Item 1 is met when the paper makes
   this claim with the logged test numbers, CIs and the speed table.
2. **Reproduction.** SaT's published numbers reproduced within gate G0a's
   tolerances.
   **Owner decision, 10 December 2026 (answers `OWNER_ACTION_NEEDED.md`
   item 5):** the clean half, which is within tolerance for all three
   models, meets this item. The corrupted half cannot be reproduced,
   because the authors' tokenizer version is not recorded. It is met by
   documenting the rebuild and the gap in the paper (as Appendix B and the
   Limitations do), with every system scored on the same rebuilt files.
3. **Rigour.** Three seeds, CIs, per-language appendix, the baselines of
   Section 4, the speed measurements with raw logs, the ablations, and a log
   showing that no test data influenced any choice.
4. **Paper.** `paper/main.pdf` and its source committed; compiles with no
   errors and no undefined references or citations; at most 4 content pages;
   anonymous; Limitations present; the number-check script passes; two
   independent review rounds (skeptical-reviewer style, ARR review form)
   recorded in `docs/reviews/` with every major point resolved.
5. **Artefacts.** Section 8 complete; `pip install .` and the reproduction
   command tested in a fresh clone.
6. **Repository.** All tests pass; everything committed and pushed; still
   private; `docs/STATUS.md` and `HANDOFF.md` describe the final state; no
   secrets committed.
7. **Final report.** Commit hash; the claim with numbers and CIs; speed-up on
   1 thread and all cores; PDF path and page count; test result; what the
   owner must still do.
8. **Hand-off marker.** When 1 to 7 hold, `touch
   ~/sat-cascade-staging/HANDOFF_DONE`.

# ARR Responsible NLP Research checklist: draft answers

Question structure from
https://aclrollingreview.org/responsibleNLPresearch/ (fetched 8 December
2026). The answers go into the ARR submission form. Section references
and numbers marked TODO are filled when the paper is final; re-check
every pointer against the final PDF before pasting into OpenReview.

## A. For every submission

**A1. Limitations?** Yes: section "Limitations" (a claim chosen after the
test results and the scope of the measured frontier, hardware, training
compute and language coverage, statistical scope, dependence on the
teacher, evaluation scope).

**A2. Potential risks?** Yes: "Ethical Considerations", paragraph "Use and
risks". A segmenter is a
preprocessing tool; its main risk is silent error propagation into
downstream systems, larger for languages and registers the model covers
poorly. We report per-language results so that users can see where it is
weak.

## B. Scientific artifacts

**B1. Creators cited?** Yes: SaT and wtpsplit, XLM-R (tokenizer and
embedding initialization), Universal Dependencies, OPUS-100, the Ersatz
test suite, SEPP-NLG, FineWeb and FineWeb-2, and every baseline tool
(sections Related Work and Experimental Setup, and the appendix); tool
versions are pinned in `results/baselines/AUDIT.md`.

**B2. Licences discussed?** Yes, in "Ethical Considerations" and the
appendix: SaT and wtpsplit (MIT); FineWeb and FineWeb-2 (ODC-By 1.0);
Universal Dependencies (per-treebank licences, some non-commercial);
OPUS-100 (licence not stated by the distributor; used for evaluation
only); TED-derived sets (evaluation only: TED's terms forbid training); the
Ersatz test suite (derived from WMT news test sets, research use). TODO:
final licence of the released model and code (must be compatible with
MIT and with the data terms; owner decides).

**B3. Use consistent with intended use?** Yes. Evaluation-only data
(TED, OPUS-100) was never used for training. The released model is
intended for sentence segmentation of text in the covered languages.

**B4. Personal information or offensive content?** Training text is web
text (FineWeb, FineWeb-2) that may contain names and offensive content;
we do not release the training text, only model weights that predict
boundary probabilities. We rely on FineWeb's filtering (PII anonymisation
of e-mail and IP addresses) and did not filter for offensive content
beyond the dataset creators' own filtering. The paper says so in "Ethical
Considerations", "Data and licences" (checked 10 Dec).

**B5. Documentation of artifacts?** Yes: languages, domains and data
sizes in Experimental Setup and the appendix; the model card documents
training data, languages, evaluation, intended use and limitations.

**B6. Statistics of the data?** Yes. Experimental Setup gives the
training web text (about the same number of characters, 20 million, per language for all
81 languages, and the total) and the evaluation sets. The appendix gives
the views mix, the gold-sentence share and the gold sentences removed by
decontamination ("Decontamination", macros from the final seed-0 corpus
manifest). The development data used for selection is named in Setup
(the threshold rule). Decided 10 Dec: no per-language data table,
because every language has the same web budget.

## C. Computational experiments

**C1. Parameters, compute budget, infrastructure?** Yes: model sizes
in the speed table, and the student's multiply-accumulates per byte in
Method. Teacher labelling and student training ran on one consumer GPU
(NVIDIA GTX 1660 SUPER, 6 GB). Every speed measurement ran on one laptop
CPU (Intel Core i7-1195G7, 4 cores, 8 threads, 15 GB RAM, no GPU). Accuracy
evaluations ran on the CPUs of both machines ("Ethical Considerations",
Compute), with the total GPU hours and CPU core-hours counted from the
run logs and result files (`scripts/paper/compute_budget.py`, lower
bounds, regenerated at the paper freeze).

**C2. Experimental setup and hyperparameters?** Yes: Method, Experimental
Setup and the appendix "Training details" (optimizer, schedule, batch
size, view mixture, gold weight, selection on development data only).
Searched, on the development data of the 20 Phase-1 languages only
(`docs/STATUS.md` D30 to D36, D41; `results/phase1/g1/`):
- student compute: chosen by speed, not accuracy. Untrained pilot, 2x
  and 4x students were timed and the 4x, the largest under the 10x
  speed bar, was trained (D30, D32); a width-120 student at 1.56x the
  4x's compute was then trained and compared on dev (D33), and the 4x
  kept;
- teacher: sat-3l-sm against sat-12l-sm targets (sat-3l-sm kept);
- input: plain byte embeddings against added hashed byte n-gram tables
  (2^20 x 16, orders 3/4/6/8) and a table twice as large (the first
  table kept);
- the decision threshold of each model, on a grid, by the rule fixed
  in D35 before any 81-language student existed;
- the checkpoint: the best clean development criterion, evaluated every
  500 steps.
Not searched: the optimizer settings (AdamW, learning rate 1e-3, the
trainer's default since it was written), the warm-up and cosine
schedule, batch and window size, the view mixture and the gold weight
were set once and used for every student. The training length (12,000
steps) was kept after the development curve of the first 4x student
was flat from about step 6,000 (D32). The D40 ablations (clean-only
views, 25% and 50% of the data, soft against hard targets, a deeper
student at the same compute) and seed replicates are reported as
analysis, not used for selection.

**C3. Descriptive statistics?** Yes: 95% confidence intervals from a
paired bootstrap (10,000 resamples over blocks of ten sentences); three
seeds for the main student, each with its own interval, and their mean
and standard deviation; seed replicates of two development students to
show training variance; speed as
the median of three timed repetitions after a three-minute warm-up
(D31; minimum and maximum in the raw timing files).

**C4. Existing packages?** Yes: ONNX Runtime 1.32.0, PyTorch 2.7.1 (CUDA 12.6
build for labelling and training on the GPU, CPU build for evaluation),
transformers 4.51.3, wtpsplit 2.2.2, the Moses tokenizer (no HTML
escaping) for the corruption, and the official SEPP-NLG scorer; versions
of every baseline tool in the appendix and in `results/baselines/AUDIT.md`.

## D. Human annotators

**D1 to D5.** Not applicable: no human annotation or human participants.

## E. AI assistants

**E1. Information about AI assistant use?** TODO for the owner: confirm
and adjust. Draft answer: AI agents were used throughout. Software
(training, evaluation and analysis code) was written by AI coding agents
under the authors' direction; the authors specified each task, reviewed
the code and verified the results against raw outputs. The text was
drafted with an AI assistant and revised by the authors, who take full
responsibility for all content. All numbers are generated from committed
result files by scripts and checked against the text by a script. No AI
system is an author.

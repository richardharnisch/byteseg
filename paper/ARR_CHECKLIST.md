# ARR Responsible NLP checklist: draft answers

Draft by the session for the owner, who submits. Answers point to paper
sections; `TODO(results)` items fill in once the final results exist,
`TODO(owner)` items are the owner's to confirm. Re-check every pointer
against the final PDF before pasting into OpenReview.

## A. For every submission

- **A1 Limitations.** Yes: section "Limitations" (hardware, evaluation
  reproduction, scope of languages, noisy text).
- **A2 Potential risks.** Yes: "Ethical Considerations", paragraph "Use and
  risks" (silent error propagation into downstream systems; accuracy
  varies by language, reported per language).

## B. Scientific artifacts

Used: SaT models (wtpsplit, MIT), XLM-R tokenizer (via SaT), FineWeb and
FineWeb-2 (ODC-By 1.0), Universal Dependencies treebanks (per-treebank
licences), SaT's evaluation sets (OPUS-100, Ersatz/WMT, TED-derived sets,
UD), SEPP-NLG 2021 data and official scorer, baseline tools (Punkt/NLTK,
PySBD, spaCy, Stanza, UDPipe, Trankit, Ersatz, NNSplit, Blingfire,
syntok, segtok, razdel, anySeg). Created: the student models, the
inference package, evaluation and timing scripts.

- **B1 Cite creators.** Yes: Related Work, Experimental Setup, Appendix;
  tool versions pinned in `results/baselines/AUDIT.md`.
- **B2 Licences and terms.** Yes: "Ethical Considerations", "Data and
  licences" (ODC-By; UD licences vary, some non-commercial; TED terms
  forbid training, so TED-derived sets are evaluation only).
  TODO(owner): the released model and code licence (repository LICENSE is
  MIT; the ethics section still carries the owner TODO).
- **B3 Intended use.** Yes: models used within their terms (evaluation
  data never used for training; decontamination in Appendix). The
  released student is for sentence segmentation; the licence and model
  card state the training-data terms.
- **B4 Personal information / offensive content.** Partly: web text can
  contain both; we rely on FineWeb's filtering (PII anonymisation of
  e-mail and IP addresses) and did not add our own; stated in "Data and
  licences". No text is released, only weights.
- **B5 Documentation of artifacts.** Yes: languages, sources and sizes of
  the training data (Method, Appendix); the model card in the release.
  TODO(results): final language list and character counts.
- **B6 Statistics.** Yes: evaluation sets per language and corpus in the
  Appendix per-language table; training data sizes in the Appendix.
  TODO(results): fill from the final data manifest.

## C. Computational experiments

- **C1 Parameters, compute, infrastructure.** Yes: student size (Method,
  Appendix); hardware in "Ethical Considerations" ("Compute") and
  Limitations; one consumer GPU (NVIDIA GTX 1660 SUPER, 6 GB) for
  teacher labelling and training, one laptop CPU (Intel Core i7-1195G7,
  4 cores, 8 threads) for evaluation and speed. TODO(results): GPU hours
  for labelling and training, CPU hours for evaluation and timing, from
  the run logs.
- **C2 Setup and hyperparameters.** Yes: Experimental Setup and Appendix
  (training schedule, data mixture, thresholds: one per model, chosen on
  dev). TODO(results): the final values and how many configurations were
  tried on dev (Phase 1 and Phase 2 runs in `docs/STATUS.md`).
- **C3 Descriptive statistics.** Yes: 95% paired block-bootstrap
  confidence intervals for every F1 difference; three training seeds for
  the final configuration; timing medians over repetitions with min and
  max. TODO(results): seed spread.
- **C4 Existing packages.** Yes: versions and settings of every baseline
  tool in the Appendix and `results/baselines/AUDIT.md`; ONNX Runtime
  version and session settings in the Appendix speed protocol.

## D. Human annotators or participants

- **D1 to D5.** No human annotation or participants. Gold labels come
  from existing treebanks and corpora; teacher labels from SaT.

## E. AI assistants

- **E1 Use of AI assistants.** Yes. TODO(owner): confirm the wording
  against ACL's current policy. Draft: "AI assistants wrote most of the
  code (implementation tasks specified and reviewed by the authors) and
  drafted the paper text under the authors' direction. All numbers are
  generated from committed result files by scripts and checked against
  the text by a script; the authors reviewed every claim." The paper's
  "Ethical Considerations" has the same statement.

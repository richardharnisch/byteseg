# Owner action needed

Open items only. No decision about the paper's claim is pending.

## 1. ARR submission (deadline 4 January 2027, AoE)

Requirements as checked against the official pages on 8 December 2026
(aclrollingreview.org/cfp, /sustainable-reviewing-2026, /qualifications;
2027.aclweb.org/calls/main).

1. **OpenReview profiles for every author**, complete, with ORCiD (and DBLP
   or ACL Anthology links if available). Adding a co-author by email only
   is no longer accepted.
2. **A qualified service contributor** for the submission. ARR guarantees
   review only for submissions that name one; others enter a lottery and
   may be desk rejected. The contributor:
   - must qualify: PhD holders or postdocs/faculty with at least 2
     publications in major CL venues (ACL, EMNLP, NAACL, EACL, COLING,
     CoNLL, TACL, CL, LREC, ...) or Findings; doctoral students or industry
     researchers with at least a Master's degree with at least 3;
   - may be an author or a non-author, and vouches that the paper is ready
     for a top-tier venue;
   - agrees to review five papers (or meta-review eight) per nominated
     paper, and may serve for at most two submissions per cycle;
   - must submit the registration form within 48 hours after the
     submission deadline.
3. **The submission itself**: the PDF, the Responsible NLP checklist
   answers (`docs/ARR_CHECKLIST.md`) and the metadata.

Steps: complete your OpenReview profile and decide the author list; choose
the service contributor (for example your supervisor or a qualified
co-author) and confirm that they are named on at most two submissions in
the January 2027 cycle; submit. The paper stays anonymous.

## 2. To confirm before submission

- **Licence of the released model and code.** The repository's `LICENSE`
  is MIT (as SaT). The student is trained on FineWeb/FineWeb-2 (ODC-By
  1.0) and UD training splits, some of whose treebank licences exclude
  commercial use. Decide the model licence and whether the non-commercial
  treebanks stay in the final training mix. Until then: MIT for code and
  model, with the data terms in the model card.
- **AI-assistance statement.** `paper/sections/ethics.tex` ("AI
  assistance") and `docs/ARR_CHECKLIST.md` (E1) say that AI assistants
  wrote most of the code and drafted the text under the authors'
  direction. Confirm or edit against ACL's current policy. Two
  `% TODO(owner)` comments in `paper/sections/ethics.tex` (licence and AI
  assistance; not typeset) are removed once you have decided.
- **Samples in a public release.** Whether `data/distill_pilot/` and
  `data/corpus/samples/` (short web-text excerpts) go into any public
  release. Until then: excluded. The history keeps them either way, so a
  public release would be a fresh export of the tree.
- **The ARR checklist** (`docs/ARR_CHECKLIST.md`): read the draft answers
  and the remaining `TODO` items.
- **Title (proposal; the current one stays until you decide).** The
  routed pair (D45 to D51) puts the paper's system on the frontier with
  and without punctuation, in every seed. Details are in
  `docs/STATUS.md` D51 and paper Appendix G.
  - Current title: "A Byte-Level Sentence Segmenter on the
    Speed-Accuracy Frontier for Text without Punctuation".
  - Proposal: "Byte-Level Sentence Segmenters on the Speed-Accuracy
    Frontier with and without Punctuation".
  - The current title is still true: the single student is on the
    frontier without punctuation. It does not name the clean-text
    result, which the abstract now reports. Change `paper/main.tex`
    (`\title`) and the README's first paragraph if you prefer the
    proposal.

## 3. Optional

- **A CPU measurement of WtP** before camera-ready. Reviewers asked for it,
  and the paper names it as not measured.
- **Codex as a reviewer.** `codex exec` on codeserver fails with "Your
  access token could not be refreshed" although `codex login status`
  reports a login. Only if you want Codex back: run `codex logout` and
  then `codex login` with your ChatGPT account.

## 4. Later

Publish the repository and the model, if and when the paper is accepted.
Nothing is published from the repository before that.

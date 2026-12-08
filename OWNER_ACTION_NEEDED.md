# Owner action needed

Written 8 December 2026 by the lead orchestrator. Two items need you; neither
blocks tonight's work. Everything else continues without you (see "What
happens meanwhile").

## 1. Snellius access (GPU and CPU)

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

## What happens meanwhile

The session sets up this machine, runs Phase 0 (gates G0c, G0b, G0a), and
then designs and runs the strongest CPU-feasible student training. It
prepares Snellius job scripts and data staging so that GPU work can start
the day access exists. Progress is recorded in `docs/STATUS.md`.

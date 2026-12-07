# v219 study data: UD 2.19 text variants with exact gold

This report documents the study data built for the v219 plan (corrupted-text
sentence segmentation): UD 2.19 checkouts, corruption variants with exact
gold sentence-end offsets, per-split metadata for statistics, and the
statistics module that consumes it (`src/microsplit/metrics2.py`).

Everything below was produced by `scripts/build_v219.py` and verified by the
asserts described in "Verification"; the per-split/per-variant detail is in
`results/data_v219/stats.json` (all numbers in this report come from it).

## Provenance (UD 2.19)

All 17 treebank repos have an `r2.19` tag (`git ls-remote --tags`); each
clone is a shallow checkout at that tag. For four treebanks the `r2.19` tag
points at the SAME commit as an older release tag (the treebank did not
change in 2.19); the table records this. `git describe --tags --exact`
picks the older tag name in those clones because tag auto-following copies
every tag at the fetched commit.

| Treebank repo | tag (checkout) | note | commit |
|---|---|---|---|
| UD_English-EWT | r2.19 | | `6b021622f3ab7902730f313fa5955a8b8cdd52b8` |
| UD_English-GUM | r2.19 | | `e92f501b037ebd38387d7479b99aa2a0c45b779e` |
| UD_English-PUD | r2.19 | | `b476442618b0bd52c973bbc0235205397f765f03` |
| UD_French-GSD | r2.19 | | `8759a998981de2e5e144d92c4fcdcee143ce99b2` |
| UD_German-GSD | r2.19 | = r2.18 commit (unchanged in 2.19) | `81d8c3612a88f5867fd089e9c0a5466ef230078b` |
| UD_Hindi-HDTB | r2.19 | | `54967649fa207179d8a2ff9a3c6acaa201445766` |
| UD_Italian-ISDT | r2.19 | = r2.18 = r2.17 commit (unchanged) | `4852011b996b9ec30d884a7a48e1118d0ce928f6` |
| UD_Korean-Kaist | r2.19 | | `1fbabb639c195dc246cecf436fffc96c49f3ec90` |
| UD_Polish-PDB | r2.19 | | `52f3630b7a72d0ded5aa9be6b0d3263e6c6cf775` |
| UD_Russian-PUD | r2.19 | | `878b61922328a8cecdec890a4352de981fcae5da` |
| UD_Russian-SynTagRus | r2.19 | | `26a8054a4ec7262af0d962534ee69e3c47218419` |
| UD_Russian-Taiga | r2.19 | | `25ec1a29bedcb51b8ca48f31b26f2cd8818739db` |
| UD_Spanish-AnCora | r2.19 | | `bdb41b5f95db8e0a64217fcb8d15cd3ad38c34db` |
| UD_Spanish-GSD | r2.19 | | `c262f3ca7897ea3b7719731d5958948614e3a214` |
| UD_Spanish-PUD | r2.19 | | `e7ae2691ecf36988467016f57647dffb43d047bd` |
| UD_Turkish-BOUN | r2.19 | = r2.18 commit (unchanged in 2.19) | `0def94a229dcbc28d32192b0138b560c075c6d87` |
| UD_Turkish-IMST | r2.19 | = r2.18 commit (unchanged in 2.19) | `64da444f835fdb32630ebd9c3f1f00760dbf3c53` |

Clones: `data/ud219/<UD_Treebank>` (25 conllu splits; Russian-Taiga train
is split into train-a..train-e, all included).

## What is built

`data/v219/<Treebank>/<split>/<variant>/` with `text.txt`,
`gold.json` (sorted sentence-end char offsets),
`para.json` (sorted paragraph-end char offsets; empty for `_flat`
variants), `sentences.json`; plus `data/v219/<Treebank>/<split>/meta.json`.
Splits: train/dev/test where present. 45 splits, 404,612 clean sentences,
38,009,511 clean chars; 450 variant directories.

Variants (5 corruptions x 2 layouts):

- `clean` - exactly the current builder output (same forms, SpaceAfter,
  newdoc/newpar, mid-sentence NewPar=Yes handling).
- `nopunct_tok` - drop tokens whose UPOS is PUNCT; a multiword-token
  surface is dropped only if ALL its covered words are PUNCT
  (`build_v219` feeds covered-word UPOS through a deferred-emission path
  added for this purpose).
- `nopunct_all` - remove every character whose `unicodedata.category`
  starts with `P` from every surface form; drop forms that become empty.
- `lower` - length-preserving character-wise lowercasing; Turkish treebanks
  (IMST, BOUN) use İ→i and I→ı; any character whose lowercase form is more
  than one code point stays unchanged (asserted equal length per form).
- `nopunct_all_lower` - `nopunct_all` then `lower`.

Layouts:

- para layout (no suffix): one paragraph per line, blank line between
  paragraphs, no 80-char wrapping - i.e. the clean builder contracted to
  `ConlluToText(wrap=False)`. The final flush appends a trailing `\n`, so
  texts end in exactly one newline (same as the pre-existing `wrap=False`
  protocol data).
- `_flat` layout: paragraph cells rstripped and joined by a single space;
  no newlines anywhere; `para.json` is empty.

### Exact spacing rule (as implemented)

The emission tracks a "gap" between the last emitted character and the
next emission, with two state bits: `gap_ws` (the uncorrupted text has
whitespace somewhere in this gap - the `SpaceAfter` of any dropped or
surviving token inside it) and `gap_done` (the single gap space was
already written).

- If the uncorrupted text had whitespace between two surviving
  characters, EXACTLY ONE space separates them after corruption; if it
  did not (e.g. `Mr.` + `Smith` glued in the clean text), the surviving
  characters stay glued (`MrSmith`).
- At most one space is ever written per gap: several dropped tokens in a
  gap, or a materialized sentence-end join space plus dropped leading
  tokens of the next sentence, still collapse to one space.
- The clean builder never emits a leading space, so a gap open at the
  start of a line is suppressed (paragraph-initial dropped punctuation
  does not shift the line).
- A paragraph break erases the open gap (the blank line is the only
  whitespace there).
- A sentence whose tokens are all dropped disappears, and its
  SpaceAfter bits OR into the surrounding gap (still one space); the
  count is kept in `dropped_sentences`.
- A paragraph left empty by drops vanishes (no blank line, no empty
  paragraph), counted in `dropped_paragraphs`.

## Verification (all run, none skipped)

1. **Perl byte-identity, default arguments**: `scripts/check_port.py` after
   the hook edit: `files checked: 25, mismatches: 0` against
   `/tmp/opencode/ud-tools/conllu_to_text.pl` (wrap=True default path).
2. **Clean variant == unhooked builder**: for every split, the clean
   variant is built WITH the hook and asserted equal (text, sentences,
   gold) to the plain `build_from_conllu(files, wrap=False)` - the
   strongest regression net for the hook (45/45 splits passed).
3. **Walker identity**: for every variant and layout,
   `segments_to_offsets(text, sentences) == set(gold)` (same assertion
   style as `scripts/build_ud.py`); the build raises on any mismatch
   (450/450 passed; plus an independent re-validation of all 450 dirs
   from disk, 0 problems).
4. **Structure alignment**: scan sentence count == builder sentence
   events (kept + dropped); kept positions == gold (asserted per split).
5. **Gold sanity**: analytic gold strictly increasing (builder assert);
   no double spaces introduced by corruption (validator + stats: 0
   occurrences across all 450 texts; the clean texts may contain them
   only from Perl-protocol data, checked 0 here).
6. **Units**: meta unit ranges partition `[0, len(text))` contiguously
   starting at 0 for all 450 (validated from disk).

## Document order (heuristic + evidence)

A split is **doc-ordered** iff its sentences can be grouped into coherent
contiguous documents. Evidence and rule (recorded per split in
`meta.json` under `doc_ordered`):

- With `# newdoc` markers: documents are the newdoc groups. A group is
  "shuffled" if it contains >= 3 sent_id document-key runs and > 30% of
  its within-key number steps jump by more than 2 (sentences sampled with
  gaps). ANY shuffled group makes the split not doc-ordered, because its
  content is provably interleaved/sampled across documents.
- Without `# newdoc` markers, sent_id structure decides:
  - a flat renumbered pool (<= 2 keys in <= 2 runs covering the split;
    e.g. `test-s1..s2215`) carries no document order;
  - a document key appearing in > 1 separated run = interleaving;
  - non-monotone or wildly gapped numbering within a key run = sampling;
  - otherwise: >= 3 coherent whole-document key runs = doc-ordered.

Results: **the five known unordered test sets are confirmed** (with
evidence above and in meta.json: fr GSD, de GSD, es GSD, pl PDB - flat
renumbered pools; it ISDT - shuffled newdoc groups with interleaved
document keys and number gaps, e.g. `isst_tanl-3, -14, -52, -89 ...`
sampled inside one group). The dev splits of those five show the same
signatures, as do the fr/de/es GSD and pl PDB train splits. Exception:
**it ISDT train is doc-ordered** (26 coherent newdoc groups, no sampled
group detected) - the shuffle entered the released dev/test, not train.
**Two new sets are not doc-ordered:** hi HDTB (flat renumbered pool, no
newdoc/newpar) and tr BOUN (5 document keys appearing in 778/786
separated runs - fully interleaved). **ko Kaist is doc-ordered** despite
no newdoc: 8-9 contiguous serialized document key runs per split.

| Treebank/split | sents | docs | paras | doc-ordered | unit type | unit count (clean) | evidence |
|---|---:|---:|---:|---|---|---:|---|
| English-EWT/dev | 2,001 | 319 | 751 | True | doc | 318 | n_newdoc=318 |
| English-EWT/test | 2,077 | 317 | 855 | True | doc | 316 | n_newdoc=316 |
| English-EWT/train | 12,544 | 541 | 2,463 | True | doc | 540 | n_newdoc=540 |
| English-GUM/dev | 1,575 | 31 | 568 | True | doc | 30 | n_newdoc=30 |
| English-GUM/test | 1,464 | 31 | 564 | True | doc | 30 | n_newdoc=30 |
| English-GUM/train | 11,314 | 198 | 4,553 | True | doc | 197 | n_newdoc=197 |
| English-PUD/test | 1,000 | 398 | 398 | True | doc | 397 | n_newdoc=397 |
| French-GSD/dev | 1,476 | 1 | 1 | False | sentence | 1,476 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| French-GSD/test | 416 | 1 | 1 | False | sentence | 416 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| French-GSD/train | 14,450 | 1 | 1 | False | sentence | 14,450 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| German-GSD/dev | 799 | 1 | 1 | False | sentence | 799 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| German-GSD/test | 977 | 1 | 1 | False | sentence | 977 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| German-GSD/train | 13,813 | 1 | 1 | False | sentence | 13,813 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| Hindi-HDTB/dev | 1,659 | 1 | 1 | False | sentence | 1,659 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| Hindi-HDTB/test | 1,684 | 1 | 1 | False | sentence | 1,684 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| Hindi-HDTB/train | 13,306 | 1 | 1 | False | sentence | 13,306 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| Italian-ISDT/dev | 564 | 3 | 3 | False | sentence | 564 | 1 newdoc group(s) contain sampled/interleaved sentences (>=3 key ru... |
| Italian-ISDT/test | 482 | 3 | 3 | False | sentence | 482 | 2 newdoc group(s) contain sampled/interleaved sentences (>=3 key ru... |
| Italian-ISDT/train | 13,121 | 27 | 27 | True | sentence | 13,121 | n_newdoc=26 |
| Korean-Kaist/dev | 2,066 | 1 | 1 | True | sentence | 2,066 | n_newdoc=0, 9 coherent key runs |
| Korean-Kaist/test | 2,287 | 1 | 1 | True | sentence | 2,287 | n_newdoc=0, 8 coherent key runs |
| Korean-Kaist/train | 23,010 | 1 | 1 | True | sentence | 23,010 | n_newdoc=0, 80 coherent key runs |
| Polish-PDB/dev | 2,215 | 1 | 1 | False | sentence | 2,215 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| Polish-PDB/test | 2,215 | 1 | 1 | False | sentence | 2,215 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| Polish-PDB/train | 17,722 | 1 | 1 | False | sentence | 17,722 | flat renumbered sent_id pool covers the whole split (<=2 keys, <=2 ... |
| Russian-PUD/test | 1,000 | 398 | 398 | True | doc | 397 | n_newdoc=397 |
| Russian-SynTagRus/dev | 8,906 | 9 | 9 | True | sentence | 8,906 | n_newdoc=8 |
| Russian-SynTagRus/test | 8,800 | 11 | 11 | True | sentence | 8,800 | n_newdoc=10 |
| Russian-SynTagRus/train | 69,631 | 94 | 94 | True | doc | 94 | n_newdoc=93 |
| Russian-Taiga/dev | 1,260 | 3 | 58 | True | para | 57 | n_newdoc=2 |
| Russian-Taiga/test | 1,217 | 4 | 461 | True | para | 461 | n_newdoc=3 |
| Russian-Taiga/train | 119,490 | 3,199 | 5,383 | True | doc | 3,199 | n_newdoc=3198 |
| Spanish-AnCora/dev | 1,654 | 156 | 156 | True | doc | 155 | n_newdoc=155 |
| Spanish-AnCora/test | 1,721 | 169 | 169 | True | doc | 168 | n_newdoc=168 |
| Spanish-AnCora/train | 14,287 | 1,313 | 1,313 | True | doc | 1,312 | n_newdoc=1312 |
| Spanish-GSD/dev | 1,400 | 1 | 1 | False | sentence | 1,400 | 6 non-monotone number steps inside key runs: sentences sampled/shuf... |
| Spanish-GSD/test | 427 | 1 | 1 | False | sentence | 427 | 1 non-monotone number steps inside key runs: sentences sampled/shuf... |
| Spanish-GSD/train | 14,186 | 1 | 1 | False | sentence | 14,186 | 49 non-monotone number steps inside key runs: sentences sampled/shu... |
| Spanish-PUD/test | 1,000 | 398 | 398 | True | doc | 397 | n_newdoc=397 |
| Turkish-BOUN/dev | 979 | 1 | 1 | False | sentence | 979 | 5 document key(s) appear in several separated runs: sentences inter... [5 keys in multiple runs] |
| Turkish-BOUN/test | 979 | 1 | 1 | False | sentence | 979 | 5 document key(s) appear in several separated runs: sentences inter... [5 keys in multiple runs] |
| Turkish-BOUN/train | 7,803 | 1 | 1 | False | sentence | 7,803 | 5 document key(s) appear in several separated runs: sentences inter... [5 keys in multiple runs] |
| Turkish-IMST/dev | 1,100 | 68 | 68 | True | doc | 67 | n_newdoc=67 |
| Turkish-IMST/test | 1,100 | 48 | 48 | True | doc | 47 | n_newdoc=47 |
| Turkish-IMST/train | 3,435 | 56 | 56 | True | doc | 55 | n_newdoc=55 |


Accounting notes for the table above: `docs`/`paras` count sent_id-level
newdoc/newpar groups plus one implicit group 0 (a file that starts with
`# newdoc` has a zero-sentence implicit group 0, so docs = markers + 1);
`unit count` counts groups that actually end a kept sentence (99.9% of the
time = markers; Taiga-dev's 57 vs 58 is the empty implicit group). Train
split unit counts: doc units wherever >= 30 docs (SynTagRus train 94 docs,
Taiga train 3,199); dev/test unit types are given above where it matters
(the bootstrap sets are evaluated on dev/test).

## Bootstrap units (per split, in meta.json)

`meta.json` stores `unit_type` and `units[<variant>]` = list of
`[start_char, end_char)` ranges for each of the 10 variant layouts
(`clean`, ..., `nopunct_all_lower`, each also `_flat`). Rule: documents if
the split has >= 30 documents; else paragraphs if >= 30 paragraphs; else
sentences. Ranges are contiguous partitions of the variant's text, built
from the last kept sentence end of each group (dropped sentences merge into
the following unit; groups without kept content merge into the next).
Inside `metrics2.counts_per_unit`, a boundary at offset `o` is assigned to
the unit containing character `o-1` (the last character of the sentence),
`o == 0` maps to the first unit; the assignment is total and disjoint by
construction, and summed unit counts recover corpus totals exactly.

## Variant statistics

`terminal-end frac` = fraction of gold sentence ends whose preceding
non-space character is in `microsplit.triggers.TERMINALS`.
`cand. recall` = |gold ∩ (candidates ∪ paragraph ends)| / |gold|
(word-gap candidates make corrupted text keep recall ~99-100%).


### Variant statistics - test sets

| Treebank | variant | chars | chars flat | sents | dropped sents | dropped paras | paras | para ends | terminal-end frac | cand. recall | cand. recall flat | units |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| English-EWT | clean | 126,391 | 124,683 | 2,077 | 0 | 0 | 854 | 853 | 0.6991 | 0.9995 | 0.9995 | 316 |
| English-EWT | nopunct_tok | 122,651 | 120,975 | 2,046 | 31 | 16 | 838 | 837 | 0.0039 | 0.9936 | 0.9936 | 316 |
| English-EWT | nopunct_all | 121,118 | 119,442 | 2,042 | 35 | 16 | 838 | 837 | 0.0000 | 0.9936 | 0.9936 | 316 |
| English-EWT | lower | 126,391 | 124,683 | 2,077 | 0 | 0 | 854 | 853 | 0.6991 | 0.9995 | 0.9995 | 316 |
| English-EWT | nopunct_all_lower | 121,118 | 119,442 | 2,042 | 35 | 16 | 838 | 837 | 0.0000 | 0.9936 | 0.9936 | 316 |
| English-GUM | clean | 144,371 | 143,245 | 1,464 | 0 | 0 | 563 | 562 | 0.8839 | 1.0000 | 1.0000 | 30 |
| English-GUM | nopunct_tok | 140,680 | 139,554 | 1,464 | 0 | 0 | 563 | 562 | 0.0041 | 0.9993 | 0.9993 | 30 |
| English-GUM | nopunct_all | 140,047 | 138,921 | 1,464 | 0 | 0 | 563 | 562 | 0.0000 | 0.9993 | 0.9993 | 30 |
| English-GUM | lower | 144,371 | 143,245 | 1,464 | 0 | 0 | 563 | 562 | 0.8839 | 1.0000 | 1.0000 | 30 |
| English-GUM | nopunct_all_lower | 140,047 | 138,921 | 1,464 | 0 | 0 | 563 | 562 | 0.0000 | 0.9993 | 0.9993 | 30 |
| English-PUD | clean | 111,929 | 111,135 | 1,000 | 0 | 0 | 397 | 396 | 0.9780 | 1.0000 | 1.0000 | 397 |
| English-PUD | nopunct_tok | 109,443 | 108,649 | 1,000 | 0 | 0 | 397 | 396 | 0.0020 | 0.9990 | 0.9990 | 397 |
| English-PUD | nopunct_all | 109,149 | 108,355 | 1,000 | 0 | 0 | 397 | 396 | 0.0000 | 0.9990 | 0.9990 | 397 |
| English-PUD | lower | 111,929 | 111,135 | 1,000 | 0 | 0 | 397 | 396 | 0.9780 | 1.0000 | 1.0000 | 397 |
| English-PUD | nopunct_all_lower | 109,149 | 108,355 | 1,000 | 0 | 0 | 397 | 396 | 0.0000 | 0.9990 | 0.9990 | 397 |
| French-GSD | clean | 49,638 | 49,636 | 416 | 0 | 0 | 1 | 0 | 0.9688 | 1.0000 | 1.0000 | 416 |
| French-GSD | nopunct_tok | 48,287 | 48,285 | 416 | 0 | 0 | 1 | 0 | 0.0000 | 0.9976 | 0.9976 | 416 |
| French-GSD | nopunct_all | 47,664 | 47,662 | 416 | 0 | 0 | 1 | 0 | 0.0000 | 0.9976 | 0.9976 | 416 |
| French-GSD | lower | 49,638 | 49,636 | 416 | 0 | 0 | 1 | 0 | 0.9688 | 1.0000 | 1.0000 | 416 |
| French-GSD | nopunct_all_lower | 47,664 | 47,662 | 416 | 0 | 0 | 1 | 0 | 0.0000 | 0.9976 | 0.9976 | 416 |
| German-GSD | clean | 98,021 | 98,019 | 977 | 0 | 0 | 1 | 0 | 0.8659 | 1.0000 | 1.0000 | 977 |
| German-GSD | nopunct_tok | 95,220 | 95,218 | 977 | 0 | 0 | 1 | 0 | 0.0010 | 0.9990 | 0.9990 | 977 |
| German-GSD | nopunct_all | 95,443 | 95,441 | 977 | 0 | 0 | 1 | 0 | 0.0000 | 0.9990 | 0.9990 | 977 |
| German-GSD | lower | 98,021 | 98,019 | 977 | 0 | 0 | 1 | 0 | 0.8659 | 1.0000 | 1.0000 | 977 |
| German-GSD | nopunct_all_lower | 95,443 | 95,441 | 977 | 0 | 0 | 1 | 0 | 0.0000 | 0.9990 | 0.9990 | 977 |
| Hindi-HDTB | clean | 169,651 | 169,649 | 1,684 | 0 | 0 | 1 | 0 | 0.9947 | 1.0000 | 1.0000 | 1,684 |
| Hindi-HDTB | nopunct_tok | 165,324 | 165,322 | 1,684 | 0 | 0 | 1 | 0 | 0.0000 | 0.9994 | 0.9994 | 1,684 |
| Hindi-HDTB | nopunct_all | 165,120 | 165,118 | 1,684 | 0 | 0 | 1 | 0 | 0.0000 | 0.9994 | 0.9994 | 1,684 |
| Hindi-HDTB | lower | 169,651 | 169,649 | 1,684 | 0 | 0 | 1 | 0 | 0.9947 | 1.0000 | 1.0000 | 1,684 |
| Hindi-HDTB | nopunct_all_lower | 165,120 | 165,118 | 1,684 | 0 | 0 | 1 | 0 | 0.0000 | 0.9994 | 0.9994 | 1,684 |
| Italian-ISDT | clean | 53,367 | 53,361 | 482 | 0 | 0 | 3 | 2 | 1.0000 | 1.0000 | 1.0000 | 482 |
| Italian-ISDT | nopunct_tok | 52,172 | 52,166 | 482 | 0 | 0 | 3 | 2 | 0.0000 | 0.9979 | 0.9979 | 482 |
| Italian-ISDT | nopunct_all | 51,890 | 51,884 | 482 | 0 | 0 | 3 | 2 | 0.0000 | 0.9979 | 0.9979 | 482 |
| Italian-ISDT | lower | 53,367 | 53,361 | 482 | 0 | 0 | 3 | 2 | 1.0000 | 1.0000 | 1.0000 | 482 |
| Italian-ISDT | nopunct_all_lower | 51,890 | 51,884 | 482 | 0 | 0 | 3 | 2 | 0.0000 | 0.9979 | 0.9979 | 482 |
| Korean-Kaist | clean | 108,100 | 108,098 | 2,287 | 0 | 0 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | 2,287 |
| Korean-Kaist | nopunct_tok | 104,991 | 104,989 | 2,287 | 0 | 0 | 1 | 0 | 0.0000 | 0.9996 | 0.9996 | 2,287 |
| Korean-Kaist | nopunct_all | 104,669 | 104,667 | 2,287 | 0 | 0 | 1 | 0 | 0.0000 | 0.9996 | 0.9996 | 2,287 |
| Korean-Kaist | lower | 108,100 | 108,098 | 2,287 | 0 | 0 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | 2,287 |
| Korean-Kaist | nopunct_all_lower | 104,669 | 104,667 | 2,287 | 0 | 0 | 1 | 0 | 0.0000 | 0.9996 | 0.9996 | 2,287 |
| Polish-PDB | clean | 196,170 | 196,168 | 2,215 | 0 | 0 | 1 | 0 | 0.9833 | 1.0000 | 1.0000 | 2,215 |
| Polish-PDB | nopunct_tok | 190,017 | 190,015 | 2,215 | 0 | 0 | 1 | 0 | 0.0000 | 0.9995 | 0.9995 | 2,215 |
| Polish-PDB | nopunct_all | 189,913 | 189,911 | 2,215 | 0 | 0 | 1 | 0 | 0.0000 | 0.9995 | 0.9995 | 2,215 |
| Polish-PDB | lower | 196,170 | 196,168 | 2,215 | 0 | 0 | 1 | 0 | 0.9833 | 1.0000 | 1.0000 | 2,215 |
| Polish-PDB | nopunct_all_lower | 189,913 | 189,911 | 2,215 | 0 | 0 | 1 | 0 | 0.0000 | 0.9995 | 0.9995 | 2,215 |
| Russian-PUD | clean | 118,312 | 117,518 | 1,000 | 0 | 0 | 397 | 396 | 1.0000 | 1.0000 | 1.0000 | 397 |
| Russian-PUD | nopunct_tok | 115,249 | 114,455 | 1,000 | 0 | 0 | 397 | 396 | 0.0020 | 0.9990 | 0.9990 | 397 |
| Russian-PUD | nopunct_all | 115,023 | 114,229 | 1,000 | 0 | 0 | 397 | 396 | 0.0000 | 0.9990 | 0.9990 | 397 |
| Russian-PUD | lower | 118,312 | 117,518 | 1,000 | 0 | 0 | 397 | 396 | 1.0000 | 1.0000 | 1.0000 | 397 |
| Russian-PUD | nopunct_all_lower | 115,023 | 114,229 | 1,000 | 0 | 0 | 397 | 396 | 0.0000 | 0.9990 | 0.9990 | 397 |
| Russian-SynTagRus | clean | 903,087 | 903,065 | 8,800 | 0 | 0 | 11 | 10 | 0.9936 | 0.9998 | 0.9998 | 8,800 |
| Russian-SynTagRus | nopunct_tok | 871,310 | 871,288 | 8,800 | 0 | 0 | 11 | 10 | 0.0011 | 0.9995 | 0.9995 | 8,800 |
| Russian-SynTagRus | nopunct_all | 869,478 | 869,456 | 8,800 | 0 | 0 | 11 | 10 | 0.0000 | 0.9995 | 0.9995 | 8,800 |
| Russian-SynTagRus | lower | 903,087 | 903,065 | 8,800 | 0 | 0 | 11 | 10 | 0.9936 | 0.9998 | 0.9998 | 8,800 |
| Russian-SynTagRus | nopunct_all_lower | 869,478 | 869,456 | 8,800 | 0 | 0 | 11 | 10 | 0.0000 | 0.9995 | 0.9995 | 8,800 |
| Russian-Taiga | clean | 82,790 | 81,868 | 1,217 | 0 | 0 | 461 | 460 | 0.7970 | 1.0000 | 1.0000 | 461 |
| Russian-Taiga | nopunct_tok | 78,888 | 77,966 | 1,217 | 0 | 0 | 461 | 460 | 0.0099 | 0.9992 | 0.9992 | 461 |
| Russian-Taiga | nopunct_all | 78,319 | 77,397 | 1,217 | 0 | 0 | 461 | 460 | 0.0000 | 0.9992 | 0.9992 | 461 |
| Russian-Taiga | lower | 82,790 | 81,868 | 1,217 | 0 | 0 | 461 | 460 | 0.7970 | 1.0000 | 1.0000 | 461 |
| Russian-Taiga | nopunct_all_lower | 78,319 | 77,397 | 1,217 | 0 | 0 | 461 | 460 | 0.0000 | 0.9992 | 0.9992 | 461 |
| Spanish-AnCora | clean | 278,948 | 278,612 | 1,721 | 0 | 0 | 168 | 167 | 0.9948 | 1.0000 | 1.0000 | 168 |
| Spanish-AnCora | nopunct_tok | 272,239 | 271,903 | 1,721 | 0 | 0 | 168 | 167 | 0.0000 | 0.9994 | 0.9994 | 168 |
| Spanish-AnCora | nopunct_all | 271,912 | 271,576 | 1,721 | 0 | 0 | 168 | 167 | 0.0000 | 0.9994 | 0.9994 | 168 |
| Spanish-AnCora | lower | 278,948 | 278,612 | 1,721 | 0 | 0 | 168 | 167 | 0.9948 | 1.0000 | 1.0000 | 168 |
| Spanish-AnCora | nopunct_all_lower | 271,912 | 271,576 | 1,721 | 0 | 0 | 168 | 167 | 0.0000 | 0.9994 | 0.9994 | 168 |
| Spanish-GSD | clean | 62,068 | 62,066 | 427 | 0 | 0 | 1 | 0 | 0.9672 | 1.0000 | 1.0000 | 427 |
| Spanish-GSD | nopunct_tok | 60,746 | 60,744 | 427 | 0 | 0 | 1 | 0 | 0.0000 | 0.9953 | 0.9953 | 427 |
| Spanish-GSD | nopunct_all | 60,662 | 60,660 | 427 | 0 | 0 | 1 | 0 | 0.0000 | 0.9953 | 0.9953 | 427 |
| Spanish-GSD | lower | 62,068 | 62,066 | 427 | 0 | 0 | 1 | 0 | 0.9672 | 1.0000 | 1.0000 | 427 |
| Spanish-GSD | nopunct_all_lower | 60,662 | 60,660 | 427 | 0 | 0 | 1 | 0 | 0.0000 | 0.9953 | 0.9953 | 427 |
| Spanish-PUD | clean | 124,449 | 123,655 | 1,000 | 0 | 0 | 397 | 396 | 0.9930 | 1.0000 | 1.0000 | 397 |
| Spanish-PUD | nopunct_tok | 122,154 | 121,360 | 1,000 | 0 | 0 | 397 | 396 | 0.0020 | 0.9990 | 0.9990 | 397 |
| Spanish-PUD | nopunct_all | 122,063 | 121,269 | 1,000 | 0 | 0 | 397 | 396 | 0.0000 | 0.9990 | 0.9990 | 397 |
| Spanish-PUD | lower | 124,449 | 123,655 | 1,000 | 0 | 0 | 397 | 396 | 0.9930 | 1.0000 | 1.0000 | 397 |
| Spanish-PUD | nopunct_all_lower | 122,063 | 121,269 | 1,000 | 0 | 0 | 397 | 396 | 0.0000 | 0.9990 | 0.9990 | 397 |
| Turkish-BOUN | clean | 75,990 | 75,988 | 979 | 0 | 0 | 1 | 0 | 0.9122 | 1.0000 | 1.0000 | 979 |
| Turkish-BOUN | nopunct_tok | 73,794 | 73,792 | 979 | 0 | 0 | 1 | 0 | 0.0020 | 0.9980 | 0.9980 | 979 |
| Turkish-BOUN | nopunct_all | 73,510 | 73,508 | 979 | 0 | 0 | 1 | 0 | 0.0000 | 0.9980 | 0.9980 | 979 |
| Turkish-BOUN | lower | 75,990 | 75,988 | 979 | 0 | 0 | 1 | 0 | 0.9122 | 1.0000 | 1.0000 | 979 |
| Turkish-BOUN | nopunct_all_lower | 73,510 | 73,508 | 979 | 0 | 0 | 1 | 0 | 0.0000 | 0.9980 | 0.9980 | 979 |
| Turkish-IMST | clean | 59,815 | 59,721 | 1,100 | 0 | 0 | 47 | 46 | 1.0000 | 1.0000 | 1.0000 | 47 |
| Turkish-IMST | nopunct_tok | 57,549 | 57,455 | 1,100 | 0 | 0 | 47 | 46 | 0.0000 | 0.9991 | 0.9991 | 47 |
| Turkish-IMST | nopunct_all | 57,376 | 57,282 | 1,100 | 0 | 0 | 47 | 46 | 0.0000 | 0.9991 | 0.9991 | 47 |
| Turkish-IMST | lower | 59,815 | 59,721 | 1,100 | 0 | 0 | 47 | 46 | 1.0000 | 1.0000 | 1.0000 | 47 |
| Turkish-IMST | nopunct_all_lower | 57,376 | 57,282 | 1,100 | 0 | 0 | 47 | 46 | 0.0000 | 0.9991 | 0.9991 | 47 |

### Variant statistics - dev sets

| Treebank | variant | chars | chars flat | sents | dropped sents | dropped paras | paras | para ends | terminal-end frac | cand. recall | cand. recall flat | units |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| English-EWT | clean | 126,855 | 125,355 | 2,001 | 0 | 0 | 750 | 749 | 0.7411 | 0.9990 | 0.9990 | 318 |
| English-EWT | nopunct_tok | 122,990 | 121,490 | 1,987 | 14 | 0 | 750 | 749 | 0.0020 | 0.9909 | 0.9909 | 318 |
| English-EWT | nopunct_all | 121,746 | 120,250 | 1,981 | 20 | 2 | 748 | 747 | 0.0000 | 0.9909 | 0.9909 | 318 |
| English-EWT | lower | 126,855 | 125,355 | 2,001 | 0 | 0 | 750 | 749 | 0.7411 | 0.9990 | 0.9990 | 318 |
| English-EWT | nopunct_all_lower | 121,746 | 120,250 | 1,981 | 20 | 2 | 748 | 747 | 0.0000 | 0.9909 | 0.9909 | 318 |
| English-GUM | clean | 137,933 | 136,799 | 1,575 | 0 | 0 | 567 | 566 | 0.9010 | 1.0000 | 1.0000 | 30 |
| English-GUM | nopunct_tok | 134,046 | 132,912 | 1,575 | 0 | 0 | 567 | 566 | 0.0019 | 0.9994 | 0.9994 | 30 |
| English-GUM | nopunct_all | 133,354 | 132,220 | 1,575 | 0 | 0 | 567 | 566 | 0.0000 | 0.9994 | 0.9994 | 30 |
| English-GUM | lower | 137,933 | 136,799 | 1,575 | 0 | 0 | 567 | 566 | 0.9010 | 1.0000 | 1.0000 | 30 |
| English-GUM | nopunct_all_lower | 133,354 | 132,220 | 1,575 | 0 | 0 | 567 | 566 | 0.0000 | 0.9994 | 0.9994 | 30 |
| French-GSD | clean | 182,961 | 182,959 | 1,476 | 0 | 0 | 1 | 0 | 0.9844 | 1.0000 | 1.0000 | 1,476 |
| French-GSD | nopunct_tok | 178,821 | 178,819 | 1,476 | 0 | 0 | 1 | 0 | 0.0007 | 0.9993 | 0.9993 | 1,476 |
| French-GSD | nopunct_all | 176,850 | 176,848 | 1,476 | 0 | 0 | 1 | 0 | 0.0000 | 0.9993 | 0.9993 | 1,476 |
| French-GSD | lower | 182,961 | 182,959 | 1,476 | 0 | 0 | 1 | 0 | 0.9844 | 1.0000 | 1.0000 | 1,476 |
| French-GSD | nopunct_all_lower | 176,850 | 176,848 | 1,476 | 0 | 0 | 1 | 0 | 0.0000 | 0.9993 | 0.9993 | 1,476 |
| German-GSD | clean | 72,740 | 72,738 | 799 | 0 | 0 | 1 | 0 | 0.9700 | 1.0000 | 1.0000 | 799 |
| German-GSD | nopunct_tok | 70,791 | 70,789 | 799 | 0 | 0 | 1 | 0 | 0.0000 | 0.9987 | 0.9987 | 799 |
| German-GSD | nopunct_all | 70,916 | 70,914 | 799 | 0 | 0 | 1 | 0 | 0.0000 | 0.9987 | 0.9987 | 799 |
| German-GSD | lower | 72,740 | 72,738 | 799 | 0 | 0 | 1 | 0 | 0.9700 | 1.0000 | 1.0000 | 799 |
| German-GSD | nopunct_all_lower | 70,916 | 70,914 | 799 | 0 | 0 | 1 | 0 | 0.0000 | 0.9987 | 0.9987 | 799 |
| Hindi-HDTB | clean | 170,052 | 170,050 | 1,659 | 0 | 0 | 1 | 0 | 0.9898 | 1.0000 | 1.0000 | 1,659 |
| Hindi-HDTB | nopunct_tok | 165,852 | 165,850 | 1,659 | 0 | 0 | 1 | 0 | 0.0000 | 0.9994 | 0.9994 | 1,659 |
| Hindi-HDTB | nopunct_all | 165,677 | 165,675 | 1,659 | 0 | 0 | 1 | 0 | 0.0000 | 0.9994 | 0.9994 | 1,659 |
| Hindi-HDTB | lower | 170,052 | 170,050 | 1,659 | 0 | 0 | 1 | 0 | 0.9898 | 1.0000 | 1.0000 | 1,659 |
| Hindi-HDTB | nopunct_all_lower | 165,677 | 165,675 | 1,659 | 0 | 0 | 1 | 0 | 0.0000 | 0.9994 | 0.9994 | 1,659 |
| Italian-ISDT | clean | 60,594 | 60,588 | 564 | 0 | 0 | 3 | 2 | 0.9947 | 1.0000 | 1.0000 | 564 |
| Italian-ISDT | nopunct_tok | 59,153 | 59,147 | 564 | 0 | 0 | 3 | 2 | 0.0018 | 0.9982 | 0.9982 | 564 |
| Italian-ISDT | nopunct_all | 58,840 | 58,834 | 564 | 0 | 0 | 3 | 2 | 0.0000 | 0.9982 | 0.9982 | 564 |
| Italian-ISDT | lower | 60,594 | 60,588 | 564 | 0 | 0 | 3 | 2 | 0.9947 | 1.0000 | 1.0000 | 564 |
| Italian-ISDT | nopunct_all_lower | 58,840 | 58,834 | 564 | 0 | 0 | 3 | 2 | 0.0000 | 0.9982 | 0.9982 | 564 |
| Korean-Kaist | clean | 96,974 | 96,972 | 2,066 | 0 | 0 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | 2,066 |
| Korean-Kaist | nopunct_tok | 94,163 | 94,161 | 2,066 | 0 | 0 | 1 | 0 | 0.0000 | 0.9995 | 0.9995 | 2,066 |
| Korean-Kaist | nopunct_all | 94,104 | 94,102 | 2,066 | 0 | 0 | 1 | 0 | 0.0000 | 0.9995 | 0.9995 | 2,066 |
| Korean-Kaist | lower | 96,974 | 96,972 | 2,066 | 0 | 0 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | 2,066 |
| Korean-Kaist | nopunct_all_lower | 94,104 | 94,102 | 2,066 | 0 | 0 | 1 | 0 | 0.0000 | 0.9995 | 0.9995 | 2,066 |
| Polish-PDB | clean | 203,785 | 203,783 | 2,215 | 0 | 0 | 1 | 0 | 0.9801 | 1.0000 | 1.0000 | 2,215 |
| Polish-PDB | nopunct_tok | 197,487 | 197,485 | 2,215 | 0 | 0 | 1 | 0 | 0.0000 | 0.9995 | 0.9995 | 2,215 |
| Polish-PDB | nopunct_all | 197,390 | 197,388 | 2,215 | 0 | 0 | 1 | 0 | 0.0000 | 0.9995 | 0.9995 | 2,215 |
| Polish-PDB | lower | 203,785 | 203,783 | 2,215 | 0 | 0 | 1 | 0 | 0.9801 | 1.0000 | 1.0000 | 2,215 |
| Polish-PDB | nopunct_all_lower | 197,390 | 197,388 | 2,215 | 0 | 0 | 1 | 0 | 0.0000 | 0.9995 | 0.9995 | 2,215 |
| Russian-SynTagRus | clean | 891,365 | 891,347 | 8,906 | 0 | 0 | 9 | 8 | 0.9917 | 0.9998 | 0.9998 | 8,906 |
| Russian-SynTagRus | nopunct_tok | 860,027 | 860,009 | 8,906 | 0 | 0 | 9 | 8 | 0.0018 | 0.9996 | 0.9996 | 8,906 |
| Russian-SynTagRus | nopunct_all | 858,717 | 858,699 | 8,906 | 0 | 0 | 9 | 8 | 0.0000 | 0.9996 | 0.9996 | 8,906 |
| Russian-SynTagRus | lower | 891,365 | 891,347 | 8,906 | 0 | 0 | 9 | 8 | 0.9917 | 0.9998 | 0.9998 | 8,906 |
| Russian-SynTagRus | nopunct_all_lower | 858,717 | 858,699 | 8,906 | 0 | 0 | 9 | 8 | 0.0000 | 0.9996 | 0.9996 | 8,906 |
| Russian-Taiga | clean | 89,257 | 89,143 | 1,260 | 0 | 0 | 57 | 56 | 0.5111 | 1.0000 | 1.0000 | 57 |
| Russian-Taiga | nopunct_tok | 86,560 | 86,446 | 1,260 | 0 | 0 | 57 | 56 | 0.0071 | 0.9984 | 0.9984 | 57 |
| Russian-Taiga | nopunct_all | 85,754 | 85,640 | 1,257 | 3 | 0 | 57 | 56 | 0.0000 | 0.9984 | 0.9984 | 57 |
| Russian-Taiga | lower | 89,257 | 89,143 | 1,260 | 0 | 0 | 57 | 56 | 0.5111 | 1.0000 | 1.0000 | 57 |
| Russian-Taiga | nopunct_all_lower | 85,754 | 85,640 | 1,257 | 3 | 0 | 57 | 56 | 0.0000 | 0.9984 | 0.9984 | 57 |
| Spanish-AnCora | clean | 277,373 | 277,063 | 1,654 | 0 | 0 | 155 | 154 | 0.9921 | 1.0000 | 1.0000 | 155 |
| Spanish-AnCora | nopunct_tok | 270,744 | 270,434 | 1,654 | 0 | 0 | 155 | 154 | 0.0000 | 0.9994 | 0.9994 | 155 |
| Spanish-AnCora | nopunct_all | 270,353 | 270,043 | 1,654 | 0 | 0 | 155 | 154 | 0.0000 | 0.9994 | 0.9994 | 155 |
| Spanish-AnCora | lower | 277,373 | 277,063 | 1,654 | 0 | 0 | 155 | 154 | 0.9921 | 1.0000 | 1.0000 | 155 |
| Spanish-AnCora | nopunct_all_lower | 270,353 | 270,043 | 1,654 | 0 | 0 | 155 | 154 | 0.0000 | 0.9994 | 0.9994 | 155 |
| Spanish-GSD | clean | 192,575 | 192,573 | 1,400 | 0 | 0 | 1 | 0 | 0.9921 | 1.0000 | 1.0000 | 1,400 |
| Spanish-GSD | nopunct_tok | 188,419 | 188,417 | 1,400 | 0 | 0 | 1 | 0 | 0.0043 | 0.9993 | 0.9993 | 1,400 |
| Spanish-GSD | nopunct_all | 187,960 | 187,958 | 1,400 | 0 | 0 | 1 | 0 | 0.0000 | 0.9993 | 0.9993 | 1,400 |
| Spanish-GSD | lower | 192,575 | 192,573 | 1,400 | 0 | 0 | 1 | 0 | 0.9921 | 1.0000 | 1.0000 | 1,400 |
| Spanish-GSD | nopunct_all_lower | 187,960 | 187,958 | 1,400 | 0 | 0 | 1 | 0 | 0.0000 | 0.9993 | 0.9993 | 1,400 |
| Turkish-BOUN | clean | 75,892 | 75,890 | 979 | 0 | 0 | 1 | 0 | 0.8989 | 1.0000 | 1.0000 | 979 |
| Turkish-BOUN | nopunct_tok | 73,684 | 73,682 | 978 | 1 | 0 | 1 | 0 | 0.0031 | 0.9980 | 0.9980 | 978 |
| Turkish-BOUN | nopunct_all | 73,427 | 73,425 | 978 | 1 | 0 | 1 | 0 | 0.0000 | 0.9980 | 0.9980 | 978 |
| Turkish-BOUN | lower | 75,892 | 75,890 | 979 | 0 | 0 | 1 | 0 | 0.8989 | 1.0000 | 1.0000 | 979 |
| Turkish-BOUN | nopunct_all_lower | 73,427 | 73,425 | 978 | 1 | 0 | 1 | 0 | 0.0000 | 0.9980 | 0.9980 | 978 |
| Turkish-IMST | clean | 64,239 | 64,105 | 1,100 | 0 | 0 | 67 | 66 | 1.0000 | 1.0000 | 1.0000 | 67 |
| Turkish-IMST | nopunct_tok | 62,027 | 61,893 | 1,090 | 10 | 0 | 67 | 66 | 0.0000 | 0.9991 | 0.9991 | 67 |
| Turkish-IMST | nopunct_all | 61,830 | 61,696 | 1,090 | 10 | 0 | 67 | 66 | 0.0000 | 0.9991 | 0.9991 | 67 |
| Turkish-IMST | lower | 64,239 | 64,105 | 1,100 | 0 | 0 | 67 | 66 | 1.0000 | 1.0000 | 1.0000 | 67 |
| Turkish-IMST | nopunct_all_lower | 61,830 | 61,696 | 1,090 | 10 | 0 | 67 | 66 | 0.0000 | 0.9991 | 0.9991 | 67 |

### Variant statistics - train sets

| Treebank | variant | chars | chars flat | sents | dropped sents | dropped paras | paras | para ends | terminal-end frac | cand. recall | cand. recall flat | units |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| English-EWT | clean | 1,012,940 | 1,008,016 | 12,544 | 0 | 0 | 2,462 | 2,461 | 0.8078 | 0.9998 | 0.9998 | 540 |
| English-EWT | nopunct_tok | 984,830 | 979,918 | 12,504 | 40 | 6 | 2,456 | 2,455 | 0.0020 | 0.9943 | 0.9943 | 540 |
| English-EWT | nopunct_all | 977,501 | 972,593 | 12,491 | 53 | 8 | 2,454 | 2,453 | 0.0000 | 0.9943 | 0.9943 | 540 |
| English-EWT | lower | 1,012,940 | 1,008,016 | 12,544 | 0 | 0 | 2,462 | 2,461 | 0.8078 | 0.9998 | 0.9998 | 540 |
| English-EWT | nopunct_all_lower | 977,501 | 972,593 | 12,491 | 53 | 8 | 2,454 | 2,453 | 0.0000 | 0.9943 | 0.9943 | 540 |
| English-GUM | clean | 987,424 | 978,320 | 11,314 | 0 | 0 | 4,552 | 4,551 | 0.8741 | 0.9999 | 0.9999 | 197 |
| English-GUM | nopunct_tok | 958,901 | 949,797 | 11,314 | 0 | 0 | 4,552 | 4,551 | 0.0029 | 0.9999 | 0.9999 | 197 |
| English-GUM | nopunct_all | 953,533 | 944,431 | 11,313 | 1 | 1 | 4,551 | 4,550 | 0.0000 | 0.9999 | 0.9999 | 197 |
| English-GUM | lower | 987,424 | 978,320 | 11,314 | 0 | 0 | 4,552 | 4,551 | 0.8741 | 0.9999 | 0.9999 | 197 |
| English-GUM | nopunct_all_lower | 953,533 | 944,431 | 11,313 | 1 | 1 | 4,551 | 4,550 | 0.0000 | 0.9999 | 0.9999 | 197 |
| French-GSD | clean | 1,813,896 | 1,813,894 | 14,450 | 0 | 0 | 1 | 0 | 0.9878 | 1.0000 | 1.0000 | 14,450 |
| French-GSD | nopunct_tok | 1,770,962 | 1,770,960 | 14,450 | 0 | 0 | 1 | 0 | 0.0019 | 0.9999 | 0.9999 | 14,450 |
| French-GSD | nopunct_all | 1,750,632 | 1,750,630 | 14,450 | 0 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 14,450 |
| French-GSD | lower | 1,813,896 | 1,813,894 | 14,450 | 0 | 0 | 1 | 0 | 0.9878 | 1.0000 | 1.0000 | 14,450 |
| French-GSD | nopunct_all_lower | 1,750,632 | 1,750,630 | 14,450 | 0 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 14,450 |
| German-GSD | clean | 1,593,140 | 1,593,138 | 13,813 | 0 | 0 | 1 | 0 | 0.9869 | 1.0000 | 1.0000 | 13,813 |
| German-GSD | nopunct_tok | 1,554,051 | 1,554,049 | 13,813 | 0 | 0 | 1 | 0 | 0.0011 | 0.9999 | 0.9999 | 13,813 |
| German-GSD | nopunct_all | 1,552,415 | 1,552,413 | 13,812 | 1 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 13,812 |
| German-GSD | lower | 1,593,140 | 1,593,138 | 13,813 | 0 | 0 | 1 | 0 | 0.9869 | 1.0000 | 1.0000 | 13,813 |
| German-GSD | nopunct_all_lower | 1,552,415 | 1,552,413 | 13,812 | 1 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 13,812 |
| Hindi-HDTB | clean | 1,352,527 | 1,352,525 | 13,306 | 0 | 0 | 1 | 0 | 0.9949 | 1.0000 | 1.0000 | 13,306 |
| Hindi-HDTB | nopunct_tok | 1,319,856 | 1,319,854 | 13,306 | 0 | 0 | 1 | 0 | 0.0002 | 0.9999 | 0.9999 | 13,306 |
| Hindi-HDTB | nopunct_all | 1,319,084 | 1,319,082 | 13,306 | 0 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 13,306 |
| Hindi-HDTB | lower | 1,352,527 | 1,352,525 | 13,306 | 0 | 0 | 1 | 0 | 0.9949 | 1.0000 | 1.0000 | 13,306 |
| Hindi-HDTB | nopunct_all_lower | 1,319,084 | 1,319,082 | 13,306 | 0 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 13,306 |
| Italian-ISDT | clean | 1,419,183 | 1,419,131 | 13,121 | 0 | 0 | 26 | 25 | 0.9883 | 0.9999 | 0.9999 | 13,121 |
| Italian-ISDT | nopunct_tok | 1,386,964 | 1,386,912 | 13,121 | 0 | 0 | 26 | 25 | 0.0020 | 0.9999 | 0.9999 | 13,121 |
| Italian-ISDT | nopunct_all | 1,379,883 | 1,379,831 | 13,121 | 0 | 0 | 26 | 25 | 0.0000 | 0.9999 | 0.9999 | 13,121 |
| Italian-ISDT | lower | 1,419,183 | 1,419,131 | 13,121 | 0 | 0 | 26 | 25 | 0.9883 | 0.9999 | 0.9999 | 13,121 |
| Italian-ISDT | nopunct_all_lower | 1,379,883 | 1,379,831 | 13,121 | 0 | 0 | 26 | 25 | 0.0000 | 0.9999 | 0.9999 | 13,121 |
| Korean-Kaist | clean | 1,105,445 | 1,105,443 | 23,010 | 0 | 0 | 1 | 0 | 0.9996 | 1.0000 | 1.0000 | 23,010 |
| Korean-Kaist | nopunct_tok | 1,072,434 | 1,072,432 | 23,010 | 0 | 0 | 1 | 0 | 0.0000 | 1.0000 | 1.0000 | 23,010 |
| Korean-Kaist | nopunct_all | 1,072,337 | 1,072,335 | 23,010 | 0 | 0 | 1 | 0 | 0.0000 | 1.0000 | 1.0000 | 23,010 |
| Korean-Kaist | lower | 1,105,445 | 1,105,443 | 23,010 | 0 | 0 | 1 | 0 | 0.9996 | 1.0000 | 1.0000 | 23,010 |
| Korean-Kaist | nopunct_all_lower | 1,072,337 | 1,072,335 | 23,010 | 0 | 0 | 1 | 0 | 0.0000 | 1.0000 | 1.0000 | 23,010 |
| Polish-PDB | clean | 1,654,091 | 1,654,089 | 17,722 | 0 | 0 | 1 | 0 | 0.9806 | 1.0000 | 1.0000 | 17,722 |
| Polish-PDB | nopunct_tok | 1,603,088 | 1,603,086 | 17,722 | 0 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 17,722 |
| Polish-PDB | nopunct_all | 1,602,251 | 1,602,249 | 17,722 | 0 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 17,722 |
| Polish-PDB | lower | 1,654,091 | 1,654,089 | 17,722 | 0 | 0 | 1 | 0 | 0.9806 | 1.0000 | 1.0000 | 17,722 |
| Polish-PDB | nopunct_all_lower | 1,602,251 | 1,602,249 | 17,722 | 0 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 17,722 |
| Russian-SynTagRus | clean | 7,061,066 | 7,060,878 | 69,631 | 0 | 0 | 94 | 93 | 0.9932 | 1.0000 | 1.0000 | 94 |
| Russian-SynTagRus | nopunct_tok | 6,822,671 | 6,822,483 | 69,631 | 0 | 0 | 94 | 93 | 0.0012 | 0.9997 | 0.9997 | 94 |
| Russian-SynTagRus | nopunct_all | 6,812,257 | 6,812,069 | 69,631 | 0 | 0 | 94 | 93 | 0.0000 | 0.9997 | 0.9997 | 94 |
| Russian-SynTagRus | lower | 7,061,066 | 7,060,878 | 69,631 | 0 | 0 | 94 | 93 | 0.9932 | 1.0000 | 1.0000 | 94 |
| Russian-SynTagRus | nopunct_all_lower | 6,812,257 | 6,812,069 | 69,631 | 0 | 0 | 94 | 93 | 0.0000 | 0.9997 | 0.9997 | 94 |
| Russian-Taiga | clean | 9,418,084 | 9,407,318 | 119,490 | 0 | 0 | 5,383 | 5,382 | 0.9488 | 1.0000 | 1.0000 | 3,199 |
| Russian-Taiga | nopunct_tok | 8,949,597 | 8,938,833 | 119,446 | 44 | 1 | 5,382 | 5,381 | 0.0135 | 1.0000 | 1.0000 | 3,199 |
| Russian-Taiga | nopunct_all | 8,920,146 | 8,909,384 | 119,434 | 56 | 2 | 5,381 | 5,380 | 0.0000 | 1.0000 | 1.0000 | 3,199 |
| Russian-Taiga | lower | 9,418,084 | 9,407,318 | 119,490 | 0 | 0 | 5,383 | 5,382 | 0.9488 | 1.0000 | 1.0000 | 3,199 |
| Russian-Taiga | nopunct_all_lower | 8,920,146 | 8,909,384 | 119,434 | 56 | 2 | 5,381 | 5,380 | 0.0000 | 1.0000 | 1.0000 | 3,199 |
| Spanish-AnCora | clean | 2,355,678 | 2,353,054 | 14,287 | 0 | 0 | 1,312 | 1,311 | 0.9953 | 1.0000 | 1.0000 | 1,312 |
| Spanish-AnCora | nopunct_tok | 2,299,823 | 2,297,199 | 14,286 | 1 | 0 | 1,312 | 1,311 | 0.0002 | 0.9999 | 0.9999 | 1,312 |
| Spanish-AnCora | nopunct_all | 2,297,063 | 2,294,439 | 14,286 | 1 | 0 | 1,312 | 1,311 | 0.0000 | 0.9999 | 0.9999 | 1,312 |
| Spanish-AnCora | lower | 2,355,678 | 2,353,054 | 14,287 | 0 | 0 | 1,312 | 1,311 | 0.9953 | 1.0000 | 1.0000 | 1,312 |
| Spanish-AnCora | nopunct_all_lower | 2,297,063 | 2,294,439 | 14,286 | 1 | 0 | 1,312 | 1,311 | 0.0000 | 0.9999 | 0.9999 | 1,312 |
| Spanish-GSD | clean | 1,986,833 | 1,986,831 | 14,186 | 0 | 0 | 1 | 0 | 0.9930 | 1.0000 | 1.0000 | 14,186 |
| Spanish-GSD | nopunct_tok | 1,943,157 | 1,943,155 | 14,186 | 0 | 0 | 1 | 0 | 0.0050 | 0.9999 | 0.9999 | 14,186 |
| Spanish-GSD | nopunct_all | 1,939,336 | 1,939,334 | 14,186 | 0 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 14,186 |
| Spanish-GSD | lower | 1,986,833 | 1,986,831 | 14,186 | 0 | 0 | 1 | 0 | 0.9930 | 1.0000 | 1.0000 | 14,186 |
| Spanish-GSD | nopunct_all_lower | 1,939,336 | 1,939,334 | 14,186 | 0 | 0 | 1 | 0 | 0.0000 | 0.9999 | 0.9999 | 14,186 |
| Turkish-BOUN | clean | 616,498 | 616,496 | 7,803 | 0 | 0 | 1 | 0 | 0.8995 | 0.9995 | 0.9995 | 7,803 |
| Turkish-BOUN | nopunct_tok | 598,353 | 598,351 | 7,800 | 3 | 0 | 1 | 0 | 0.0017 | 0.9986 | 0.9986 | 7,800 |
| Turkish-BOUN | nopunct_all | 595,856 | 595,854 | 7,800 | 3 | 0 | 1 | 0 | 0.0000 | 0.9986 | 0.9986 | 7,800 |
| Turkish-BOUN | lower | 616,498 | 616,496 | 7,803 | 0 | 0 | 1 | 0 | 0.8995 | 0.9995 | 0.9995 | 7,803 |
| Turkish-BOUN | nopunct_all_lower | 595,856 | 595,854 | 7,800 | 3 | 0 | 1 | 0 | 0.0000 | 0.9986 | 0.9986 | 7,800 |
| Turkish-IMST | clean | 227,014 | 226,904 | 3,435 | 0 | 0 | 55 | 54 | 1.0000 | 1.0000 | 1.0000 | 55 |
| Turkish-IMST | nopunct_tok | 220,028 | 219,920 | 3,430 | 5 | 1 | 54 | 53 | 0.0003 | 0.9997 | 0.9997 | 54 |
| Turkish-IMST | nopunct_all | 219,405 | 219,297 | 3,430 | 5 | 1 | 54 | 53 | 0.0000 | 0.9997 | 0.9997 | 54 |
| Turkish-IMST | lower | 227,014 | 226,904 | 3,435 | 0 | 0 | 55 | 54 | 1.0000 | 1.0000 | 1.0000 | 55 |
| Turkish-IMST | nopunct_all_lower | 219,405 | 219,297 | 3,430 | 5 | 1 | 54 | 53 | 0.0000 | 0.9997 | 0.9997 | 54 |


## Candidate recall exceptions

Recall of `microsplit.triggers.candidate_positions(text) | paragraph_end_offsets(text)`
over gold sentence ends stays at 99.9-100% for `clean`/`lower` (only the
pre-existing rare gaps: e.g. SynTagRus test 8,798/8,800 = 0.9998; EWT
dev 1,999/2,001 = 0.9990) and 99.0-100% for the punctuation-free variants.
The full list over all 450 (split, variant, layout) combinations is in
`stats.json` (`candidate_recall`, `candidate_recall_flat`); the lowest
value anywhere is 0.9909 (English-EWT dev, nopunct_tok/nopunct_all). The
missing boundaries are cases where removal of glued punctuation leaves NO
whitespace between two sentences and no terminal character before the
boundary, so the candidate definition cannot see them. Examples:

- English-EWT test, nopunct_all (13 missing): `l Dont give these guys a penny` -
  the quotation and period were glued to the next sentence's first word in
  the clean text (`."Don't` with SpaceAfter=No), so after corruption the
  boundary sits inside `give...` with no whitespace before it.
- English-EWT dev, nopunct_tok (18 missing): `maybe the cat needs a new home` -
  same mechanism with a dropped `--`/quote.
- French-GSD dev, nopunct_tok (1 missing): `nt transition avec l'Angoumois` -
  boundary after a dropped quotation glued to the following capitalized
  word.
- Taiga and SynTagRus missing ends are mid-line drops of `-`, `,` or quote
  punctuation with SpaceAfter=No on both sides.

This is inherent to the candidate set (it bounds recall, not part of F1
gold), consistent with the existing README ceiling statement (99.99% on
clean text).

## Totals

- 45 splits, 404,612 clean sentences, 38,009,511 clean chars.
- Sentences dropped by corruption (all splits): nopunct_tok 149,
  nopunct_all 189, lower 0, nopunct_all_lower 189 (= nopunct_all).
- Paragraphs dropped by corruption (all splits): nopunct_tok 24,
  nopunct_all 30.
- Double spaces introduced by corruption: 0 in all variants.
- Turkish lowercasing applied to Turkish-IMST and Turkish-BOUN only
  (İ→i, I→ı; length-preserving, asserted).

## Statistics module usage (src/microsplit/metrics2.py)

```python
from microsplit import metrics2
tp, fp, fn = metrics2.counts_per_unit(
    pred_offsets, gold_offsets, para_offsets, units, mode="nonpara")
r = metrics2.bootstrap_ci((tp, fp, fn), n=10000, seed=0)     # f1 + CI
d = metrics2.paired_bootstrap((tp_a, fp_a, fn_a), (tp_b, fp_b, fn_b),
                              n=10000, seed=0)              # delta, CI, frac<=0
m = metrics2.macro_bootstrap([(tp_1, fp_1, fn_1), (tp_2, ...)],
                             n=10000, seed=0)                # macro F1 + CI
```

`mode="nonpara"` removes paragraph-end offsets from BOTH gold and
predictions before counting (the study's primary metric). Units come from
`meta.json` `units[<variant>]` of the matching layout.

## How to reproduce

```bash
cd sat-cascade
# 1. clone the 17 UD repos at r2.19 into data/ud219 (git clone --depth 1
#    --branch r2.19 https://github.com/UniversalDependencies/<repo>.git)
git -C data/ud219/UD_English-EWT rev-parse HEAD   # top of each clone
# 2. byte-identity of the raw-text port (default arguments)
.venv/bin/python scripts/check_port.py           # 25 files, 0 mismatches
# 3. build all variants + metadata + stats (asserts internally)
.venv/bin/python scripts/build_v219.py           # -> data/v219, stats.json
# 4. unit tests for the corruption + statistics modules
.venv/bin/python -m pytest tests/test_variants.py tests/test_metrics2.py
#    41 passed
```

Build run recorded: `scripts/build_v219.py` printed one line per split
(chars/sents/paras/docs/ordered/units; see stats.json) and finished with
`Built 45 splits, 404,612 clean sentences, 17 treebanks.` - no assert
fired.

## Appendix (2026-11-25): parallel-content control (10 PUD treebanks)

The 7 new PUD treebanks hold content fixed while the language changes: they
translate the same 1,000 sentences as the existing English/Russian/Spanish
PUD sets. Built by `scripts/build_v219_pud.py` with the same code paths,
asserts and meta.json (bootstrap units) as the main build. Existing
`data/v219/` and `data/ud219/` entries were neither modified nor rebuilt;
the script only adds new directories and, on re-runs, re-derives the
statistics read-only from disk.

### Provenance (new clones in data/ud219/, all at tag r2.19)

| Treebank repo | tag | commit |
|---|---|---|
| UD_German-PUD | r2.19 | `7240e319b194315c513aa922f1792d7338e1bee7` |
| UD_French-PUD | r2.19 | `39795fdf1dfbe2c51a8a77256c41cd97c8107b01` |
| UD_Italian-PUD | r2.19 | `85b341bc75e399cdaf278168fe5a9467ce7f328` |
| UD_Polish-PUD | r2.19 | `4ef4759414902ce01a5c44de5cc94ecf02cd4bf7` |
| UD_Korean-PUD | r2.19 | `ff0088129730dde47c0b36004c64ac173df782f5` |
| UD_Hindi-PUD | r2.19 | `7359d835b662849e1091007c8d57a81f2bb359eb` |
| UD_Turkish-PUD | r2.19 | `c1eaa2fabb3c615451cd3f12b35390f45aefaa7f` |

Japanese-PUD (and other no-space scripts) is irrelevant to this study:
measured on a throwaway r2.19 clone outside the repo, 28,353 of 28,788
tokens (98.5%) carry `SpaceAfter=No` - Japanese PUD text has no inter-word
spaces, so the whitespace-gap candidates and the study's spacing
assumptions do not apply. Only the 7 listed languages were requested and
built.

### Parallelism verification (test splits, vs English-PUD)

| Language | sents | sent_ids matching English | order identical | newdoc markers | docs | markers aligned |
|---|---:|---:|---|---:|---:|---|
| English (ref) | 1,000 | 1,000 | yes | 397 | 398 | yes |
| Russian | 1,000 | 1,000 | yes | 397 | 398 | yes |
| Spanish | 1,000 | 1,000 | yes | 397 | 398 | yes |
| German | 1,000 | 1,000 | yes | 397 | 398 | yes |
| French | 1,000 | 1,000 | yes | 397 | 398 | yes |
| Italian | 1,000 | 1,000 | yes | 397 | 398 | yes |
| Polish | 1,000 | 1,000 | yes | 0 | 1 | no |
| Korean | 1,000 | 1,000 | yes | 0 | 1 | no |
| Hindi | 1,000 | 1,000 | yes | 397 | 398 | yes |
| Turkish | 1,000 | 1,000 | yes | 397 | 398 | yes |

Content is perfectly parallel: all 10 sets contain the same 1,000
sent_ids (`n01001011`, `n01001013`, ...) in the SAME order. Structure
divergence: **Polish-PUD and Korean-PUD at r2.19 carry no `# newdoc`
markers** (verified by grep: 0 `# newdoc` lines, vs 397 in every other
PUD), so their built text is one single paragraph, `doc_ordered=False`,
and their bootstrap units are single sentences; the other 8 sets share a
397-marker/398-document structure aligned sentence-by-sentence with
English (the `newdoc` id sequence is identical). Cross-language
comparison on pl/ko PUD must therefore either ignore paragraph structure
or use sentence units in all languages.

Verification for the 7 new treebanks, all passed: clean hook build ==
unhooked builder == on-disk text and gold; walker identity
(`segments_to_offsets(text, sentences) == set(gold)`) for all 70 new
variant dirs; no double spaces introduced; unit ranges partition
`[0, len(text))` (independent read-only validation from disk:
`problems: 0`). The shared library code was not modified in this task, so
the earlier `check_port.py` (25/25 byte-identical) and the 41 unit tests
remain the valid verification for it.

### Per-language statistics (test splits)

`term/recall` = fraction of gold ends preceded by terminal punctuation /
candidate recall (same definitions as the main tables).

| Language | chars (clean) | sents | paras | docs | doc-ordered | unit type | units |
|---|---:|---:|---:|---:|---|---|---:|
| English-PUD | 111,929 | 1,000 | 397 | 398 | True | doc | 397 |
| Russian-PUD | 118,312 | 1,000 | 397 | 398 | True | doc | 397 |
| Spanish-PUD | 124,449 | 1,000 | 397 | 398 | True | doc | 397 |
| German-PUD | 127,469 | 1,000 | 397 | 398 | True | doc | 397 |
| French-PUD | 128,534 | 1,000 | 397 | 398 | True | doc | 397 |
| Italian-PUD | 125,610 | 1,000 | 397 | 398 | True | doc | 397 |
| Polish-PUD | 112,843 | 1,000 | 1 | 1 | False | sentence | 1,000 |
| Korean-PUD | 55,109 | 1,000 | 1 | 1 | False | sentence | 1,000 |
| Hindi-PUD | 112,723 | 1,000 | 397 | 398 | True | doc | 397 |
| Turkish-PUD | 112,071 | 1,000 | 397 | 398 | True | doc | 397 |

| Language | clean term/recall | nopunct_tok term/recall | nopunct_all term/recall | lower term/recall | nopunct_all_lower term/recall |
|---|---:|---:|---:|---:|---:|
| English-PUD | 0.978 / 1.0000 | 0.002 / 0.9990 | 0.000 / 0.9990 | 0.978 / 1.0000 | 0.000 / 0.9990 |
| Russian-PUD | 1.000 / 1.0000 | 0.002 / 0.9990 | 0.000 / 0.9990 | 1.000 / 1.0000 | 0.000 / 0.9990 |
| Spanish-PUD | 0.993 / 1.0000 | 0.002 / 0.9990 | 0.000 / 0.9990 | 0.993 / 1.0000 | 0.000 / 0.9990 |
| German-PUD | 0.986 / 1.0000 | 0.006 / 0.9990 | 0.000 / 0.9990 | 0.986 / 1.0000 | 0.000 / 0.9990 |
| French-PUD | 0.991 / 1.0000 | 0.000 / 0.9990 | 0.000 / 0.9990 | 0.991 / 1.0000 | 0.000 / 0.9990 |
| Italian-PUD | 0.997 / 1.0000 | 0.005 / 0.9990 | 0.000 / 0.9990 | 0.997 / 1.0000 | 0.000 / 0.9990 |
| Polish-PUD | 0.987 / 1.0000 | 0.000 / 0.9990 | 0.000 / 0.9990 | 0.987 / 1.0000 | 0.000 / 0.9990 |
| Korean-PUD | 0.995 / 0.9990 | 0.001 / 0.9980 | 0.000 / 0.9980 | 0.995 / 0.9990 | 0.000 / 0.9980 |
| Hindi-PUD | 0.969 / 1.0000 | 0.001 / 0.9990 | 0.000 / 0.9990 | 0.969 / 1.0000 | 0.000 / 0.9990 |
| Turkish-PUD | 0.993 / 1.0000 | 0.000 / 0.9990 | 0.000 / 0.9990 | 0.993 / 1.0000 | 0.000 / 0.9990 |

| Language | variant | chars | chars flat | dropped sents | dropped paras |
|---|---|---:|---:|---:|---:|
| English-PUD | clean | 111,929 | 111,135 | 0 | 0 |
| English-PUD | nopunct_tok | 109,443 | 108,649 | 0 | 0 |
| English-PUD | nopunct_all | 109,149 | 108,355 | 0 | 0 |
| English-PUD | lower | 111,929 | 111,135 | 0 | 0 |
| English-PUD | nopunct_all_lower | 109,149 | 108,355 | 0 | 0 |
| French-PUD | clean | 128,534 | 127,740 | 0 | 0 |
| French-PUD | nopunct_tok | 125,686 | 124,892 | 0 | 0 |
| French-PUD | nopunct_all | 124,286 | 123,492 | 0 | 0 |
| French-PUD | lower | 128,534 | 127,740 | 0 | 0 |
| French-PUD | nopunct_all_lower | 124,286 | 123,492 | 0 | 0 |
| German-PUD | clean | 127,469 | 126,675 | 0 | 0 |
| German-PUD | nopunct_tok | 124,658 | 123,864 | 0 | 0 |
| German-PUD | nopunct_all | 124,470 | 123,676 | 0 | 0 |
| German-PUD | lower | 127,469 | 126,675 | 0 | 0 |
| German-PUD | nopunct_all_lower | 124,470 | 123,676 | 0 | 0 |
| Hindi-PUD | clean | 112,723 | 111,929 | 0 | 0 |
| Hindi-PUD | nopunct_tok | 110,383 | 109,589 | 0 | 0 |
| Hindi-PUD | nopunct_all | 110,325 | 109,531 | 0 | 0 |
| Hindi-PUD | lower | 112,723 | 111,929 | 0 | 0 |
| Hindi-PUD | nopunct_all_lower | 110,325 | 109,531 | 0 | 0 |
| Italian-PUD | clean | 125,610 | 124,816 | 0 | 0 |
| Italian-PUD | nopunct_tok | 123,280 | 122,486 | 0 | 0 |
| Italian-PUD | nopunct_all | 122,611 | 121,817 | 0 | 0 |
| Italian-PUD | lower | 125,610 | 124,816 | 0 | 0 |
| Italian-PUD | nopunct_all_lower | 122,611 | 121,817 | 0 | 0 |
| Korean-PUD | clean | 55,109 | 55,107 | 0 | 0 |
| Korean-PUD | nopunct_tok | 53,504 | 53,502 | 0 | 0 |
| Korean-PUD | nopunct_all | 53,452 | 53,450 | 0 | 0 |
| Korean-PUD | lower | 55,109 | 55,107 | 0 | 0 |
| Korean-PUD | nopunct_all_lower | 53,452 | 53,450 | 0 | 0 |
| Polish-PUD | clean | 112,843 | 112,841 | 0 | 0 |
| Polish-PUD | nopunct_tok | 110,097 | 110,095 | 0 | 0 |
| Polish-PUD | nopunct_all | 109,990 | 109,988 | 0 | 0 |
| Polish-PUD | lower | 112,843 | 112,841 | 0 | 0 |
| Polish-PUD | nopunct_all_lower | 109,990 | 109,988 | 0 | 0 |
| Russian-PUD | clean | 118,312 | 117,518 | 0 | 0 |
| Russian-PUD | nopunct_tok | 115,249 | 114,455 | 0 | 0 |
| Russian-PUD | nopunct_all | 115,023 | 114,229 | 0 | 0 |
| Russian-PUD | lower | 118,312 | 117,518 | 0 | 0 |
| Russian-PUD | nopunct_all_lower | 115,023 | 114,229 | 0 | 0 |
| Spanish-PUD | clean | 124,449 | 123,655 | 0 | 0 |
| Spanish-PUD | nopunct_tok | 122,154 | 121,360 | 0 | 0 |
| Spanish-PUD | nopunct_all | 122,063 | 121,269 | 0 | 0 |
| Spanish-PUD | lower | 124,449 | 123,655 | 0 | 0 |
| Spanish-PUD | nopunct_all_lower | 122,063 | 121,269 | 0 | 0 |
| Turkish-PUD | clean | 112,071 | 111,277 | 0 | 0 |
| Turkish-PUD | nopunct_tok | 109,916 | 109,122 | 0 | 0 |
| Turkish-PUD | nopunct_all | 109,126 | 108,332 | 0 | 0 |
| Turkish-PUD | lower | 112,071 | 111,277 | 0 | 0 |
| Turkish-PUD | nopunct_all_lower | 109,126 | 108,332 | 0 | 0 |


The candidate-recall misses in the corrupted variants are one boundary
per 1,000 sentences in each language (0.9980-0.9990): the boundary after
a sentence whose last words are glued to the next sentence by
`SpaceAfter=No` after punctuation is dropped (e.g. Korean-PUD
`...인수했다` / `...선언한내용을 읽었다`), the same mechanism as in
English-PUD. No PUD sentence or paragraph vanishes under corruption
(dropped counts are zero everywhere).

### Residual symbols after nopunct_all / nopunct_all_lower (ALL 24 test sets)

Characters that are not letters (`L*`), digits (`Nd`), or whitespace,
counted in the `nopunct_all` test texts, by Unicode category, with the
top characters. `nopunct_all_lower` has identical category counts and
residual totals in all 24 sets (verified programmatically below);
lowercasing never adds or removes a non-letter character in these texts.

Reading notes: the large Mn/Mc blocks in the Hindi rows are Devanagari
dependent vowel signs (matras) and the virama - parts of written words,
not removable noise; `nopunct_all` only strips `P*`. German-GSD's 299
backticks (` U+0060, category Sk) are the treebank's quoting style.
Currencies (Sc: $, £, €), math (Sm: =, +, <, >, ×), and other symbols
(So: °, №, ►, emoji) survive by definition.

| Test set | residual chars | text chars | categories (count) | top characters |
|---|---:|---:|---|---|
| English-EWT | 147 | 121,118 | Sc=31, Sk=5, Sm=111 | 60x = (Sm, EQUALS SIGN), 31x $ (Sc, DOLLAR SIGN), 17x + (Sm, PLUS SIGN) |
| English-GUM | 12 | 140,047 | Mn=3, Sc=2, Sk=3, Sm=4 | 3x ` (Sk, GRAVE ACCENT), 2x = (Sm, EQUALS SIGN), 2x × (Sm, MULTIPLICATION SIGN) |
| English-PUD | 21 | 109,149 | Sc=21 | 12x £ (Sc, POUND SIGN), 8x $ (Sc, DOLLAR SIGN), 1x € (Sc, EURO SIGN) |
| French-GSD | 9 | 47,664 | Sc=3, Sm=4, So=2 | 4x + (Sm, PLUS SIGN), 3x € (Sc, EURO SIGN), 2x ° (So, DEGREE SIGN) |
| French-PUD | 14 | 124,286 | Sc=10, So=4 | 10x £ (Sc, POUND SIGN), 4x ° (So, DEGREE SIGN) |
| German-GSD | 301 | 95,443 | Sc=1, Sk=299, Sm=1 | 299x ` (Sk, GRAVE ACCENT), 1x € (Sc, EURO SIGN), 1x + (Sm, PLUS SIGN) |
| German-PUD | 5 | 124,470 | Sc=4, So=1 | 3x € (Sc, EURO SIGN), 1x $ (Sc, DOLLAR SIGN), 1x ° (So, DEGREE SIGN) |
| Hindi-HDTB | 51,422 | 165,120 | Mc=27050, Mn=24372 | 12097x ा (Mc, DEVANAGARI VOWEL SIGN ), 8315x े (Mn, DEVANAGARI VOWEL SIGN ), 5810x ् (Mn, DEVANAGARI SIGN VIRAMA) |
| Hindi-PUD | 33,825 | 110,325 | Cf=1, Mc=16896, Mn=16907, Sc=21 | 7227x ा (Mc, DEVANAGARI VOWEL SIGN ), 5787x े (Mn, DEVANAGARI VOWEL SIGN ), 4736x ् (Mn, DEVANAGARI SIGN VIRAMA) |
| Italian-ISDT | 1 | 51,890 | So=1 | 1x ° (So, DEGREE SIGN) |
| Italian-PUD | 12 | 122,611 | Sc=10, So=2 | 10x £ (Sc, POUND SIGN), 2x ° (So, DEGREE SIGN) |
| Korean-Kaist | 28 | 104,669 | Sm=28 | 14x < (Sm, LESS-THAN SIGN), 14x > (Sm, GREATER-THAN SIGN) |
| Korean-PUD | 0 | 53,452 | - | - |
| Polish-PDB | 0 | 189,913 | - | - |
| Polish-PUD | 2 | 109,990 | So=2 | 2x ° (So, DEGREE SIGN) |
| Russian-PUD | 1 | 115,023 | So=1 | 1x № (So, NUMERO SIGN) |
| Russian-SynTagRus | 55 | 869,478 | Sc=43, Sm=4, So=8 | 43x $ (Sc, DOLLAR SIGN), 8x № (So, NUMERO SIGN), 2x < (Sm, LESS-THAN SIGN) |
| Russian-Taiga | 50 | 78,319 | Mn=8, Sm=6, So=36 | 8x ́ (Mn, COMBINING ACUTE ACCENT), 5x ► (So, BLACK RIGHT-POINTING P), 4x + (Sm, PLUS SIGN) |
| Spanish-AnCora | 14 | 271,912 | Sk=13, Sm=1 | 13x ` (Sk, GRAVE ACCENT), 1x + (Sm, PLUS SIGN) |
| Spanish-GSD | 10 | 60,662 | No=5, Sc=1, Sk=2, So=2 | 5x ² (No, SUPERSCRIPT TWO), 2x ° (So, DEGREE SIGN), 2x ¨ (Sk, DIAERESIS) |
| Spanish-PUD | 4 | 122,063 | Sc=2, So=2 | 2x $ (Sc, DOLLAR SIGN), 2x ° (So, DEGREE SIGN) |
| Turkish-BOUN | 0 | 73,510 | - | - |
| Turkish-IMST | 0 | 57,376 | - | - |
| Turkish-PUD | 0 | 109,126 | - | - |

Automated check output embedded in this build (`scripts/build_v219_pud.py`):
`nopunct_all_lower categories identical to nopunct_all in every set: True` -
same residual totals, same per-category counts, same top characters in
all 24 test sets; lowercasing never adds or removes a
non-letter/digit/whitespace character.

| Turkish-PUD | 0 | 109,126 | - | - |

Computed against `stats_pud.json` (`residual_symbols`), the same check
also holds for the top characters: only lowercased names appear in a few
rows (e.g. English-EWT shows the same `=` 60x). The largest residual
block is Devanagari matras/virama in the Hindi sets (inherent to the
script, see reading notes above), the largest non-mark block is
German-GSD's 299 `Sk` backticks, and the two sets whose top residual
character is a math symbol are English-EWT (`=` 60x) and Korean-Kaist
(`<` 14x).

## Reproduction (this appendix)

```bash
cd sat-cascade
# 1. clone the 7 PUD repos at r2.19 into data/ud219/ (as listed above)
# 2. build their test variants into data/v219/<Treebank>/test/ and write
#    results/data_v219/stats_pud.json (parallelism + residual census are
#    part of the same script; re-runs are read-only for existing dirs)
nice -n 5 env OMP_NUM_THREADS=2 .venv/bin/python scripts/build_v219_pud.py
```

Build output of the run recorded here (first pass): 7 splits built
(German/French/Italian/Polish/Korean/Hindi/Turkish PUD test), then
`built 7 new splits; parallelism table over 10 PUDs; residual census over
24 test sets` (second pass, read-only, prints the same numbers). The
independent post-build validator over the 70 new variant dirs reported
`problems: 0`.

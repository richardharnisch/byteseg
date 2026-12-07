"""Shared I/O helpers for SEPP-NLG data in the sat-cascade layout.

Layout produced by convert.py (documented in results/sepp/SEPP.md):

  <split_dir>/text.txt    one line per document: tokens joined by single
                          spaces; blank line between documents; single
                          trailing newline at end of file.
  <split_dir>/gold.json   sorted list of char offsets of sentence ends
                          (subtask 1 label = 1). An offset is the position
                          after the last character of the sentence-final
                          token (end-exclusive), the same convention as
                          src/microsplit/ud_text.py segments_to_offsets.
  <split_dir>/para.json   sorted list of char offsets of document ends,
                          same convention (end of the document's last
                          token).
  <split_dir>/tokens.json list of [start, end) char spans of every token,
                          in text order.
  <split_dir>/docs.json   list of [tsv_name, n_tokens] per document, in
                          text order.

All offsets are Python str character offsets into the content of text.txt,
excluding the final trailing newline of the file (it belongs to no token).
"""

import json
from pathlib import Path


def load_offsets(path):
    """Load a JSON file of offsets as a sorted, deduplicated list."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return sorted(set(data))


def iter_docs(split_dir):
    """Yield (name, base_offset, content) per document, streaming.

    name: original TSV file name (from docs.json)
    base_offset: char offset of the document's first token in text.txt
    content: the document text, no trailing newline
    """
    split_dir = Path(split_dir)
    docs = json.loads((split_dir / "docs.json").read_text(encoding="utf-8"))
    it = iter(docs)
    base = 0
    with open(split_dir / "text.txt", encoding="utf-8") as f:
        for line in f:
            if line == "\n":  # blank separator line between documents
                base += 1
                continue
            name, _n = next(it)
            content = line[:-1] if line.endswith("\n") else line
            yield name, base, content
            base += len(content) + 1  # own trailing newline


def tokenize_doc(content):
    """Re-derive the token list of one document from its text.

    Valid by construction: convert.py asserts that no token is empty and
    no token contains whitespace, so ' '.join(tokens) == content is a
    bijection.
    """
    return content.split(" ")


def offsets_to_tsv(split_dir, offsets, out_dir, labels=("0", "1")):
    """Inverse of convert.py: predicted char offsets -> official TSVs.

    Writes one TSV per document into out_dir (created if needed), named as
    the original files, with rows 'token<TAB>label'. A token is labelled 1
    exactly when its token-end offset (start + len(token)) is in offsets.

    Returns a dict with diagnostics:
      n_tokens, n_docs, n_matched_offsets, n_unmatched_offsets
    """
    split_dir = Path(split_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets = set(offsets)
    matched = 0
    n_tokens = 0
    n_docs = 0
    for name, base, content in iter_docs(split_dir):
        n_docs += 1
        pos = 0
        rows = []
        for tok in tokenize_doc(content):
            end = base + pos + len(tok)
            label = labels[1] if end in offsets else labels[0]
            if end in offsets:
                matched += 1
            rows.append(tok + "\t" + label + "\n")
            pos += len(tok) + 1
            n_tokens += 1
        with open(out_dir / name, "w", encoding="utf-8", newline="") as f:
            f.writelines(rows)
    return {
        "n_docs": n_docs,
        "n_tokens": n_tokens,
        "n_matched_offsets": matched,
        "n_unmatched_offsets": len(offsets) - matched,
    }


def f1_positive(gt_labels, pred_labels):
    """Exact F1 of the positive class ('1'), same definition as the task."""
    tp = sum(1 for g, p in zip(gt_labels, pred_labels) if g == "1" and p == "1")
    fp = sum(1 for g, p in zip(gt_labels, pred_labels) if g != "1" and p == "1")
    fn = sum(1 for g, p in zip(gt_labels, pred_labels) if g == "1" and p != "1")
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }

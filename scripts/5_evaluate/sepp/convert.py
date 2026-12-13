"""Convert official SEPP-NLG 2021 TSVs into this repository's text format.

Input:  extracted official zip layout, sepp_nlg_2021_data/<lang>/<split>/<doc>.tsv
        each row is 'token<TAB>subtask1_label<TAB>subtask2_label'
Output: data/sepp/<lang>/<split>/{text.txt, gold.json, para.json, tokens.json, docs.json}
        plus a per-split stats JSON (for stats.py).

Run with: <venv>/python -I convert.py ...
Because the input is downloaded (untrusted) data, this script uses only the
standard library and is run with -I.

Rules encoded (from the organizers' create_shared_task_data.py, verified
against the data):
  - one TSV file = one document; tokens are lowercased, punctuation removed
  - subtask 1 label column: '1' marks the last token of a sentence
  - documents ordered by numeric file id
  - anomalies (rows with != 3 columns, empty tokens, tokens containing
    whitespace) abort the run; the data is expected to be clean
"""

import argparse
import json
import sys
from pathlib import Path


def doc_sort_key(name):
    stem = name.split(".")[0]
    return (0, int(stem), "") if stem.isdigit() else (1, 0, stem)


def convert_split(indir, outdir, statsdir, lang, split):
    src = Path(indir) / lang / split
    dst = Path(outdir) / lang / split
    dst.mkdir(parents=True, exist_ok=True)
    Path(statsdir).mkdir(parents=True, exist_ok=True)

    names = sorted((p.name for p in src.iterdir() if p.name.endswith(".tsv")), key=doc_sort_key)

    gold = []      # sentence-end offsets
    para = []      # document-end offsets
    docs = []      # [name, n_tokens]
    n_tokens = 0
    n_sents = 0
    n_chars = 0    # chars of doc lines joined by \n\n (no final newline)
    n_label1 = 0
    anomalies = []

    textf = open(dst / "text.txt", "w", encoding="utf-8", newline="")
    tokf = open(dst / "tokens.json", "w", encoding="utf-8", newline="")
    emitted = 0  # chars written to text.txt so far (own bookkeeping)

    def tokens_chunk(pairs):
        return ",".join("[%d,%d]" % (s, e) for s, e in pairs)

    try:
        tokf.write("[")
        first_doc = True
        first_chunk = True
        for name in names:
            base = n_chars + (0 if first_doc else 2)
            if not first_doc:
                textf.write("\n\n")
                emitted += 2
            assert base == emitted, f"base {base} != emitted {emitted} for {name}"
            toks = []
            doc_gold = set()
            with open(src / name, encoding="utf-8", newline="") as f:
                content = f.read()
            lines = content.split("\n")
            if lines and lines[-1] == "":
                lines.pop()  # trailing newline of file
            for ln, line in enumerate(lines, 1):
                row = line.split("\t")
                if len(row) != 3:
                    anomalies.append(f"{lang}/{split}/{name}:{ln}: {len(row)} columns: {line!r}")
                    continue
                tok, l1, l2 = row
                if tok == "" or any(ch.isspace() for ch in tok):
                    anomalies.append(f"{lang}/{split}/{name}:{ln}: bad token {tok!r}")
                    continue
                if l1 not in ("0", "1"):
                    anomalies.append(f"{lang}/{split}/{name}:{ln}: bad subtask1 label {l1!r}")
                    continue
                toks.append(tok)
                if l1 == "1":
                    doc_gold.add(len(toks) - 1)
            if not toks:
                anomalies.append(f"{lang}/{split}/{name}: 0 usable rows")
                continue
            # sanity: reconstruct joins
            doc_text = " ".join(toks)
            assert doc_text.split(" ") == toks
            textf.write(doc_text)
            emitted += len(doc_text)
            # token spans
            pairs = []
            within = 0
            for i, tok in enumerate(toks):
                s = base + within
                e = s + len(tok)
                pairs.append((s, e))
                within += len(tok) + 1
                if i in doc_gold:
                    gold.append(e)
            para.append(pairs[-1][1])
            tokf.write(("" if first_chunk else ",") + tokens_chunk(pairs))
            first_chunk = False
            docs.append([name, len(toks)])
            n_tokens += len(toks)
            n_sents += len(doc_gold)
            n_label1 += len(doc_gold)
            n_chars = base + len(doc_text)
            first_doc = False
        textf.write("\n")
        tokf.write("]")
    finally:
        textf.close()
        tokf.close()

    if anomalies:
        for a in anomalies[:50]:
            print("ANOMALY:", a, file=sys.stderr)
        raise SystemExit(
            f"ABORT: {len(anomalies)} anomalous rows in {lang}/{split}; "
            f"first shown above; refusing to produce output"
        )

    gold.sort()
    para.sort()
    (dst / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
    (dst / "para.json").write_text(json.dumps(para), encoding="utf-8")
    (dst / "docs.json").write_text(
        json.dumps(docs, ensure_ascii=False), encoding="utf-8"
    )

    stats = {
        "lang": lang,
        "split": split,
        "documents": len(docs),
        "tokens": n_tokens,
        "sentences": n_sents,
        "label1_tokens": n_label1,
        "chars_content": n_chars,             # text.txt without final newline
        "chars_file": n_chars + 1,            # with the trailing newline
        "gold_offsets": len(gold),
        "gold_eq_label1": len(gold) == n_label1 and len(set(gold)) == len(gold),
    }
    assert stats["gold_eq_label1"], f"duplicate or lost gold offsets in {lang}/{split}"
    stats.pop("gold_eq_label1")
    (Path(statsdir) / f"{lang}_{split}.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    print(
        f"{lang}/{split}: docs={len(docs)} tokens={n_tokens} "
        f"sentences={n_sents} chars={n_chars + 1}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--indir", required=True, help="sepp_nlg_2021_data dir (extracted)")
    ap.add_argument("--outdir", required=True, help="output base dir (e.g. data/sepp)")
    ap.add_argument("--statsdir", required=True, help="dir for per-split stats JSON")
    ap.add_argument("--langs", nargs="+", default=["en", "de", "fr", "it"])
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test", "surprise_test"])
    args = ap.parse_args()
    for lang in args.langs:
        for split in args.splits:
            convert_split(args.indir, args.outdir, args.statsdir, lang, split)


if __name__ == "__main__":
    main()

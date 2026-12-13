#!/usr/bin/env python
"""Write the prefix view of a web corpus (no text is copied).

For every language, the view selects the first --chars characters of the
language's sampled stream as a list of shard FILES plus a per-shard
document-count cut, which the labelling step applies while reading the
same corpus directory (scripts/2_labels/label_corpus.py --view):

  for each entry in languages[lang]["shards"] (in order):
      read corpus_dir / entry["file"] and take its first
      entry["docs_view"] documents (byteseg.research.corpus.iter_jsonl_zst)

The cut is defined on WHOLE DOCUMENTS: the smallest prefix of documents
whose cumulative character count reaches the request; the document that
crosses the boundary is included in full (a document is never split), so
the view holds between --chars and --chars + max_document_chars
characters. Only closed shards (with a sidecar) are referenced; if a
language's corpus is shorter than the request, all of its closed shards
are included and the entry is marked complete=false.

    .venv/bin/python scripts/1_data/make_view.py --corpus data/corpus/full \\
        --out data/corpus/p2_view/p2_view.json --chars 100000000 \\
        --langs $(.venv/bin/python scripts/3_train/benchmark_langs.py --what train)
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from byteseg.research import corpus  # noqa: E402


def source_of(lang):
    """The sampler's source for `lang` (scripts/1_data/sample.py)."""
    return "fineweb" if lang == "en" else "fw2"


def view_language(corpus_dir, lang, chars):
    src = source_of(lang)
    state_path = corpus_dir / f"state.{lang}.{src}.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) \
        if state_path.exists() else None
    entry = {
        "lang": lang,
        "source": src,
        "requested_chars": chars,
        "chars_view": 0,
        "docs_view": 0,
        "complete": False,
        "corpus_chars": state.get("chars") if state else None,
        "state_done": bool(state.get("done")) if state else None,
        "shards": [],
    }
    shards = corpus.closed_shards(corpus_dir, f"{lang}.{src}")
    if not shards:
        entry["note"] = "no closed shards"
        return entry
    total = 0
    first_record = None
    for path in shards:
        side = json.loads((path.parent / (path.name + ".json")).read_text(encoding="utf-8"))
        docs_view, chars_view = 0, 0
        cut = False
        for _, rec in corpus.iter_jsonl_zst(path):
            if first_record is None:
                first_record = rec
            docs_view += 1
            chars_view += rec["n"]
            total += rec["n"]
            if total >= chars:
                cut = True
                break
        entry["shards"].append({
            "file": path.name,
            "docs_total": side["n_docs"],
            "chars_total": side["n_chars"],
            "docs_view": docs_view,
            "chars_view": chars_view,
        })
        if cut:
            break
    entry["chars_view"] = total
    entry["docs_view"] = sum(s["docs_view"] for s in entry["shards"])
    entry["complete"] = total >= chars
    if first_record is not None:
        entry["config"] = first_record.get("cfg")
        entry["revision"] = first_record.get("rev")
    if state and state.get("config"):
        entry["config"] = state["config"]
        entry["revision"] = state["revision"]
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path,
                    help="output JSON file (written atomically)")
    ap.add_argument("--chars", type=int, default=100_000_000)
    ap.add_argument("--langs", nargs="+", default=None,
                    help="languages of the view (default: every SaT language "
                         "the corpus has a sampler state for)")
    args = ap.parse_args()
    if args.chars <= 0:
        sys.exit("--chars must be positive")
    corpus_dir = args.corpus if args.corpus.is_absolute() else ROOT / args.corpus
    langs = args.langs or [l for l in corpus.SAT_LANGUAGES
                           if (corpus_dir / f"state.{l}.{source_of(l)}.json").exists()]
    unknown = [l for l in langs if l not in corpus.SAT_LANGUAGES]
    if unknown:
        sys.exit(f"not SaT languages: {unknown}")
    entries = {lang: view_language(corpus_dir, lang, args.chars) for lang in langs}
    try:
        corpus_rel = str(corpus_dir.resolve().relative_to(ROOT))
    except ValueError:
        corpus_rel = str(corpus_dir.resolve())
    out = {
        "written_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        # relative to the repository root when inside it (the labelling
        # step runs from there)
        "corpus_dir": corpus_rel,
        "requested_chars": args.chars,
        "cut_definition": (
            "per language, the smallest prefix of WHOLE documents whose "
            "cumulative characters reach requested_chars (the crossing "
            "document is included in full; a document is never split). "
            "Reader: for each shard in order, take its first docs_view "
            "documents. Sum of document 'n' equals chars_view, which is "
            "within one document of requested_chars."
        ),
        # the default language list of scripts/2_labels/label_corpus.py
        "p1_languages": langs,
        "totals": {
            "languages_present": sum(1 for e in entries.values() if e["shards"]),
            "languages_complete": sum(1 for e in entries.values() if e["complete"]),
            "chars_view": sum(e["chars_view"] for e in entries.values()),
            "docs_view": sum(e["docs_view"] for e in entries.values()),
        },
        "languages": entries,
    }
    out_path = args.out if args.out.is_absolute() else ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    tmp.replace(out_path)
    print(f"wrote {out_path}: {out['totals']['languages_present']} present, "
          f"{out['totals']['languages_complete']} complete, "
          f"{out['totals']['chars_view']} chars in view")


if __name__ == "__main__":
    sys.exit(main())

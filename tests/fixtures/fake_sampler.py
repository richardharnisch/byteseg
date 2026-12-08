"""Synthetic sampler backend for build_p1_corpus.sh tests
(P1_SAMPLER_CMD).

Same CLI contract as scripts/corpus/sample.py (--lang --out --chars
--shard-chars --decontam-index --on-contaminated --revision [--source]),
but the document stream is synthetic, deterministic per language and
needs no network. Used by tests/test_build_p1_corpus.py through
tools/sample_wrapped.py's $P1_SAMPLER_CMD hook to exercise the DRIVER:
the scheduler, the per-language locks, the memory guard, the manifest
and the p1 view. corpus.sample_documents does the real writing, so the
outputs are ordinary corpus state/shards/dedup files.

The stream is identical for a given language on every run and every
invocation (resume included), so a sequential reference run and a driver
run with --jobs, or a run after a kill and resume, must produce
byte-identical shards and dedup logs.

Stream shape (i counts yielded docs, 1-based):
  i % 31 == 7   exact_sentence-contaminated (embeds EVAL_SENTENCES[2])
  i % 31 == 15  ngram13-contaminated (first 15 words of EVAL_SENTENCES[1])
  i % 31 == 23  exact_doc-contaminated (the joined EVAL_SENTENCES)
  i % 23 == 5   too short (skipped_short)
  i % 23 == 11  non-letter junk (skipped_junk)
  i % 23 == 17  duplicate of clean doc i-1 (skipped_dup)
  otherwise     a clean deterministic document (170-330 chars)
EVAL_SENTENCES must match the sentences the test builds its synthetic
decontamination index from (tests/test_build_p1_corpus.py::_build_index).

Environment knobs (set per driver invocation by the tests):
  P1_FAKE_CAP        cap the budget below --chars (chars)
  P1_FAKE_SLOW_S     sleep before sampling (seconds; widens the window
                     in which several samplers overlap)
  P1_FAKE_RSS_MB     allocate and hold this much memory while sampling
                     (drives the start guard's max-seen-RSS term)
  P1_FAKE_PAUSE_AFTER  sleep P1_FAKE_PAUSE_S once, after this many
                     yielded docs (the test's kill window; shards closed
                     before the pause survive, docs of the open shard
                     are re-accepted after resume)
  P1_FAKE_PAUSE_S    the pause length (default 3)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import corpus  # noqa: E402

# Must match tests/test_build_p1_corpus.py's _build_index sentences.
EVAL_SENTENCES = [
    "This is the first evaluation sentence with plenty of words in it.",
    "Second sentence, also long enough for a thirteen word n-gram "
    "overlap to appear inside it fully.",
    "PS. Love the new website!",
    "Thank you.",
]

MIN_CHARS = 150
JUNK = ("1 2 3 4 5 6 7 8 9 0 ! @ # $ % ^ & * ( ) - _ = + [ ] { } ; , . ? ")


def _clean_text(lang: str, i: int) -> str:
    head = f"Clean document {i:05d} about ordinary topics in {lang}. "
    filler = (f"Rivers mountains and quiet towns of {lang} number {i} "
              "fill the pages of this ordinary text with plain words. ")
    n = 170 + (i % 5) * 40
    text = head
    while len(text) < n:
        text += filler
    return text[:n]


def doc_for(lang: str, i: int) -> dict:
    if i % 31 == 7:
        return {"id": f"{lang}-es{i}", "text": (
            f"Opening words for document {i} in language {lang}. "
            + EVAL_SENTENCES[2]
            + " After that ordinary filler text about rivers and "
              "mountains and quiet towns follows here, and it keeps "
              "going with more words until the document is long "
              "enough to pass easily.")}
    if i % 31 == 15:
        return {"id": f"{lang}-ng{i}", "text": (
            f"Some opening words that are unrelated to anything indexed "
            f"here at all in language {lang}. "
            + " ".join(EVAL_SENTENCES[1].split()[:15])
            + " and then trailing words that are also unrelated to "
              "everything else in the test index today.")}
    if i % 31 == 23:
        return {"id": f"{lang}-ed{i}", "text": " ".join(EVAL_SENTENCES)}
    if i % 23 == 5:
        return {"id": f"{lang}-short{i}", "text": "Way too small to keep."}
    if i % 23 == 11:
        return {"id": f"{lang}-junk{i}", "text": JUNK * 4}
    if i % 23 == 17:
        return {"id": f"{lang}-dup{i}", "text": _clean_text(lang, i - 1)}
    return {"id": f"{lang}-c{i:05d}", "text": _clean_text(lang, i)}


def doc_stream(lang: str, pause_after: int = 0, pause_s: float = 3.0):
    """Deterministic infinite stream for one language; optionally sleeps
    once after `pause_after` yielded docs (the tests' kill window)."""
    i = 0
    while True:
        i += 1
        yield doc_for(lang, i)
        if pause_after and i == pause_after:
            time.sleep(pause_s)


def source_config_rev(lang: str, source: str | None,
                      revision: str | None) -> tuple[str, str, str]:
    if lang == "en":
        return "fineweb", "sample-10BT", revision or ""
    if source == "hplt":
        return "hplt", "+".join(corpus.HPLT_CODES[lang]), revision or ""
    return "fw2", corpus.FW2_CONFIG[lang], revision or ""


def sample_direct(lang: str, out_dir, index_dir, chars: int,
                  shard_chars: int, source: str, config: str,
                  revision: str):
    """Sample `chars` synthetic chars of `lang` (reference path used by
    the tests and by main())."""
    hold = None
    rss_mb = int(os.environ.get("P1_FAKE_RSS_MB", "0") or 0)
    if rss_mb:
        hold = bytearray(rss_mb * 1_000_000)
    slow_s = float(os.environ.get("P1_FAKE_SLOW_S", "0") or 0)
    if slow_s:
        time.sleep(slow_s)
    cap = int(os.environ.get("P1_FAKE_CAP", "0") or 0)
    if cap and cap < chars:
        chars = cap
    pause_after = int(os.environ.get("P1_FAKE_PAUSE_AFTER", "0") or 0)
    pause_s = float(os.environ.get("P1_FAKE_PAUSE_S", "3") or 0)
    decontam = None
    if index_dir:
        decontam = corpus.DecontamIndex(index_dir)
    stats = corpus.sample_documents(
        lang=lang,
        docs=doc_stream(lang, pause_after=pause_after, pause_s=pause_s),
        budget_chars=chars,
        out_dir=out_dir,
        source=source,
        config=config,
        revision=revision,
        min_chars=MIN_CHARS,
        max_nonletter=0.25,
        shard_chars=shard_chars,
        decontam_index=decontam,
        on_contaminated="drop",
    )
    del hold   # keep the allocation live until sampling is done
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--chars", type=int, required=True)
    ap.add_argument("--shard-chars", type=int, default=100_000_000)
    ap.add_argument("--decontam-index", type=Path, default=None)
    ap.add_argument("--on-contaminated", default="drop")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--source", default=None)
    args = ap.parse_args()
    source, config, revision = source_config_rev(
        args.lang, args.source, args.revision)
    stats = sample_direct(args.lang, args.out, args.decontam_index,
                          args.chars, args.shard_chars, source, config,
                          revision)
    print(f"{args.lang}: {stats['chars']}/{stats['budget_chars']} chars, "
          f"{stats['n_docs_out']} docs "
          f"(seen {stats['seen']}, short {stats['skipped_short']}, "
          f"junk {stats['skipped_junk']}, dup {stats['skipped_dup']}, "
          f"contaminated {stats['skipped_contaminated']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""D14 selection-set filter: benchmark-overlap removal for dev sets.

Decision D14 (docs/STATUS.md, after review R2's M2): every selection set
(UD 2.13 and 2.19 dev, web dev, the future ``data/sateval/devsets``) has
every sentence whose normalized form occurs in ANY benchmark file of its
language removed - eligible or short, clean, corrupted and
code-switching - and an assertion where a selection set is loaded.
Review R2 measured the leak this closes: 12 eligible and 140 short
overlaps among the 27,654 UD 2.19 dev sentences of G0c's 14 treebanks
(German-GSD 8, Polish-PDB 2, French-GSD 1, Turkish-BOUN 1).

The benchmark side is the SaT evaluation suite tree
``data/sateval/evalsets/``: for language ``lang`` every ``*.jsonl`` file
of ``evalsets/<lang>/`` (clean, all corrupted-asr variants,
document-mode short-sequences) plus every file of a code-switching
directory whose name contains the language (``es-en``, ``tr-de``).
Sentences are collected with the decontamination index's own unit
collector (``DecontamIndex._collect_units``) and normalized with the
index's own ``normalize_eval_text``, so a selection sentence matches a
benchmark sentence exactly when the index's exact-sentence channel
would see the same text.

NOT wired into any training code: the loader-side integration is
another task (Q22 spec, deliverable B). Everything here is read-only
with respect to the benchmark tree.
"""

from __future__ import annotations

from pathlib import Path

from microsplit.corpus import (
    DecontamIndex,
    _exact_sent_eligible,
    normalize_eval_text,
)

# Default benchmark tree: <repo>/data/sateval/evalsets
EVALSETS_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "sateval" / "evalsets"
)


def _language_dirs(lang: str, evalsets_dir: Path) -> list[Path]:
    """Language directories of the benchmark tree: the language's own
    directory plus every code-switching directory whose name contains it
    as a ``-``-separated token (``es-en`` for ``en`` and ``es``)."""
    out = []
    for d in sorted(evalsets_dir.iterdir()):
        if d.is_dir() and lang in d.name.split("-"):
            out.append(d)
    return out


def benchmark_norms(
    lang: str, evalsets_dir: str | Path | None = None
) -> set[str]:
    """Set of normalized benchmark sentences of `lang`: every sentence
    unit of every ``*.jsonl`` file under the language's directory and its
    code-switching directories (see module docstring), normalized with
    the index's own normalization. Empty normalizations are skipped (a
    blank selection sentence must not match everything)."""
    evalsets = Path(evalsets_dir) if evalsets_dir else EVALSETS_DIR
    norms: set[str] = set()
    for d in _language_dirs(lang, evalsets):
        for f in sorted(d.glob("*.jsonl")):
            for unit_kind, text in DecontamIndex._collect_units(
                "sateval", f, lang
            ):
                if unit_kind != "sentence":
                    continue
                n = normalize_eval_text(text)
                if n:
                    norms.add(n)
    return norms


def filter_selection_sentences(
    sentences,
    lang: str,
    evalsets_dir: str | Path | None = None,
    norms: set[str] | None = None,
) -> tuple[list[str], dict]:
    """Remove every benchmark sentence from a selection set (D14).

    A sentence is removed when its normalized form occurs in
    `benchmark_norms(lang)` - regardless of eligibility (D14 removes
    eligible AND short overlaps; the short ones are exactly the
    sub-threshold sentences the index deliberately does not protect,
    see CORPUS.md section 3). Returns ``(kept, report)`` where report
    counts the input, the kept, the removed, and the removed split into
    eligible and short (by the index's own eligibility rule).
    """
    materialized = list(sentences)
    if norms is None:
        norms = benchmark_norms(lang, evalsets_dir)
    kept: list[str] = []
    removed_eligible = removed_short = 0
    removed: list[str] = []
    for s in materialized:
        n = normalize_eval_text(s)
        if n and n in norms:
            if _exact_sent_eligible(n, lang):
                removed_eligible += 1
            else:
                removed_short += 1
            removed.append(s)
        else:
            kept.append(s)
    report = {
        "lang": lang,
        "n_input": len(materialized),
        "n_kept": len(kept),
        "n_removed": len(removed),
        "removed_eligible": removed_eligible,
        "removed_short": removed_short,
        "n_benchmark_norms": len(norms),
    }
    return kept, report


def assert_no_benchmark_overlap(
    sentences,
    lang: str,
    evalsets_dir: str | Path | None = None,
    norms: set[str] | None = None,
) -> None:
    """Raise ValueError if any sentence of a selection set occurs (in
    normalized form) in the benchmark files of the language. Call this
    where a selection set is loaded (D14); it assumes
    filter_selection_sentences already ran and the caller wants to prove
    it - use it directly on an unfiltered set to refuse loading it."""
    materialized = list(sentences)
    if norms is None:
        norms = benchmark_norms(lang, evalsets_dir)
    offenders = [
        s for s in materialized
        if (n := normalize_eval_text(s)) and n in norms
    ]
    if offenders:
        raise ValueError(
            f"{len(offenders)}/{len(materialized)} selection sentences "
            f"of {lang!r} occur in the benchmark (normalized exact "
            f"match); filter them first with "
            f"filter_selection_sentences (D14). First offender: "
            f"{offenders[0]!r}"
        )

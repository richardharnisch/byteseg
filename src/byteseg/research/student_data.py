"""Data helpers of the byte-student corpus build.

byte_student.build_language_windows composes these into one language's
training entries:

- **View mixing weights** (:func:`parse_view_weights`,
  :func:`view_kinds_order`): ``--views`` as normalized weights and a stable
  id order ('clean' first).

- **Pieces and seeded view assignment** (:func:`cut_pieces`,
  :func:`draw_views_for_pieces`).  The training text of a language is cut
  into pieces of at least ``piece_chars`` characters, each cut at a
  whitespace position: a piece ends right BEFORE the whitespace and the
  next piece starts WITH it.  Each piece gets ONE view drawn i.i.d. from
  the mixing weights with a seeded RNG, which keeps char-level view ratios
  faithful to the weights.  The corruption views drop leading whitespace;
  boundaries map to the previous piece's last kept character, so no
  target is lost.

- **Target mapping** (:func:`map_piece_targets`).  The canonical clean-view
  per-character targets (uint8 = round(p*255)) of a piece are dequantized,
  mapped onto the piece's view and re-quantized.  Mapping is ONE fixed
  path: kind-agnostic ``byteseg.research.views.map_clean_probs_view``
  (boundary after clean char i -> last kept non-space view char at or
  before i; merged positions take the max - correct also for repeated
  ``kept_clean_idx`` entries, i.e. one clean character expanded into
  several view characters, where the merged maximum must land only on the
  LAST view character of the expansion), then ``distill0.spread_full``
  (the space fallback; idempotent).  Mapping happens in float and is
  quantized once at the end.

- **Gold UD** (:func:`read_conllu_sentences`,
  :func:`gold_text_and_targets`).  Sentences from CoNLL-U train files
  (metadata ``# text = ...`` lines; joined with ' ' exactly as SaT's
  evaluation joins them; '' for zh/ja/km/my) become hard targets: 255 at
  the last non-whitespace character of each sentence, 0 elsewhere.  Hard
  labels survive the max-of-merged rule of the view mapping (max(255, x) =
  255).

- **Gold decontamination** (:func:`load_decontam_index`,
  :func:`decontam_gold_sentences`, :func:`decontam_gold_sentences_multi`,
  :func:`decontam_provenance`).  Before joining, every gold sentence is
  checked against the decontamination index(es)
  (``byteseg.research.corpus.DecontamIndex``) with the index's own
  ``measure`` rules - exact normalized sentence hash plus 13-gram overlap
  for sentences long enough - and contaminated sentences are dropped.
  Counts (read / dropped exact / dropped n-gram / kept) and the index
  provenance go into the language's manifest.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import distill0 as d0
from . import views as views_module

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
VIEW_KINDS = ("clean", "nopunct_lower", "moses_lower", "lower",
              "moses_nopunct")
NO_SPACE_JOIN_LANGS = {"zh", "ja", "km", "my"}
SOURCE_WEB = 0
SOURCE_GOLD = 1


# ---------------------------------------------------------------------------
# mixing weights
# ---------------------------------------------------------------------------
def parse_view_weights(spec: str) -> dict[str, float]:
    """'clean:0.34,moses_lower:0.33,...' -> {'clean': 0.34, ...}.

    A bare name means weight 1.  The result is normalized to sum to 1.
    Unknown kinds raise ValueError.
    """
    out: dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            name, w = part.rsplit(":", 1)
            weight = float(w)
        else:
            name, weight = part, 1.0
        name = name.strip()
        if name not in VIEW_KINDS:
            raise ValueError(f"unknown view kind {name!r}")
        out[name] = out.get(name, 0.0) + weight
    if not out:
        raise ValueError("empty view spec")
    total = sum(out.values())
    if total <= 0:
        raise ValueError("weights must sum to a positive number")
    return {k: v / total for k, v in out.items()}


def view_kinds_order(weights: dict[str, float]) -> list[str]:
    """Stable id order for the view table: 'clean' first, rest sorted."""
    kinds = sorted(weights.keys(), key=lambda k: (k != "clean", k))
    return kinds


# ---------------------------------------------------------------------------
# pieces + seeded view assignment
# ---------------------------------------------------------------------------
def cut_pieces(text: str, piece_chars: int) -> list[tuple[int, int]]:
    """[(start, end)] char ranges cutting `text` at whitespace.

    Each piece (except the tail) ends right BEFORE the first whitespace
    at or after ``start + piece_chars``, so pieces have at least
    ``piece_chars`` characters (up to the next whitespace; a spaceless
    run longer than piece_chars makes a proportionally longer piece)
    and the NEXT piece starts WITH that whitespace.  Consequences:
    concatenating pieces reproduces the text; the XLM-R fast tokenizer
    produces the same token sequence for the pieces as for the whole
    text, and the same token spans; whitespace never starts a piece
    except the first (the text start).
    """
    n = len(text)
    if n == 0:
        return []
    if n <= piece_chars:
        return [(0, n)]
    pieces = []
    start = 0
    while start < n:
        target = start + piece_chars
        if target >= n:
            pieces.append((start, n))
            break
        cut = target
        while cut < n and not text[cut].isspace():
            cut += 1
        if cut >= n:
            pieces.append((start, n))
            break
        pieces.append((start, cut))
        start = cut
    return pieces


def draw_views_for_pieces(n_pieces: int, weights: dict[str, float],
                          kinds: list[str], rng: np.random.Generator
                          ) -> np.ndarray:
    """View id per piece (i.i.d. from the mixing weights; ids index
    `kinds`)."""
    p = np.asarray([weights.get(k, 0.0) for k in kinds], dtype=np.float64)
    s = p.sum()
    if not np.isclose(s, 1.0, atol=1e-9):
        raise ValueError(f"weights sum {s} != 1")
    if (p < 0).any():
        raise ValueError("negative weights")
    return rng.choice(len(kinds), size=n_pieces, p=p)


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def map_piece_targets(text: str, start: int, end: int,
                      clean_targets_full: np.ndarray, view
                      ) -> tuple[str, np.ndarray]:
    """Map the canonical clean-view targets of piece [start, end) onto
    an ALREADY BUILT view of that piece (the batching path: the view
    comes from one ``make_views`` call over many pieces)."""
    probs = d0.dequantize_u8(
        np.asarray(clean_targets_full[start:end], dtype=np.uint8))
    mapped = views_module.map_clean_probs_view(probs, view, end - start)
    # spread_full is idempotent: safe whether `mapped` is already
    # spread or holds values only at kept positions (the
    # map_clean_probs_view convention).
    full = d0.spread_full(np.asarray(mapped, dtype=np.float64), view.text)
    return view.text, d0.quantize_u8(full)


# ---------------------------------------------------------------------------
# gold UD
# ---------------------------------------------------------------------------
def read_conllu_sentences(path: Path) -> list[str]:
    """Sentence texts from a CoNLL-U file's '# text = ...' metadata lines,
    in file order (unmodified, like SaT's evaluation reads them)."""
    sents: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("# text = "):
                sents.append(line[len("# text = "):].rstrip("\n"))
    return sents


def gold_text_and_targets(sentences: list[str], lang: str
                          ) -> tuple[str, np.ndarray]:
    """(text, uint8 targets) for gold sentences: 255 at the last
    NON-WHITESPACE character of each sentence, 0 elsewhere.

    Sentences are joined with ' ' (or '' for zh/ja/km/my - SaT's
    evaluation convention for scripts without spaces).  A boundary
    label snapping back over trailing whitespace matches
    segments_to_offsets (the segment end is the last non-whitespace
    character).
    """
    joiner = "" if lang in NO_SPACE_JOIN_LANGS else " "
    parts = [s for s in sentences if s]
    if not parts:
        return "", np.zeros(0, dtype=np.uint8)
    text = joiner.join(parts)
    targets = np.zeros(len(text), dtype=np.uint8)
    pos = 0
    for s in parts:
        pos += len(s)
        k = pos
        while k > 0 and text[k - 1].isspace():
            k -= 1
        if k > 0:
            targets[k - 1] = 255
        pos += len(joiner)
    return text, targets


# ---------------------------------------------------------------------------
# gold decontamination
# ---------------------------------------------------------------------------
def load_decontam_index(index_dir: Path):
    """Load the frozen decontamination index and verify the hash backend.

    The index's hashes are backend-dependent (xxh3_64 vs blake2b-8), so
    querying an index built with a different backend than this
    interpreter's would silently find nothing.  The backend is recorded
    in index.json (``meta["hash"]``); on mismatch this raises instead
    of producing fake "no contamination" numbers.  The index itself is
    NEVER modified here (read-only load; the merged cache is only
    rewritten by ``DecontamIndex.load`` when it is stale - the frozen
    index on disk already has a fresh cache).
    """
    from .corpus import HASH_BACKEND, DecontamIndex

    idx = DecontamIndex(Path(index_dir))
    backend = idx.meta.get("hash")
    if backend != HASH_BACKEND:
        raise RuntimeError(
            f"decontamination index {index_dir} was built with hash "
            f"backend {backend!r} but this interpreter hashes with "
            f"{HASH_BACKEND!r} (xxhash missing); the values are not "
            f"interchangeable and every query would silently miss. "
            f"Run the build in an environment that provides the index's "
            f"backend (envs/corpus has xxhash).")
    return idx


def decontam_provenance(index, pins: bool = False) -> dict:
    """Manifest record for the index used: directory, ``built_at``
    timestamp from index.json, the sha256 of index.json itself, and the
    measure-time rules (they can change without an index rebuild, so the
    index hash alone does not identify what was filtered).
    ``pins=True`` adds ``pins_sha256``, the sha256 of the index
    directory's PINS.sha256 (None when the file is absent), so a
    multi-index record pins the index by its pins file too."""
    from .corpus import DECONTAM_RULES

    index_dir = Path(index.index_dir)
    out = {
        "index_dir": str(index_dir),
        "index_built_at": index.meta.get("built_at"),
        "index_sha256": sha256_of_file(index_dir / "index.json"),
        "measure_rules": DECONTAM_RULES,
    }
    if pins:
        pins_path = index_dir / "PINS.sha256"
        out["pins_sha256"] = (sha256_of_file(pins_path)
                              if pins_path.is_file() else None)
    return out


def decontam_gold_sentences(sentences: list[str], lang: str, index
                            ) -> tuple[list[str], dict]:
    """Drop contaminated gold UD sentences.

    Every sentence is measured with the index's OWN rules
    (``DecontamIndex.measure``): exact normalized sentence hash (through
    the index's candidate-sentence and eligibility rules) plus 13-gram
    overlap - which applies only to sentences long enough to have a
    13-gram.  No new rules are invented here.  A sentence hit by both
    channels counts as exact (the strictly stronger reason).

    Returns (kept sentences in order, stats dict with sentences_read /
    dropped_exact / dropped_ngram / kept).
    """
    kept: list[str] = []
    n_exact = n_ngram = 0
    for s in sentences:
        m = index.measure(s, lang)
        if not m["contaminated"]:
            kept.append(s)
            continue
        if m["exact_doc"] or m["exact_sentence_hits"]:
            n_exact += 1
        else:
            n_ngram += 1
    stats = {
        "sentences_read": len(sentences),
        "dropped_exact": n_exact,
        "dropped_ngram": n_ngram,
        "kept": len(kept),
    }
    return kept, stats


def decontam_gold_sentences_multi(sentences: list[str], lang: str, indices
                                  ) -> tuple[list[str], dict]:
    """Drop contaminated gold UD sentences under EVERY index.

    The indices are applied in the given order; a sentence survives only
    when no index flags it. Each drop is attributed to the FIRST index
    that flagged the sentence (the same first-flag attribution the web
    document loop of byte_student.build_language_windows uses), so the
    per-index counts sum to the total.

    Returns (kept sentences in order, stats): the flat totals of
    :func:`decontam_gold_sentences` plus an ``indices`` list holding each
    index's provenance (:func:`decontam_provenance` with pins) and its
    own sentences_read / dropped_exact / dropped_ngram / kept_after
    counts (relative to what reached that index, i.e. after the earlier
    indices dropped theirs).
    """
    kept = list(sentences)
    per: list[dict] = []
    n_exact = n_ngram = 0
    for index in indices:
        before = len(kept)
        kept, dstats = decontam_gold_sentences(kept, lang, index)
        n_exact += dstats["dropped_exact"]
        n_ngram += dstats["dropped_ngram"]
        per.append({
            **decontam_provenance(index, pins=True),
            "sentences_read": before,
            "dropped_exact": dstats["dropped_exact"],
            "dropped_ngram": dstats["dropped_ngram"],
            "kept_after": dstats["kept"],
        })
    stats = {
        "sentences_read": len(sentences),
        "dropped_exact": n_exact,
        "dropped_ngram": n_ngram,
        "kept": len(kept),
        "indices": per,
    }
    return kept, stats

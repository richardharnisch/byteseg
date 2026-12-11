"""Student training data: teacher clean-view targets -> view-mixed token blocks.

Turns the distill0-format per-character teacher targets
(data/distill_pilot/corpus/<lang>/train.txt + targets/<lang>/clean_train_targets.u8)
into fixed-size token blocks for the S1 student (LocalSubwordTransformer),
with a per-block view label and a source label (web vs gold UD).

Design (Phase-1 CPU plan):

- **Piece-based view mixing.**  The training text of a language is cut
  into pieces of at least ``piece_chars`` characters, each cut at a
  whitespace position: a piece ends right BEFORE the whitespace and the
  next piece starts WITH it.  With that split, per-piece tokenization
  by the XLM-R fast tokenizer is identical to whole-text tokenization
  (the cut lands at the start of a whitespace run, where the tokenizer
  starts a new pretoken; verified in tests), and the CLEAN view of the
  pieces re-tokenizes exactly like the clean text.  Each piece gets ONE
  view drawn i.i.d. from the mixing weights with a seeded RNG.  Per-
  piece (not per-block) mixing keeps a block homogeneous in view, which
  the edge mask needs, and keeps char-level view ratios faithful to
  the weights.  Known imperfection (documented): the corruption views
  drop leading whitespace, so the first token after a piece boundary
  loses its leading-space marker in corrupted views (~1 token in
  ~piece_chars/sqrt; under 0.2% of tokens); boundaries themselves map
  to the previous piece's last kept character, so no target is lost.

- **Target mapping.**  For each piece the view is applied
  (``make_view(text, kind, lang)``, default ``microsplit.views.make_view``;
  the alignment arrays come with the view) and the canonical clean-view
  per-character targets (space fallback included, uint8 = round(p*255))
  are dequantized to float, mapped onto the view and re-quantized.
  Mapping is the ONE fixed path (review items 7-9): kind-agnostic
  ``microsplit.views.map_clean_probs_view`` (distill0's boundary rule -
  boundary after clean char i -> last kept non-space view char at or
  before i; merged positions take the max - correct also for repeated
  ``kept_clean_idx`` entries, i.e. one clean character expanded into
  several view characters, where the merged maximum must land only on
  the LAST view character of the expansion).  ``spread_full`` (the
  space fallback) is applied afterwards - it is idempotent, so this is
  correct whether or not the view already spreads.  Mapping happens in
  float and is quantized once at the end, the distill0 convention.
  There is no distill0 fallback any more: ``microsplit.views`` is
  required (it raises on import if missing); ``_fallback_make_view``
  survives only as the test oracle that checks views.py against
  distill0.

- **Token targets.**  The view text is tokenized with the XLM-R
  tokenizer exactly as distill0 does (``probes.tokenize_text``:
  add_special_tokens=False, return_offsets_mapping=True, zero-length
  spans dropped).  A token's target = the mapped uint8 target at the
  LAST character of its span (distill0's convention, the position
  where wtpsplit reads/writes boundary logits).  A token ending on a
  space inherits the boundary probability of the last non-space
  position (the canonical space fallback).

- **Gold UD.**  Sentences from CoNLL-U train files (metadata
  ``# text = ...`` lines; sentences joined with ' ' exactly as SaT's
  evaluation joins them; '' for zh/ja/km/my) become hard targets: 255
  at the last non-whitespace character of each sentence, 0 elsewhere.
  Before joining, every sentence is checked against the decontamination
  index (``microsplit.corpus.DecontamIndex``) with the index's own
  ``measure`` rules - exact normalized sentence hash (through the
  index's candidate/eligibility rules) plus 13-gram overlap for
  sentences long enough - and contaminated sentences are dropped; the
  joining itself is unchanged for the survivors.  Counts (read /
  dropped exact / dropped n-gram / kept) and the index provenance
  (built_at, sha256 of index.json) go into the block manifest.
  Default on; ``--gold-no-decontam`` (build_blocks.py) disables it for
  ablations and is logged.
  The view process then treats them like any other target (hard
  labels survive the max-of-merged rule: max(255, x) = 255).  Gold
  blocks are tagged source=1.  ``gold_weight`` is the target
  gold:web character ratio of the language: the gold text is repeated
  whole `floor(r)` times plus a seeded-Bernoulli fractional pass,
  where r = gold_weight * web_chars_used / gold_chars.

- **Blocks.**  Per language and source, pieces of the SAME view are
  concatenated at the token level and cut into blocks of
  ``block_tokens`` consecutive tokens (a trailing partial stream is
  dropped), exactly like distill0's ``blocks_from_tokens``.  Every
  block is homogeneous in (lang, source, view).

- **Views (batched).**  Each (language, view kind) is built through
  ONE ``microsplit.views.make_views`` call over all its pieces (web
  and every gold repetition), not one Moses Perl process pair per
  piece; ``make_view(t) == make_views([t])[0]`` is tested in
  test_views.py, and tests here assert the blocks are identical to the
  per-piece path.

- **Storage.**  One .npz per language (written atomically,
  uncompressed for fast loading): ids int32 [N, B], targets uint8
  [N, B], view uint8 [N], source uint8 [N] (0 web, 1 gold), plus
  manifest.json with counts per view and source, chars, tokens,
  seeds, input file sha256s, the gold decontamination record and the
  exact command (written by scripts/student/build_blocks.py).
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
# views: the one fixed path, microsplit.views (review items 7-9)
# ---------------------------------------------------------------------------
def _fallback_make_view(text: str, kind: str, lang: str):
    """distill0 oracle for the TESTS (review item 9): 'clean' = identity
    over the non-space characters, 'nopunct_lower' =
    ``distill0.corrupt_text``.

    NOT a runtime fallback - the build path always uses
    ``microsplit.views`` (see :func:`_load_view_fn`); tests compare
    views.py's output against this to prove the two agree.
    """
    if kind == "clean":
        keep = np.flatnonzero(np.fromiter(
            (not c.isspace() for c in text), dtype=bool, count=len(text)))
        return d0.CorruptView(text, keep, keep, 0)
    if kind == "nopunct_lower":
        return d0.corrupt_text(text, turkish=lang in d0.TURKISH)
    raise ValueError(
        f"view kind {kind!r} requires microsplit.views, which is not "
        f"importable; only 'clean' and 'nopunct_lower' are available")


def _load_view_fn():
    """(make_view, map_clean_probs_view, supported kinds): the ONE fixed
    view path, ``microsplit.views`` (review items 7-9).

    No signature guessing, no distill0 fallback: the ImportError
    propagates if ``microsplit.views`` is missing, so every caller
    (build_language, student_train.load_dev_pack, build_blocks.py)
    refuses to run instead of silently changing the corruption.
    """
    return (views_module.make_view, views_module.map_clean_probs_view,
            list(views_module.VIEW_KINDS))


def available_view_kinds() -> list[str]:
    """View kinds usable right now: all of microsplit.views.VIEW_KINDS."""
    return list(_load_view_fn()[2])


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
    and the NEXT piece starts WITH that whitespace.  Consequences
    (both verified in tests): concatenating pieces reproduces the
    text; the XLM-R fast tokenizer produces the same token sequence
    for the pieces as for the whole text, and the same token spans;
    whitespace never starts a piece except the first (the text start).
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


def piece_targets(text: str, start: int, end: int,
                  clean_targets_full: np.ndarray,
                  make_view, kind: str, lang: str
                  ) -> tuple[str, np.ndarray]:
    """View one piece [start, end) of `text` and map the canonical
    clean-view targets onto the view.

    clean_targets_full: canonical clean-view uint8 targets (space
    fallback included) over the WHOLE text; the piece's slice is used.
    Dequantize -> map in float (max over merged positions) ->
    spread_full -> quantize: the distill0 rule, float throughout and
    quantized once at the end.  The mapping is the one fixed path:
    ``views.map_clean_probs_view`` (correct also for expansions, see
    its docstring) for every kind.

    Returns (view_text, uint8 targets over the view text).
    """
    piece = text[start:end]
    return map_piece_targets(text, start, end, clean_targets_full,
                             make_view(piece, kind, lang))


def map_piece_targets(text: str, start: int, end: int,
                      clean_targets_full: np.ndarray, view
                      ) -> tuple[str, np.ndarray]:
    """Map the canonical clean-view targets of piece [start, end) onto
    an ALREADY BUILT view of that piece (the batching path: the view
    comes from one ``make_views`` call over many pieces; the mapping is
    identical to :func:`piece_targets`, which delegates here)."""
    probs = d0.dequantize_u8(
        np.asarray(clean_targets_full[start:end], dtype=np.uint8))
    mapped = views_module.map_clean_probs_view(probs, view, end - start)
    # spread_full is idempotent: safe whether `mapped` is already
    # spread or holds values only at kept positions (the
    # map_clean_probs_view convention).
    full = d0.spread_full(np.asarray(mapped, dtype=np.float64), view.text)
    return view.text, d0.quantize_u8(full)


def _batch_view_fn(make_view):
    """Batched view builder for build_language: ONE ``make_views`` call
    per (view kind) over all pieces of that kind.

    Default (``make_view=None``): ``microsplit.views.make_views`` -
    the Moses kinds then start ONE Perl tokenizer/detokenizer pair per
    (language, kind) instead of one per piece (the build-time win,
    task D).  With an injected single-text ``make_view`` (tests, the
    distill0 oracle) the "batch" is the per-piece loop; the two paths
    are asserted identical in tests (``make_view(t) ==
    make_views([t])[0]`` is itself tested in test_views.py).
    """
    if make_view is None:
        return views_module.make_views

    def _make_views(texts, kind, lang):
        return [make_view(t, kind, lang) for t in texts]

    return _make_views


# ---------------------------------------------------------------------------
# token blocks per (lang, source, view) stream
# ---------------------------------------------------------------------------
class TokenStream:
    """Accumulates token ids/targets for one (lang, source, view) stream
    and cuts them into fixed blocks (a trailing partial block is
    dropped, like distill0's blocks_from_tokens)."""

    def __init__(self, block_tokens: int):
        self.block_tokens = block_tokens
        self.ids: list[np.ndarray] = []
        self.targets: list[np.ndarray] = []
        self.n_tokens = 0
        self.chars = 0
        self.n_pieces = 0
        self.n_tail_dropped = 0

    def add(self, text: str, targets_u8: np.ndarray) -> None:
        if not text:
            return
        tgt = np.asarray(targets_u8, dtype=np.uint8)
        if len(tgt) != len(text):
            raise ValueError("targets length must equal text length")
        ids, starts, ends = d0.tokenize(text)
        ends = np.asarray(ends, dtype=np.int64)
        if len(ids) == 0:
            return
        if ((ends - 1) < 0).any() or ((ends - 1) >= len(text)).any():
            raise ValueError("token span ends outside the text")
        self.ids.append(np.asarray(ids, dtype=np.int32))
        self.targets.append(tgt[ends - 1])
        self.n_tokens += len(ids)
        self.chars += len(text)
        self.n_pieces += 1

    def blocks(self) -> tuple[np.ndarray, np.ndarray]:
        """(ids [N, B] int32, targets [N, B] uint8); drops the tail."""
        B = self.block_tokens
        n_blocks = self.n_tokens // B
        self.n_tail_dropped = self.n_tokens - n_blocks * B
        if n_blocks == 0:
            return (np.zeros((0, B), dtype=np.int32),
                    np.zeros((0, B), dtype=np.uint8))
        ids = np.concatenate(self.ids)[: n_blocks * B].reshape(n_blocks, B)
        tgt = np.concatenate(self.targets)[: n_blocks * B].reshape(n_blocks,
                                                                  B)
        return ids, tgt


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


def find_gold_files(gold_dir: Path, langs: list[str]) -> dict[str, list[Path]]:
    """{lang: [conllu train files]} under a UD v2.13-style directory.

    Two accepted layouts:
      (a) a UD_ extract: <gold_dir>/<treebank-dir>/**/*-ud-train.conllu
          where the directory name is 'UD_<Language>-<TB>' (e.g.
          UD_English-EWT -> en) or plain '<Language>-<TB>';
      (b) per-language-code directories: <gold_dir>/<lang>/**/...
    Files whose path contains 'not-to-release' are excluded
    (scripts/build_ud.py convention).
    """
    gold_dir = Path(gold_dir)
    if not gold_dir.is_dir():
        raise FileNotFoundError(f"gold dir {gold_dir} not found")
    name_to_lang = {name.lower(): lang
                    for lang, name in d0.LANG_NAMES.items()}
    out: dict[str, list[Path]] = {lang: [] for lang in langs}
    for repo in sorted(gold_dir.iterdir()):
        if not repo.is_dir():
            continue
        files = sorted(
            p for p in repo.glob("**/*-ud-train.conllu")
            if "not-to-release" not in str(p))
        if not files:
            continue
        tb = repo.name[3:] if repo.name.startswith("UD_") else repo.name
        lang = name_to_lang.get(tb.split("-")[0].lower())
        if lang is None:
            lang = repo.name if repo.name in out else None
        if lang in out and out[lang] == []:
            out[lang].extend(files)
        elif lang in out:
            out[lang].extend(files)
    return out


# ---------------------------------------------------------------------------
# gold decontamination (task A)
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
            f"backend (envs/corpus and envs/sateval have xxhash) or "
            f"pass --gold-no-decontam (ablation only).")
    return idx


def decontam_provenance(index, pins: bool = False) -> dict:
    """Manifest record for the index used: directory, ``built_at``
    timestamp from index.json, the sha256 of index.json itself, and the
    measure-time rules (D20: they changed without an index rebuild, so the
    index hash alone does not identify what was filtered).
    ``pins=True`` (D45) adds ``pins_sha256``, the sha256 of the index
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
    """Drop contaminated gold UD sentences (task A).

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
    """Drop contaminated gold UD sentences under EVERY index (D45).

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


# ---------------------------------------------------------------------------
# language assembly
# ---------------------------------------------------------------------------
def build_language(lang: str, corpus_root: Path, targets_root: Path,
                   views: dict[str, float], piece_chars: int,
                   block_tokens: int, chars_cap: int | None,
                   gold_files, gold_weight: float, seed: int,
                   make_view=None, decontam_index=None):
    """Build all blocks for one language.

    Returns (arrays dict {ids, targets, view, source}, manifest dict).

    Web text uses the canonical clean-view targets; gold UD (hard
    labels) enters with ``gold_weight`` = target gold:web char ratio.
    The view path is fixed (review items 7-9): ``microsplit.views``
    (make_views + map_clean_probs_view) for every kind; pass
    ``make_view`` explicitly only to inject a different implementation
    (tests do, with the distill0 oracle; the injected function then
    runs per piece - the batching is a ``views.make_views`` property).

    Task A: with ``decontam_index`` (a loaded
    ``microsplit.corpus.DecontamIndex``; see :func:`load_decontam_index`),
    every gold sentence is measured against the frozen evaluation index
    and contaminated sentences are dropped BEFORE joining; the manifest
    records the counts and the index provenance.

    Task D: each (language, view kind) is built through ONE
    ``make_views`` call over all its pieces (web + every gold
    repetition); the RNG sequence (view draws, repetition keep) is
    unchanged, so the output is identical to the per-piece path.
    """
    kinds = view_kinds_order(views)
    make_views_fn = _batch_view_fn(make_view)

    rng = np.random.default_rng(seed)
    view_ids = {k: i for i, k in enumerate(kinds)}

    corpus = Path(corpus_root) / lang
    tdir = Path(targets_root) / lang
    train_path = corpus / "train.txt"
    clean_path = tdir / "clean_train_targets.u8"
    train = train_path.read_text(encoding="utf-8")
    n_file = len(train)
    text = train
    if chars_cap is not None and chars_cap > 0 and n_file > chars_cap:
        text = train[:chars_cap]      # data-size ablation: a PREFIX
    clean_u8 = np.fromfile(clean_path, dtype=np.uint8)
    if len(clean_u8) < len(text):
        raise ValueError(
            f"{lang}: clean targets len {len(clean_u8)} < text {len(text)}")
    clean_u8 = clean_u8[: len(text)]

    streams = {k: TokenStream(block_tokens) for k in kinds}
    gold_streams = {k: TokenStream(block_tokens) for k in kinds}

    # ---- collect per-(kind) view jobs: (stream, text, start, end,
    # targets).  All RNG draws happen here in the same order as the
    # per-piece code did, so the build is reproducible and byte-ident.
    jobs: dict[str, list] = {k: [] for k in kinds}

    # ---- web pieces
    pieces = cut_pieces(text, piece_chars)
    vids = draw_views_for_pieces(len(pieces), views, kinds, rng)
    for (s, e), vid in zip(pieces, vids):
        kind = kinds[vid]
        jobs[kind].append((streams[kind], text, s, e, clean_u8))

    # ---- gold pieces (hard labels), repeated to the gold:web ratio
    gold_info = {"files": [str(f) for f in (gold_files or [])],
                 "weight": gold_weight, "sentences": 0, "chars": 0,
                 "repetitions": 0.0}
    gold_info["decontam"] = {"enabled": decontam_index is not None}
    if gold_files:
        sents: list[str] = []
        for fp in gold_files:
            sents.extend(read_conllu_sentences(fp))
        gold_info["sentences"] = len(sents)
        if decontam_index is not None:
            sents, dstats = decontam_gold_sentences(sents, lang,
                                                   decontam_index)
            gold_info["decontam"].update(dstats)
            gold_info["decontam"].update(
                decontam_provenance(decontam_index))
        else:
            gold_info["decontam"].update({
                "sentences_read": len(sents), "dropped_exact": 0,
                "dropped_ngram": 0, "kept": len(sents)})
        gtext, gtargets = gold_text_and_targets(sents, lang)
        gold_info["chars"] = len(gtext)
        if gtext:
            ratio = gold_weight * len(text) / len(gtext)
            gold_info["repetitions"] = ratio
            reps = int(ratio)
            frac = ratio - reps
            gpieces = cut_pieces(gtext, piece_chars)
            for _ in range(reps):
                gvids = draw_views_for_pieces(len(gpieces), views, kinds,
                                               rng)
                for (s, e), vid in zip(gpieces, gvids):
                    kind = kinds[vid]
                    jobs[kind].append((gold_streams[kind], gtext,
                                       s, e, gtargets))
            if frac > 0:
                gvids = draw_views_for_pieces(len(gpieces), views, kinds,
                                              rng)
                keep = rng.random(len(gpieces)) < frac
                for (s, e), vid, kp in zip(gpieces, gvids, keep):
                    if not kp:
                        continue
                    kind = kinds[vid]
                    jobs[kind].append((gold_streams[kind], gtext,
                                       s, e, gtargets))

    # ---- build every (language, view kind) through ONE make_views
    # call over all its pieces (task D), then map + add in piece order
    # (a stream's add order - and therefore its blocks - is identical
    # to the per-piece path).
    for kind in kinds:
        kind_jobs = jobs[kind]
        if not kind_jobs:
            continue
        kind_views = make_views_fn(
            [t[s:e] for (_st, t, s, e, _tg) in kind_jobs], kind, lang)
        for (stream, t, s, e, tg), view in zip(kind_jobs, kind_views):
            vtext, vtarg = map_piece_targets(t, s, e, tg, view)
            stream.add(vtext, vtarg)

    # ---- assemble blocks
    out_ids: list[np.ndarray] = []
    out_targets: list[np.ndarray] = []
    out_view: list[int] = []
    out_source: list[int] = []
    counts = {k: {"blocks": 0, "tokens": 0, "chars": 0, "pieces": 0,
                  "tail_dropped": 0} for k in kinds}

    def _emit(stream: TokenStream, kind: str, source: int):
        ids, tgt = stream.blocks()
        nb = ids.shape[0]
        if nb == 0:
            return
        out_ids.append(ids)
        out_targets.append(tgt)
        out_view.extend([view_ids[kind]] * nb)
        out_source.extend([source] * nb)
        c = counts[kind]
        c["blocks"] += nb
        c["tokens"] += nb * block_tokens
        c["chars"] += stream.chars
        c["pieces"] += stream.n_pieces
        c["tail_dropped"] += stream.n_tail_dropped

    for kind in kinds:
        _emit(streams[kind], kind, SOURCE_WEB)
    for kind in kinds:
        _emit(gold_streams[kind], kind, SOURCE_GOLD)

    ids_m = (np.concatenate(out_ids) if out_ids else
             np.zeros((0, block_tokens), dtype=np.int32))
    tgt_m = (np.concatenate(out_targets) if out_targets else
             np.zeros((0, block_tokens), dtype=np.uint8))
    view_m = np.asarray(out_view, dtype=np.uint8)
    source_m = np.asarray(out_source, dtype=np.uint8)

    web_chars = sum(counts[k]["chars"] for k in kinds)
    manifest = {
        "lang": lang,
        "block_tokens": block_tokens,
        "piece_chars": piece_chars,
        "views": {k: float(views[k]) for k in kinds},
        "view_kinds": kinds,
        "view_ids": {k: view_ids[k] for k in kinds},
        "seed": seed,
        "chars_cap": chars_cap,
        "n_train_chars_file": n_file,
        "n_train_chars_used": len(text),
        "n_pieces": len(pieces),
        "web_chars_in_blocks": web_chars,
        "counts": counts,
        "gold": gold_info,
        "totals": {
            "blocks": int(ids_m.shape[0]),
            "tokens": int(ids_m.size),
            "view_block_counts": {k: int((view_m == view_ids[k]).sum())
                                  for k in kinds},
            "source_block_counts": {
                "web": int((source_m == SOURCE_WEB).sum()),
                "gold": int((source_m == SOURCE_GOLD).sum()),
            },
        },
    }
    arrays = {"ids": ids_m, "targets": tgt_m, "view": view_m,
              "source": source_m}
    return arrays, manifest


def savez_atomic(path: Path, **arrays) -> None:
    """np.savez (uncompressed) to the final name, atomically.

    numpy's savez appends '.npz' to filenames that lack it, so the tmp
    file must already end in '.npz' before the rename (a plain '.tmp'
    suffix breaks it - the rename then raises FileNotFoundError).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    tmp.replace(path)

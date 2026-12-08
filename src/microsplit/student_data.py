"""Student training data: teacher clean-view targets -> view-mixed token blocks.

Turns the distill0-format per-character teacher targets
(data/distill_pilot/corpus/<lang>/train.txt + targets/<lang>/clean_train_targets.u8)
into fixed-size token blocks for the S1 student (LocalSubwordTransformer),
with a per-block view label and a source label (web vs gold UD).

Design (task spec, PHASE1_CPU_PLAN.md section 3):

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
  (``make_view(text, kind, lang) -> CorruptView``, default
  ``microsplit.views.make_view`` when importable; fallback: 'clean' =
  identity, 'nopunct_lower' = ``distill0.corrupt_text``).  The
  canonical clean-view per-character targets (space fallback included,
  uint8 = round(p*255)) are dequantized to float, mapped onto the view
  and re-quantized.  Mapping: ``distill0.map_clean_probs`` (boundary
  after clean char i -> last kept non-space char at or before i;
  merged positions take the max) when only the CorruptView alignment
  arrays are available; ``microsplit.views.map_clean_probs_view`` when
  the sibling module provides it.  ``spread_full`` (the space fallback)
  is applied in BOTH cases - it is idempotent, so this is correct
  whether or not the module-level variant already spreads.  This is
  exactly the distill0 convention ("mapped in float, quantized
  afterwards").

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

- **Storage.**  One .npz per language (written atomically,
  uncompressed for fast loading): ids int32 [N, B], targets uint8
  [N, B], view uint8 [N], source uint8 [N] (0 web, 1 gold), plus
  manifest.json with counts per view and source, chars, tokens,
  seeds, input file sha256s and the exact command (written by
  scripts/student/build_blocks.py).
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np

from . import distill0 as d0

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
VIEW_KINDS = ("clean", "nopunct_lower", "moses_lower", "lower",
              "moses_nopunct")
NO_SPACE_JOIN_LANGS = {"zh", "ja", "km", "my"}
SOURCE_WEB = 0
SOURCE_GOLD = 1


# ---------------------------------------------------------------------------
# views: microsplit.views.make_view when importable, distill0 fallback
# ---------------------------------------------------------------------------
def _fallback_make_view(text: str, kind: str, lang: str):
    if kind == "clean":
        n = len(text)
        return d0.CorruptView(text, np.arange(n), np.arange(n), 0)
    if kind == "nopunct_lower":
        return d0.corrupt_text(text, turkish=lang in d0.TURKISH)
    raise ValueError(
        f"view kind {kind!r} requires microsplit.views, which is not "
        f"importable; only 'clean' and 'nopunct_lower' are available")


def _fallback_map_view(clean_probs, view, n_clean, kind, lang):
    if kind == "clean":
        return d0.spread_full(clean_probs, view.text)
    return d0.spread_full(
        d0.map_clean_probs(clean_probs, view, n_clean), view.text)


def _probe_kinds(make_view) -> list[str]:
    supported = []
    for kind in VIEW_KINDS:
        try:
            make_view("Abc. Def!", kind, "en")
            supported.append(kind)
        except Exception:
            continue
    return supported


def _load_view_fn():
    """(make_view, map_clean_probs_view | None, supported kinds).

    Primary: microsplit.views.make_view (sibling module) for kinds
    'clean', 'nopunct_lower', 'moses_lower', 'lower', 'moses_nopunct'.
    Fallback (module missing or 'clean'/'nopunct_lower' unsupported):
    'clean' = identity and 'nopunct_lower' = distill0.corrupt_text.
    """
    try:
        from . import views

        if not callable(getattr(views, "make_view", None)):
            raise ImportError("views.make_view missing")
        supported = _probe_kinds(views.make_view)
        if "clean" not in supported or "nopunct_lower" not in supported:
            raise ImportError(f"views.make_view incomplete: {supported}")
        mapper = getattr(views, "map_clean_probs_view", None)
        return views.make_view, mapper, supported
    except ImportError:
        return _fallback_make_view, None, ["clean", "nopunct_lower"]


def available_view_kinds() -> list[str]:
    """View kinds usable right now (views.py present or not)."""
    return list(_load_view_fn()[2])


def _call_module_mapper(mapper, clean_probs, view, n_clean, kind, lang):
    """Adapt the sibling's map_clean_probs_view to our calling convention.

    Its signature is not fixed yet, so bind by what it accepts:
    (clean_probs, view, n_clean) or (clean_probs, view, n_clean, kind,
    lang).  Returns the raw mapped array; the caller always applies
    spread_full afterwards (idempotent), so both possible return
    conventions (kept positions only, or already spread) are handled.
    """
    try:
        params = inspect.signature(mapper).parameters
        kwargs = {}
        names = list(params)
        for cand, val in (("clean_probs", clean_probs), ("probs", None),
                          ("view", view), ("n_clean", n_clean),
                          ("kind", kind), ("lang", lang)):
            if cand in params and val is not None:
                kwargs[cand] = val
        if "probs" in params and "clean_probs" not in params:
            kwargs["probs"] = clean_probs
        if kwargs:
            missing = [p for p in params if p not in kwargs and
                       params[p].default is inspect.Parameter.empty and
                       params[p].kind in (inspect.Parameter.POSITIONAL_ONLY,
                                          inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            if not missing:
                return mapper(**kwargs)
    except (TypeError, ValueError):
        pass
    # last resort: plain positional
    return mapper(clean_probs, view, n_clean)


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
                  make_view, map_probs_view, kind: str, lang: str
                  ) -> tuple[str, np.ndarray]:
    """View one piece [start, end) of `text` and map the canonical
    clean-view targets onto the view.

    clean_targets_full: canonical clean-view uint8 targets (space
    fallback included) over the WHOLE text; the piece's slice is used.
    Dequantize -> map in float (max over merged positions) ->
    spread_full -> quantize: the distill0 rule, float throughout and
    quantized once at the end.

    Returns (view_text, uint8 targets over the view text).
    """
    piece = text[start:end]
    view = make_view(piece, kind, lang)
    probs = d0.dequantize_u8(
        np.asarray(clean_targets_full[start:end], dtype=np.uint8))
    if map_probs_view is not None:
        mapped = _call_module_mapper(map_probs_view, probs, view,
                                     len(piece), kind, lang)
    elif kind == "clean":
        mapped = probs
    else:
        mapped = d0.map_clean_probs(probs, view, len(piece))
    # spread_full is idempotent: safe whether `mapped` is already
    # spread (module variant) or holds values only at kept positions
    # (distill0.map_clean_probs convention).
    full = d0.spread_full(np.asarray(mapped, dtype=np.float64), view.text)
    return view.text, d0.quantize_u8(full)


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
# language assembly
# ---------------------------------------------------------------------------
def build_language(lang: str, corpus_root: Path, targets_root: Path,
                   views: dict[str, float], piece_chars: int,
                   block_tokens: int, chars_cap: int | None,
                   gold_files, gold_weight: float, seed: int,
                   make_view=None, map_probs_view=None):
    """Build all blocks for one language.

    Returns (arrays dict {ids, targets, view, source}, manifest dict).

    Web text uses the canonical clean-view targets; gold UD (hard
    labels) enters with ``gold_weight`` = target gold:web char ratio.
    View kinds not supported by the loaded view function raise
    ValueError; pass make_view/map_probs_view explicitly to use a
    custom view implementation (tests do this).
    """
    kinds = view_kinds_order(views)
    if make_view is None:
        make_view, map_probs_view, supported = _load_view_fn()
        missing = [k for k in kinds if k not in supported]
        if missing:
            raise ValueError(
                f"view kinds {missing} not available (have {supported}); "
                f"microsplit.views is required for the Moses/lower views")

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

    # ---- web pieces
    pieces = cut_pieces(text, piece_chars)
    vids = draw_views_for_pieces(len(pieces), views, kinds, rng)
    for (s, e), vid in zip(pieces, vids):
        kind = kinds[vid]
        vtext, vtarg = piece_targets(text, s, e, clean_u8, make_view,
                                      map_probs_view, kind, lang)
        streams[kind].add(vtext, vtarg)

    # ---- gold pieces (hard labels), repeated to the gold:web ratio
    gold_streams = {k: TokenStream(block_tokens) for k in kinds}
    gold_info = {"files": [str(f) for f in (gold_files or [])],
                 "weight": gold_weight, "sentences": 0, "chars": 0,
                 "repetitions": 0.0}
    if gold_files:
        sents: list[str] = []
        for fp in gold_files:
            sents.extend(read_conllu_sentences(fp))
        gold_info["sentences"] = len(sents)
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
                    vt, vtarg = piece_targets(gtext, s, e, gtargets,
                                              make_view, map_probs_view,
                                              kind, lang)
                    gold_streams[kind].add(vt, vtarg)
            if frac > 0:
                gvids = draw_views_for_pieces(len(gpieces), views, kinds,
                                              rng)
                keep = rng.random(len(gpieces)) < frac
                for (s, e), vid, kp in zip(gpieces, gvids, keep):
                    if not kp:
                        continue
                    kind = kinds[vid]
                    vt, vtarg = piece_targets(gtext, s, e, gtargets,
                                              make_view, map_probs_view,
                                              kind, lang)
                    gold_streams[kind].add(vt, vtarg)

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

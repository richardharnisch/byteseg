"""Student training: S1 LocalSubwordTransformer from view-mixed blocks.

Trains the S1 student (``students.LocalSubwordTransformer``) on the block
npz files produced by ``microsplit.student_data`` (via
``scripts/student/build_blocks.py``): BCE with soft targets (target/255)
over the unmasked positions of every block, AdamW, linear warm-up then
cosine decay (documented below), resumable checkpoints, seed-controlled
block order, and a dev evaluation that runs the student through the
SAME one-pass chunk plan as inference.

Design decisions (documented; task spec + PHASE1_CPU_PLAN.md):

- **Edge mask (default on).**  A training block of B tokens is a slice
  of a token stream; its first ``W//2`` and last ``W-1-W//2`` positions
  lack the full local context that every KEPT token of an inference
  chunk has (students.local_chunk_plan guarantees full windows inside
  the chunk).  The loss therefore excludes those positions of every
  block, so every scored token is scored with exactly the context it
  would have at inference.  Scored positions per block: B - W + 1.

- **Position handling.**  A block of B tokens is fed at a per-row
  uniform random offset in [0, max(0, C - B)] on the position axis
  (``LocalSubwordTransformer.forward_pos``; the S1 configs' chunks are
  1024/2048 > 512 = B).  Sliding-window attention is translation-
  equivariant, so the relative window structure is unchanged; the
  augmentation makes training see every absolute position id the
  one-pass inference plan uses (kept tokens sit at chunk-local
  positions [W//2, C - R)).  Disable with --no-pos-offsets (B == C
  degenerates to offset 0 automatically).

- **Block order (memory-bounded, reproducible).**  All blocks of all
  languages form one logical concatenation (per-language npz paths +
  counts).  The order is an affine pseudo-shuffle: block i goes to
  position (a*i + b) mod N with a coprime to N, a and b drawn from a
  seeded RNG.  It is computed per step from the shuffled-position range
  [step*batch, (step+1)*batch) via the modular inverse - the full
  permutation array is never materialized, and resume needs no replay.
  Only ``--batch`` blocks are read per step from the UNCOMPRESSED npz
  (each member read is a direct zip-range read).

- **Optimizer / schedule.**  AdamW (lr --lr, weight_decay
  --weight-decay, betas (0.9, 0.95)), gradients clipped at --clip
  (clip_grad_norm_, 0 = off).  Schedule: linear warm-up over --warmup
  steps then COSINE decay to 0 over the remaining steps (0.5*(1+cos(
  pi*t)) - the standard transformer choice); --schedule linear
  switches to linear decay (distill0's schedule).

- **Freeze-embed-steps.**  --freeze-embed-steps K keeps the embedding
  table frozen (grad zeroed) for the first K steps, then trainable.  A
  PCA-initialized table benefits from a short freeze while the rest of
  the model adapts; 0 = never frozen (default).

- **Determinism.**  Given the seed: torch/numpy RNG states are set at
  start and saved/restored on resume; the block order is a pure
  function of (seed, n_blocks); the only per-step torch RNG use is the
  position-offset draw (restored exactly).  Resume equivalence (2+2 ==
  4 steps, identical parameters) is tested.

- **Dev evaluation (checkpoint selection + threshold).**  TWO dev
  sources (PHASE1_CPU_PLAN.md section 3 "Selection"):

  1. the held-out web dev text of each --dev-langs language
     (corpus/<lang>/dev.txt, gold = teacher clean-view boundaries
     thresholded at 0.25 in targets/<lang>/dev_gold.json, exactly what
     distill0's dev_f1 uses), in the views clean, nopunct_lower and
     moses_lower (whichever are available);
  2. the UD v2.13 DEV split of the benchmark's treebank for each
     language (``load_ud_dev_pack``: sentences preprocessed and joined
     exactly as SaT's evaluation joins them, gold = sentence ends,
     views = clean and every trained view through
     ``microsplit.views.make_views`` with the same alignment the
     training targets use; the pack refuses to load if any
     evaluation-worthy (index-eligible) sentence of it occurs in the
     benchmark test sets of the language - the only place benchmark
     test files are ever read; both the raw and the eligible overlap
     counts are reported).

  In every view the student runs through the SAME one-pass chunk plan
  as inference (``students.local_chunk_plan``) in torch; F1 is computed
  on a threshold grid 0.05..0.95 step 0.05 (metrics2 nonpara counts
  over 10k-char units, distill0.counts_for_offsets).  Each source gets
  its own macro criterion at threshold t (mean over the source's
  languages of (clean F1 + mean noisy F1)/2, the original rule,
  unchanged); the SELECTION criterion is the documented combination of
  the two (default: their MEAN, i.e. equal weights; configurable:
  "web", "ud" or "web:W,ud:U" weights from train_student.py).  The
  criterion reported/logged is the combined value at the SINGLE
  threshold that maximizes it, and that threshold is exported with the
  model.  Logs: train_log.jsonl (step, loss, lr, tokens, tokens/s by
  perf_counter, elapsed) and dev_log.jsonl.

- **Memory.**  The training data is never loaded whole: blocks are
  read per step from uncompressed npz.  Dev texts are capped by
  --dev-chars (default 120_000 = distill0's DEV_EVAL_CHARS).  Peak RSS
  is dominated by the model (250k x d embedding) + AdamW states + one
  batch of blocks.

- **Device (fp32; CPU default).**  ``train(..., device=...)`` keeps the
  model, batches, loss and the dev evaluation's forward passes on one
  torch device ("cpu" or "cuda"; fp32 everywhere, never fp16 - the
  desktop GPU has no tensor cores).  Block reads run in ONE background
  reader thread that stays ``prefetch`` batches ahead of the optimizer
  step (the GPU must not wait for npz reads); reads are pure functions
  of (seed, step), so training results are bitwise unchanged.  The
  per-step time spent waiting for the reader is logged
  (``data_wait_s``) and summarized (``data_wait_s_total`` in
  train_summary.json) - the direct starvation metric behind the GPU
  utilisation measured outside (nvidia-smi).  Position-offset draws
  stay on the CPU RNG on every device, so the RNG stream is identical
  on CPU and CUDA; on CUDA the checkpoint additionally stores the CUDA
  RNG state.  ``TrainState.restore`` loads with ``map_location="cpu"``
  and ``Optimizer.load_state_dict`` casts optimizer state to the
  parameter device, so checkpoints resume on either device (the
  arithmetic itself differs between devices, as expected - fp32
  matmul order - but the block order, RNG streams and schedule are
  device-independent).
"""
from __future__ import annotations

import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np

from . import distill0 as d0
from . import student_data as sdata
from . import views as views_module

# ---------------------------------------------------------------------------
# threshold grid
# ---------------------------------------------------------------------------
THRESHOLD_GRID = [round(0.05 * k, 2) for k in range(1, 20)]  # 0.05..0.95
DEV_VIEWS = ("clean", "nopunct_lower", "moses_lower")


# ---------------------------------------------------------------------------
# block order: reproducible affine pseudo-shuffle, lazily materialized
# ---------------------------------------------------------------------------
def _coprime_multiplier(m: int, rng: np.random.Generator) -> int:
    """A random a in [1, m) coprime to m (so a*i+b mod m is a bijection)."""
    if m <= 2:
        return 1
    while True:
        a = int(rng.integers(1, m))
        if math.gcd(a, m) == 1:
            return a


class BlockOrder:
    """Reproducible pseudo-shuffle of [0, n): block i sits at position
    (a*i + b) % n (a coprime to n, a/b seeded).

    The full permutation array is never materialized: ``blocks_for``'
    maps a shuffled-position range back to block indices via the
    modular inverse of a.  This keeps resume trivial (positions are
    step*batch + 0..batch) and memory O(batch).
    """

    def __init__(self, n: int, seed: int):
        self.n = int(n)
        rng = np.random.default_rng(np.uint64(seed ^ 0x5EEDB10C))
        if self.n <= 1:
            self.a, self.b, self.a_inv = 1, 0, 1
            return
        self.a = _coprime_multiplier(self.n, rng)
        self.b = int(rng.integers(0, self.n))
        self.a_inv = pow(self.a, -1, self.n)

    def position_of(self, block: int) -> int:
        return int((self.a * block + self.b) % self.n)

    def block_at(self, pos: int) -> int:
        return int((self.a_inv * (pos - self.b)) % self.n)

    def blocks_for(self, lo: int, hi: int) -> np.ndarray:
        """Block indices for shuffled positions [lo, hi), in position
        order (the training step order)."""
        pos = np.arange(lo, hi, dtype=np.int64)
        return (self.a_inv * (pos - self.b)) % self.n


class BlockStore:
    """Lazy per-step block reader over the per-language npz files.

    ``specs``: list of (lang, npz path).  Block k of the global
    concatenation lives in the npz whose range covers k.  npz files are
    opened once (uncompressed npz members read directly per access;
    ``np.load`` returns a lazy NpzFile, so only the requested rows are
    ever in memory).
    """

    def __init__(self, specs: list[tuple[str, Path]], block_tokens: int):
        self.specs = [(str(l), Path(p)) for l, p in specs]
        self.block_tokens = int(block_tokens)
        self._z: dict[int, "np.lib.npyio.NpzFile"] = {}
        self.ranges: list[tuple[int, int, int]] = []   # (spec_i, start, n)
        start = 0
        for i, (lang, path) in enumerate(self.specs):
            with np.load(path) as z:
                n = int(z["ids"].shape[0])
                bt = int(z["ids"].shape[1])
            if bt != self.block_tokens:
                raise ValueError(
                    f"{path}: block_tokens {bt} != {self.block_tokens}")
            self.ranges.append((i, start, n))
            start += n
        self.n_blocks = start

    def _file(self, i: int):
        if i not in self._z:
            self._z[i] = np.load(self.specs[i][1])
        return self._z[i]

    def get(self, blocks: np.ndarray):
        """(ids int64 [k, B], targets uint8 [k, B], view uint8 [k],
        source uint8 [k]) for the given GLOBAL block indices (any
        order; the caller's order is preserved)."""
        blocks = np.asarray(blocks, dtype=np.int64)
        out_ids, out_tgt, out_v, out_s = [], [], [], []
        by_file: dict[int, list[int]] = {}
        order_by_file: dict[int, list[int]] = {}
        for j, b in enumerate(blocks.tolist()):
            for i, start, n in self.ranges:
                if start <= b < start + n:
                    by_file.setdefault(i, []).append(b - start)
                    order_by_file.setdefault(i, []).append(j)
                    break
            else:
                raise IndexError(f"block {b} out of range")
        k = blocks.shape[0]
        ids = np.zeros((k, self.block_tokens), dtype=np.int64)
        tgt = np.zeros((k, self.block_tokens), dtype=np.uint8)
        view = np.zeros(k, dtype=np.uint8)
        source = np.zeros(k, dtype=np.uint8)
        for i, loc in by_file.items():
            z = self._file(i)
            loc_arr = np.asarray(loc, dtype=np.int64)
            sel_ids = z["ids"][loc_arr]
            sel_tgt = z["targets"][loc_arr]
            idx_out = np.asarray(order_by_file[i], dtype=np.int64)
            ids[idx_out] = sel_ids
            tgt[idx_out] = sel_tgt
            view[idx_out] = z["view"][loc_arr]
            source[idx_out] = z["source"][loc_arr]
        return ids, tgt, view, source


# ---------------------------------------------------------------------------
# edge mask
# ---------------------------------------------------------------------------
def edge_mask(block_tokens: int, window: int) -> np.ndarray:
    """bool [block_tokens]: True where the loss is scored.

    Excludes the first window//2 and last window-1-window//2 positions
    of every block, so every scored token has full local context as at
    inference (one-pass chunks keep [W//2, C-R), each with its full
    window inside the chunk).
    """
    L = window // 2
    R = window - 1 - window // 2
    m = np.ones(block_tokens, dtype=bool)
    m[:L] = False
    if R:
        m[block_tokens - R:] = False
    return m


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------
def make_lr_lambda(warmup: int, total: int, schedule: str = "cosine"):
    """LambdaLR factor: linear warm-up then cosine/linear decay to 0.

    warmup == 0 -> no warm-up.  total <= warmup -> the decay leg is
    empty (lr holds at 1.0 * base... see lam: t is clamped to [0, 1])."""
    if schedule not in ("cosine", "linear"):
        raise ValueError(f"unknown schedule {schedule!r}")

    def lam(step: int) -> float:
        if warmup > 0 and step < warmup:
            return step / warmup
        t = (step - warmup) / max(1, total - warmup)
        t = min(1.0, t)
        if schedule == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * t))
        return 1.0 - t

    return lam


# ---------------------------------------------------------------------------
# checkpoint state
# ---------------------------------------------------------------------------
class TrainState:
    """Model + optimizer + scheduler + RNG states, saved atomically.

    On CPU nothing changes.  On CUDA the checkpoint additionally stores
    the CUDA RNG state (``cuda_rng``); ``restore`` loads everything to
    CPU (map_location) and lets ``load_state_dict`` cast to the target
    device, so a checkpoint written on one device resumes on the other.
    """

    def __init__(self, model, optimizer, scheduler):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler

    @staticmethod
    def _cuda_index(model):
        import torch

        try:
            p = next(model.parameters())
        except StopIteration:
            return None
        if p.device.type == "cuda":
            return p.device.index or torch.cuda.current_device()
        return None

    def save(self, path: Path, step: int, extra: dict | None = None):
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "step": int(step),
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
        }
        cuda_i = self._cuda_index(self.model)
        if cuda_i is not None:
            doc["cuda_rng"] = torch.cuda.get_rng_state(cuda_i)
        if extra:
            doc.update(extra)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(doc, tmp)
        tmp.replace(path)

    def restore(self, path: Path) -> int:
        import torch

        st = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(st["model"])
        self.optimizer.load_state_dict(st["optimizer"])
        self.scheduler.load_state_dict(st["scheduler"])
        torch.set_rng_state(st["torch_rng"])
        np.random.set_state(st["numpy_rng"])
        cuda_i = self._cuda_index(self.model)
        if cuda_i is not None and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"], cuda_i)
        return int(st["step"])


def soft_bce_loss(logits, targets_u8, scored: np.ndarray | None):
    """BCE with soft targets (targets/255) over scored positions.

    logits: torch (B, T); targets_u8: numpy (B, T) uint8; scored: bool
    (T,) edge mask (None = all positions scored).  The target tensor is
    built on the logits' device (CPU or CUDA, fp32 either way).
    """
    import torch
    import torch.nn.functional as F

    tgt = torch.from_numpy(
        np.asarray(targets_u8, dtype=np.float32) / 255.0).to(logits.device)
    if scored is not None:
        keep = torch.from_numpy(np.asarray(scored, dtype=bool))
        logits = logits[:, keep]
        tgt = tgt[:, keep]
    return F.binary_cross_entropy_with_logits(logits, tgt)


# ---------------------------------------------------------------------------
# dev evaluation: one-pass chunk plan in torch + threshold-grid F1
# ---------------------------------------------------------------------------
def load_dev_pack(data_root: Path, lang: str, dev_chars: int,
                  views=DEV_VIEWS, make_view=None):
    """Dev texts + gold per (lang, view): {view: {text, gold}}.

    Gold = the teacher clean-view boundaries of the CLEAN dev text
    (targets/<lang>/dev_gold.json: gold_clean, i.e. teacher clean-view
    probabilities thresholded at 0.25 - exactly what distill0's dev_f1
    uses), restricted to the first dev_chars characters, and mapped
    onto each noisy view via distill0's offset mapping.
    """
    corpus = Path(data_root) / "corpus" / lang
    tdir = Path(data_root) / "targets" / lang
    gold_doc = json.loads(
        (tdir / "dev_gold.json").read_text(encoding="utf-8"))
    clean_text = (corpus / "dev.txt").read_text(encoding="utf-8")[:dev_chars]
    gold_clean = [g for g in gold_doc["gold_clean"]
                  if g <= len(clean_text)]
    if make_view is None:
        make_view, _mapper, supported = sdata._load_view_fn()
    else:
        supported = views
    pack = {}
    for view in views:
        if view == "clean":
            pack["clean"] = {"text": clean_text, "gold": gold_clean}
            continue
        if view not in supported:
            continue
        v = make_view(clean_text, view, lang)
        mapped = d0.map_offsets_clean_to_corr(gold_clean, v,
                                              len(clean_text))
        pack[view] = {"text": v.text, "gold": mapped}
    return pack


# ---------------------------------------------------------------------------
# UD dev splits as the second dev source (task B)
# ---------------------------------------------------------------------------
UD_ROOT_DEFAULT = Path(__file__).resolve().parents[2] / \
    "data" / "sateval" / "external" / "ud" / "v2.13"
EVALSETS_DIR_DEFAULT = Path(__file__).resolve().parents[2] / \
    "data" / "sateval" / "evalsets"
LANGUAGE_INFO_DEFAULT = Path(__file__).resolve().parents[2] / \
    "data" / "sateval" / "wtpsplit_repo" / "wtpsplit" / "data" / \
    "language_info.csv"


def ud_treebank_for_lang(lang: str,
                         language_info_path: Path = LANGUAGE_INFO_DEFAULT
                         ) -> str:
    """The UD v2.13 treebank the benchmark uses for `lang`.

    Read from the wtpsplit language_info.csv ``ud`` column - the exact
    source both the treebank fetch (scripts/sateval/fetch_ud.py) and
    the evalset build (scripts/sateval/build_evalsets.py
    ``li[lang]["ud"]``) use, i.e. the treebanks behind
    data/sateval/evalsets/<lang>/ud.jsonl (results/sateval/SATEVAL.md
    sections 1 and 3; en -> UD_English-GUM, ko -> UD_Korean-Kaist).
    """
    import csv

    path = Path(language_info_path)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("") == lang:
                tb = (row.get("ud") or "").strip()
                if tb:
                    return tb
                break
    raise KeyError(
        f"no UD treebank for {lang!r} in {path} (the language_info.csv "
        f"'ud' column the benchmark uses)")


def _preprocess_sentence_fn():
    """SaT's own ``preprocess_sentence`` (wtpsplit.evaluation port),
    imported from scripts/sateval/build_evalsets.py through
    microsplit.views - the same module the benchmark evalsets and the
    training views use, never a reimplementation."""
    return views_module._load_builder().preprocess_sentence


def evalset_clean_test_files(lang: str, evalsets_dir: Path) -> dict:
    """{filename: [test sentences]} of the CLEAN benchmark test files
    of `lang` (data/sateval/evalsets/<lang>/*.jsonl WITHOUT
    '-corrupted-asr-' in the name; sentence-mode files hold one JSON
    string per line, document-mode files one JSON array per line).

    Rule C (task): benchmark TEST files are read ONLY here, for the
    overlap assertion of :func:`assert_ud_dev_not_in_evalsets` - never
    for targets, training or selection.
    """
    lang_dir = Path(evalsets_dir) / lang
    out: dict[str, list[str]] = {}
    if not lang_dir.is_dir():
        return out
    for p in sorted(lang_dir.glob("*.jsonl")):
        if "-corrupted-asr-" in p.stem:
            continue
        sents: list[str] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if isinstance(obj, list):
                sents.extend(obj)
            else:
                sents.append(obj)
        out[p.name] = sents
    return out


def assert_ud_dev_not_in_evalsets(lang: str, sentences,
                                  evalsets_dir: Path) -> dict:
    """Assert no evaluation-worthy UD dev sentence occurs in the
    benchmark test sets of `lang`; return the counts (task B).

    Normalization is the decontamination index's own
    ``corpus.normalize_eval_text`` (NFKC, casefold, punctuation and
    symbols stripped with marks kept, whitespace collapsed) - the same
    normalization that protects the web corpus.  The ASSERTION uses the
    index's own exact-sentence eligibility rule
    (``corpus._exact_sent_eligible``: at least 5 words, 10 normalized
    characters for zh/ja/km/my): below that threshold a sentence is by
    documented policy too generic to protect (CORPUS.md section 3),
    and measured on the real data those fragments are exactly what
    overlaps: en GUM dev has 40 verbatim overlaps with the en test
    sets, ALL of them 1-4-word fragments ('Oh.', 'No.', 'Yeah.',
    "I don't know.") and none eligible (ko: 0 of either).  The counts
    report BOTH the raw and the eligible overlap; the assertion raises
    only for an eligible overlap (real leakage).
    """
    from .corpus import _exact_sent_eligible, normalize_eval_text

    files = evalset_clean_test_files(lang, evalsets_dir)
    test_norm: dict[str, str] = {}
    for name, sents in files.items():
        for s in sents:
            n = normalize_eval_text(s)
            if n:
                test_norm.setdefault(n, name)
    overlap: list[tuple[str, str]] = []
    overlap_eligible: list[tuple[str, str]] = []
    for s in sentences:
        n = normalize_eval_text(s)
        if n and n in test_norm:
            overlap.append((s, test_norm[n]))
            if _exact_sent_eligible(n, lang):
                overlap_eligible.append((s, test_norm[n]))
    counts = {
        "files": {name: len(sents) for name, sents in files.items()},
        "test_sentences": sum(len(v) for v in files.values()),
        "distinct_normalized_test_sentences": len(test_norm),
        "ud_dev_sentences": len(sentences),
        "overlap": len(overlap),
        "overlap_eligible": len(overlap_eligible),
        "overlap_examples": [
            {"sentence": s, "test_file": f}
            for s, f in (overlap_eligible + overlap)[:10]],
    }
    if overlap_eligible:
        raise AssertionError(
            f"UD dev sentences of {lang!r} occur in the benchmark test "
            f"sets under {evalsets_dir} - the UD dev split is NOT "
            f"evaluation-clean ({len(overlap_eligible)} eligible "
            f"overlapping sentences, e.g. {overlap_eligible[:3]!r}); "
            f"refusing to use it as dev data")
    return counts


def _sentence_end_offsets(sentences: list[str], separator: str
                          ) -> list[int]:
    """Char offset after the last character of every sentence in the
    joined text (the dev-pack gold convention, boundary_offsets:
    boundary after char i -> offset i+1)."""
    ends: list[int] = []
    pos = 0
    for s in sentences:
        pos += len(s)
        ends.append(pos)
        pos += len(separator)
    return ends


def load_ud_dev_pack(ud_root: Path, lang: str, views=None, treebank=None,
                     evalsets_dir: Path = EVALSETS_DIR_DEFAULT
                     ) -> tuple[dict, dict] | None:
    """UD v2.13 dev split as a dev pack (task B): (pack, provenance) or
    None when the treebank has no dev file.

    The pack has the same shape as ``load_dev_pack``'s: {view kind:
    {"text", "gold"}} for the CLEAN view and every trained view
    (`views`; None = every kind microsplit.views provides).  The
    sentences are read from the dev conllu's ``# text = ...`` metadata,
    preprocessed and joined exactly as SaT's evaluation joins them
    (``preprocess_sentence``, separator ' ' - '' for zh/ja/km/my); gold
    = the sentence-end offsets.  Each view is built through
    ``microsplit.views.make_views`` (one call for the single text) and
    the gold offsets are mapped onto it with the same alignment arrays
    the training targets use (``distill0.map_offsets_clean_to_corr``
    over the view's kept_clean_idx/corr_pos_of_kept).

    Before use, the pack asserts (see
    :func:`assert_ud_dev_not_in_evalsets`) that no evaluation-worthy
    (index-eligible) sentence of it occurs in the benchmark test sets
    of the language; the counts - raw and eligible overlap - are
    returned in the provenance dict.
    """
    ud_root = Path(ud_root)
    treebank = treebank or ud_treebank_for_lang(lang)
    matches = sorted((ud_root / treebank).glob("*-ud-dev.conllu"))
    if not matches:
        return None
    path = matches[0]
    preprocess = _preprocess_sentence_fn()
    sents = [preprocess(s)
             for s in sdata.read_conllu_sentences(path)]
    sents = [s for s in sents if s]
    if not sents:
        return None
    overlap = assert_ud_dev_not_in_evalsets(lang, sents, evalsets_dir)
    separator = "" if lang in sdata.NO_SPACE_JOIN_LANGS else " "
    text = separator.join(sents)
    gold = _sentence_end_offsets(sents, separator)
    if views is None:
        views = sdata.available_view_kinds()
    views = [v for v in views if v in views_module.VIEW_KINDS]
    if "clean" not in views:      # the clean view is always evaluated
        views = ["clean"] + views
    pack: dict = {}
    for kind in views:
        if kind == "clean":
            pack["clean"] = {"text": text, "gold": gold}
            continue
        v = views_module.make_views([text], kind, lang)[0]
        pack[kind] = {
            "text": v.text,
            "gold": d0.map_offsets_clean_to_corr(gold, v, len(text)),
        }
    provenance = {
        "treebank": treebank,
        "file": str(path),
        "sentences": len(sents),
        "chars": len(text),
        "separator": separator,
        "views": list(pack.keys()),
        "evalset_overlap": overlap,
    }
    return pack, provenance


def student_char_probs_torch(model, text: str, batch: int = 16):
    """Per-character probabilities through the one-pass chunk plan
    (students.local_chunk_plan), in torch - the exact inference scheme.

    Returns float32 [len(text)]: sigmoid(logit) at the last character of
    each token's span (0 where no token ends).  Runs on whatever device
    the model lives on (CPU or CUDA fp32); results come back as a CPU
    numpy array either way.  Keeps the model's train/eval mode
    unchanged on return.
    """
    import torch

    from .students import local_chunk_plan

    cfg = model.cfg
    device = next(model.parameters()).device
    ids, starts, ends = d0.tokenize(text)
    if len(ids) == 0:
        return np.zeros(len(text), dtype=np.float32)
    ends = np.asarray(ends, dtype=np.int64)
    plans = local_chunk_plan(len(ids), cfg.chunk, cfg.window)
    out = np.zeros(len(text), dtype=np.float32)
    if not plans:
        return out
    was_training = model.training
    model.eval()
    rows_ids = np.zeros((len(plans), cfg.chunk), dtype=np.int64)
    rows_mask = np.zeros((len(plans), cfg.chunk), dtype=np.float32)
    for k, (s, e, kl, kh) in enumerate(plans):
        rows_ids[k, : e - s] = ids[s:e]
        rows_mask[k, : e - s] = 1.0
    try:
        with torch.inference_mode():
            for b0 in range(0, len(plans), batch):
                b1 = min(b0 + batch, len(plans))
                t_ids = torch.from_numpy(rows_ids[b0:b1]).to(device)
                t_mask = torch.from_numpy(rows_mask[b0:b1]).to(device)
                logits = model(t_ids, t_mask)
                probs = torch.sigmoid(logits.float()).cpu().numpy()
                for j in range(b0, b1):
                    s, e, kl, kh = plans[j]
                    p = probs[j - b0, kl - s:kh - s]
                    out[ends[kl:kh] - 1] = p
    finally:
        if was_training:
            model.train()
    return out


def dev_grid_f1(model, pack: dict, grid=THRESHOLD_GRID,
                unit_chars: int = d0.UNIT_CHARS):
    """Threshold-grid F1 for one language over its dev views.

    Returns {view: {"chars", "f1_by_threshold"}} - the F1 at every
    threshold of the grid, computed from a single one-pass probability
    run per view.
    """
    from .metrics2 import f1_from_counts

    res = {}
    for view, entry in pack.items():
        text = entry["text"]
        gold = entry["gold"]
        probs = student_char_probs_torch(model, text)
        f1s = []
        for thr in grid:
            pred = d0.boundary_offsets(probs, thr)
            tp, fp, fn = d0.counts_for_offsets(pred, gold, len(text),
                                                unit_chars)
            f1s.append(float(f1_from_counts(tp, fp, fn)))
        res[view] = {"chars": len(text), "f1_by_threshold": f1s}
    return res


def parse_dev_mix(mix: str) -> dict[str, float]:
    """Dev-source weights from a spec string (train_student.py
    --dev-criterion-mix):

    - "mean" (default): {"web": 1.0, "ud": 1.0} - the documented
      default combination, the MEAN of the web-dev and UD-dev macro
      criteria;
    - "web" / "ud": that source only;
    - "web:W,ud:U": explicit non-negative weights (e.g.
      "web:2,ud:1" = 2/3 web + 1/3 ud).
    """
    if mix in (None, "mean", ""):
        return {"web": 1.0, "ud": 1.0}
    if mix == "web":
        return {"web": 1.0, "ud": 0.0}
    if mix == "ud":
        return {"ud": 1.0, "web": 0.0}
    weights: dict[str, float] = {}
    for part in mix.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, w = part.partition(":")
        name = name.strip()
        if name not in ("web", "ud"):
            raise ValueError(f"unknown dev source {name!r} in mix {mix!r}")
        weights[name] = weights.get(name, 0.0) + float(w or 1.0)
    if not weights:
        raise ValueError(f"empty dev mix {mix!r}")
    if any(w < 0 for w in weights.values()):
        raise ValueError(f"negative weight in dev mix {mix!r}")
    return weights


def _source_criterion(per_lang_grid: dict, grid) -> list[float]:
    """One source's macro criterion at every threshold: mean over the
    source's languages of (clean F1 + mean noisy F1)/2 - the original
    rule, unchanged, applied per source."""
    if not per_lang_grid:
        return []
    per_thr = []
    for ti, _thr in enumerate(grid):
        vals = []
        for lang, views in per_lang_grid.items():
            clean = views.get("clean")
            if clean is None:
                raise ValueError(f"{lang}: no clean view in dev pack")
            c_f1 = clean["f1_by_threshold"][ti]
            noisy = [v["f1_by_threshold"][ti]
                     for k, v in views.items() if k != "clean"]
            n_f1 = float(np.mean(noisy)) if noisy else c_f1
            vals.append(0.5 * (c_f1 + n_f1))
        per_thr.append(float(np.mean(vals)))
    return per_thr


def dev_criterion(per_lang_grid: dict, grid=THRESHOLD_GRID,
                  ud_per_lang_grid: dict | None = None,
                  mix: str | dict | None = None) -> dict:
    """Dev criterion from per-language threshold-grid results.

    criterion(t) = combine(web_macro(t), ud_macro(t)) where each
    source's macro(t) is the ORIGINAL rule applied to that source
    alone (mean over its languages of (clean F1 + mean noisy F1)/2),
    and combine is the documented weighted mean (default "mean" =
    equal weights, i.e. the mean of the web-dev and UD-dev macro F1;
    see :func:`parse_dev_mix`).  A source with weight 0 or without
    languages contributes nothing.  The reported criterion is the
    combined value at the argmax threshold; that threshold is what the
    export carries.
    """
    if not per_lang_grid and not ud_per_lang_grid:
        raise ValueError("no languages")
    weights = (mix if isinstance(mix, dict) else parse_dev_mix(mix))
    by_source = {
        "web": _source_criterion(per_lang_grid, grid),
        "ud": _source_criterion(ud_per_lang_grid or {}, grid),
    }
    active = {s: w for s, w in weights.items()
              if w > 0 and by_source[s]}
    if not active:
        raise ValueError(
            f"dev mix {mix!r} selects no dev source with data "
            f"(web langs {len(per_lang_grid)}, ud langs "
            f"{len(ud_per_lang_grid or {})})")
    total_w = sum(active.values())
    per_thr = [sum(active[s] * by_source[s][ti] for s in active) / total_w
               for ti in range(len(grid))]
    best_i = int(np.argmax(per_thr))
    return {"criterion": per_thr[best_i], "threshold": grid[best_i],
            "criterion_by_threshold": per_thr, "threshold_grid": grid,
            "mix": weights,
            "per_source_criterion_by_threshold": {
                s: by_source[s] for s in ("web", "ud")}}


def evaluate_dev(model, dev_packs: dict, ud_dev_packs: dict | None = None,
                 grid=THRESHOLD_GRID, mix: str | dict | None = None):
    """Full dev evaluation: per-source, per-language, per-view grid F1
    plus the combined criterion.

    dev_packs: {lang: {view: {text, gold}}} (web dev, as before);
    ud_dev_packs: the same shape for the UD dev source (task B).  The
    two sources are reported SEPARATELY (per_lang / views_summary for
    web, ud_per_lang / ud_views_summary for UD) and combined only in
    the criterion.  Returns a JSON-ready dict.
    """
    ud_dev_packs = ud_dev_packs or {}
    per_lang = {}
    for lang, pack in dev_packs.items():
        per_lang[lang] = dev_grid_f1(model, pack, grid=grid)
    ud_per_lang = {}
    for lang, pack in ud_dev_packs.items():
        ud_per_lang[lang] = dev_grid_f1(model, pack, grid=grid)
    crit = dev_criterion(per_lang, grid=grid,
                         ud_per_lang_grid=ud_per_lang, mix=mix)
    sel_i = grid.index(crit["threshold"])

    def _summary(grid_per_lang: dict) -> dict:
        out = {}
        for lang, views in grid_per_lang.items():
            for view, r in views.items():
                f1s = r["f1_by_threshold"]
                out[f"{lang}/{view}"] = {
                    "best_f1": float(max(f1s)),
                    "f1_at_selected_threshold": f1s[sel_i],
                    "chars": r["chars"],
                }
        return out

    return {"per_lang": per_lang, "ud_per_lang": ud_per_lang,
            "criterion": crit["criterion"],
            "threshold": crit["threshold"],
            "criterion_by_threshold": crit["criterion_by_threshold"],
            "per_source_criterion_by_threshold":
                crit["per_source_criterion_by_threshold"],
            "mix": crit["mix"],
            "grid": crit["threshold_grid"],
            "views_summary": _summary(per_lang),
            "ud_views_summary": _summary(ud_per_lang)}


# ---------------------------------------------------------------------------
# model construction
# ---------------------------------------------------------------------------
def build_model(cfg, embed_init: str = "pca", seed: int = 0):
    """S1 student with PCA (default) or random embedding init.

    PCA: students.init_s1_embeddings_from_sat from sat-3l-sm - the
    teacher's 768-d embedding table projected to d by PCA of a seeded
    row subsample (deterministic given the seed).
    """
    import torch

    from .students import LocalSubwordTransformer

    torch.manual_seed(seed)
    model = LocalSubwordTransformer(cfg)
    if embed_init == "pca":
        from .students import init_s1_embeddings_from_sat

        init_s1_embeddings_from_sat(model, "sat-3l-sm", seed=seed)
    elif embed_init != "random":
        raise ValueError(f"unknown embed-init {embed_init!r}")
    return model


def _step_batches(store: BlockStore, order: BlockOrder, start: int,
                  total_steps: int, batch: int, depth: int):
    """Background block reader: yields (step, ids, targets, ...) from a
    queue so npz reads overlap the GPU step (depth = batches read
    ahead).  Reads are pure functions of (seed, step) - the reader only
    decides WHEN they happen, never what they return - so training
    results are bitwise identical to the synchronous loop.  Returns
    (queue, thread); the queue yields per-step tuples, then None (end)
    or an exception (re-raised by the consumer).
    """
    q: "queue.Queue" = queue.Queue(maxsize=max(1, depth))

    def reader():
        try:
            for step in range(start, total_steps):
                lo = step * batch
                hi = min((step + 1) * batch, store.n_blocks)
                if lo >= store.n_blocks:
                    break
                blocks = order.blocks_for(lo, hi)
                q.put((step,) + store.get(blocks))
            q.put(None)
        except BaseException as e:      # re-raised in the consumer
            q.put(e)

    th = threading.Thread(target=reader, name="block-reader", daemon=True)
    th.start()
    return q, th


# ---------------------------------------------------------------------------
# training loop
# ---------------------------------------------------------------------------
def train(model, store: BlockStore, out: Path, seed: int, threads: int,
          batch: int, lr: float, warmup: int, schedule: str,
          weight_decay: float, clip: float, total_steps: int,
          edge_mask_on: bool, pos_offsets: bool, save_every: int,
          eval_every: int, eval_fn=None, resume: bool = True,
          log_fn=print, freeze_embed_steps: int = 0,
          start_step: int | None = None, device: str | None = None,
          prefetch: int = 1):
    """The training loop.  Returns (last step run, summary dict).

    eval_fn(step) -> {"criterion", "threshold", ...} (called at step 0
    before training, every eval_every steps, and at the final step);
    its "criterion" drives best.pt.  Checkpoints: last.pt every
    save_every steps and at exit (model, optimizer, scheduler, RNG
    states, step); best.pt on criterion improvement.  Resume: when
    out/last.pt exists and resume=True, all states + the step cursor
    are restored.

    Step semantics: step k processes global shuffled positions
    [k*batch, min((k+1)*batch, n_blocks)); blocks whose shuffled
    positions fall there are read (in shuffled order) and trained on.

    device: None = wherever the model lives (as built/moved by the
    caller); "cpu"/"cuda" move each batch to that device.  fp32 only.
    prefetch: batches read ahead by the background reader thread (1 =
    double buffering; 0 = synchronous reads, the pre-GPU behaviour).
    The per-step time blocked on the reader is logged as data_wait_s
    (the starvation metric; GPU utilisation is sampled outside with
    nvidia-smi).
    """
    import torch

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    device = torch.device(device) if device is not None \
        else next(model.parameters()).device

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay,
                            betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, make_lr_lambda(warmup, total_steps, schedule))
    state = TrainState(model, opt, sched)

    B = store.block_tokens
    cfg = model.cfg
    scored_np = edge_mask(B, cfg.window) if edge_mask_on else None
    if scored_np is not None and not scored_np.any():
        raise ValueError(
            f"edge mask is empty: block_tokens {B} <= window "
            f"{cfg.window}, so no position has full local context and "
            f"the loss would be NaN over zero scored positions; build "
            f"the blocks with block_tokens > window")
    pos_max = max(0, cfg.chunk - B)

    best = {"criterion": -1.0, "step": -1}
    if (out / "best.json").exists():
        try:
            best = json.loads(
                (out / "best.json").read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    start = 0
    if resume and (out / "last.pt").exists():
        start = state.restore(out / "last.pt")
        log_fn(f"resumed from step {start}")
    if start_step is not None:
        start = start_step

    train_log = out / "train_log.jsonl"
    dev_log = out / "dev_log.jsonl"

    def append_log(path: Path, rec: dict) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def run_eval(step: int) -> dict:
        nonlocal best
        res = eval_fn(step) if eval_fn is not None else \
            {"criterion": -1.0, "threshold": None}
        append_log(dev_log, {"step": step, **res})
        log_fn(f"dev @ step {step}: criterion {res.get('criterion')} "
               f"threshold {res.get('threshold')}")
        if res.get("criterion", -1.0) > best["criterion"]:
            best = {"criterion": float(res["criterion"]),
                    "threshold": res.get("threshold"),
                    "step": int(step)}
            torch.save({"model": model.state_dict(), "step": int(step),
                        "criterion": float(res["criterion"]),
                        "threshold": res.get("threshold")},
                       str(out / "best.pt.tmp"))
            (out / "best.pt.tmp").replace(out / "best.pt")
            (out / "best.json").write_text(
                json.dumps(best, indent=1), encoding="utf-8")
        return res

    if start == 0 and eval_fn is not None and not dev_log.exists():
        run_eval(0)

    order = BlockOrder(store.n_blocks, seed)
    n_scored = int(scored_np.sum()) if scored_np is not None else B
    if prefetch and prefetch > 0:
        rq, rth = _step_batches(store, order, start, total_steps, batch,
                                prefetch)
    t_tokens = 0
    t_wait = 0.0
    t0 = time.perf_counter()
    last = start
    for step in range(start, total_steps):
        lo = step * batch
        hi = min((step + 1) * batch, store.n_blocks)
        if lo >= store.n_blocks:
            break
        tw0 = time.perf_counter()
        if prefetch and prefetch > 0:
            item = rq.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            r_step, ids, tgt, view, source = item
            assert r_step == step, (r_step, step)
        else:
            blocks = order.blocks_for(lo, hi)
            ids, tgt, view, source = store.get(blocks)
        t_wait += time.perf_counter() - tw0
        ids_t = torch.from_numpy(ids).to(device)
        mask_t = torch.ones_like(ids_t, dtype=torch.float32)
        pos_off = None
        if pos_offsets and pos_max > 0:
            # drawn on the CPU RNG on every device (the RNG stream is
            # part of the reproducible training state), then moved
            pos_off = torch.randint(0, pos_max + 1, (ids_t.shape[0],),
                                    dtype=torch.int64).to(device)
        logits = model.forward_pos(ids_t, mask_t, pos_off)
        loss = soft_bce_loss(logits, tgt, scored_np)
        opt.zero_grad()
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(params, clip)
        if freeze_embed_steps and step < freeze_embed_steps:
            model.embed.weight.grad = None
        opt.step()
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        n_tok = int(ids_t.numel())
        t_tokens += n_tok
        last = step + 1
        dt = time.perf_counter() - t0
        append_log(train_log, {
            "step": step, "loss": float(loss),
            "lr": float(sched.get_last_lr()[0]), "tokens": n_tok,
            "tokens_per_s": (t_tokens / dt) if dt > 0 else 0.0,
            "elapsed_s": dt, "scored_positions_per_block": n_scored,
            "data_wait_s": round(t_wait, 6),
        })
        if (step + 1) % 50 == 0 or step == total_steps - 1:
            log_fn(f"step {step + 1}/{total_steps} loss {float(loss):.4f} "
                   f"lr {float(sched.get_last_lr()[0]):.2e}")
        if eval_fn is not None and eval_every > 0 \
                and (step + 1) % eval_every == 0 and step != total_steps - 1:
            run_eval(step + 1)
        if save_every > 0 and ((step + 1) % save_every == 0
                               or step == total_steps - 1):
            state.save(out / "last.pt", step + 1)
    if prefetch and prefetch > 0:
        # drain the reader (it stops itself at total_steps/end of data)
        while True:
            item = rq.get()
            if item is None or isinstance(item, BaseException):
                if isinstance(item, BaseException):
                    raise item
                break
        rth.join(timeout=5.0)
    if last > start or start == 0:
        state.save(out / "last.pt", last)
    steps_run = max(0, last - start)
    summary = {"steps": total_steps, "steps_run": last,
               "blocks": store.n_blocks, "batch": batch, "seed": seed,
               "threads": threads, "best": best,
               "device": str(device), "prefetch": int(prefetch),
               "data_wait_s_total": round(t_wait, 6),
               "data_wait_s_per_step": (round(t_wait / steps_run, 6)
                                        if steps_run else 0.0)}
    (out / "train_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False),
        encoding="utf-8")
    return last, summary

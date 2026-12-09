"""Secondary evaluations for any final-eval system: the paper's three side
protocols (paper/sections/setup.tex: "the SEPP-NLG surprise test set with its
official scorer, and short sequences (sentence pairs and tweets)") through
EXACTLY the segmenter `run_eval.py` uses -- `final_eval.parse_system` +
`final_eval.system_boundary_segmenter` (same thresholds: SaT -sm 0.25,
students from student.json, tools as adapters) -- with the same test-log
discipline.  Nothing here re-implements a protocol; everything is reused:
the scorer and the short-sequence/document protocols from `microsplit.sateval`
(the verbatim port of the authors' metric path), the evalset addressing and
variant-to-file mapping from `microsplit.final_eval`, the SEPP I/O and the
official scorer invocation from `scripts/sepp` (run_sat_en_ted.py's protocol).

Tasks:

- ``pairs``   SaT's short-sequence protocol (run_repro.py --mode pairs):
              per (lang, dataset, variant) load the evalset file run_eval.py
              would load (fe.evalset_path / fe.load_sentences), then
              sateval.score_pairs(lang, sentences, adapter, k=2,
              sample_pct=0.5, exclude_every_k=0) -- the authors' released
              short/*.json convention (``u`` = mean pair F1, ``u_acc`` =
              proportion of perfectly segmented pairs).
- ``tweets``  the document-mode ``short-sequences`` files of sr and sl (one
              JSON array of sentences per line, the format build_evalsets.py
              writes), scored with sateval.score_documents(lang, documents,
              adapter, exclude_every_k=0) -- the authors' list-of-lists branch
              (intrinsic_baselines.py:89-133; per-document scoring, averaged
              metrics, ``acc`` = perfectly segmented documents).  There is no
              dev split: the files exist only in the test tree.
- ``sepp``    SEPP-NLG 2021 subtask 1 for en/de/fr/it on split surprise_test
              (the test split) or dev, following
              scripts/sepp/run_sat_en_ted.py exactly: one document per line of
              text.txt (sepp_io.iter_docs), the system's predicted segments
              mapped to token-end offsets with
              microsplit.ud_text.segments_to_offsets (the same helper
              run_sat_en_ted.py uses; base offsets added per document),
              official TSVs via sepp_io.offsets_to_tsv, the OFFICIAL scorer
              script run as a subprocess (its classification-report row for
              label 1 parsed: precision/recall/F1/support, 2-decimal as
              printed), plus the exact F1 from the same label lists
              (sepp_io.f1_positive over the zip's gold TSVs and the written
              prediction TSVs).

How the segmenter is adapted for these protocols (the shape conversion):
run_eval.py's boundary segmenter returns positions in the OFFICIAL scorer's
label convention (final_eval.system_boundary_segmenter: cumsum of the
predicted segment lengths, i.e. the boundary sits at the FIRST character of
the next segment, and the final position ``len(text)`` is included).
sateval.SegmenterAdapter, however, reads a ``text -> sentences`` callable
(or offsets in wtpsplit's OTHER convention: the index of the last character
of each segment, which is NOT the label convention -- feeding label
positions to the adapter's int path would mis-place every boundary).  The
adapter here therefore wraps a callable that CUTS the text at the label
positions and returns the segments (an exact character-preserving
re-segmentation, the very one the official scorer sees in the main
protocol via fe.evaluate_cell), so SegmenterAdapter.sentences passes it
through unchanged (its reconstruct_sentences repair can never fire); the
conversion is `segments_from_label_positions`, with fe.evaluate_cell's own
normalization (dedupe, drop non-in-range positions, force the final
``len(text)`` cut).  For SEPP the segments then go through
microsplit.ud_text.segments_to_offsets exactly as in run_sat_en_ted.py.

Cells: one JSON per cell under
``<out-root>/<system id>/<task>/<lang>/<dataset>__<variant>.json`` (SEPP:
``<out-root>/<system id>/sepp/<lang>/<split>.json``), written atomically
(fe.atomic_write_json).  The cell name in the test log is TASK-PREFIXED
(``<lang>/pairs/ud__clean``, ``sr/tweets/short-sequences__corrupted``,
``en/sepp/surprise_test``) via SecondaryCellKey.name, so a secondary cell
can never collide with a main-protocol cell of run_eval.py in the one real
log; the log discipline itself (start/done lines, refusal of an already
logged cell, --rerun-reason) is final_eval.check_test_log / log_has_event /
log_test_access, called with these keys.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence
from zipfile import ZipFile

from . import final_eval as fe
from . import sateval
from .ud_text import segments_to_offsets

__all__ = [
    "TASKS",
    "TWEETS_LANGS",
    "TWEETS_DATASET",
    "SEPP_LANGS",
    "SEPP_SPLITS",
    "PAIRS_K",
    "PAIRS_SAMPLE_PCT",
    "SHORT_EXCLUDE_K",
    "SecondaryCellKey",
    "cell_path",
    "load_documents",
    "segments_from_label_positions",
    "BoundarySegments",
    "make_adapter",
    "eval_pairs",
    "eval_documents",
    "eval_sepp",
    "load_sepp_io",
    "official_scorer_path",
    "parse_official_report",
    "sepp_exact_f1",
    "write_cell_json",
    "verify_existing_cell",
]

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

TASKS = ("pairs", "tweets", "sepp")

# tweets: the only languages with short-sequences files (SATEVAL.md: the
# ReLDI sr tweets and the Janes sl tweets, document mode)
TWEETS_LANGS = ("sr", "sl")
TWEETS_DATASET = "short-sequences"

# SEPP-NLG 2021 subtask 1: the shared task's four languages; split names
# (the official zips hold {train,dev,test,surprise_test})
SEPP_LANGS = ("en", "de", "fr", "it")
SEPP_SPLITS = {"test": "surprise_test", "dev": "dev"}

# short-sequence protocol constants (sateval.score_pairs call of
# run_repro.py --mode pairs; the authors' released short/*.json convention)
PAIRS_K = 2
PAIRS_SAMPLE_PCT = 0.5
# the short-sequence convention of sateval.py ("lyrics/short datasets use
# exclude_every_k=0"; run_repro.py --mode pairs passes 0)
SHORT_EXCLUDE_K = 0

# the official scorer's classification-report row for label 1
# (run_sat_en_ted.py's regex, the support column captured too)
_OFFICIAL_ROW = re.compile(
    r"^\s*1\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+(\d+)\s*$")


# ---------------------------------------------------------------------------
# Cell addressing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SecondaryCellKey(fe.CellKey):
    """A secondary cell, addressed like final_eval.CellKey (so the log
    helpers keep working) plus the task.  ``name`` is TASK-PREFIXED -- the
    cell name can never collide with a main-protocol cell of run_eval.py:

      pairs:  ``pairs/<dataset>__<variant>``   (e.g. pairs/ud__clean)
      tweets: ``tweets/short-sequences__<variant>``
      sepp:   ``sepp/<split>``                 (e.g. sepp/surprise_test)

    For SEPP cells the dataset is the shared task itself ("sepp") and the
    variant holds the split name (the SEPP cell IS (lang, split)).
    """

    task: str = ""

    @property
    def name(self) -> str:
        if self.task == "sepp":
            return f"sepp/{self.variant}"
        return f"{self.task}/{self.dataset}__{self.variant}"


def cell_path(out_root, system_id: str, key: SecondaryCellKey) -> Path:
    """<out-root>/<system id>/<task>/<lang>/<dataset>__<variant>.json
    (SEPP: <out-root>/<system id>/sepp/<lang>/<split>.json)."""
    if key.task == "sepp":
        return (Path(out_root) / system_id / key.task / key.lang
                / f"{key.variant}.json")
    return (Path(out_root) / system_id / key.task / key.lang
            / f"{key.dataset}__{key.variant}.json")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_documents(path) -> List[List[str]]:
    """Document-mode evalset loader (the ``short-sequences`` files): one JSON
    array of sentences per line (the format scripts/sateval/build_evalsets.py
    writes; its own reader calls the same format "docs" mode).  Every other
    evalset file holds one JSON string per line and is read by
    final_eval.load_sentences."""
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if (not isinstance(obj, list)
                    or not all(isinstance(s, str) for s in obj)):
                raise ValueError(
                    f"{path}: document-mode lines must be JSON arrays of "
                    f"sentence strings (build_evalsets.py's docs format)")
            docs.append(obj)
    return docs


# ---------------------------------------------------------------------------
# Segmenter adaptation: label positions -> exact segments -> adapter
# ---------------------------------------------------------------------------

def segments_from_label_positions(text: str, positions) -> List[str]:
    """Cut `text` at the boundary segmenter's OFFICIAL label positions into
    the exact predicted re-segmentation (fe._segments_from_positions, with
    fe.evaluate_cell's normalization: dedupe, drop positions outside
    (0, len(text)], force the final ``len(text)`` cut so the segments cover
    the text exactly).  This is the same re-segmentation the official scorer
    sees in the main protocol (evaluate_cell -> _segments_from_positions).

    An empty text yields no segments (SegmenterAdapter then returns
    ``[text]`` itself, its own empty-output rule).
    """
    n = len(text)
    if n == 0:
        return []
    pos = sorted({int(p) for p in positions})
    pos = [p for p in pos if 0 < p <= n]
    if not pos or pos[-1] != n:
        pos = sorted(set(pos) | {n})
    return fe._segments_from_positions(text, pos)


class BoundarySegments:
    """Wraps a boundary-position segmenter (run_eval.py's convention:
    ``text -> official label positions``) as the ``text -> list[str]``
    callable sateval.SegmenterAdapter expects, timing the boundary calls
    (the cell JSON's ``seconds`` is the segmenter inference time, exactly
    as fe.evaluate_cell times the main protocol)."""

    def __init__(self, boundary: Callable[[str], list]):
        self.boundary = boundary
        self.seconds = 0.0
        self.calls = 0
        self.chars = 0

    def __call__(self, text: str) -> List[str]:
        t0 = time.perf_counter()
        positions = self.boundary(text)
        elapsed = time.perf_counter() - t0
        self.seconds += elapsed
        self.calls += 1
        self.chars += len(text)
        return segments_from_label_positions(text, positions)


def make_adapter(boundary: Callable[[str], list],
                 name: str = "segmenter"):
    """Wrap the boundary segmenter in sateval.SegmenterAdapter (the adapter
    of the authors' short-sequence modes) and return ``(adapter, conv)``:
    the adapter is what the sateval protocols take; `conv` is the timing
    wrapper (its ``seconds``/``calls``/``chars`` are recorded per cell)."""
    conv = BoundarySegments(boundary)
    adapter = sateval.SegmenterAdapter(conv, name=name)
    return adapter, conv


# ---------------------------------------------------------------------------
# Task protocols
# ---------------------------------------------------------------------------

def eval_pairs(lang: str, sentences: Sequence[str], adapter) -> dict:
    """The short-sequence (sentence pair) protocol, exactly as run_repro.py
    --mode pairs scores a dataset: sateval.score_pairs with k=2,
    sample_pct=0.5, exclude_every_k=0 (same pair sampling -- seed 42 inside
    generate_k_mers -- and the language separator via separator_for)."""
    res = sateval.score_pairs(lang, sentences, adapter, k=PAIRS_K,
                              sample_pct=PAIRS_SAMPLE_PCT,
                              exclude_every_k=SHORT_EXCLUDE_K)
    res["n_sentences"] = len(sentences)
    return res


def eval_documents(lang: str, documents: Sequence[Sequence[str]],
                   adapter) -> dict:
    """The tweets protocol: sateval.score_documents on the document-mode
    short-sequences files (per-document scoring, averaged metrics,
    ``acc`` = proportion of perfectly segmented documents), with the
    short-sequence exclude_every_k=0 convention."""
    res = sateval.score_documents(lang, documents, adapter,
                                  exclude_every_k=SHORT_EXCLUDE_K)
    res["n_sentences"] = int(sum(len(d) for d in documents))
    return res


# ---------------------------------------------------------------------------
# SEPP-NLG 2021 subtask 1 (scripts/sepp/run_sat_en_ted.py's protocol)
# ---------------------------------------------------------------------------

_sepp_io_cache = None


def load_sepp_io():
    """Import scripts/sepp/sepp_io.py (the SEPP scripts are not a package
    and must stay byte-identical): loaded by file path, never copied.  The
    module is cached; it has no repo-internal imports."""
    global _sepp_io_cache
    if _sepp_io_cache is None:
        import importlib.util
        p = fe._repo_root() / "scripts" / "sepp" / "sepp_io.py"
        if not p.is_file():
            raise FileNotFoundError(
                f"sepp_io.py not found at {p} (the SEPP scripts of this "
                "repository)")
        spec = importlib.util.spec_from_file_location("sepp_io", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _sepp_io_cache = mod
    return _sepp_io_cache


def official_scorer_path() -> Path:
    """The OFFICIAL SEPP-NLG subtask-1 scorer (verbatim copy under
    scripts/sepp/official/, sha256-verified against the organizers'
    download in results/sepp/SEPP.md)."""
    return (fe._repo_root() / "scripts" / "sepp" / "official"
            / "evaluate_sepp_nlg_2021_subtask1.py")


def parse_official_report(stdout: str) -> dict:
    """Parse the official scorer's classification-report row for label 1
    (run_sat_en_ted.py's regex; the printed values are 2-decimal).  Also
    returns the report block itself for the cell JSON."""
    m = None
    for line in stdout.splitlines():
        mm = _OFFICIAL_ROW.match(line)
        if mm:
            m = mm
    if m is None:
        raise SystemExit(
            "no classification-report row for label 1 in scorer output "
            f"(stdout tail: {stdout[-400:]!r})")
    lines = stdout.splitlines()
    head = max((i for i, l in enumerate(lines)
                if l.lstrip().startswith("precision") and "recall" in l),
               default=0)
    return {
        "precision": float(m.group(1)),
        "recall": float(m.group(2)),
        "f1": float(m.group(3)),
        "support": int(m.group(4)),
        "report": "\n".join(lines[head:]).strip(),
    }


def sepp_exact_f1(official_zip, lang: str, split_name: str,
                  preds_dir) -> dict:
    """The exact F1 from the same label lists the official scorer
    aggregated (run_sat_en_ted.py's zip walk): gold labels from the
    official zip's TSVs, predicted labels from the written prediction
    TSVs, sepp_io.f1_positive (label column 1, the subtask-1 labels)."""
    sepp_io = load_sepp_io()
    gt, pred = [], []
    with ZipFile(official_zip) as zf:
        prefix = f"sepp_nlg_2021_data/{lang}/{split_name}/"
        for fname in zf.namelist():
            if fname.startswith(prefix) and fname.endswith(".tsv"):
                with zf.open(fname) as raw:
                    gt.extend(r.split("\t")[1]
                              for r in raw.read().decode("utf-8")
                              .strip().split("\n"))
                p = (Path(preds_dir) / lang / split_name
                     / Path(fname).name).read_text(encoding="utf-8")
                pred.extend(r.split("\t")[1]
                            for r in p.strip().split("\n"))
    return sepp_io.f1_positive(gt, pred)


def eval_sepp(lang: str, split_name: str, split_dir, adapter,
              official_zip, scorer_path: Optional[Path] = None) -> dict:
    """SEPP-NLG 2021 subtask 1 with the system's segmenter, following
    scripts/sepp/run_sat_en_ted.py: one document per line of text.txt
    (sepp_io.iter_docs), the adapter's predicted segments mapped to
    token-end offsets with microsplit.ud_text.segments_to_offsets (the
    same helper run_sat_en_ted.py uses), base-shifted per document; the
    official TSVs via sepp_io.offsets_to_tsv; the OFFICIAL scorer script
    run for real; plus the exact F1 from the same label lists.  The
    prediction TSVs are temporary (written under a temp dir, removed after
    scoring); the cell JSON records the parsed scorer output instead."""
    sepp_io = load_sepp_io()
    split_dir = Path(split_dir)
    official_zip = Path(official_zip)
    scorer = Path(scorer_path) if scorer_path else official_scorer_path()

    pred_offsets = set()
    n_docs = 0
    n_segments = 0
    for _name, base, content in sepp_io.iter_docs(split_dir):
        segments = adapter.sentences(lang, content)
        n_segments += len(segments)
        n_docs += 1
        for o in segments_to_offsets(content, segments):
            pred_offsets.add(base + o)
    pred_offsets = sorted(pred_offsets)

    with tempfile.TemporaryDirectory(prefix="sepp_preds_") as tmp:
        preds_dir = Path(tmp)
        diag = sepp_io.offsets_to_tsv(
            split_dir, pred_offsets, preds_dir / lang / split_name)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-I", str(scorer), str(official_zip),
             lang, split_name, str(preds_dir)],
            capture_output=True, text=True, check=True,
            cwd=str(official_zip.parent))
        t_scorer = time.perf_counter() - t0
        official = parse_official_report(proc.stdout)
        exact = sepp_exact_f1(official_zip, lang, split_name, preds_dir)

    return {
        "official_f1": official["f1"],
        "official_precision": official["precision"],
        "official_recall": official["recall"],
        "official_support": official["support"],
        "official_report": official["report"],
        "exact_f1": exact["f1"],
        "exact_precision": exact["precision"],
        "exact_recall": exact["recall"],
        "exact_tp": exact["tp"],
        "exact_fp": exact["fp"],
        "exact_fn": exact["fn"],
        "n_docs": n_docs,
        "n_segments": n_segments,
        "n_pred_offsets": len(pred_offsets),
        "tsv_diag": diag,
        "official_scorer_seconds": t_scorer,
    }


# ---------------------------------------------------------------------------
# Cell JSON I/O (atomic)
# ---------------------------------------------------------------------------

def write_cell_json(path: Path, *, spec_str: str, spec: fe.SystemSpec,
                    key: SecondaryCellKey, split: str, metrics: dict,
                    evalset, evalset_sha256: Optional[str],
                    extra: Optional[dict] = None) -> None:
    """Write one secondary cell JSON: system id and spec, task, lang,
    dataset, variant, split, evalset path and sha256, threshold, the
    metrics the protocol defines, seconds and command line (via `extra`),
    plus the model-file provenance fe.write_cell_json records."""
    model_files = {}
    for f in spec.model_files():
        try:
            model_files[str(f)] = {"sha256": fe.sha256_file(f),
                                   "bytes": f.stat().st_size}
        except OSError as e:
            model_files[str(f)] = {"error": str(e)}
    doc = {
        "system": spec_str,
        "system_id": spec.system_id,
        "task": key.task,
        "lang": key.lang,
        "dataset": key.dataset,
        "variant": key.variant,
        "split": split,
        "threshold": None if spec.threshold is None else float(spec.threshold),
        "evalset": str(evalset),
        "evalset_sha256": evalset_sha256,
        "model_files": model_files,
    }
    doc.update(metrics)
    if extra:
        doc.update(extra)
    fe.atomic_write_json(path, doc)


def verify_existing_cell(cpath: Path, system_id: str,
                        key: SecondaryCellKey,
                        evalset_sha256: str) -> None:
    """An existing secondary cell JSON is reused (skipped) only if its
    provenance matches the current run exactly (run_eval.py's rule):
    system id, task, cell (lang/dataset/variant) and the evalset file's
    sha256; any mismatch is an error naming the field."""
    doc = fe.load_cell_json(cpath)
    expected = {
        "system_id": system_id,
        "task": key.task,
        "lang": key.lang,
        "dataset": key.dataset,
        "variant": key.variant,
        "evalset_sha256": evalset_sha256,
    }
    for field, want in expected.items():
        got = doc.get(field)
        if got != want:
            raise SystemExit(
                f"REFUSING to reuse the existing cell JSON {cpath}: field "
                f"'{field}' is {got!r}, expected {want!r} (the current "
                "run's evaluation). The file comes from another system, "
                "cell, evalset build or protocol version; delete it or "
                "re-evaluate with '--rerun-reason \"...\"' (the reason is "
                "logged).")

"""Final evaluation: any segmenter on SaT's own benchmark, per (lang, dataset,
variant) cell, with the official scorer and per-block counts for the paired
bootstrap (paper claim: student NON-INFERIOR to SaT iff the lower bound of the
95% CI of (student macro F1 - SaT macro F1) is above -0.5 points on clean text
and -1.0 points on corrupted text; paired bootstrap over evaluation units).

Conventions (results/sateval/SATEVAL.md):
- eval data: data/sateval/evalsets/<lang>/<dataset>.jsonl; corrupted variant =
  the `-corrupted-asr-mosesne` files (Moses-noescape, decided by the smoke
  tests against the authors' released numbers);
- scorer: microsplit.sateval.evaluate_sentences with exclude_every_k=10,
  exactly as scripts/sateval/run_repro.py calls it (one joined text per cell);
- thresholds: fixed per model (SaT -sm models: 0.25, as SATEVAL.md uses;
  student: from student.json), never tuned on test data;
- variants: "clean" and "corrupted" are the test-tree default;
  "corrupted" is the ADOPTED corrupted build, which is the sacrene build
  since D19 (docs/STATUS.md; it was the mosesne build under D16, and no
  "corrupted" cell was ever written under that mapping). The builds can
  also be named explicitly ("mosesne", "moses", "sacrene"); every cell
  records its evalset file and sha256;
- aggregation: per-language mean over the available datasets, macro over
  languages (sateval.per_language_score / macro_average).

Evaluation units for the bootstrap: BLOCKS of 10 consecutive gold sentences
(the last block may be shorter).  Block counts (tp, fp, fn) are computed from
the SAME label/prediction character arrays and the SAME exclude_every_k mask
that produce the official F1, so summing the block counts reproduces the
official cell totals exactly (asserted at write time).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np

from . import sateval

__all__ = [
    "BLOCK_SIZE",
    "EXCLUDE_K",
    "CORRUPTED_SUFFIX",
    "PRECISIONS",
    "INT8_PRECISION_ALIASES",
    "INT8_VARIANT_FILES",
    "MAIN_TABLE_LANGS",
    "TOOL_VENVS",
    "TOOL_CONTAMINATION",
    "SystemSpec",
    "parse_system",
    "tool_contamination",
    "tool_info",
    "tool_interpreter",
    "tool_supported_langs",
    "tool_worker_path",
    "ToolSegmenter",
    "CellKey",
    "cell_path",
    "evalset_path",
    "load_sentences",
    "system_boundary_segmenter",
    "block_counts",
    "evaluate_cell",
    "metrics_from_counts",
    "assert_counts_match_official",
    "assert_metrics_match_official",
    "write_cell_json",
    "load_cell_json",
    "sha256_file",
    "log_test_access",
    "check_test_log",
    "log_has_event",
    "atomic_write_json",
    "atomic_write_text",
]

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------

BLOCK_SIZE = 10        # gold sentences per bootstrap block (last may be short)
EXCLUDE_K = 10          # evaluate_sentences exclude_every_k (SATEVAL.md)
CORRUPTED_SUFFIX = "-corrupted-asr-sacrene"   # adopted build: D19 (was mosesne, D16)
SAT_SM_THRESHOLD = 0.25  # fixed threshold of every "-sm" SaT model (SATEVAL.md)

DEFAULT_DATASETS = ["ud", "opus100", "ersatz"]
DEFAULT_VARIANTS = ["clean", "corrupted"]

# int8 ONNX layout from SPEED2_READY.md / scripts/speed2/quantize_sat.py:
# results/speed2/int8/<model>.<variant>.onnx  (variant: pertensor|perchannel|matmul_only)
INT8_ROOT = os.path.join("results", "speed2", "int8")

# fastsat precisions.  int8pc = per-channel dynamic quantization (the
# accuracy winner per SPEED2_READY.md), int8pt = per-tensor.  The old spec
# token `int8` stays an alias of int8pt for old specs; parse_system resolves
# it, the system id names the resolved variant and every cell JSON records
# the resolved variant and file.
PRECISIONS = ("fp32", "int8pc", "int8pt")
INT8_PRECISION_ALIASES = {"int8": "int8pt"}
# spec precision -> quantization variant of the file name
# (scripts/speed2/quantize_sat.py)
INT8_VARIANT_FILES = {"int8pc": "perchannel", "int8pt": "pertensor"}

# The language set of SaT's main-table macro, i.e. of the paper's headline
# numbers: the 85 SaT languages minus the four whose supervised data comes
# from the NLLB fallback only (ceb, jv, mn, yo) -- the 81 train+test
# languages.  This is the harness's own definition (src/microsplit/
# sateval.py): MACRO81_EXCLUDED plus macro_average's default language set,
# verified against the 81 *_f.tex files of wtpsplit's main_table_mean
# (results/sateval/SATEVAL.md, gate G0a).  `--langs all` in the
# final-eval drivers resolves to this list.
MAIN_TABLE_LANGS = [l for l in sateval.LANGS_85
                    if l not in sateval.MACRO81_EXCLUDED]
assert len(MAIN_TABLE_LANGS) == 81, (
    f"expected 81 main-table languages, got {len(MAIN_TABLE_LANGS)}")


# ---------------------------------------------------------------------------
# Common-tool baselines (`tool:<adapter>:<variant>` systems)
# ---------------------------------------------------------------------------

# adapter module (scripts/baselines/adapter_<name>.py, no prefix) -> the venv
# it must run in ("" = the main .venv, i.e. the interpreter of this process;
# otherwise a directory under <repo>/envs/).  Results/baselines/AUDIT.md
# records why ersatz/nnsplit/trankit need their own environments
# (conflicting torch/numpy/onnxruntime pins).
TOOL_VENVS = {
    "pysbd": "",
    "punkt": "",
    "spacy": "",
    "stanza": "",
    "udpipe": "",
    "blingfire": "",
    "syntok": "",
    "segtok": "",
    "razdel": "",
    "anyseg": "",
    "ersatz": "ersatz",
    "nnsplit": "nnsplit",
    "trankit": "trankit",
}

# spec name -> adapter module suffix under scripts/baselines/ (default: the
# spec name itself, i.e. adapter_<name>.py; punkt lives in adapter_nltk_punkt)
TOOL_ADAPTER_MODULES = {
    "punkt": "nltk_punkt",
}


def tool_adapter_module(adapter: str) -> str:
    """The scripts/baselines module name of the adapter (e.g.
    "pysbd" -> "adapter_pysbd", "punkt" -> "adapter_nltk_punkt")."""
    return "adapter_" + TOOL_ADAPTER_MODULES.get(adapter, adapter)

# AUDIT.md contamination notes per (adapter, variant) and language.
# "_default" is the note for every supported language without its own entry.
# UD evalset treebanks per language from data/sateval/evalsets/MANIFEST.json
# (en->GUM, de/fr->GSD, it->ISDT, pl->PDB, ru->Taiga, es->AnCora, tr->IMST).
TOOL_CONTAMINATION = {
    ("pysbd", "default"): {
        "_default": "none - rule-based (Pragmatic Segmenter port, AUDIT.md)"},
    ("punkt", "pretrained"): {
        "_default": "NLTK-distributed Punkt pickles (Kiss & Strunk 2006); "
                    "training corpora per language undocumented - unverified "
                    "(AUDIT.md)"},
    ("punkt", "fit"): {
        "_default": "PunktTrainer fit unsupervised on the evalset treebank's "
                    "own train text (AUDIT.md recipe, fit_punkt.py): "
                    "UD-trained model, test treebank overlap (fit on the UD "
                    "master clone, evalset is UD 2.13)"},
    ("spacy", "sentencizer"): {
        "_default": "no training data - punctuation rules (AUDIT.md)"},
    ("spacy", "senter"): {
        "_default": "spaCy per-language *_sm model; no UD overlap "
                    "(AUDIT.md sources)",
        "en": "trained on OntoNotes 5 (AUDIT.md); eval treebank GUM - no UD "
              "overlap",
        "de": "trained on TIGER (AUDIT.md); eval treebank GSD - no UD overlap",
        "fr": "trained on UD-Sequoia 2.8 (AUDIT.md); eval treebank GSD - no "
              "direct overlap",
        "it": "trained on UD-ISDT 2.8 (AUDIT.md) == eval treebank ISDT - "
              "UD-trained model, test treebank overlap",
        "pl": "trained on UD-PDB 2.8 (AUDIT.md) == eval treebank PDB - "
              "UD-trained model, test treebank overlap",
        "ru": "trained on Nerus (AUDIT.md); eval treebank Taiga - no UD "
              "overlap",
        "es": "trained on UD-AnCora 2.8 (AUDIT.md) == eval treebank AnCora - "
              "UD-trained model, test treebank overlap",
    },
    ("spacy", "pipeline"): None,       # same notes as ("spacy", "senter")
    ("spacy", "xx_sent_ud"): {
        "_default": "senter trained on a UD v2.8 subset (AUDIT.md); no "
                    "overlap with this language's eval treebank",
        "de": "senter trained on UD 2.8 subset incl. German-GSD (AUDIT.md) "
              "== eval treebank GSD - UD-trained model, test treebank overlap",
        "fr": "senter trained on UD 2.8 subset incl. French-GSD (AUDIT.md) == "
              "eval treebank GSD - UD-trained model, test treebank overlap",
        "ru": "senter trained on UD 2.8 subset incl. Russian-Taiga "
              "(AUDIT.md) == eval treebank Taiga - UD-trained model, test "
              "treebank overlap",
    },
    ("stanza", "tokenize"): {
        "_default": "UD-trained stanza tokenizer (AUDIT.md)",
        "en": "combined tokenizer trained on EWT+GUM+GUMReddit+PUD+Pronouns "
              "(AUDIT.md) includes eval treebank GUM - UD-trained model, "
              "test treebank overlap",
        "de": "combined tokenizer trained on GSD (AUDIT.md) == eval treebank "
              "GSD - UD-trained model, test treebank overlap",
        "fr": "combined tokenizer trained on GSD+ParisStories+Rhapsodie+"
              "Sequoia (AUDIT.md) includes eval treebank GSD - UD-trained "
              "model, test treebank overlap",
        "it": "combined tokenizer trained on ISDT+VIT+PoSTWITA+TWITTIRO "
              "(AUDIT.md) includes eval treebank ISDT - UD-trained model, "
              "test treebank overlap",
        "es": "combined tokenizer trained on AnCora+GSD (AUDIT.md) includes "
              "eval treebank AnCora - UD-trained model, test treebank "
              "overlap",
        "pl": "PDB tokenizer (AUDIT.md) == eval treebank PDB - UD-trained "
              "model, test treebank overlap",
        "ru": "SynTagRus tokenizer (AUDIT.md); eval treebank Taiga - same "
              "language, different treebank",
        "tr": "IMST tokenizer (AUDIT.md) == eval treebank IMST - UD-trained "
              "model, test treebank overlap",
    },
    ("udpipe", "tokenize"): {
        "_default": "UD 2.5 model trained solely on the evalset treebank's "
                    "train split (AUDIT.md): UD-trained model, test treebank "
                    "overlap (evalset is UD 2.13; same treebank, later "
                    "release generation)"},
    ("blingfire", "default"): {
        "_default": "pattern-based sbd.bin; no published training corpus - "
                    "unverified (AUDIT.md)"},
    ("syntok", "default"): {
        "_default": "no training data - hand-written rules (AUDIT.md)"},
    ("segtok", "default"): {
        "_default": "no training data - hand-written regexes, latin-script "
                    "oriented (AUDIT.md)"},
    ("razdel", "default"): {
        "_default": "rule-based, tuned to mimic SynTagRus/OpenCorpora/GICRYA/"
                    "RNC segmentation; no trained model (AUDIT.md)"},
    ("anyseg", "default"): {
        "_default": "rules + per-language lists, follows UD conventions; no "
                    "trained model (AUDIT.md)"},
    ("ersatz", "default"): {
        "_default": "documented non-UD training data (AUDIT.md); no UD "
                    "treebank overlap",
        "en": "monolingual model trained on English News Commentary "
              "(AUDIT.md); no UD treebank overlap",
        "de": "monolingual model trained on German NC+Wikipedia (AUDIT.md); "
              "no UD treebank overlap",
        "es": "monolingual model trained on Spanish NC (AUDIT.md); no UD "
              "treebank overlap",
        "fr": "monolingual model trained on French NC+Wikipedia (AUDIT.md); "
              "no UD treebank overlap",
        "it": "default-multilingual model (wmtlangs, AUDIT.md); no UD "
              "treebank overlap",
        "pl": "monolingual model trained on Polish News Crawl+Global Voices"
              "+Wikipedia (AUDIT.md); no UD treebank overlap",
        "ru": "monolingual model trained on Russian NC+Wikipedia (AUDIT.md); "
              "no UD treebank overlap",
        "tr": "monolingual model trained on Turkish Global Voices+Wikipedia"
              "+News Crawl (AUDIT.md); no UD treebank overlap",
    },
    ("nnsplit", "default"): {
        "_default": "byte-level RNN; training corpora undocumented - "
                    "unverified (AUDIT.md)"},
    ("trankit", "sentence_split"): {
        "_default": "UD 2.5 adapter per language (AUDIT.md)",
        "en": "UD 2.5 EWT adapter (AUDIT.md); eval treebank GUM - same "
              "language, different treebank",
        "de": "UD 2.5 GSD adapter (AUDIT.md) == eval treebank GSD - "
              "UD-trained model, test treebank overlap",
        "fr": "UD 2.5 GSD adapter (AUDIT.md) == eval treebank GSD - "
              "UD-trained model, test treebank overlap",
        "it": "UD 2.5 ISDT adapter (AUDIT.md) == eval treebank ISDT - "
              "UD-trained model, test treebank overlap",
        "pl": "UD 2.5 PDB adapter (AUDIT.md) == eval treebank PDB - "
              "UD-trained model, test treebank overlap",
        "ru": "UD 2.5 SynTagRus adapter (AUDIT.md); eval treebank Taiga - "
              "same language, different treebank",
        "es": "UD 2.5 AnCora adapter (AUDIT.md) == eval treebank AnCora - "
              "UD-trained model, test treebank overlap",
        "tr": "UD 2.5 IMST adapter (AUDIT.md) == eval treebank IMST - "
              "UD-trained model, test treebank overlap",
    },
}


def tool_contamination(adapter: str, variant: str, lang: str) -> str:
    """The AUDIT.md contamination note for (tool, variant, language)."""
    table = TOOL_CONTAMINATION.get((adapter, variant))
    if table is None:
        table = TOOL_CONTAMINATION.get((adapter, "senter"))  # spacy pipeline
    if table is None:
        return "no contamination note recorded (see results/baselines/AUDIT.md)"
    return table.get(lang, table["_default"])


# ---------------------------------------------------------------------------
# System specs
# ---------------------------------------------------------------------------

@dataclass
class SystemSpec:
    """One segmenter configuration, parsed from a spec string.

    Specs:
      fastsat:<model>:s<stride>:<fp32|int8pc|int8pt>  -- microsplit.fastinfer.FastSat
           (int8pc/int8pt resolve to results/speed2/int8/<model>.perchannel.onnx
            / <model>.pertensor.onnx built by scripts/speed2/quantize_sat.py;
            the old token int8 is an alias of int8pt, resolved at parse time;
            fp32 uses the HF model_optimized.onnx)
      wtpsplit:<model>                       -- wtpsplit.SaT.split library
           defaults (stride 64, batch 32); the returned generator is consumed
      student:<dir>                          -- dir holds model.onnx plus
           student.json {"config": <S1 config name>, "threshold": <float>};
           inference via microsplit.students.StudentS1
      bytestudent:<dir>                      -- dir holds model.onnx plus
           student.json {"arch": {"dim", "width", "dilations"},
           "receptive_field": int, "threshold": float, ...} (written by
           scripts/student/export_byte_student.py from a Q23 byte-student
           checkpoint); inference runs through the SAME ONNX path as the
           timing harness (students.StudentS3's predict_proba /
           boundary_offsets via byte_student.OnnxByteStudent; the PyTorch
           model is rebuilt from arch ONLY for the window plan - structural
           properties, its weights are never run)
      routed:<dir>                           -- a routed system (D45,
           microsplit.routed.RoutedSegmenter): the dir holds routed.json
           (router rule + cutoff, both models' subdirectory names,
           thresholds and model sha256 values) and two byte-student
           subdirectories, each exactly a bytestudent:<dir> directory;
           every cell's text is routed by the punct_density rule to ONE
           model, which runs through the SAME ONNX path as the
           bytestudent kind (so a routed cell equals bytestudent:<the
           chosen subdirectory> at that model's threshold); each cell
           JSON records the router, the chosen model and both thresholds
      tool:<adapter>:<variant>               -- common-tool baseline via its
           scripts/baselines/adapter_<adapter>.py in the environment AUDIT.md
           assigns to the tool (own venv or the main .venv); the variant is
           the adapter's variant (e.g. tool:pysbd:default, tool:spacy:senter,
           tool:punkt:pretrained).  The tool runs as ONE worker subprocess
           per (tool, language) batch (scripts/final_eval/tool_worker.py);
           texts travel over a pipe, thread caps via --threads.  The system
           id names tool, variant and the tool version read in the tool's
           environment, e.g. tool:pysbd:default:pysbd-0.3.4.
    """

    kind: str                  # fastsat | wtpsplit | student |
                               # bytestudent | routed | tool
    model: str                 # HF model name / student dir / adapter / ""
    stride: int = 64
    precision: str = "fp32"    # resolved: fp32 | int8pc | int8pt (fastsat only)
    extra: dict = field(default_factory=dict)   # student.json / tool fields

    @property
    def variant(self) -> str:
        """The adapter variant of a tool system ("" for other kinds)."""
        return str(self.extra.get("variant", "")) if self.kind == "tool" else ""

    @property
    def system_id(self) -> str:
        if self.kind == "fastsat":
            return f"fastsat:{self.model}:s{self.stride}:{self.precision}"
        if self.kind == "wtpsplit":
            return f"wtpsplit:{self.model}"
        if self.kind == "student":
            return f"student:{self.model}"
        if self.kind == "bytestudent":
            return f"bytestudent:{self.model}"
        if self.kind == "routed":
            return f"routed:{self.model}"
        if self.kind == "tool":
            return f"tool:{self.model}:{self.variant}:{self.extra['version']}"
        raise ValueError(self.kind)

    @property
    def int8_variant(self) -> Optional[str]:
        """The quantization variant of the int8 file (int8pc -> perchannel,
        int8pt -> pertensor); None for fp32."""
        if self.precision == "fp32":
            return None
        return INT8_VARIANT_FILES[self.precision]

    @property
    def threshold(self) -> Optional[float]:
        """The system's fixed threshold for all corpora (None for tools:
        rule/model-based baselines have no decision threshold)."""
        if self.kind == "tool":
            return None
        if self.kind == "routed":
            # a routed system has TWO thresholds (one per model); the
            # cell JSON records the chosen model's, plus both, in its
            # "routed" block (write_cell_json)
            return None
        if self.kind in ("student", "bytestudent"):
            return float(self.extra["threshold"])
        # SaT -sm models: 0.25 (SATEVAL.md; wtpsplit's own default)
        if "-sm" in self.model:
            return SAT_SM_THRESHOLD
        # non-sm SaT models keep the library defaults (0.025 / 0.01)
        from .sat_windows import sat_default_threshold
        return float(sat_default_threshold(self.model))

    def model_files(self) -> List[Path]:
        """Model files whose sha256 is recorded in each cell JSON."""
        files: List[Path] = []
        if self.kind == "fastsat":
            files.append(Path(self._fastsat_onnx()))
        elif self.kind == "wtpsplit":
            # the HF snapshot dir the library resolves to (config + onnx)
            snap = _hf_snapshot_dir(self.model)
            if snap is not None:
                for name in ("model_optimized.onnx", "config.json"):
                    p = snap / name
                    if p.is_file():
                        files.append(p)
        elif self.kind == "student":
            files.append(Path(self.model) / "model.onnx")
            sj = Path(self.model) / "student.json"
            if sj.is_file():
                files.append(sj)
        elif self.kind == "bytestudent":
            files.append(Path(self.model) / "model.onnx")
            sj = Path(self.model) / "student.json"
            if sj.is_file():
                files.append(sj)
        elif self.kind == "routed":
            # both models' files: the cell JSON records every file the
            # routed system may run
            for name in ("clean", "unpunct"):
                sub = Path(self.model) / str(self.extra["models"][name]["dir"])
                files.append(sub / "model.onnx")
                sj = sub / "student.json"
                if sj.is_file():
                    files.append(sj)
        elif self.kind == "tool":
            # the tool's model files are recorded per cell from the worker's
            # ready line (extra["tool_model_files"]), not here: they are
            # per-language and live in the tool's environment
            pass
        return [f for f in files if f.is_file()]

    # -- fastsat helpers ----------------------------------------------------
    def _fastsat_onnx(self) -> str:
        if self.precision == "fp32":
            from .fastinfer import resolve_onnx
            return str(resolve_onnx(self.model))
        # int8: SPEED2_READY.md layout
        # results/speed2/int8/<model>.<pertensor|perchannel>.onnx
        variant = self.int8_variant
        root = Path(os.environ.get("SAT_CASCADE_ROOT", "."))
        p = root / INT8_ROOT / f"{self.model}.{variant}.onnx"
        if not p.is_file():
            raise FileNotFoundError(
                f"int8 ({self.precision}, {variant}) ONNX for {self.model} "
                f"not found at {p}. Per SPEED2_READY.md the int8 exports "
                "live at results/speed2/int8/<model>.<variant>.onnx "
                "(pertensor|perchannel|matmul_only) and are built by "
                "scripts/speed2/quantize_sat.py; run that script (or pass "
                ":fp32) to evaluate this configuration."
            )
        return str(p)


def parse_system(spec: str) -> SystemSpec:
    """Parse `fastsat:<model>:s<stride>:<fp32|int8pc|int8pt>`,
    `wtpsplit:<model>`, `student:<dir>`, `bytestudent:<dir>` or
    `tool:<adapter>:<variant>` or `routed:<dir>`; loads student.json
    for student and bytestudent specs and routed.json (with the model
    sha256 verification of microsplit.routed.load_routed_doc) for routed
    specs.  The old precision token `int8`
    is accepted as an alias of `int8pt` and resolved at parse time, so the
    system id and the cell JSON always name the variant that actually ran.

    For `tool:<adapter>:<variant>` the adapter must exist in TOOL_VENVS and
    declare the variant; the tool version is read ONCE in the tool's own
    environment (a short-lived tool_worker.py --info subprocess) and cached,
    so the system id names the tool, the variant and the version that will
    actually run."""
    parts = spec.split(":")
    if parts[0] == "fastsat":
        if len(parts) != 4 or not parts[2].startswith("s"):
            raise ValueError(
                f"bad fastsat spec {spec!r}: expected "
                "fastsat:<model>:s<stride>:<fp32|int8pc|int8pt>")
        model = parts[1]
        try:
            stride = int(parts[2][1:])
        except ValueError:
            raise ValueError(f"bad stride in {spec!r}: {parts[2]!r}")
        precision = INT8_PRECISION_ALIASES.get(parts[3], parts[3])
        if precision not in PRECISIONS:
            raise ValueError(
                f"bad precision {parts[3]!r} in {spec!r}: expected "
                "fp32|int8pc|int8pt (int8 = alias of int8pt)")
        return SystemSpec("fastsat", model, stride=stride,
                          precision=precision)
    if parts[0] == "wtpsplit":
        if len(parts) != 2:
            raise ValueError(f"bad wtpsplit spec {spec!r}: expected wtpsplit:<model>")
        return SystemSpec("wtpsplit", parts[1])
    if parts[0] == "student":
        if len(parts) != 2:
            raise ValueError(f"bad student spec {spec!r}: expected student:<dir>")
        d = Path(parts[1])
        if not d.is_dir():
            raise FileNotFoundError(f"student dir not found: {d}")
        onnx = d / "model.onnx"
        if not onnx.is_file():
            raise FileNotFoundError(f"no model.onnx in student dir {d}")
        sj = d / "student.json"
        if not sj.is_file():
            raise FileNotFoundError(
                f"no student.json in student dir {d} (needs at least "
                '{"config": <S1 config name>, "threshold": <float>})')
        try:
            extra = json.loads(sj.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON in {sj}: {e}")
        for key in ("config", "threshold"):
            if key not in extra:
                raise ValueError(f"{sj} misses required key {key!r}")
        return SystemSpec("student", parts[1], extra=extra)
    if parts[0] == "bytestudent":
        if len(parts) != 2:
            raise ValueError(
                f"bad bytestudent spec {spec!r}: expected bytestudent:<dir>")
        d = Path(parts[1])
        if not d.is_dir():
            raise FileNotFoundError(f"byte-student dir not found: {d}")
        onnx = d / "model.onnx"
        if not onnx.is_file():
            raise FileNotFoundError(f"no model.onnx in byte-student dir {d}")
        sj = d / "student.json"
        if not sj.is_file():
            raise FileNotFoundError(
                f"no student.json in byte-student dir {d} (needs arch, "
                "receptive_field, threshold; written by scripts/student/"
                "export_byte_student.py)")
        try:
            extra = json.loads(sj.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON in {sj}: {e}")
        for key in ("arch", "receptive_field", "threshold"):
            if key not in extra:
                raise ValueError(f"{sj} misses required key {key!r}")
        arch = extra["arch"]
        if not isinstance(arch, dict) or not {
                "dim", "width", "dilations"} <= set(arch):
            raise ValueError(
                f"{sj}: 'arch' must hold dim, width and dilations "
                f"(the ByteFC keys), got {arch!r}")
        return SystemSpec("bytestudent", parts[1], extra=extra)
    if parts[0] == "routed":
        if len(parts) != 2:
            raise ValueError(
                f"bad routed spec {spec!r}: expected routed:<dir>")
        d = Path(parts[1])
        if not d.is_dir():
            raise FileNotFoundError(f"routed dir not found: {d}")
        from .routed import load_routed_doc

        # load_routed_doc validates routed.json (format, router kind and
        # cutoff, both models) and refuses a recorded sha256 that does
        # not match a model file
        doc = load_routed_doc(d)
        models = doc["models"]
        return SystemSpec(
            "routed", parts[1],
            extra={
                "router": dict(doc["router"]),
                "thresholds": {n: float(models[n]["threshold"])
                               for n in ("clean", "unpunct")},
                "models": {n: {"dir": str(models[n]["dir"])}
                           for n in ("clean", "unpunct")},
            })
    if parts[0] == "tool":
        if len(parts) != 3 or not parts[1] or not parts[2]:
            raise ValueError(
                f"bad tool spec {spec!r}: expected tool:<adapter>:<variant> "
                "(e.g. tool:pysbd:default, tool:spacy:senter)")
        adapter, variant = parts[1], parts[2]
        if adapter not in TOOL_VENVS:
            raise ValueError(
                f"unknown tool adapter {adapter!r}: expected one of "
                f"{sorted(TOOL_VENVS)}")
        info = tool_info(adapter)
        if variant not in info["variants"]:
            raise ValueError(
                f"unknown variant {variant!r} of tool {adapter!r}: "
                f"adapter declares {info['variants']}")
        return SystemSpec(
            "tool", adapter,
            extra={"variant": variant, "versions": dict(info["versions"]),
                   "version": info["version"],
                   "interpreter": info["interpreter"], "venv": info["venv"]})
    raise ValueError(
        f"unknown system kind {parts[0]!r} in {spec!r}: expected "
        "fastsat:... | wtpsplit:... | student:... | tool:<adapter>:<variant>")


# ---------------------------------------------------------------------------
# HF snapshot helper (model file hashing for wtpsplit systems)
# ---------------------------------------------------------------------------

def _hf_snapshot_dir(model: str) -> Optional[Path]:
    """Local HF snapshot dir of `segment-any-text/<model>`, if cached."""
    cache = Path(os.environ.get("HF_HUB_CACHE")
                 or os.path.expanduser("~/.cache/huggingface/hub"))
    d = cache / f"models--segment-any-text--{model}"
    refs = d / "refs" / "main"
    if not refs.is_file():
        return None
    rev = refs.read_text().strip()
    snap = d / "snapshots" / rev
    return snap if snap.is_dir() else None


# ---------------------------------------------------------------------------
# Common-tool baselines: worker subprocess management
# ---------------------------------------------------------------------------

def _repo_root() -> Path:
    root = os.environ.get("SAT_CASCADE_ROOT")
    if root:
        return Path(root)
    return Path(__file__).resolve().parents[2]


def tool_worker_path() -> Path:
    return _repo_root() / "scripts" / "final_eval" / "tool_worker.py"


def tool_interpreter(adapter: str) -> str:
    """The interpreter of the environment AUDIT.md assigns to the tool:
    the main .venv's python (this process) or envs/<venv>/bin/python."""
    venv = TOOL_VENVS[adapter]
    if not venv:
        return sys.executable
    p = _repo_root() / "envs" / venv / "bin" / "python"
    if not p.is_file():
        raise FileNotFoundError(
            f"tool {adapter!r} runs in venv {venv!r} but {p} does not exist "
            "(see results/baselines/AUDIT.md 'Install commands')")
    return str(p)


_tool_info_cache: dict = {}


def tool_info(adapter: str) -> dict:
    """Tool metadata read in the tool's own environment: name, the versions
    of the packages that make up the tool, the primary version (used in the
    system id) and the adapter's variants.  One short-lived
    `tool_worker.py --info` subprocess per adapter (cached)."""
    if adapter in _tool_info_cache:
        return _tool_info_cache[adapter]
    proc = subprocess.run(
        [tool_interpreter(adapter), str(tool_worker_path()),
         "--adapter", tool_adapter_module(adapter), "--info"],
        capture_output=True, text=True, encoding="utf-8", timeout=600,
        cwd=str(_repo_root()))
    if proc.returncode != 0:
        raise RuntimeError(
            f"tool_worker --info for {adapter!r} failed "
            f"(exit {proc.returncode}): {(proc.stderr or '').strip()[-500:]}")
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    info["interpreter"] = tool_interpreter(adapter)
    info["venv"] = TOOL_VENVS[adapter] or "main"
    _tool_info_cache[adapter] = info
    return info


_tool_langs_cache: dict = {}


def tool_supported_langs(adapter: str, variant: str,
                          bench_langs: Sequence[str] = sateval.LANGS_85,
                          ) -> List[str]:
    """The benchmark languages the tool supports, determined BY THE TOOL
    (the adapter probes its own language registry/model cache inside the
    tool's environment).  One short-lived `tool_worker.py --langs`
    subprocess per (adapter, variant) (cached)."""
    key = (adapter, variant, tuple(bench_langs))
    if key in _tool_langs_cache:
        return list(_tool_langs_cache[key])
    proc = subprocess.run(
        [tool_interpreter(adapter), str(tool_worker_path()),
         "--adapter", tool_adapter_module(adapter), "--langs", "--variant", variant,
         "--bench-langs", ",".join(bench_langs)],
        capture_output=True, text=True, encoding="utf-8", timeout=1800,
        cwd=str(_repo_root()))
    if proc.returncode != 0:
        raise RuntimeError(
            f"tool_worker --langs for {adapter}/{variant} failed "
            f"(exit {proc.returncode}): {(proc.stderr or '').strip()[-500:]}")
    langs = json.loads(proc.stdout.strip().splitlines()[-1])["langs"]
    _tool_langs_cache[key] = langs
    return list(langs)


class ToolSegmenter:
    """One worker subprocess per (tool, language) batch.

    The worker (scripts/final_eval/tool_worker.py) runs in the tool's own
    environment, imports the adapter and answers one JSON line per request
    over stdin/stdout (texts travel through the pipe, never the command
    line).  The worker returns the adapter's raw offsets in the smoke
    protocol's semantics (position after the last non-whitespace character
    of each segment -- `microsplit.ud_text.segments_to_offsets`); this class
    converts them to the official label positions exactly like the fastsat
    and student kinds (offsets_to_label_positions).
    """

    STARTUP_TIMEOUT = 1800   # trankit model loads are slow on a loaded CPU

    def __init__(self, adapter: str, variant: str, lang: str,
                 threads: int, versions: Optional[dict] = None):
        self.adapter = adapter
        self.variant = variant
        self.lang = lang
        self.threads = threads
        self.proc = subprocess.Popen(
            [tool_interpreter(adapter), str(tool_worker_path()),
             "--adapter", tool_adapter_module(adapter),
             "--variant", variant,
             "--lang", lang, "--threads", str(threads)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1,
            cwd=str(_repo_root()))
        ready = self._readline(self.STARTUP_TIMEOUT)
        rec = json.loads(ready)
        if "error" in rec:
            self.close()
            raise RuntimeError(
                f"tool {adapter}/{variant} worker failed for language "
                f"{lang!r}: {rec['error']}")
        self.ready = rec
        self.pid = rec.get("pid")
        self.versions = dict(rec.get("versions") or versions or {})
        # model files of THIS language, reported by the worker (may be empty
        # for rule-based tools); the driver hashes them into the cell JSON
        self.model_files = list(rec.get("model_files") or [])

    def _readline(self, timeout: Optional[float] = None) -> str:
        # single in-flight request per worker -> blocking readline is fine;
        # for the startup line a timeout catches a hung tool import
        if timeout is None:
            line = self.proc.stdout.readline()
            if not line:
                self.close()
                raise RuntimeError(
                    f"tool {self.adapter} worker died "
                    f"(exit {self.proc.poll()})")
            return line
        import threading
        result: list = []

        def reader():
            result.append(self.proc.stdout.readline())

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t.join(timeout)
        if not result:
            self.close()
            raise RuntimeError(
                f"tool {self.adapter}/{self.variant} worker for language "
                f"{self.lang!r} did not become ready within {timeout}s")
        if not result[0]:
            raise RuntimeError(
                f"tool {self.adapter} worker died during startup "
                f"(exit {self.proc.poll()})")
        return result[0]

    def raw_offsets(self, text: str) -> List[int]:
        """The adapter's offsets in smoke semantics (after the last
        non-whitespace character of each predicted segment)."""
        self.proc.stdin.write(json.dumps({"text": text}) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self._readline())
        if "error" in resp:
            self.close()
            raise RuntimeError(
                f"tool {self.adapter}/{self.variant} failed on language "
                f"{self.lang!r}: {resp['error']}")
        return [int(o) for o in resp["offsets"]]

    def __call__(self, text: str) -> List[int]:
        """Official label positions (same convention as the SaT kinds)."""
        return offsets_to_label_positions(text, self.raw_offsets(text))

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        try:
            self.proc.stdout.close()
        except OSError:
            pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Cell addressing / data
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CellKey:
    lang: str
    dataset: str
    variant: str

    @property
    def name(self) -> str:
        return f"{self.dataset}__{self.variant}"


def dataset_filename(dataset: str, variant: str) -> str:
    if variant == "clean":
        return f"{dataset}.jsonl"
    if variant == "corrupted":
        # the adopted build (D19: sacrene); "mosesne"/"moses"/"sacrene"
        # name a build explicitly
        return f"{dataset}{CORRUPTED_SUFFIX}.jsonl"
    if variant == "mosesne":
        return f"{dataset}-corrupted-asr-mosesne.jsonl"
    if variant == "moses":
        return f"{dataset}-corrupted-asr-moses.jsonl"
    if variant == "sacrene":
        return f"{dataset}-corrupted-asr-sacrene.jsonl"
    raise ValueError(
        f"unknown variant {variant!r}: expected clean|corrupted|"
        "mosesne|moses|sacrene")


def evalset_path(root: Path, lang: str, dataset: str, variant: str) -> Path:
    return Path(root) / lang / dataset_filename(dataset, variant)


def cell_path(out_root: Path, system_id: str, key: CellKey) -> Path:
    return Path(out_root) / system_id / key.lang / f"{key.name}.json"


def load_sentences(path: Path) -> List[str]:
    sents = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                sents.append(json.loads(line))
    return sents


# ---------------------------------------------------------------------------
# System construction
# ---------------------------------------------------------------------------

def _load_onnx_byte_student(student_dir, threads: int, sj: dict | None = None):
    """OnnxByteStudent over a byte-student directory's student.json -
    the bytestudent kind's construction, shared with the routed kind so
    a routed model runs through EXACTLY the bytestudent: path (same
    class, same window plan, same files)."""
    from .byte_student import (ByteStudentConfig, OnnxByteStudent,
                               build_model)
    from .model import MicroSplit

    if sj is None:
        sj = json.loads((Path(student_dir) / "student.json")
                        .read_text(encoding="utf-8"))
    arch = dict(sj["arch"])
    cfg = ByteStudentConfig.from_dict({
        **arch, "name": str(sj.get("name", "bytestudent")),
        "variant": str(sj.get("variant", "res")),
        "threshold": float(sj["threshold"])})
    model = build_model(cfg, seed=0)
    declared = int(sj["receptive_field"])
    actual = int(model.receptive_field())
    if actual != declared:
        raise ValueError(
            f"student.json declares receptive field {declared} but "
            f"arch {arch} rebuilds to {actual}; refusing to run a "
            "student whose metadata does not match its architecture")
    ms = MicroSplit(model, threshold=float(cfg.threshold))
    return OnnxByteStudent(ms, Path(student_dir) / "model.onnx",
                           threads=threads)


def system_boundary_segmenter(spec: SystemSpec, threads: int,
                              lang: Optional[str] = None,
                              ) -> Callable[[str], List[int]]:
    """Build a `text -> boundary positions` callable for the spec.

    The returned positions are in the OFFICIAL scorer's label convention:
    the boundary label of a predicted segment sits at the segment's cumsum
    position (sateval.evaluate_sentences sets predictions[cumsum] = 1),
    i.e. at the FIRST character of the next segment with the separator
    charged to the preceding segment -- exactly the positions the gold
    labels use (sateval.get_labels).

    ``lang`` is required for (and only used by) ``tool:`` systems: each tool
    is served by ONE worker subprocess per (tool, language) batch, so the
    driver must pass the cell's language and close the segmenter when the
    language changes (ToolSegmenter.close).  The existing kinds ignore it.
    """
    if spec.kind == "tool":
        if not lang:
            raise ValueError(
                "tool: systems need the cell's language "
                "(system_boundary_segmenter(..., lang=...))")
        return ToolSegmenter(spec.model, spec.variant, lang,
                             threads=threads, versions=spec.extra.get("versions"))

    if spec.kind == "wtpsplit":
        from wtpsplit import SaT
        sat = SaT(spec.model)
        try:
            import torch
            torch.set_num_threads(int(threads))
        except Exception:
            pass

        def seg(text: str) -> List[int]:
            # library defaults (stride 64, batch 32); consume the generator
            segments = list(sat.split(text, threshold=spec.threshold,
                                      verbose=False))
            if "".join(segments) != text:
                segments = sateval.reconstruct_sentences(text, segments)
            # official label positions == cumsum of the segment lengths
            return [int(x) for x in np.cumsum(
                [len(s) for s in segments])]
        return seg

    if spec.kind == "fastsat":
        from .fastinfer import FastSat
        fs = FastSat(spec.model, onnx_path=spec._fastsat_onnx(),
                     threads=threads, stride=spec.stride,
                     threshold=spec.threshold)

        def seg(text: str) -> List[int]:
            return offsets_to_label_positions(text,
                                              fs.boundary_offsets(text))
        return seg

    if spec.kind == "student":
        from .students import S1_CONFIGS, StudentS1
        cfg_name = spec.extra["config"]
        if cfg_name not in S1_CONFIGS:
            raise ValueError(
                f"unknown S1 config {cfg_name!r} in student.json; "
                f"known: {sorted(S1_CONFIGS)}")
        # copy, never mutate the module-global S1_CONFIGS entry: two students
        # built with different thresholds must not leak state into each
        # other or into later runs
        cfg = replace(S1_CONFIGS[cfg_name],
                      threshold=float(spec.extra["threshold"]))
        student = StudentS1(cfg, Path(spec.model) / "model.onnx",
                            threads=threads)
        # StudentS1.boundary_offsets returns a set for single strings
        def seg(text: str) -> List[int]:
            return offsets_to_label_positions(text,
                                              student.boundary_offsets(text))
        return seg

    if spec.kind == "bytestudent":
        # the SAME ONNX inference path as the timing harness: StudentS3's
        # predict_proba/boundary_offsets (inherited by OnnxByteStudent).
        # The PyTorch model is rebuilt from student.json's arch ONLY to
        # give MicroSplit its structural margins (receptive field ->
        # safe/inf_win/window plan); its random weights are never run,
        # the ONNX session does all inference.  The construction is
        # shared with the routed kind (_load_onnx_byte_student), so a
        # routed model runs through exactly this path.
        # spec.extra (student.json as parsed, possibly with the threshold
        # overridden, as threshold_sweep's check does) - not the file again
        student = _load_onnx_byte_student(Path(spec.model), threads,
                                          sj=spec.extra)

        def seg(text: str) -> List[int]:
            return offsets_to_label_positions(text,
                                              student.boundary_offsets(text))
        return seg

    if spec.kind == "routed":
        # D45: the routed system delegates each cell's text to ONE of
        # its two byte students, chosen by the punct_density rule of
        # routed.json (microsplit.routed.RoutedSegmenter).  Each model
        # runs through EXACTLY the bytestudent path (same construction,
        # same files, its own student.json threshold), so a routed cell
        # equals bytestudent:<the chosen subdirectory>.  The model the
        # router chose is recorded on the spec and lands in the cell
        # JSON (write_cell_json's "routed" block).
        from .routed import RoutedSegmenter

        def factory(subdir, _threads, _threshold=None):
            # the subdirectory's own student.json threshold is the one
            # the bytestudent path runs; load_routed_doc verified it
            # against routed.json's record
            return _load_onnx_byte_student(subdir, _threads)

        rs = RoutedSegmenter(spec.model, threads=threads,
                             model_factory=factory)

        def seg(text: str) -> List[int]:
            name = rs.route(text)
            spec.extra["routed_last_choice"] = name
            return offsets_to_label_positions(
                text, rs.boundary_offsets(text))
        return seg

    raise ValueError(spec.kind)


def offsets_to_label_positions(text: str, raw_offsets) -> List[int]:
    """FastSat/Student offsets (position AFTER the last non-whitespace
    character of each predicted segment) -> official label positions.

    wtpsplit's ``indices_to_sentences`` attaches the whitespace run after
    a boundary character to the LEFT segment, so the segment's cumsum
    position (the official prediction label) is the first character of the
    NEXT segment: skip the whitespace run following each raw offset.  The
    final segment always ends at ``len(text)`` (the last cumsum equals
    len(text), masked out by evaluate_sentences' last-position rule but
    needed for the exact re-segmentation).
    """
    n = len(text)
    out = set()
    for o in sorted(set(int(x) for x in raw_offsets)):
        j = o
        while j < n and text[j].isspace():
            j += 1
        out.add(j)
    out.add(n)
    return sorted(o for o in out if 0 < o <= n)


# ---------------------------------------------------------------------------
# Official scoring with per-block counts
# ---------------------------------------------------------------------------

def _char_arrays(lang: str, sentences: Sequence[str],
                 predicted_offsets: Sequence[int]):
    """Labels and prediction arrays of the official metric path
    (sateval.get_labels + cumsum of predicted segment lengths), BEFORE the
    exclude_every_k mask."""
    labels = sateval.get_labels(lang, sentences)
    predictions = np.zeros_like(labels)
    # a predicted boundary at end-offset i is the label at position i
    # (evaluate_sentences sets predictions[cumsum(len)] = 1 where cumsum is
    # exactly the end offset of each predicted segment)
    offs = np.asarray(sorted(set(int(o) for o in predicted_offsets)), dtype=np.int64)
    keep = (offs >= 0) & (offs < len(predictions))
    predictions[offs[keep]] = 1
    return labels, predictions


def _exclude_mask(labels: np.ndarray, exclude_every_k: int) -> np.ndarray:
    """The keep-mask of evaluate_sentences' exclude_every_k branch."""
    mask = np.ones_like(labels, dtype=bool)
    if exclude_every_k > 0:
        true_ends = np.where(labels == 1)[0]
        remove = true_ends[exclude_every_k - 1::exclude_every_k]
        mask[remove] = False
        mask[-1] = False   # last position always excluded
    return mask


def block_counts(lang: str, sentences: Sequence[str],
                 predicted_offsets: Sequence[int],
                 block_size: int = BLOCK_SIZE,
                 exclude_every_k: int = EXCLUDE_K) -> dict:
    """Official per-cell counts plus per-block (tp, fp, fn).

    Blocks are `block_size` consecutive gold sentences (the last may be
    shorter).  A character position p belongs to the block of the gold
    sentence that starts at or before p; positions inside the separator
    after sentence i belong to sentence i's block.  The boundary LABEL of
    sentence i, however, sits (official get_labels convention: the
    separator is charged to the preceding sentence) at the FIRST character
    of sentence i+1, so it is counted in sentence i+1's block -- at a
    block edge the last gold boundary of a block lands in the NEXT block.
    Predicted positions use the same convention, so both systems' block
    counts charge identical positions to identical blocks and the paired
    difference is unbiased.  All positions masked out by exclude_every_k
    are excluded from every block.

    The returned per-block counts sum exactly to the totals behind
    evaluate_sentences' official F1 (asserted by the caller via
    `assert_counts_match_official` and
    `assert_metrics_match_official`).
    """
    separator = sateval.separator_for(lang)
    # char start of every gold sentence inside the joined text
    starts = np.cumsum(np.concatenate(
        [[0], [len(s) + len(separator) for s in sentences[:-1]]]))
    starts = np.asarray(starts, dtype=np.int64)
    labels, predictions = _char_arrays(lang, sentences, predicted_offsets)
    mask = _exclude_mask(labels, exclude_every_k)
    n_positions = len(labels)

    # sentence index of every char position: positions before the first
    # sentence start (none, starts[0]==0) belong to sentence 0; position p in
    # the separator after sentence i belongs to sentence i.
    sent_idx = np.searchsorted(starts, np.arange(n_positions),
                               side="right") - 1
    sent_idx = np.clip(sent_idx, 0, len(sentences) - 1)
    block_idx = sent_idx // block_size

    active = mask  # positions kept by the exclude mask
    tp = (labels == 1) & (predictions == 1)
    fp = (labels == 0) & (predictions == 1)
    fn = (labels == 1) & (predictions == 0)

    n_blocks = (len(sentences) + block_size - 1) // block_size
    blocks = []
    for b in range(n_blocks):
        sel = active & (block_idx == b)
        blocks.append({
            "block": b,
            "first_sentence": b * block_size,
            "n_sentences": int(min(block_size, len(sentences) - b * block_size)),
            "tp": int(np.count_nonzero(sel & tp)),
            "fp": int(np.count_nonzero(sel & fp)),
            "fn": int(np.count_nonzero(sel & fn)),
        })
    return {
        "labels": labels,
        "predictions": predictions,
        "mask": mask,
        "blocks": blocks,
        "starts": starts,
    }


def counts_from_arrays(labels, predictions, mask):
    tp = int(np.count_nonzero(mask & (labels == 1) & (predictions == 1)))
    fp = int(np.count_nonzero(mask & (labels == 0) & (predictions == 1)))
    fn = int(np.count_nonzero(mask & (labels == 1) & (predictions == 0)))
    return tp, fp, fn


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2 * tp) / denom if denom > 0 else 0.0


def metrics_from_counts(tp: int, fp: int, fn: int) -> tuple:
    """(f1, precision, recall) from (tp, fp, fn), with the official
    zero_division=0 semantics of sateval._binary_prf (0.0 on empty
    denominators)."""
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    return f1_from_counts(tp, fp, fn), precision, recall


def assert_metrics_match_official(blocks, f1, precision, recall,
                                  tol: float = 1e-12) -> None:
    """Write-time check against the official scorer itself: F1, precision
    and recall recomputed from the SUMMED per-block counts must equal the
    values sateval.evaluate_sentences returned for the same cell (the
    blocks and the official score must come from the same label and
    prediction arrays)."""
    tp = sum(b["tp"] for b in blocks)
    fp = sum(b["fp"] for b in blocks)
    fn = sum(b["fn"] for b in blocks)
    f1_b, prec_b, rec_b = metrics_from_counts(tp, fp, fn)
    assert abs(f1_b - float(f1)) <= tol, (
        f"block-sum F1 {f1_b!r} != official F1 from evaluate_sentences "
        f"{float(f1)!r}")
    assert abs(prec_b - float(precision)) <= tol, (
        f"block-sum precision {prec_b!r} != official precision from "
        f"evaluate_sentences {float(precision)!r}")
    assert abs(rec_b - float(recall)) <= tol, (
        f"block-sum recall {rec_b!r} != official recall from "
        f"evaluate_sentences {float(recall)!r}")


def assert_counts_match_official(lang, sentences, predicted_offsets,
                                  blocks, exclude_every_k=EXCLUDE_K):
    """Sum of per-block counts == official totals (the ones behind
    evaluate_sentences' F1)."""
    labels, predictions = _char_arrays(lang, sentences, predicted_offsets)
    mask = _exclude_mask(labels, exclude_every_k)
    tp, fp, fn = counts_from_arrays(labels, predictions, mask)
    btp = sum(b["tp"] for b in blocks)
    bfp = sum(b["fp"] for b in blocks)
    bfn = sum(b["fn"] for b in blocks)
    assert (btp, bfp, bfn) == (tp, fp, fn), (
        f"block counts {(btp, bfp, bfn)} != official totals {(tp, fp, fn)}")


# ---------------------------------------------------------------------------
# Cell evaluation
# ---------------------------------------------------------------------------

def evaluate_cell(lang: str, sentences: Sequence[str],
                   segmenter: Callable[[str], List[int]],
                   threshold: Optional[float],
                   block_size: int = BLOCK_SIZE,
                   exclude_every_k: int = EXCLUDE_K) -> dict:
    """Run the segmenter on the joined cell text, score officially, compute
    per-block counts, verify they sum to the official totals, and verify
    that F1, precision and recall from the summed block counts equal the
    values returned by sateval.evaluate_sentences (write-time check).

    ``segmenter`` returns boundary positions in the official label
    convention (cumsum of the predicted segment lengths; the final position
    ``len(text)`` may or may not be included -- it is masked out by the
    scorer's last-position rule either way).

    ``threshold`` is the system's fixed decision threshold (None for
    threshold-free tool baselines; recorded as null in the cell JSON).
    """
    separator = sateval.separator_for(lang)
    text = separator.join(sentences)

    t0 = time.perf_counter()
    positions = segmenter(text)
    elapsed = time.perf_counter() - t0
    positions = sorted(set(int(o) for o in positions))
    # the final cumsum position len(text) completes the re-segmentation but
    # is never a scored boundary; strip a leading 0 (empty first segment)
    positions = [p for p in positions if 0 < p <= len(text)]
    if not positions or positions[-1] != len(text):
        positions = sorted(set(positions) | {len(text)})

    # predictions as segments for the OFFICIAL scorer call
    predicted_sentences = _segments_from_positions(text, positions)

    # official score, exactly as run_repro.py computes it
    f1, info = sateval.evaluate_sentences(
        lang, sentences, predicted_sentences, exclude_every_k=exclude_every_k)

    # per-block counts from the same label/prediction arrays
    bc = block_counts(lang, sentences, positions, block_size=block_size,
                      exclude_every_k=exclude_every_k)
    assert_counts_match_official(lang, sentences, positions, bc["blocks"],
                                 exclude_every_k=exclude_every_k)
    # write-time check of F1/precision/recall against the official scorer
    # itself (not just our reimplementation of its arrays)
    assert_metrics_match_official(bc["blocks"], f1,
                                   info["precision"], info["recall"])

    return {
        "f1": float(f1),
        "precision": float(info["precision"]),
        "recall": float(info["recall"]),
        "n_sentences": len(sentences),
        "n_chars": len(text),
        "predicted_offsets": positions,
        "blocks": bc["blocks"],
        "seconds": elapsed,
        "threshold": None if threshold is None else float(threshold),
    }


def _segments_from_positions(text: str, positions: Sequence[int]) -> List[str]:
    """Exact re-segmentation of `text` cut at the given cumsum positions
    (official label convention: position p ends a segment at text[:p])."""
    out = []
    prev = 0
    for o in sorted(set(int(x) for x in positions)):
        if o <= prev or o > len(text):
            raise ValueError(f"position {o} out of range (prev {prev}, len {len(text)})")
        out.append(text[prev:o])
        prev = o
    if prev != len(text):
        out.append(text[prev:])
    # de-dup guard: ''.join(out) == text by construction
    assert "".join(out) == text
    return out


# ---------------------------------------------------------------------------
# Cell JSON I/O (atomic)
# ---------------------------------------------------------------------------

def atomic_write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text (e.g. the markdown report)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_cell_json(path: Path, *, spec_str: str, system: SystemSpec,
                    key: CellKey, result: dict, evalset: Path,
                    extra: Optional[dict] = None) -> None:
    model_files = {}
    for f in system.model_files():
        try:
            model_files[str(f)] = {"sha256": sha256_file(f),
                                   "bytes": f.stat().st_size}
        except OSError as e:
            model_files[str(f)] = {"error": str(e)}
    doc = {
        "system": spec_str,
        "system_id": system.system_id,
        "lang": key.lang,
        "dataset": key.dataset,
        "variant": key.variant,
        "threshold": result["threshold"],
        "evalset": str(evalset),
        "evalset_sha256": sha256_file(evalset) if Path(evalset).is_file() else None,
        "n_sentences": result["n_sentences"],
        "n_chars": result["n_chars"],
        "f1": result["f1"],
        "precision": result["precision"],
        "recall": result["recall"],
        "seconds": result["seconds"],
        "exclude_every_k": EXCLUDE_K,
        "block_size": BLOCK_SIZE,
        "model_files": model_files,
        "predicted_offsets": result["predicted_offsets"],
        "blocks": result["blocks"],
    }
    if system.kind == "routed":
        # the routed system's per-cell metadata: the router rule, the
        # model the router chose for THIS cell's text and both models'
        # thresholds (a routed cell is one model's bytestudent cell;
        # "threshold" names the chosen model's)
        chosen = system.extra.get("routed_last_choice")
        doc["routed"] = {
            "router": dict(system.extra["router"]),
            "chosen_model": chosen,
            "thresholds": dict(system.extra["thresholds"]),
            "models": {n: dict(system.extra["models"][n])
                       for n in system.extra["models"]},
        }
        if chosen is not None:
            doc["threshold"] = float(system.extra["thresholds"][chosen])
    if system.kind == "fastsat":
        # resolved precision, int8 variant and ONNX file actually evaluated
        # (names the variant even when the spec used the old `int8` alias).
        # `precision` stays the cell's precision METRIC.
        doc["model_precision"] = system.precision
        doc["int8_variant"] = system.int8_variant
        doc["onnx_file"] = str(system._fastsat_onnx())
    if extra:
        doc.update(extra)
    atomic_write_json(path, doc)


def load_cell_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Test-set access log (one logged test evaluation per configuration)
# ---------------------------------------------------------------------------
# The REAL log is results/final/TEST_LOG.jsonl (run_eval.REAL_TEST_LOG): it
# records every evaluation that reads the real test tree
# (data/sateval/evalsets).  A run appends an `event: "start"` line BEFORE
# evaluating a cell (the intent, so an interrupted run leaves a trace) and
# an `event: "done"` line after the cell JSON is written (with the
# result's F1 and the output path).  Every line records the evalset file's
# sha256 and the git commit the evaluation ran at.  A legacy line without
# `event` counts as `done`.


def _iter_test_log(log_path: Path):
    """Yield the parsed JSON records of a test-access log; a missing file
    and unparsable lines yield nothing."""
    if not Path(log_path).is_file():
        return
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def check_test_log(log_path: Path, system_id: str, key: CellKey,
                   rerun_reason: Optional[str],
                   evalset_sha256: Optional[str] = None) -> None:
    """Refuse if `system_id` already has an entry for this cell, unless a
    rerun reason is given.  Any entry counts -- a completed evaluation
    (`event: done`; legacy lines without `event` count as done) as well as
    an unfinished `start`.  A logged `evalset_sha256` that differs from the
    current evalset file's hash is reported in the error message (the same
    cell name was evaluated on a different evalset build)."""
    if rerun_reason:
        return
    cell_name = f"{key.lang}/{key.name}"
    for rec in _iter_test_log(log_path):
        if rec.get("system_id") != system_id or rec.get("cell") != cell_name:
            continue
        event = rec.get("event", "done")
        state = ("started but not finished" if event == "start"
                 else "already logged")
        sha_note = ""
        logged_sha = rec.get("evalset_sha256")
        if (evalset_sha256 is not None and logged_sha is not None
                and logged_sha != evalset_sha256):
            sha_note = (f"; the logged evalset_sha256 {logged_sha} differs "
                        f"from the current evalset file's {evalset_sha256} "
                        "(a different evalset build was evaluated under "
                        "this cell name)")
        raise SystemExit(
            f"REFUSING to re-evaluate test cell {cell_name} for system "
            f"{system_id}: {state} at {rec.get('timestamp')}{sha_note} "
            "(research standard: evaluate each final configuration on "
            "test once). Pass '--rerun-reason \"...\"' to override; the "
            "reason is logged.")


def log_has_event(log_path: Path, system_id: str, key: CellKey,
                  event: str = "done") -> bool:
    """True if the log holds an entry with this `event` for (system_id,
    cell); a legacy line without `event` counts as `done`."""
    cell_name = f"{key.lang}/{key.name}"
    for rec in _iter_test_log(log_path):
        if (rec.get("system_id") == system_id
                and rec.get("cell") == cell_name
                and rec.get("event", "done") == event):
            return True
    return False


def log_test_access(log_path: Path, *, system_id: str, spec: str,
                    key: CellKey, git_commit: str, command_line: str,
                    event: str = "done",
                    evalset_sha256: Optional[str] = None,
                    f1: Optional[float] = None,
                    output_path: Optional[str] = None,
                    rerun_reason: Optional[str] = None) -> None:
    """Append one JSON line per test-log event of a test cell:
    `event="start"` before the evaluation (the intent) and `event="done"`
    after the cell JSON was written, with the result's F1 and the output
    path.  Every line records the evalset file's sha256 and the git
    commit."""
    rec = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "event": event,
        "system_id": system_id,
        "spec": spec,
        "cell": f"{key.lang}/{key.name}",
        "git_commit": git_commit,
        "command_line": command_line,
        "evalset_sha256": evalset_sha256,
    }
    if f1 is not None:
        rec["f1"] = float(f1)
    if output_path is not None:
        rec["output_path"] = output_path
    if rerun_reason:
        rec["rerun_reason"] = rerun_reason
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

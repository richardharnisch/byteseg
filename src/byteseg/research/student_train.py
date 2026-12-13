"""Shared helpers of the byte-student trainer.

- :func:`make_lr_lambda`: the learning-rate schedule (linear warm-up, then
  cosine or linear decay to 0) for ``torch.optim.lr_scheduler.LambdaLR``.
- :func:`ud_treebank_for_lang`: the UD v2.13 treebank SaT's benchmark uses
  for a language (wtpsplit's language_info.csv), which decides the gold
  training sentences (scripts/2_labels/build_training_data.py) and the dev
  split the trainer selects checkpoints on (byte_student.load_dev_pack).
- :func:`_preprocess_sentence_fn` and :func:`_sentence_end_offsets`: SaT's
  sentence preprocessing and the joined-text gold offsets of a dev pack.
"""
from __future__ import annotations

import math
from pathlib import Path

from . import views as views_module


def make_lr_lambda(warmup: int, total: int, schedule: str = "cosine"):
    """LambdaLR factor: linear warm-up then cosine/linear decay to 0.

    warmup == 0 -> no warm-up.  total <= warmup -> the decay leg is
    empty (t is clamped to [0, 1], so the factor drops to 0 one step
    after the warm-up)."""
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


UD_ROOT_DEFAULT = Path(__file__).resolve().parents[3] / \
    "data" / "sateval" / "external" / "ud" / "v2.13"
LANGUAGE_INFO_DEFAULT = Path(__file__).resolve().parents[3] / \
    "data" / "sateval" / "wtpsplit_repo" / "wtpsplit" / "data" / \
    "language_info.csv"


def ud_treebank_for_lang(lang: str,
                         language_info_path: Path = LANGUAGE_INFO_DEFAULT
                         ) -> str:
    """The UD v2.13 treebank the benchmark uses for `lang`.

    Read from the wtpsplit language_info.csv ``ud`` column - the exact
    source both the treebank fetch (scripts/1_data/fetch_ud.py) and
    the evalset build (scripts/1_data/build_evalsets.py
    ``li[lang]["ud"]``) use, i.e. the treebanks behind
    data/sateval/evalsets/<lang>/ud.jsonl (e.g. en -> UD_English-GUM,
    ko -> UD_Korean-Kaist).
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
    imported from scripts/1_data/build_evalsets.py through
    byteseg.research.views - the same module the benchmark evalsets and the
    training views use, never a reimplementation."""
    return views_module._load_builder().preprocess_sentence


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

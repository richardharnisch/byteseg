#!/usr/bin/env python
"""The Phase-2 language lists (D26, Q35): the final student covers every
language of SaT's main benchmark, and the language set comes from the DEV
tree - ``data/sateval/devsets`` (run Q25 builds it: one directory per
benchmark language holding the dev cells) - never from the test tree.

Three lists (one source of truth for the driver and the checks):

  benchmark_languages(devsets_root)  every benchmark language: the
      sorted directory names of the devsets tree that hold at least one
      ``*.jsonl`` cell (the code-switching pair directories count as
      benchmark languages when the dev tree has cells for them);
  training_languages(langs)          the same minus the code-switching
      pairs - any name containing ``-`` (es-en, tr-de): evaluation-only
      in SaT's benchmark, no corpus, no labels;
  ud_dev_languages(langs, ud_root)  the languages whose benchmark
      treebank (student_train.ud_treebank_for_lang, the
      language_info.csv ``ud`` column the benchmark uses) has a
      ``*-ud-dev.conllu`` - the ones the trainer can build dev packs
      (and select best.pt) for.  A language WITHOUT a treebank (about 27
      of the 81: language_info.csv ``ud`` empty) is skipped, not an
      error: it trains web-only (D26).

CLI (the driver consumes the space-separated output):

  benchmark_langs.py --what all|train|uddev [--devsets-root DIR]
      [--ud-root DIR] [--langs en am ...]

``--what all`` prints the input list (the devsets tree's languages, or
``--langs`` when given), ``train`` the training languages of it, ``uddev``
the UD-dev languages OF THE TRAINING LANGUAGES (what phase1.sh passes to
train_byte_student.py --dev-langs).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from microsplit.student_train import UD_ROOT_DEFAULT, ud_treebank_for_lang  # noqa: E402

DEVSETS_ROOT_DEFAULT = ROOT / "data" / "sateval" / "devsets"


def benchmark_languages(devsets_root: Path) -> list[str]:
    """The benchmark languages: sorted devsets directories holding at
    least one ``*.jsonl`` dev cell (files at the tree root, e.g. the
    build's MANIFEST.json, are not languages)."""
    root = Path(devsets_root)
    if not root.is_dir():
        sys.exit(f"error: no devsets tree at {root} (run Q25 builds it; "
                  "pass --devsets-root)")
    return sorted(d.name for d in root.iterdir()
                  if d.is_dir() and any(d.glob("*.jsonl")))


def training_languages(langs: list[str]) -> list[str]:
    """`langs` minus the code-switching pairs: any name containing '-' is
    evaluation-only in SaT's benchmark (es-en, tr-de) and gets no corpus,
    no labels, no training entry (D26)."""
    return [l for l in langs if "-" not in l]


def ud_dev_languages(langs: list[str], ud_root: Path) -> list[str]:
    """The languages of `langs` whose benchmark treebank exists and has a
    ``*-ud-dev.conllu`` under `ud_root` - exactly the languages the
    trainer's dev packs can be built for.  A language without a treebank
    in the benchmark (ud_treebank_for_lang raises KeyError) or without a
    dev split is skipped, never an exception (D26: it trains web-only)."""
    root = Path(ud_root)
    out = []
    for lang in langs:
        try:
            tb = ud_treebank_for_lang(lang)
        except KeyError:
            continue
        if any((root / tb).glob("*-ud-dev.conllu")):
            out.append(lang)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", choices=["all", "train", "uddev"],
                    default="all",
                    help="all: the benchmark languages; train: minus the "
                         "code-switching pairs; uddev: the training "
                         "languages with a UD dev split")
    ap.add_argument("--devsets-root", type=Path,
                    default=DEVSETS_ROOT_DEFAULT,
                    help="the devsets tree the language list comes from "
                         "(default: data/sateval/devsets)")
    ap.add_argument("--ud-root", type=Path, default=UD_ROOT_DEFAULT,
                    help="UD v2.13 root for --what uddev (default: "
                         "data/sateval/external/ud/v2.13)")
    ap.add_argument("--langs", nargs="+", default=None,
                    help="input language list (default: the devsets "
                         "tree's benchmark languages)")
    args = ap.parse_args(argv)

    langs = list(args.langs) if args.langs else \
        benchmark_languages(args.devsets_root)
    if args.what == "all":
        out = langs
    elif args.what == "train":
        out = training_languages(langs)
    else:
        out = ud_dev_languages(training_languages(langs), args.ud_root)
    print(" ".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

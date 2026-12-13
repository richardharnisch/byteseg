#!/usr/bin/env python3
"""Build data/sateval/devsets_sib (extra dev cells) and the dev union
data/sateval/devsets2.

Dev cells for benchmark corpora that have no development split, taken
from the same source distribution:

- Ersatz: the test suite's OTHER manually segmented file of the language
  (the benchmark uses one file per language as its test set; the suite
  holds a second year for several languages). es has no second file.
- OPUS100: the OPUS-100 en-xx VALIDATION split (xx side) for languages
  whose benchmark pair (fr-nl, nl-ru, ru-zh) has no validation split.

Every cell goes through the same benchmark-overlap filter, corruption
functions and writer as `build_evalsets.py --split dev` (write_dev_cell):
a sentence whose normalized clean or corrupted form occurs in any
benchmark file of the language is removed from every variant, and the
written files are asserted free of benchmark sentences.

--make-union DIR writes the union tree (data/sateval/devsets2): one
directory per language with relative symlinks to every cell file of the
dev mirror (--devsets-root) and of this tree; a file name present in both
is refused.

    .venv/bin/python -I scripts/1_data/build_devsets_sib.py \\
        --out-root data/sateval/devsets_sib --pyarrow-python envs/corpus/bin/python
    .venv/bin/python -I scripts/1_data/build_devsets_sib.py \\
        --out-root data/sateval/devsets_sib --make-union data/sateval/devsets2
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def load_builder():
    """scripts/1_data/build_evalsets.py, loaded by path."""
    if "build_evalsets" in sys.modules:
        return sys.modules["build_evalsets"]
    spec = importlib.util.spec_from_file_location(
        "build_evalsets", os.path.join(HERE, "build_evalsets.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_evalsets"] = module
    spec.loader.exec_module(module)
    return module


# the benchmark's Ersatz test file -> the suite's other file
ERSATZ_SIBLINGS = {
    "cs": ("wmt20.cs-en.cs", "wmt18.cs-en.cs"),
    "de": ("wmt20.de-en.de", "wmt19.de-en.de"),
    "en": ("wsj.03-06.en", "merged.nc-wsj.en"),
    "fi": ("wmt19.fi-en.fi", "wmt18.fi-en.fi"),
    "fr": ("wmt20.fr-de.fr", "wmt15.fr-en.fr"),
    "ru": ("wmt20.ru-en.ru", "wmt18.ru-en.ru"),
    "tr": ("wmt18.tr-en.tr", "wmt16.tr-en.tr"),
    "zh": ("wmt20.zh-en.zh", "wmt18.zh-en.zh"),
}
# language -> the OPUS-100 pair whose validation split serves as its dev
# cell (the benchmark pair has none)
OPUS100_SIBLINGS = {"fr": "en-fr", "nl": "en-nl", "ru": "en-ru"}


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)


def check_sibling_table(be, external_ersatz, langs):
    """The benchmark's own Ersatz file must be the named test file, and the
    sibling must exist and differ from it (refuse otherwise)."""
    for lang, (test_file, sib) in ERSATZ_SIBLINGS.items():
        if lang not in langs:
            continue
        got = be.ERSATZ_TEST_DATASETS.get(lang)
        if got != test_file:
            sys.exit(f"[ersatz {lang}] benchmark file is {got!r}, table says "
                     f"{test_file!r}: refusing")
        if sib == test_file:
            sys.exit(f"[ersatz {lang}] sibling equals the test file")
        p = os.path.join(external_ersatz, "segmented", lang, sib)
        if not os.path.exists(p):
            sys.exit(f"[ersatz {lang}] sibling file missing: {p}")


def read_ersatz_sibling(be, lang, external_ersatz):
    fname = ERSATZ_SIBLINGS[lang][1]
    path = os.path.join(external_ersatz, "segmented", lang, fname)
    with open(path, "rb") as f:
        raw = f.read()
    sents = [be.preprocess_sentence(line.rstrip("\n"))
             for line in raw.decode("utf-8").splitlines()]
    return sents, {"source_file": be._rel(path),
                   "source_sha256": hashlib.sha256(raw).hexdigest(),
                   "benchmark_test_file": ERSATZ_SIBLINGS[lang][0],
                   "source": "ersatz-test-suite, the language's other "
                             "segmented file"}


def read_opus100_sibling(be, lang, pyarrow_python):
    """The authors' filter and preprocessing on the en-xx validation split,
    exactly as for the dev mirror's own opus100 cells."""
    pair = OPUS100_SIBLINGS[lang]
    res = be.opus100_split(lang, pair, "validation", pyarrow_python)
    if res is None:
        sys.exit(f"[opus100 {lang}] {pair} has no validation split")
    sents, meta = res
    meta = {**meta, "source": f"OPUS-100 {pair} validation split, {lang} side "
                              "(the benchmark pair has no validation split)"}
    return sents, meta


def make_union(union_root, sources):
    """One directory per language with relative symlinks to every cell
    file of each source tree; a file name present in two sources is
    refused (a sibling cell never shadows an original one)."""
    os.makedirs(union_root, exist_ok=True)
    n = 0
    for src in sources:
        for lang in sorted(os.listdir(src)):
            d = os.path.join(src, lang)
            if not os.path.isdir(d):
                continue
            ud = os.path.join(union_root, lang)
            os.makedirs(ud, exist_ok=True)
            for f in sorted(os.listdir(d)):
                if not f.endswith(".jsonl"):
                    continue
                link = os.path.join(ud, f)
                target = os.path.relpath(os.path.join(d, f), ud)
                if os.path.lexists(link):
                    if os.readlink(link) != target:
                        sys.exit(f"collision: {link} -> {os.readlink(link)} "
                                 f"vs {target}")
                    continue
                os.symlink(target, link)
                n += 1
    with open(os.path.join(union_root, "MANIFEST.json"), "w",
              encoding="utf-8") as f:
        json.dump({"split": "dev",
                   "union_of": [os.path.relpath(x, union_root) for x in sources],
                   "note": "symlinks; each source tree's MANIFEST.json "
                           "records the cells"}, f, indent=1)
    print(f"{union_root}: {n} new links")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default="data/sateval/devsets_sib")
    ap.add_argument("--evalsets-root", default="data/sateval/evalsets",
                    help="the benchmark tree the cells are filtered against")
    ap.add_argument("--devsets-root", default="data/sateval/devsets",
                    help="the dev mirror --make-union links next to --out-root")
    ap.add_argument("--make-union", default=None, metavar="DIR",
                    help="write DIR (e.g. data/sateval/devsets2): symlinks "
                         "to --devsets-root plus --out-root")
    ap.add_argument("--langs", nargs="+", default=None,
                    help="restrict to these languages (default: all in "
                         "the two tables)")
    ap.add_argument("--pyarrow-python", default=None,
                    help="interpreter with pyarrow for the opus100 parquets "
                         "(see build_evalsets.py)")
    args = ap.parse_args()
    out_root = _abs(args.out_root)
    if args.make_union:
        make_union(_abs(args.make_union), [_abs(args.devsets_root), out_root])
        return
    be = load_builder()
    pyarrow_python = _abs(args.pyarrow_python) if args.pyarrow_python else None
    langs = sorted(set(ERSATZ_SIBLINGS) | set(OPUS100_SIBLINGS))
    if args.langs:
        langs = [l for l in langs if l in args.langs]
    external_ersatz = os.path.join(be.EXTERNAL, "ersatz-test-suite")
    check_sibling_table(be, external_ersatz, langs)

    devsets = be.load_devsets_module()
    evalsets_dir = _abs(args.evalsets_root)
    corruptions = list(be.CORRUPTION_VARIANTS)
    os.makedirs(out_root, exist_ok=True)
    manifest_path = os.path.join(out_root, "MANIFEST.json")
    manifest = be.load_manifest(manifest_path, {"split": "dev"})
    manifest.update({
        "punctuation_file": be.punctuation_record(),
        "benchmark_overlap_filter": be.dev_filter_record(evalsets_dir),
        "ersatz_siblings": {k: {"benchmark_test_file": v[0], "dev_file": v[1]}
                            for k, v in ERSATZ_SIBLINGS.items()},
        "opus100_siblings": OPUS100_SIBLINGS,
        "opus100_revision": be.OPUS100_REVISION})

    for lang in langs:
        t0 = time.time()
        norms = devsets.benchmark_norms(lang, evalsets_dir)
        lang_dir = os.path.join(out_root, lang)
        os.makedirs(lang_dir, exist_ok=True)
        todo = []
        if lang in ERSATZ_SIBLINGS:
            todo.append(("ersatz",) + read_ersatz_sibling(be, lang, external_ersatz))
        if lang in OPUS100_SIBLINGS:
            todo.append(("opus100",) + read_opus100_sibling(be, lang, pyarrow_python))
        datasets = {}
        for dataset, sents, meta in todo:
            blocks = be.write_dev_cell(lang, dataset, sents, lang_dir,
                                       corruptions, norms, devsets)
            for b in blocks.values():
                b.update(meta)
            datasets.update(blocks)
            be.print_dev_cell(dataset, lang, blocks[dataset])
        be.record_build(manifest, lang, datasets, split="dev")
        print(f"[{lang}] {time.time() - t0:.1f}s", flush=True)

    manifest["builds"].sort(key=lambda b: b["lang"])
    be.save_manifest(manifest_path, manifest)
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()

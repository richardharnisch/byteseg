"""Build data/sateval/devsets_sib: the D45 dev extension.

Dev cells for benchmark corpora that have no development split, taken from
the same source distribution (docs/STATUS.md D45, item 1):

- Ersatz: the test suite's OTHER manually segmented file of the language
  (the benchmark uses one file per language as its test set; the suite
  holds a second year for several languages). es has no second file.
- OPUS100: the OPUS-100 en-xx VALIDATION split (xx side) for languages
  whose benchmark pair (fr-nl, nl-ru, ru-zh) has no validation split.

Every cell goes through the same D14 filter, corruption functions and
writer as `build_evalsets.py --split dev` (write_dev_cell): a sentence
whose normalized clean or corrupted form occurs in any benchmark file of
the language is removed from every variant, and the written files are
asserted free of benchmark sentences. Test files are read at hash level
only (TEST_ACCESS B13). The sacrene variant is added afterwards with
`build_evalsets.py --add-corruption sacrene --split dev --out-root
data/sateval/devsets_sib` (sacremoses 0.1.0 lives in .venv).

Two steps, because pyarrow (parquet) and wtpsplit (the builder's
punctuation file) live in different environments:

    envs/sateval/bin/python scripts/sateval/build_devsets_sib.py --fetch-opus100
    .venv/bin/python scripts/sateval/build_devsets_sib.py

The first step downloads the three OPUS-100 validation parquets at the
pinned revision into the HF cache and writes their rows unchanged to
<out-root>/_opus100_raw.json (with each parquet's sha256); the second
applies the authors' parallel-sample filter and preprocessing exactly as
build_opus100_dev does, then builds every cell.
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
be = None   # build_evalsets, loaded by load_builder() (needs wtpsplit)


def load_builder():
    global be
    spec = importlib.util.spec_from_file_location(
        "build_evalsets", os.path.join(HERE, "build_evalsets.py"))
    be = importlib.util.module_from_spec(spec)
    sys.modules["build_evalsets"] = be
    spec.loader.exec_module(be)
    return be

# D45 item 1: the benchmark's Ersatz test file -> the suite's other file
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
# D45 item 1: language -> the OPUS-100 pair whose validation split serves
# as its dev cell (the benchmark pair has none)
OPUS100_SIBLINGS = {"fr": "en-fr", "nl": "en-nl", "ru": "en-ru"}
OPUS100_REVISION = "805090dc28bf78897da9641cdf08b61287580df9"   # devsets'
CORRUPTIONS = ["char", "moses", "mosesne"]   # sacrene: --add-corruption


def check_sibling_table(external_ersatz):
    """The benchmark's own Ersatz file must be the named test file, and the
    sibling must exist and differ from it (refuse otherwise)."""
    for lang, (test_file, sib) in ERSATZ_SIBLINGS.items():
        got = be.ERSATZ_TEST_DATASETS.get(lang)
        if got != test_file:
            sys.exit(f"[ersatz {lang}] benchmark file is {got!r}, table says "
                     f"{test_file!r}: refusing")
        if sib == test_file:
            sys.exit(f"[ersatz {lang}] sibling equals the test file")
        p = os.path.join(external_ersatz, "segmented", lang, sib)
        if not os.path.exists(p):
            sys.exit(f"[ersatz {lang}] sibling file missing: {p}")


def read_ersatz_sibling(lang, external_ersatz):
    fname = ERSATZ_SIBLINGS[lang][1]
    path = os.path.join(external_ersatz, "segmented", lang, fname)
    raw = open(path, "rb").read()
    sents = [be.preprocess_sentence(line.rstrip("\n"))
             for line in raw.decode("utf-8").splitlines()]
    return sents, {"source_file": os.path.relpath(path, be.REPO_ROOT),
                   "source_sha256": hashlib.sha256(raw).hexdigest(),
                   "benchmark_test_file": ERSATZ_SIBLINGS[lang][0],
                   "source": "ersatz-test-suite, the language's other "
                             "segmented file (D45)"}


def fetch_opus100(out_root):
    """Step 1 (envs/sateval): download the validation parquet of every
    OPUS100_SIBLINGS pair at the pinned revision and dump its rows."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    cache_dir = os.path.join(REPO_ROOT, "data", "sateval", "hf_home")
    dump = {"revision": OPUS100_REVISION, "pairs": {}}
    for lang, pair in sorted(OPUS100_SIBLINGS.items()):
        fname = f"{pair}/validation-00000-of-00001.parquet"
        local = hf_hub_download("opus100", fname, repo_type="dataset",
                                revision=OPUS100_REVISION, cache_dir=cache_dir)
        rows = pq.read_table(local).column("translation").to_pylist()
        dump["pairs"][pair] = {
            "parquet_file": os.path.basename(local),
            "parquet_sha256": hashlib.sha256(open(local, "rb").read()).hexdigest(),
            "rows": rows}
        print(f"[opus100 {pair}] {len(rows)} rows")
    os.makedirs(out_root, exist_ok=True)
    path = os.path.join(out_root, "_opus100_raw.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(dump, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)
    print(f"wrote {path}")


def read_opus100_sibling(lang, out_root):
    """The authors' filter (the two sides differ after strip) and
    preprocessing, exactly as build_evalsets.build_opus100_dev."""
    pair = OPUS100_SIBLINGS[lang]
    dump = json.load(open(os.path.join(out_root, "_opus100_raw.json"),
                          encoding="utf-8"))
    if dump["revision"] != OPUS100_REVISION:
        sys.exit(f"_opus100_raw.json revision {dump['revision']} is not "
                 f"{OPUS100_REVISION}")
    d = dump["pairs"][pair]
    other = (set(pair.split("-")) - {lang}).pop()
    sents = [be.preprocess_sentence(row[lang]) for row in d["rows"]
             if row[lang].strip() != row[other].strip()]
    meta = {"pair": pair, "split_used": "validation",
            "parquet_file": d["parquet_file"],
            "parquet_sha256": d["parquet_sha256"],
            "hub_revision": OPUS100_REVISION,
            "source": f"OPUS-100 {pair} validation split, {lang} side "
                      "(D45; the benchmark pair has no validation split)"}
    return sents, meta


def make_union(union_root, sources):
    """devsets2 (D45): one directory per language with relative symlinks
    to every cell file of each source tree; a file name present in two
    sources is refused (a sibling cell never shadows an original one)."""
    os.makedirs(union_root, exist_ok=True)
    n = 0
    listing = {}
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
                listing.setdefault(lang, []).append(f)
                n += 1
    with open(os.path.join(union_root, "MANIFEST.json"), "w",
              encoding="utf-8") as f:
        json.dump({"split": "dev", "decision": "D45",
                   "union_of": [os.path.relpath(x, REPO_ROOT) for x in sources],
                   "note": "symlinks; each source tree's MANIFEST.json "
                           "records the cells"}, f, indent=1)
    print(f"{union_root}: {n} new links")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="data/sateval/devsets_sib")
    ap.add_argument("--fetch-opus100", action="store_true",
                    help="step 1 only (envs/sateval): download + dump the "
                         "OPUS-100 validation rows")
    ap.add_argument("--make-union", default=None, metavar="DIR",
                    help="write DIR (e.g. data/sateval/devsets2): symlinks "
                         "to data/sateval/devsets plus --out-root")
    ap.add_argument("--langs", nargs="+", default=None,
                    help="restrict to these languages (default: all in "
                         "the two tables)")
    args = ap.parse_args()
    out_root = args.out_root if os.path.isabs(args.out_root) \
        else os.path.join(REPO_ROOT, args.out_root)
    if args.fetch_opus100:
        fetch_opus100(out_root)
        return
    if args.make_union:
        make_union(os.path.join(REPO_ROOT, args.make_union),
                   [os.path.join(REPO_ROOT, "data", "sateval", "devsets"),
                    out_root])
        return
    load_builder()
    external_ersatz = os.path.join(be.EXTERNAL, "ersatz-test-suite")
    check_sibling_table(external_ersatz)
    langs = sorted(set(ERSATZ_SIBLINGS) | set(OPUS100_SIBLINGS))
    if args.langs:
        langs = [l for l in langs if l in args.langs]

    devsets = be._load_devsets()
    from microsplit.corpus import EVAL_NORM_VERSION
    evalsets_dir = os.path.join(be.DATA_ROOT, "evalsets")
    os.makedirs(out_root, exist_ok=True)
    manifest_path = os.path.join(out_root, "MANIFEST.json")
    manifest = {"split": "dev", "decision": "D45", "builds": [],
                "punctuation_file": {
                    "path": be.PUNCTUATION_FILE,
                    "sha256": hashlib.sha256(
                        open(be.PUNCTUATION_FILE, "rb").read()).hexdigest(),
                    "n_chars": len(be.PUNCT_CHARS)},
                "d14": {"rule": "as data/sateval/devsets (write_dev_cell of "
                                "build_evalsets.py)",
                        "eval_norm_version": EVAL_NORM_VERSION},
                "ersatz_siblings": {k: {"benchmark_test_file": v[0],
                                        "dev_file": v[1]}
                                    for k, v in ERSATZ_SIBLINGS.items()},
                "opus100_siblings": OPUS100_SIBLINGS,
                "opus100_revision": OPUS100_REVISION}
    if os.path.exists(manifest_path):
        old = json.load(open(manifest_path, encoding="utf-8"))
        manifest["builds"] = [b for b in old.get("builds", [])
                              if b["lang"] not in langs]
        if "corruption_backends" in old:
            manifest["corruption_backends"] = old["corruption_backends"]

    for lang in langs:
        t0 = time.time()
        norms = devsets.benchmark_norms(lang, evalsets_dir)
        lang_dir = os.path.join(out_root, lang)
        os.makedirs(lang_dir, exist_ok=True)
        built = {"lang": lang, "split": "dev", "decision": "D45",
                 "datasets": {}}
        todo = []
        if lang in ERSATZ_SIBLINGS:
            todo.append(("ersatz",) + read_ersatz_sibling(lang, external_ersatz))
        if lang in OPUS100_SIBLINGS:
            todo.append(("opus100",) + read_opus100_sibling(lang, out_root))
        for dataset, sents, meta in todo:
            blocks = be.write_dev_cell(lang, dataset, sents, lang_dir,
                                       CORRUPTIONS, norms, devsets)
            for k, b in blocks.items():
                b.update(meta)
            built["datasets"].update(blocks)
            be._print_dev_cell(dataset, lang, blocks[dataset])
        manifest["builds"].append(built)
        print(f"[{lang}] {time.time() - t0:.1f}s", flush=True)

    manifest["builds"].sort(key=lambda b: b["lang"])
    tmp = manifest_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    os.replace(tmp, manifest_path)
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()

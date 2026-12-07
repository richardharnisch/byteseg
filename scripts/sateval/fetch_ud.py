#!/usr/bin/env python3
"""Fetch UD treebanks (test conllu) for the SaT evaluation, for both UD 2.10
(as in wtpsplit's extract_eval_data.py) and UD 2.13 (as in extract_all_data.py
and the SaT paper, Table 15).

Downloads are per-treebank GitHub release tarballs from the
UniversalDependencies organisation (tag r<version>), extracted into their own
directory (untrusted-download rule). Only the extract happens here; nothing
from the archives is executed.

Usage:
    envs/sateval/bin/python scripts/sateval/fetch_ud.py --version 2.13 --langs en de fr
    envs/sateval/bin/python scripts/sateval/fetch_ud.py --version 2.10 --langs all
"""

import argparse
import csv
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LANGUAGE_INFO = os.path.join(
    REPO_ROOT, "data", "sateval", "wtpsplit_repo", "wtpsplit", "data", "language_info.csv"
)
DEST_ROOT = os.path.join(REPO_ROOT, "data", "sateval", "external", "ud")

# UD treebanks additionally needed for the code-switching datasets.
CODE_SWITCHING_TREEBANKS = ["UD_Spanish_English-Miami", "UD_Turkish_German-SAGT"]


def treebanks_for_langs(langs):
    with open(LANGUAGE_INFO, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for row in rows:
        lang = row[""]  # index column
        if langs is not None and lang not in langs:
            continue
        ud = (row.get("ud") or "").strip()
        if ud:
            out[lang] = ud
    return out


def fetch_treebank(treebank, version, dest_root, test_only=False):
    dest = os.path.join(dest_root, f"v{version}", treebank)
    if os.path.exists(dest):
        print(f"[skip] {treebank} v{version} already present")
        return True
    url = f"https://github.com/UniversalDependencies/{treebank}/archive/refs/tags/r{version}.tar.gz"
    tmp = tempfile.mkdtemp(
        prefix="ud-",
        dir="/tmp/opencode" if os.path.isdir("/tmp/opencode") else None)
    try:
        tgz = os.path.join(tmp, "tb.tar.gz")
        with urllib.request.urlopen(url, timeout=300) as r, open(tgz, "wb") as out:
            shutil.copyfileobj(r, out)
        extract_dir = os.path.join(tmp, "x")
        os.makedirs(extract_dir)  # extract into its own empty directory
        with tarfile.open(tgz) as tf:
            if test_only:
                members = [m for m in tf.getmembers()
                           if m.name.endswith("-ud-test.conllu") or m.name.endswith("README.txt")]
                tf.extractall(extract_dir, members=members, filter="tar")
            else:
                tf.extractall(extract_dir, filter="tar")
        src = os.path.join(extract_dir, treebank + f"-r{version}")
        if not os.path.isdir(src):
            inner = [d for d in os.listdir(extract_dir) if os.path.isdir(os.path.join(extract_dir, d))]
            src = os.path.join(extract_dir, inner[0])
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.move(src, dest)
        print(f"[ok] {treebank} v{version}")
        return True
    except urllib.error.HTTPError as e:
        print(f"[fail] {treebank} v{version}: HTTP {e.code}")
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, choices=["2.10", "2.13"])
    ap.add_argument("--langs", nargs="*", default=None,
                    help="ISO codes, or 'all' for every language with a UD treebank")
    ap.add_argument("--test-only", action="store_true", default=False,
                    help="extract only *-ud-test.conllu (+ README.txt); much smaller")
    args = ap.parse_args()

    langs = None if (not args.langs or args.langs == ["all"]) else args.langs
    tbs = treebanks_for_langs(langs)
    if langs is not None:
        missing = [l for l in langs if l not in tbs]
        if missing:
            print(f"[note] no UD treebank in language_info.csv for: {missing}")

    results = {}
    todo = sorted(tbs.items())
    if langs is None:
        todo += [("(code-switching)", tb) for tb in CODE_SWITCHING_TREEBANKS]
    for lang, tb in todo:
        results[tb] = fetch_treebank(tb, args.version, DEST_ROOT, test_only=args.test_only)
    failed = [tb for tb, ok in results.items() if not ok]
    if failed:
        print(f"FAILED: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()

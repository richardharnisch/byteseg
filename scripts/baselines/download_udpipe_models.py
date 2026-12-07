#!/usr/bin/env python
"""Download the UDPipe 1 models for UD 2.5 (LINDAT/CLARIAH, handle 11234/1-3131)
for the treebanks used in this study, into results/baselines/udpipe_models/.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

BASE = "https://lindat.mff.cuni.cz/repository/xmlui/bitstream/handle/11234/1-3131"
MODELS = [
    "english-ewt", "english-gum", "french-gsd", "german-gsd", "italian-isdt",
    "polish-pdb", "russian-syntagrus", "russian-taiga", "spanish-ancora",
    "spanish-gsd", "turkish-imst",
]


def main():
    out = common.OUT / "udpipe_models"
    out.mkdir(parents=True, exist_ok=True)
    for m in MODELS:
        fname = f"{m}-ud-2.5-191206.udpipe"
        dest = out / fname
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"{fname}: exists")
            continue
        url = f"{BASE}/{fname}"
        print(f"downloading {url} ...", flush=True)
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"{fname}: {dest.stat().st_size:,} bytes")
        except Exception as e:  # noqa: BLE001
            print(f"{fname}: FAILED {type(e).__name__} {e}")


if __name__ == "__main__":
    main()

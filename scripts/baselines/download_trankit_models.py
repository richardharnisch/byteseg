"""Populate the trankit model cache from the official HF mirror
(hf.co/uonlp/trankit) because trankit's default download host
http://nlp.uoregon.edu is unreachable (ConnectTimeout - recorded in AUDIT).

Replicates trankit.utils.base_utils.download() layout exactly:
<cache_dir>/xlm-roberta-base/<language>/  (unzipped) + <language>.downloaded
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from huggingface_hub import hf_hub_download  # main venv has huggingface-hub

LANGS = ["english", "german", "french", "italian", "polish",
         "russian", "spanish", "turkish"]


def main():
    import os
    cache = common.OUT / "trankit_models"
    for lang in LANGS:
        lang_dir = cache / "xlm-roberta-base" / lang
        marker = lang_dir / f"{lang}.downloaded"
        if marker.exists():
            print(f"{lang}: cached")
            continue
        lang_dir.mkdir(parents=True, exist_ok=True)
        print(f"{lang}: downloading from uonlp/trankit ...", flush=True)
        z = hf_hub_download(repo_id="uonlp/trankit",
                            filename=f"models/v1.0.0/xlm-roberta-base/{lang}.zip")
        with zipfile.ZipFile(z) as f:
            f.extractall(lang_dir)
        marker.write_text("")
        print(f"{lang}: ok ({sum(p.stat().st_size for p in lang_dir.rglob('*') if p.is_file()):,} bytes)")


if __name__ == "__main__":
    main()

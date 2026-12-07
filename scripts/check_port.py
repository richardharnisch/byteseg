#!/usr/bin/env python
"""Byte-for-byte protocol check: my Python port vs the real conllu_to_text.pl."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import ud_text  # noqa: E402

PERL = ROOT / "data" / "ud-tools" / "conllu_to_text.pl"
UD_DIR = ROOT / "data" / "ud"


def conllu_files(repo_dir: Path, split: str) -> list[Path]:
    if split == "train":
        pats = ["*-ud-train*.conllu"]
    else:
        pats = [f"*-ud-{split}.conllu"]
    return sorted(
        p
        for pat in pats
        for p in repo_dir.glob(f"**/{pat}")
        if "not-to-release" not in str(p)
    )


def main() -> None:
    n_files, n_mismatch = 0, 0
    for repo_dir in sorted(UD_DIR.iterdir()):
        if not repo_dir.is_dir() or not repo_dir.name.startswith("UD_"):
            continue
        for split in ("dev", "test"):
            for f in conllu_files(repo_dir, split):
                perl_txt = subprocess.run(
                    ["perl", PERL, str(f)], capture_output=True, text=True
                ).stdout
                mine = ud_text.build_from_conllu([f]).text
                n_files += 1
                if perl_txt != mine:
                    n_mismatch += 1
                    # find first diff
                    k = next(
                        (i for i, (a, b) in enumerate(zip(perl_txt, mine)) if a != b),
                        min(len(perl_txt), len(mine)),
                    )
                    print(f"MISMATCH {f.name} len {len(perl_txt)} vs {len(mine)} at {k}")
                    print(f"  perl: {perl_txt[max(0,k-40):k+40]!r}")
                    print(f"  mine: {mine[max(0,k-40):k+40]!r}")
    print(f"\nfiles checked: {n_files}, mismatches: {n_mismatch}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Build raw text + gold boundary offsets for all downloaded UD treebanks.

Runs the faithful conllu_to_text.pl port, cross-checks the analytic gold
offsets with the segment walker, and reports the trigger-candidate recall
ceiling of the microsplit system (triggers + paragraph ends).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import triggers, ud_text  # noqa: E402

UD_DIR = ROOT / "data" / "ud"
OUT_DIR = ROOT / "data" / "built"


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
    rows = []
    for repo_dir in sorted(UD_DIR.iterdir()):
        if not repo_dir.is_dir() or not repo_dir.name.startswith("UD_"):
            continue
        treebank = repo_dir.name.replace("UD_", "")
        for split in ("train", "dev", "test"):
            files = conllu_files(repo_dir, split)
            if not files:
                continue
            built = ud_text.build_from_conllu(files, wrap=False)
            # cross-check analytic gold vs walker
            walked = ud_text.segments_to_offsets(built.text, built.sentences)
            if walked != built.gold:
                diff_a = set(built.gold) - walked
                diff_b = walked - set(built.gold)
                raise AssertionError(
                    f"analytic gold != walked gold for {treebank}/{split}: "
                    f"analytic-only={sorted(diff_a)[:5]} walked-only={sorted(diff_b)[:5]} "
                    f"counts: {len(built.gold)} vs {len(walked)}"
                )
            st = triggers.trigger_stats(built.text, built.gold)
            st.update(treebank=treebank, split=split, **built.stats())
            rows.append(st)
            out = OUT_DIR / treebank / split
            ud_text.save_built(out, built)
            print(
                f"{treebank:16s} {split:5s} chars={st['chars']:>9,} "
                f"sents={st['sentences']:>7,} paras={st['paragraphs']:>6,} "
                f"cands={st['candidates']:>8,} trig_recall={st['candidate_recall']:.4%}"
            )
    (OUT_DIR / "trigger_stats.json").write_text(json.dumps(rows, indent=1))
    test_rows = [r for r in rows if r["split"] == "test"]
    tot_gold = sum(r["gold"] for r in test_rows)
    tot_cov = sum(round(r["candidate_recall"] * r["gold"]) for r in test_rows)
    print(f"\nOverall test-split trigger recall ceiling: {tot_cov / max(1, tot_gold):.4%}")


if __name__ == "__main__":
    main()

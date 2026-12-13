#!/usr/bin/env python3
"""tools_gate.py - a student against every common tool on the same cells
(test: the paper's tools table; dev: the comparison used before test).

For each tool: the languages it supports (its run_eval coverage file),
intersected with the requested languages, then `compare.py` student minus
tool on that grid (paired block bootstrap, 10,000 resamples, seed 0),
clean and the second variant (dev: sacrene, test: corrupted).  The
summary says whether the student beats EVERY tool on clean text with the
lower 95% bound of the difference above zero (stricter than beating "the
best tool", the tool with the highest clean macro on its own languages,
which is reported too).

Writes <out-dir>/<tag>__vs__<tool>.json (compare.py's output) and
<out-dir>/<tag>__tools_gate.{json,md}.  Exit 0 = every tool compared;
the verdict is in the summary (it is not an exit code).

    python scripts/5_evaluate/tools_gate.py \
        --student bytestudent:/abs/export --tag byte-4x-t3l \
        --results-root <dir with the student's and the tools' cells> \
        --tools-root results/final/dev \
        --langs en de ... --out-dir results/phase1/tools_gate
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def tool_dirs(tools_root: Path):
    """[(system id, coverage dict)] for every tool evaluated under
    tools_root (the directory names carry the tool's version)."""
    out = []
    for d in sorted(tools_root.iterdir()):
        if not (d.is_dir() and d.name.startswith("tool:")):
            continue
        cov = tools_root / (d.name.replace(":", "_") + ".coverage.json")
        out.append((d.name, json.loads(cov.read_text(encoding="utf-8"))
                    if cov.is_file() else None))
    return out


def supported_langs(cov, langs):
    """The requested languages the tool supports, from its coverage file
    (unknown layout -> every requested language; compare.py then compares
    the cells that exist)."""
    if not cov:
        return list(langs)
    for key in ("supported", "supported_langs", "languages_supported"):
        if isinstance(cov.get(key), list):
            s = set(cov[key])
            return [l for l in langs if l in s]
    if isinstance(cov.get("languages"), dict):
        return [l for l in langs
                if cov["languages"].get(l, {}).get("supported", True)]
    return list(langs)


def out_name(sid: str, all_sids: list[str]) -> str:
    """File stem for a tool's comparison: the tool name ('punkt'), or
    'tool-config' ('spacy-sentencizer', 'spacy-xx_sent_ud') when another
    tool in the set has the same name, so no tool overwrites another's
    files."""
    parts = sid.split(":")
    same = [s for s in all_sids if s.split(":")[1] == parts[1]]
    return parts[1] if len(same) <= 1 else f"{parts[1]}-{parts[2]}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--tools-root", required=True)
    ap.add_argument("--langs", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=["ud", "opus100", "ersatz"])
    ap.add_argument("--variants", nargs="+", default=["clean", "sacrene"])
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="dev: the comparison on dev cells; test: the paper's comparison "
                         "of a final student with every tool (cells must "
                         "exist; compare.py only reads them)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tools", nargs="*", default=None,
                    help="restrict to these tool system ids")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    tools = list(tool_dirs(Path(args.tools_root)))
    for sid, cov in tools:
        if args.tools and sid not in args.tools:
            continue
        langs = supported_langs(cov, args.langs)
        if not langs:
            rows.append({"tool": sid, "langs": [], "error": "no supported language"})
            continue
        name = out_name(sid, [s for s, _ in tools])
        out = out_dir / f"{args.tag}__vs__{name}.json"
        cmd = [sys.executable, str(ROOT / "scripts/5_evaluate/compare.py"),
               "--a", args.student, "--b", sid, "--split", args.split,
               "--results-root", args.results_root, "--langs", *langs,
               "--datasets", *args.datasets, "--variants", *args.variants,
               "--n", str(args.n), "--seed", "0", "--margin-clean", "0",
               "--margin-corrupted", "0", "--allow-partial", "--out", str(out)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        (out_dir / f"{args.tag}__vs__{name}.log").write_text(
            r.stdout + r.stderr, encoding="utf-8")
        if r.returncode != 0 or not out.is_file():
            rows.append({"tool": sid, "langs": langs,
                         "error": f"compare.py exit {r.returncode}: "
                                  + (r.stderr or r.stdout)[-400:]})
            continue
        doc = json.loads(out.read_text(encoding="utf-8"))
        row = {"tool": sid, "langs": doc["compared_langs"],
               "n_langs": doc["n_compared_langs"]}
        for v in args.variants:
            res = doc["variants"][v]
            row[v] = {k: res[k] for k in ("macro_a", "macro_b", "point",
                                          "ci_low", "ci_high")}
        rows.append(row)

    ok = [r for r in rows if "error" not in r]
    best = max(ok, key=lambda r: r["clean"]["macro_b"]) if ok else None
    beats_all = bool(ok) and len(ok) == len(rows) and all(
        r["clean"]["ci_low"] > 0 for r in ok)
    summary = {"student": args.student, "tag": args.tag,
               "split": args.split,
               "langs_requested": args.langs, "rows": rows,
               "best_tool_by_clean_macro": best["tool"] if best else None,
               "beats_best_tool_clean": (best["clean"]["ci_low"] > 0
                                         if best else None),
               "beats_every_tool_clean": beats_all}
    (out_dir / f"{args.tag}__tools_gate.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    pct = lambda x: f"{100 * x:.2f}"
    # the second variant (dev: sacrene; test: corrupted) - its own column
    second = next((v for v in args.variants if v != "clean"), "sacrene")
    lines = [f"# Tools gate: {args.tag} ({args.split})", "",
             "Student minus tool, macro F1 x 100 over the languages the "
             "tool supports, paired block bootstrap 95% CI.", "",
             "| tool | langs | tool clean | student clean | diff [95% CI] "
             f"| tool {second} | student {second} | diff [95% CI] |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['tool']} | {len(r['langs'])} | ERROR: "
                         f"{r['error'][:80]} | | | | | |")
            continue
        c, s = r["clean"], r.get(second)
        cells = [r["tool"], str(r["n_langs"]), pct(c["macro_b"]),
                 pct(c["macro_a"]),
                 f"{pct(c['point'])} [{pct(c['ci_low'])}, {pct(c['ci_high'])}]"]
        if s:
            cells += [pct(s["macro_b"]), pct(s["macro_a"]),
                      f"{pct(s['point'])} [{pct(s['ci_low'])}, {pct(s['ci_high'])}]"]
        else:
            cells += ["", "", ""]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"Best tool by clean macro: {summary['best_tool_by_clean_macro']}; "
              f"student beats it on clean (lower bound > 0): "
              f"{summary['beats_best_tool_clean']}; beats every tool: "
              f"{summary['beats_every_tool_clean']}."]
    (out_dir / f"{args.tag}__tools_gate.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if len(ok) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())

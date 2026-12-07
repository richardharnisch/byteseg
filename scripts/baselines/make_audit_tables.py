"""Aggregate all smoke_*.json runs into the summary tables for AUDIT.md.

Writes results/baselines/summary_tables.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

METAS = {
    # tool:variant -> (display name, venv note)
    "sat:sat-1l": ("SaT-1l (wtpsplit)", "main .venv"),
    "sat:sat-3l": ("SaT-3l (wtpsplit)", "main .venv"),
    "sat:sat-12l": ("SaT-12l (wtpsplit)", "main .venv"),
    "sat:sat-1l-sm": ("SaT-1l-sm (wtpsplit)", "main .venv"),
    "sat:sat-3l-sm": ("SaT-3l-sm (wtpsplit)", "main .venv"),
    "sat:sat-12l-sm": ("SaT-12l-sm (wtpsplit)", "main .venv"),
    "sat:sat-3l-sm-onnx": ("SaT-3l-sm ONNX (onnxruntime)", "main .venv"),
    "punkt:fit": ("NLTK Punkt, fit on treebank train", "main .venv"),
    "punkt:pretrained": ("NLTK Punkt, NLTK pretrained per-language", "main .venv"),
    "pysbd:default": ("PySBD", "main .venv"),
    "spacy:sentencizer": ("spaCy sentencizer (rule)", "main .venv"),
    "spacy:senter": ("spaCy per-language *_sm senter", "main .venv"),
    "spacy:pipeline": ("spaCy per-language *_sm parser", "main .venv"),
    "spacy:xx_sent_ud": ("spaCy xx_sent_ud_sm", "main .venv"),
    "stanza:tokenize": ("Stanza tokenize (default packages)", "main .venv"),
    "blingfire:default": ("Blingfire text_to_sentences", "main .venv"),
    "syntok:default": ("syntok segmenter", "main .venv"),
    "segtok:default": ("segtok split_single", "main .venv"),
    "razdel:default": ("razdel sentenize (ru)", "main .venv"),
    "anyseg:default": ("anySeg (ru, es)", "main .venv"),
    "ersatz:default": ("Ersatz (monolingual models)", "envs/ersatz (py3.9)"),
    "nnsplit:default": ("NNSplit", "envs/nnsplit (py3.10)"),
    "trankit:sentence_split": ("Trankit v1 adapters (UD 2.5)", "envs/trankit (py3.10)"),
    "udpipe:tokenize": ("UDPipe 1.2, UD 2.5 models", "main .venv"),
}


def main():
    rows = []
    per_set = {}
    for p in sorted(common.OUT.glob("smoke_*.json")):
        d = json.loads(p.read_text())
        key = f"{d['tool']}:{d['variant']}"
        m = prf_summary(d)
        disp, venv = METAS.get(key, (key, "?"))
        rows.append((disp, d, venv))
        for r in d["rows"]:
            per_set.setdefault(r["treebank"], {})[disp] = (
                r["f1"], r["t_seg_s"], r.get("t_load_s"))

    lines = ["# Smoke-test summary (first ~20k chars of each test set)", "",
             "| Tool | n_sets | F1 mean | F1 min..max | total seg wall (s) | map mode | venv |",
             "|---|---:|---:|---|---:|---|---|"]
    for disp, d, venv in rows:
        f1s = [r["f1"] for r in d["rows"]]
        t = sum(r["t_seg_s"] for r in d["rows"])
        mm = ",".join(d["map_modes"]) if d["map_modes"] else "native-offsets"
        if d["rows"]:
            lines.append(f"| {disp} | {d['n_sets']} | {d['f1_mean']:.4f} "
                         f"| {d['f1_min']:.4f}..{d['f1_max']:.4f} | {t:.1f} | {mm} | {venv} |")
        else:
            err = d["errors"][0]["error"].strip().splitlines()[-1] if d["errors"] else "?"
            lines.append(f"| {disp} | 0 | FAILED | {err[:60]} | - | - | {venv} |")

    lines += ["", "## Per-treebank smoke F1", "",
              "| Treebank | " + " | ".join(r[0] for r in rows) + " |",
              "|---|" + "---:|" * len(rows)]
    for tb in common.TREEBANKS:
        cells = []
        for disp, _, _ in rows:
            v = per_set.get(tb, {}).get(disp)
            cells.append(f"{v[0]:.4f}" if v else "-")
        lines.append(f"| {tb} | " + " | ".join(cells) + " |")

    out = common.OUT / "summary_tables.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    print("\n".join(lines))


def prf_summary(d):
    # reserved for future use
    return d


if __name__ == "__main__":
    main()

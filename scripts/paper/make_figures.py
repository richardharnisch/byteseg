#!/usr/bin/env python3
"""Generate the paper's speed-accuracy figure (paper/figures/) from committed
result files.

Contract (scripts/paper/README.md): every figure in the paper is regenerated
by a committed script; paper/figures/ is never edited by hand.  This script
reads the same control file as make_tables.py (paper/generated.json; see its
docstring for the config/manifest split and the SYNTHETIC placeholder mode).

The figure: x = end-to-end throughput (characters per second, log scale) at
the thread count named by the config, y = macro F1 (SaT's main-table macro,
in points).  Two panels show the clean and the noisy (corrupted) variant.
Points: the SaT frontier configurations (models x strides x precision), the
wtpsplit library default, the common tools and the students, one marker style
per group; the Pareto front of the SaT frontier is drawn as a step line.
A JSON sidecar next to the PDF records every plotted value.

The PDF is deterministic (fixed metadata, Type 42 fonts embedded, no Type 3),
so check_numbers.py can regenerate it and compare byte for byte.  The page
is exactly the ACL \\columnwidth wide (219.08 pt) and at most 3.6 in tall.

Usage:
    python scripts/paper/make_figures.py              # write paper/figures/
    python scripts/paper/make_figures.py --check      # compare, write nothing
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tables as mt  # noqa: E402  (config, inputs, aggregation)

import matplotlib  # noqa: E402
matplotlib.use("Agg")           # headless, deterministic
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO_ROOT / "paper"
GENERATED_JSON = PAPER_DIR / "generated.json"
FIGURES_DIR = PAPER_DIR / "figures"

FIGURE_NAME = "speed_accuracy"
# the ACL template's \columnwidth: 219.08 pt (a4paper, 2.5 cm margins, 0.6 cm
# column separation); the figure must be exactly one column wide.  Height is
# capped at 3.6 in so the two stacked panels plus the outside legend stay
# legible within one column.
FIGURE_WIDTH_PT = 219.08
PT_PER_IN = 72.0
FIGURE_HEIGHT_IN = 3.6
FIGURE_SIZE_IN = (FIGURE_WIDTH_PT / PT_PER_IN, FIGURE_HEIGHT_IN)
WATERMARK_TEXT = "synthetic placeholder -- not results"
PDF_METADATA = {                 # fixed: the PDF must be byte-deterministic
    "Title": "Speed-accuracy Pareto plot",
    "Author": "",
    "Subject": "",
    "Keywords": "",
    "Creator": "scripts/paper/make_figures.py (matplotlib)",
    "Producer": "matplotlib",
    "CreationDate": None,
    "ModDate": None,
}

# one marker style per config group (order of the config's groups dict)
GROUP_STYLES = [
    {"marker": "o", "color": "tab:blue", "open": True},
    {"marker": "s", "color": "tab:gray", "open": False},
    {"marker": "^", "color": "tab:orange", "open": False},
    {"marker": "D", "color": "tab:green", "open": False},
    {"marker": "*", "color": "tab:red", "open": False},
    {"marker": "v", "color": "tab:purple", "open": False},
]


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The Pareto front of (chars/s, F1) points, both maximised: every
    point whose F1 exceeds the best F1 of all faster points, returned sorted
    by chars/s ascending (so F1 descends along the front). A point that is
    not faster than another and not more accurate never appears; of
    equally fast points only the most accurate can appear."""
    front: list[tuple[float, float]] = []
    best = float("-inf")
    for x, y in sorted(points, key=lambda p: (-p[0], -p[1])):
        if y > best:
            front.append((x, y))
            best = y
    front.reverse()
    return front


def front_vertices(front: list[tuple[float, float]]) -> list[list[float]]:
    """Staircase vertices of the front (sorted by chars/s ascending, F1
    descending): the boundary of what is attainable at a required speed.
    From each front point drop vertically to the next point's F1, then run
    horizontally to that point (the best F1 for any speed between the two
    is the faster point's)."""
    verts: list[list[float]] = []
    for i, (x, y) in enumerate(front):
        verts.append([x, y])
        if i + 1 < len(front):
            verts.append([x, front[i + 1][1]])
    return verts


def collect_points(fig_cfg: dict, datasets: list, inputs: mt.Inputs) -> list[dict]:
    """One record per configured system: label, group, chars/s at the
    configured thread count, macro F1 (points) clean and noisy, and the
    number of languages behind the macro (a tool's macro covers only the
    languages it supports)."""
    threads = int(fig_cfg.get("threads_for_x", 1))
    records = []
    for gname, group in fig_cfg["groups"].items():
        for row in group["systems"]:
            system_id = row["system"]
            langs = sorted({k[0] for k in mt._iter_langs(inputs, system_id)})
            if not langs:
                raise ValueError(
                    f"figure group {gname!r}: system {system_id!r} has no "
                    "cells; the figure needs its macro F1")
            macros = mt.macro_f1(inputs, system_id, langs, datasets,
                                 mt.VARIANTS)
            if row.get("timing"):
                timing = inputs.timing(row["timing"], threads)
                chars_per_s = float(timing["chars_per_s_median"])
            else:
                raise ValueError(
                    f"figure group {gname!r}: system {system_id!r} names no "
                    "timing configuration; the figure needs its throughput")
            records.append({
                "group": gname,
                "group_label": group.get("label") or gname,
                "label": row.get("label") or system_id,
                "system": system_id,
                "chars_per_s": chars_per_s,
                "f1_clean": (None if macros["clean"] is None
                             else round(macros["clean"] * 100.0, 4)),
                "f1_noisy": (None if macros["corrupted"] is None
                             else round(macros["corrupted"] * 100.0, 4)),
                "n_langs": len(langs),
            })
    return records


def build_sidecar(fig_cfg: dict, inputs: mt.Inputs, records: list[dict],
                  fronts: dict) -> dict:
    pareto_group = fig_cfg.get("pareto_group", "sat_frontier")
    return {
        "figure": FIGURE_NAME,
        "synthetic": inputs.synthetic,
        "generator": "scripts/paper/make_figures.py",
        "x_axis": {"metric": "end-to-end characters per second",
                   "threads": int(fig_cfg.get("threads_for_x", 1)),
                   "scale": "log"},
        "y_axis": {"metric": "macro F1 (main-table macro) in points"},
        "figure_size_in": list(FIGURE_SIZE_IN),
        "figure_size_pt": [FIGURE_WIDTH_PT,
                           round(FIGURE_HEIGHT_IN * PT_PER_IN, 2)],
        "pareto_group": pareto_group,
        "groups": [{"name": gname,
                    "label": next(r["group_label"] for r in records
                                  if r["group"] == gname)}
                   for gname in dict.fromkeys(r["group"] for r in records)],
        "points": records,
        "pareto_front": fronts,
        "inputs": [{"name": name, "sha256": sha}
                   for name, sha in inputs.log],
        "comment": ("Every plotted value is listed in 'points' and "
                    "'pareto_front'; regenerate the PDF and this sidecar "
                    "with scripts/paper/make_figures.py."),
    }


def render_figure(fig_cfg: dict, records: list[dict],
                  fronts: dict, synthetic: bool = False
                  ) -> "matplotlib.figure.Figure":
    """Render the two stacked panels at the ACL column width.

    Layout rules (asserted by tests/test_paper_tables.py): constrained
    layout keeps every text element clear of every other (in particular the
    lower panel's title clear of the upper panel's x-axis); the legend sits
    outside the data below both panels; the SYNTHETIC watermark (if any) is
    drawn fully inside the axes area of EACH panel, in the empty lower-left
    corner so it covers no point."""
    threads = int(fig_cfg.get("threads_for_x", 1))
    groups = list(fig_cfg["groups"])
    styles = {g: GROUP_STYLES[i % len(GROUP_STYLES)]
              for i, g in enumerate(groups)}

    plt.rcParams.update({
        "pdf.fonttype": 42,       # embed TrueType subsets; never Type 3
        "ps.fonttype": 42,
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 6.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "grid.linewidth": 0.4,
        "lines.markersize": 5,
        "legend.frameon": False,
    })
    fig, (ax_clean, ax_noisy) = plt.subplots(
        2, 1, figsize=FIGURE_SIZE_IN, sharex=True,
        constrained_layout=True)
    front_plotted = False
    for ax, key, title in ((ax_clean, "f1_clean", "Clean text"),
                           (ax_noisy, "f1_noisy", "Noisy (corrupted) text")):
        for gname in groups:
            pts = [r for r in records if r["group"] == gname
                   and r[key] is not None]
            if not pts:
                continue
            style = styles[gname]
            ax.plot([p["chars_per_s"] for p in pts], [p[key] for p in pts],
                    linestyle="none",
                    marker=style["marker"],
                    markerfacecolor="none" if style["open"] else style["color"],
                    markeredgecolor=style["color"],
                    color=style["color"],
                    label=next(r["group_label"] for r in records
                               if r["group"] == gname))
        front = fronts.get(key.removeprefix("f1_"))
        if front:
            xs = [v[0] for v in front]
            ys = [v[1] for v in front]
            ax.step(xs, ys, where="post", color="black", linewidth=0.9,
                    label=("SaT Pareto front" if not front_plotted else None))
            front_plotted = True
        ax.set_xscale("log")
        ax.set_ylabel("Macro F1")
        ax.set_title(title, fontsize=8)
        ax.grid(True, which="both", axis="x", linewidth=0.3, alpha=0.4)
        ax.grid(True, which="major", axis="y", linewidth=0.3, alpha=0.4)
        ax.set_axisbelow(True)
        if synthetic:
            ax.text(0.02, 0.04, WATERMARK_TEXT, transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=5.0, color="0.45")
    ax_noisy.set_xlabel(
        f"Characters per second ({threads} thread{'s' if threads > 1 else ''})")
    handles, labels = ax_clean.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3,
               handletextpad=0.3, columnspacing=0.9)
    return fig


def build_figure(config: dict, root: Path):
    """Resolve the config's inputs and render the figure in memory (no
    files written); returns (figure, sidecar, synthetic)."""
    if FIGURE_NAME not in config.get("figures", {}):
        raise ValueError(f"config figures: no entry for {FIGURE_NAME!r}")
    fig_cfg = config["figures"][FIGURE_NAME]
    with tempfile.TemporaryDirectory(prefix="figure_inputs_") as td:
        inputs = mt.resolve_inputs(config, root, Path(td))
        records = collect_points(fig_cfg, config["datasets"], inputs)
        pareto_group = fig_cfg.get("pareto_group", "sat_frontier")
        front_clean = pareto_front([(r["chars_per_s"], r["f1_clean"])
                                    for r in records
                                    if r["group"] == pareto_group
                                    and r["f1_clean"] is not None])
        front_noisy = pareto_front([(r["chars_per_s"], r["f1_noisy"])
                                    for r in records
                                    if r["group"] == pareto_group
                                    and r["f1_noisy"] is not None])
        fronts = {"clean": front_vertices(front_clean),
                  "noisy": front_vertices(front_noisy)}
        sidecar = build_sidecar(fig_cfg, inputs, records, fronts)
        synthetic = inputs.synthetic
    fig = render_figure(fig_cfg, records, fronts, synthetic=synthetic)
    return fig, sidecar, synthetic


def generate_figure(config: dict, root: Path, out_dir: Path) -> list[dict]:
    """Build the figure, write PDF and sidecar into out_dir, return the
    manifest entries (paths relative to the repo root)."""
    fig, sidecar, synthetic = build_figure(config, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{FIGURE_NAME}.pdf"
    fig.savefig(pdf_path, format="pdf", metadata=PDF_METADATA)
    plt.close(fig)
    sidecar_path = out_dir / f"{FIGURE_NAME}.json"
    sidecar_text = json.dumps(sidecar, indent=1, ensure_ascii=False) + "\n"
    sidecar_path.write_text(sidecar_text, encoding="utf-8")
    return [{
        "path": f"paper/figures/{FIGURE_NAME}.pdf",
        "figure": FIGURE_NAME,
        "sidecar": f"paper/figures/{FIGURE_NAME}.json",
        "synthetic": synthetic,
        "sha256": mt._sha(pdf_path.read_bytes()),
        "sidecar_sha256": mt._sha(sidecar_text.encode("utf-8")),
    }]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=GENERATED_JSON)
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--check", action="store_true",
                        help="compare the committed figure and sidecar with "
                             "a fresh regeneration; write nothing")
    args = parser.parse_args(argv)

    doc = mt.load_config(args.config)
    config = doc.get("config")
    if config is None:
        raise SystemExit(f"{args.config}: misses the 'config' section")
    mt.validate_config(config)
    entries = generate_figure(config, args.root, args.out_dir)

    if args.check:
        bad = 0
        for entry in entries:
            for key in ("path", "sidecar"):
                committed = args.root / entry[key]
                regen = args.out_dir / Path(entry[key]).name
                if not committed.is_file():
                    print(f"FAIL {entry[key]} is missing")
                    bad += 1
                elif committed.read_bytes() != regen.read_bytes():
                    print(f"FAIL {entry[key]} does not match a fresh "
                          "regeneration (hand-edited, or an input changed; "
                          "run scripts/paper/make_figures.py and review the "
                          "diff)")
                    bad += 1
                else:
                    print(f"OK   {entry[key]} matches a fresh regeneration")
        if bad:
            return 1
        print(f"\nAll generated figure files match a fresh regeneration.")
        return 0

    mt.update_manifest(doc, args.config, "figures", entries)
    for entry in entries:
        print(f"wrote {entry['path']} and {entry['sidecar']} "
              f"(synthetic={entry['synthetic']})")
    print(f"updated manifest {args.config}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

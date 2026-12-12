"""Tests for the paper's generated figure (scripts/paper/make_figures.py).

The fixture writers are shared with tests/test_paper_tables.py (the same
result-file formats); these tests pin the figure's contract (the docstring
of make_figures.py): the sidecar JSON lists every plotted value and every
omitted system with a reason, the page is exactly the ACL \\columnwidth
wide and capped in height, constrained layout keeps every text element
clear of every other (get_window_extent), the library default is drawn as
a vertical dashed line labelled with its throughput, and the PDF is
byte-deterministic (the checker compares it byte for byte).  The last
test pins the committed state: the figure and its sidecar regenerate from
the control file paper/generated.json records (the dev preview).
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))                # fixture writers
sys.path.insert(0, str(REPO / "scripts" / "paper"))

import check_numbers  # noqa: E402
import make_figures  # noqa: E402
import make_tables as mt  # noqa: E402
from test_paper_tables import build_final_fixture  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")


@pytest.fixture(scope="module")
def final_figure(tmp_path_factory):
    """The FINAL-layout fixture tree (tests/test_paper_tables.py's writer)
    with the figure and sidecar generated into a temporary directory."""
    tmp = tmp_path_factory.mktemp("final_figure")
    config = build_final_fixture(tmp)
    entries = make_figures.generate_figure(config, tmp, tmp / "figures")
    sidecar = json.loads((tmp / "figures" / "speed_accuracy.json")
                         .read_text(encoding="utf-8"))
    return tmp, config, entries, sidecar


def test_sidecar_lists_points_and_missing(final_figure):
    """The sidecar names the figure, its axes, every plotted point (label,
    group, chars/s, both variants' macro F1, the language count) and every
    omitted system with a reason; the library default's throughput is
    recorded for the vertical line."""
    _tmp, _config, entries, sidecar = final_figure
    assert entries[0]["path"] == "paper/figures/speed_accuracy.pdf"
    assert entries[0]["sidecar"] == "paper/figures/speed_accuracy.json"
    assert sidecar["figure"] == "speed_accuracy"
    assert sidecar["x_axis"] == {"metric": "end-to-end characters per "
                                 "second", "threads": 1, "scale": "log"}
    assert sidecar["y_axis"]["split"] == "test"
    assert sidecar["y_axis"]["n_langs"] == 3
    assert sidecar["y_axis"]["variants"] == {"clean": "clean",
                                            "corrupted": "corrupted"}
    assert {g["name"] for g in sidecar["groups"]} == {
        "sat_frontier", "students", "tools"}
    for point in sidecar["points"]:
        assert set(point) >= {"group", "group_label", "label",
                             "chars_per_s", "f1_clean", "f1_corrupted",
                             "n_langs"}
    # the seeds that name no timing record are omitted with a reason
    missing = {m["label"]: m for m in sidecar["missing"]}
    assert set(missing) == {"Student seed 1",
                            "Student seed 2"}
    assert all("not timed" in m["reason"] for m in missing.values())
    # the vertical line's throughput
    assert sidecar["library_default"]["chars_per_s"] == 500.0
    # every input file the figure read is recorded with its sha256
    assert all("sha256" in entry for entry in sidecar["inputs"])


def test_figure_is_acl_columnwidth(final_figure):
    """The page is exactly the ACL \\columnwidth wide (219.08 pt, the
    acl.sty of this repository) and capped in height; the sidecar records
    the size and the rendered figure matches it."""
    tmp, config, _entries, sidecar = final_figure
    assert make_figures.FIGURE_WIDTH_PT == pytest.approx(219.08)
    assert make_figures.FIGURE_SIZE_IN[0] == pytest.approx(
        make_figures.FIGURE_WIDTH_PT / make_figures.PT_PER_IN)
    assert sidecar["figure_size_pt"] == pytest.approx(
        [make_figures.FIGURE_WIDTH_PT,
         make_figures.FIGURE_HEIGHT_IN * make_figures.PT_PER_IN])
    fig, _sidecar = make_figures.build_figure(config, tmp)
    try:
        assert tuple(fig.get_size_inches()) == pytest.approx(
            make_figures.FIGURE_SIZE_IN)
    finally:
        make_figures.plt.close(fig)


def test_no_text_overlap(final_figure):
    """Constrained layout keeps every visible text element clear of every
    other (get_window_extent): titles, axis labels, tick labels and the
    legend below both panels never collide, and the ticks are pruned to
    the axis ranges so no label spills outside a panel; the legend
    carries the library default's throughput."""
    tmp, _config, _entries, _sidecar = final_figure
    config = build_final_fixture(tmp)
    fig, _sidecar = make_figures.build_figure(config, tmp)
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        texts, boxes = [], []
        for t in fig.findobj(matplotlib.text.Text):
            # skip empty and unplaced texts (their extent is a default
            # unit box, which would overlap every other unplaced text)
            if not t.get_text().strip() or not t.get_visible():
                continue
            box = t.get_window_extent(renderer)
            if box.width <= 1.5 or box.height <= 1.5:
                continue
            texts.append(t)
            boxes.append(box)
        assert len(texts) >= 8    # two titles, labels, ticks, the legend
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                assert not boxes[i].overlaps(boxes[j]), (
                    f"the text {texts[i].get_text()!r} overlaps "
                    f"{texts[j].get_text()!r}")
        # the legend entries name the groups and the library default
        legend = fig.legends[0]
        labels = [t.get_text() for t in legend.get_texts()]
        assert any("SaT frontier" in label for label in labels)
        assert any("500" in label and "library default" in label
                   for label in labels)
    finally:
        make_figures.plt.close(fig)


def test_pdf_is_byte_deterministic(final_figure):
    """Two renders of the same config produce identical PDF bytes (fixed
    metadata, no timestamps): the checker regenerates the committed PDF
    and compares byte for byte."""
    tmp, config, _entries, _sidecar = final_figure
    out1, out2 = tmp / "det1", tmp / "det2"
    make_figures.generate_figure(config, tmp, out1)
    make_figures.generate_figure(config, tmp, out2)
    assert (out1 / "speed_accuracy.pdf").read_bytes() == \
        (out2 / "speed_accuracy.pdf").read_bytes()
    assert (out1 / "speed_accuracy.json").read_bytes() == \
        (out2 / "speed_accuracy.json").read_bytes()


def test_committed_figure_matches_the_manifest():
    """The committed figure and sidecar regenerate byte for byte from the
    control file paper/generated.json records (check 6 covers them
    together with the tables; this pins it for the figure alone)."""
    failures, ok = check_numbers.check_generated(REPO / "paper", REPO)
    assert failures == []
    assert any("speed_accuracy.pdf matches" in line for line in ok)
    assert any("pareto_corrupted.pdf matches" in line for line in ok)
    assert any("pareto_clean.pdf matches" in line for line in ok)


# -- the Pareto figure (D43) -------------------------------------------------

def _rec(label, cps, clean, corr, group="rules"):
    def entry(d):
        return {"diff": d, "ci_lo": d - 0.1, "ci_hi": d + 0.1, "n_langs": 3}
    return {"group": group, "label": label, "system": label,
            "chars_per_s": cps, "clean": entry(clean),
            "corrupted": entry(corr)}


def test_pareto_region_rule():
    """The shaded region holds exactly the systems that are faster than
    the student AND more accurate (difference > 0); the student is on a
    panel's frontier exactly when that set is empty.  Worked by hand:
    a faster, better tool dominates; a faster, worse one and a slower,
    better one do not."""
    student = _rec("Student", 100.0, 0.0, 0.0, group="student")
    records = [_rec("fast-worse", 1000.0, -5.0, -40.0),
               _rec("slow-better", 10.0, 9.0, 20.0, group="sat"),
               _rec("fast-better-clean", 500.0, 1.0, -38.0)]
    corr = make_figures.pareto_region(records, student, "corrupted")
    assert corr["faster"] == ["fast-worse", "fast-better-clean"]
    assert corr["more_accurate"] == ["slow-better"]
    assert corr["faster_and_more_accurate"] == []
    assert corr["faster_ci_reaches_above_zero"] == []
    assert corr["student_on_frontier"] is True
    clean = make_figures.pareto_region(records, student, "clean")
    assert clean["faster_and_more_accurate"] == ["fast-better-clean"]
    assert clean["student_on_frontier"] is False


def test_pareto_variant_entry_flips_the_sign():
    """compare.py and tools_gate.py store student MINUS system; the figure
    plots system minus student, so the point and the CI bounds swap and
    change sign."""
    e = make_figures._pareto_variant_entry(
        {"point": -0.2058, "ci_low": -0.2083, "ci_high": -0.2033},
        "corrupted", "test")
    assert e == {"diff": 20.58, "ci_lo": 20.33, "ci_hi": 20.83}


@pytest.fixture(scope="module")
def final_pareto(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("final_pareto")
    config = build_final_fixture(tmp)
    entries = make_figures.generate_pareto(config, tmp, tmp / "figures")
    sidecars = {k: json.loads((tmp / "figures" / f"pareto_{k}.json")
                              .read_text(encoding="utf-8"))
                for k in ("corrupted", "clean")}
    return tmp, config, entries, sidecars


def test_pareto_entries_and_sidecar(final_pareto):
    """Two PDFs with sidecars; every point carries its paired difference
    (system minus student, from the compare/gate files) and CI; the SaT
    rows come from the timed seed's compare files; configured systems
    without a gate row or timing are listed in 'missing' with a reason."""
    tmp, config, entries, sidecars = final_pareto
    assert [e["path"] for e in entries] == [
        "paper/figures/pareto_corrupted.pdf",
        "paper/figures/pareto_clean.pdf"]
    side = sidecars["corrupted"]
    assert side["x_axis"]["threads"] == 1
    assert side["y_axis"]["variant"] == config["corrupted_variant"]
    sat = {p["label"]: p for p in side["points"] if p["group"] == "sat"}
    assert set(sat) == {r["label"] for r in
                        config["figures"]["pareto"]["sat"]}
    ref = json.loads((tmp / "results/final/compare" /
                      config["figures"]["pareto"]["sat"][0]["compare"])
                     .read_text(encoding="utf-8"))
    point = ref["variants"]["corrupted"]["point"]
    first = sat[config["figures"]["pareto"]["sat"][0]["label"]]
    assert first["diff"] == pytest.approx(-100.0 * point, abs=1e-3)
    assert first["ci_lo"] <= first["diff"] <= first["ci_hi"]
    for m in side["missing"]:
        assert m["reason"]
    assert set(side["region"]) == {"faster", "more_accurate",
                                   "faster_and_more_accurate",
                                   "faster_ci_reaches_above_zero",
                                   "student_on_frontier"}


def test_pareto_pdf_is_byte_deterministic(final_pareto):
    tmp, config, _entries, _sidecars = final_pareto
    out1, out2 = tmp / "p1", tmp / "p2"
    make_figures.generate_pareto(config, tmp, out1)
    make_figures.generate_pareto(config, tmp, out2)
    for name in ("pareto_corrupted", "pareto_clean"):
        assert (out1 / f"{name}.pdf").read_bytes() == \
            (out2 / f"{name}.pdf").read_bytes()
        assert (out1 / f"{name}.json").read_bytes() == \
            (out2 / f"{name}.json").read_bytes()


def _text_boxes(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    out = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_text().strip() or not t.get_visible():
            continue
        box = t.get_window_extent(renderer)
        if box.width > 1.5 and box.height > 1.5:
            out.append((t.get_text(), box))
    return out


def test_real_pareto_layout():
    """On the committed result files (the paper's own figure): no text
    element overlaps another, every annotation stays inside the axes, and
    without punctuation the shaded region is empty (the paper's claim)
    while on clean text it is not (the paper says which tools)."""
    config = mt.load_config(REPO / "paper" / "tables_config_final.json")[
        "config"]
    built = make_figures.build_pareto(config, REPO)
    try:
        for key, (fig, sidecar) in built.items():
            boxes = _text_boxes(fig)
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    assert not boxes[i][1].overlaps(boxes[j][1]), (
                        f"{key}: {boxes[i][0]!r} overlaps {boxes[j][0]!r}")
            ax = fig.axes[0]
            axbox = ax.get_window_extent()
            for ann in ax.texts:
                b = ann.get_window_extent()
                assert axbox.x0 <= b.x0 and b.x1 <= axbox.x1 and \
                    axbox.y0 <= b.y0 and b.y1 <= axbox.y1, (
                        f"{key}: {ann.get_text()!r} leaves the axes")
            assert sidecar["missing"] == []
        assert built["corrupted"][1]["region"]["student_on_frontier"]
        # without punctuation the frontier also holds on the 95% CIs
        assert built["corrupted"][1]["region"][
            "faster_ci_reaches_above_zero"] == []
        assert not built["clean"][1]["region"]["student_on_frontier"]
    finally:
        for fig, _s in built.values():
            make_figures.plt.close(fig)


def test_pareto_pair_fixture(tmp_path):
    """The second Pareto instance plots every system against the
    two-model system: its own output files, the subject's throughput from
    the later timing session, the single student as a system of ours
    (from the pair-vs-student compare file, sign flipped) and the tools
    from the pair's own gate file."""
    config = build_final_fixture(tmp_path)
    entries = make_figures.generate_pareto(config, tmp_path,
                                           tmp_path / "figures",
                                           "pareto_pair")
    assert [e["path"] for e in entries] == [
        "paper/figures/pareto_pair_corrupted.pdf",
        "paper/figures/pareto_pair_clean.pdf"]
    side = json.loads((tmp_path / "figures" / "pareto_pair_clean.json")
                      .read_text(encoding="utf-8"))
    fig_cfg = config["figures"]["pareto_pair"]
    assert side["figure"] == "pareto_pair_clean"
    assert side["student"]["system"] == fig_cfg["subject"]["system"]
    assert side["student"]["chars_per_s"] == 99000.0
    ours = [p for p in side["points"] if p["group"] == "ours"]
    assert len(ours) == 1 and ours[0]["chars_per_s"] == 101000.0
    # the pair is 3 points above the single student on clean text
    assert ours[0]["diff"] == pytest.approx(-3.0, abs=1e-3)
    punkt = next(p for p in side["points"] if p["label"] == "Punkt")
    # Punkt minus the pair, seed 0: -(0.10 + 0.03)
    assert punkt["diff"] == pytest.approx(-13.0, abs=1e-3)
    # the single student is faster than the pair in this session and is
    # listed among the faster systems, not above zero
    assert "General student" in side["region"]["faster"]
    assert "General student" not in side["region"][
        "faster_and_more_accurate"]


def test_real_pareto_pair_layout():
    """The paper's main figure on the committed result files: no text
    overlaps, every annotation inside the axes, no configured system
    missing, and on both panels no system is faster and more accurate
    than the two-model system (released seed)."""
    config = mt.load_config(REPO / "paper" / "tables_config_final.json")[
        "config"]
    built = make_figures.build_pareto(config, REPO, "pareto_pair")
    try:
        for key, (fig, sidecar) in built.items():
            boxes = _text_boxes(fig)
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    assert not boxes[i][1].overlaps(boxes[j][1]), (
                        f"{key}: {boxes[i][0]!r} overlaps {boxes[j][0]!r}")
            ax = fig.axes[0]
            axbox = ax.get_window_extent()
            for ann in ax.texts:
                b = ann.get_window_extent()
                assert axbox.x0 <= b.x0 and b.x1 <= axbox.x1 and \
                    axbox.y0 <= b.y0 and b.y1 <= axbox.y1, (
                        f"{key}: {ann.get_text()!r} leaves the axes")
            assert sidecar["missing"] == []
            assert sidecar["region"]["student_on_frontier"]
            assert len(sidecar["points"]) == 19    # 14 tools, 4 SaT, 1 ours
    finally:
        for fig, _s in built.values():
            make_figures.plt.close(fig)

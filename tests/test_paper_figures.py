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
    assert set(missing) == {"Byte student (hash) seed 1",
                            "Byte student (hash) seed 2"}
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

"""Tests for scripts/distill0/_common.py savez_atomic (G0c blocker).

Regression: savez_atomic passed a '.tmp' name to np.savez_compressed,
which appends '.npz' to any filename that lacks it.  The data landed in
'<name>.npz.tmp.npz' and the following rename raised FileNotFoundError
(teacher_clean.log, lang es), leaving a stray partial file in the
targets directory and stopping every later phase.  The fixed helper
must write compressed .npz data atomically: exact round trip through
np.load on the final path, overwrite support, and no file left behind
at the final path or as a temporary, on success or on failure.
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"
                       / "distill0"))
import _common as c  # noqa: E402


class Unpicklable:
    """savez pickles object-dtype arrays; __reduce__ fails on purpose."""

    def __reduce__(self):
        raise RuntimeError("cannot be pickled")


def tmp_leftovers(directory: Path) -> list:
    """Any file whose name contains '.tmp', at any depth."""
    return sorted(p.name for p in directory.rglob("*") if ".tmp" in p.name)


def test_round_trip_from_exact_path_and_no_tmp(tmp_path):
    # nested output dir is created on demand, as in the G0c layout
    path = tmp_path / "targets" / "es" / "corr_train_map.npz"
    kept = np.array([0, 3, 7, 11], dtype=np.int64)
    corr = np.array([0, 3, 6, 10], dtype=np.int64)

    c.savez_atomic(path, kept_clean_idx=kept, corr_pos_of_kept=corr)

    assert path.is_file()
    # the exact directory tree holds nothing else, in particular no tmp
    assert sorted(p.name for p in tmp_path.rglob("*")) == [
        "corr_train_map.npz", "es", "targets"]
    assert tmp_leftovers(tmp_path) == []
    with np.load(path) as z:
        assert sorted(z.files) == ["corr_pos_of_kept", "kept_clean_idx"]
        assert np.array_equal(z["kept_clean_idx"], kept)
        assert np.array_equal(z["corr_pos_of_kept"], corr)
    # savez_compressed, not savez: every member is deflated
    with zipfile.ZipFile(path) as zf:
        assert zf.namelist()
        assert all(i.compress_type == zipfile.ZIP_DEFLATED
                   for i in zf.infolist())


def test_overwrite_replaces_existing_file(tmp_path):
    path = tmp_path / "blocks.npz"
    c.savez_atomic(path, clean_ids=np.zeros((2, 4), dtype=np.int32))

    c.savez_atomic(path,
                   clean_ids=np.ones((3, 4), dtype=np.int32),
                   corr_ids=np.full((3, 4), 5, dtype=np.int32))

    with np.load(path) as z:
        # wholesale replace: the key set of the new save only
        assert sorted(z.files) == ["clean_ids", "corr_ids"]
        assert np.array_equal(z["clean_ids"], np.ones((3, 4), dtype=np.int32))
        assert np.array_equal(z["corr_ids"], np.full((3, 4), 5, np.int32))
    assert tmp_leftovers(tmp_path) == []


def test_failed_write_leaves_no_file_and_no_tmp(tmp_path):
    path = tmp_path / "corr_train_map.npz"
    bad = np.array([Unpicklable(), Unpicklable()], dtype=object)

    with pytest.raises(RuntimeError, match="cannot be pickled"):
        c.savez_atomic(path, kept_clean_idx=bad)

    assert not path.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_failed_write_keeps_previous_file(tmp_path):
    path = tmp_path / "corr_train_map.npz"
    good = np.arange(5, dtype=np.int64)
    c.savez_atomic(path, kept_clean_idx=good)

    with pytest.raises(RuntimeError, match="cannot be pickled"):
        c.savez_atomic(path,
                       kept_clean_idx=np.array([Unpicklable()], dtype=object))

    # the previous complete archive survives the failed overwrite
    with np.load(path) as z:
        assert np.array_equal(z["kept_clean_idx"], good)
    assert tmp_leftovers(tmp_path) == []


def test_writer_exception_cleanup(tmp_path, monkeypatch):
    path = tmp_path / "x.npz"

    def boom(file, **kw):
        raise OSError("simulated write failure")

    monkeypatch.setattr(np, "savez_compressed", boom)
    with pytest.raises(OSError, match="simulated write failure"):
        c.savez_atomic(path, a=np.arange(2))

    assert not path.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == []

"""profile_bytestudent.profile splits a pass into session.run time and the
rest, and restores the session's run method."""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "profile_bytestudent", ROOT / "scripts/speed2/profile_bytestudent.py")
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)


class FakeOrt:
    def run(self, *flat):
        time.sleep(0.002)
        return None


class FakeStudent:
    def __init__(self):
        self.ort = FakeOrt()

    def boundary_offsets(self, text):
        time.sleep(0.002)            # "pre/post-processing"
        self.ort.run("bytes", text)  # one model call per slice
        return set()


def test_profile_shares_and_restore():
    stu = FakeStudent()
    orig = stu.ort.run
    res = pb.profile(stu, [("a", "x"), ("b", "y")], passes=3, warmup=1)
    assert res["calls_per_pass"] == 2
    assert len(res["passes"]) == 3
    assert 0.2 < res["model_share_median"] < 0.8
    assert stu.ort.run == orig        # wrapper removed

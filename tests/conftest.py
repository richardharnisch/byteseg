"""Shared test isolation for the sat-cascade suite.

One pytest process runs the whole ``tests/`` tree, so process-global
state must not leak between test files.  The known global-state hazards
this conftest neutralises:

* torch's intra-op thread count (``torch.set_num_threads``).  It is
  process state: several test files call it at module level, but in a
  suite run all modules are imported during collection before any test
  runs, so only the LAST imported module's setting would survive - and
  any test that trains (``student_train.train`` sets the count from its
  config) leaks its count into every later test.  Convolution reduction
  order changes with the thread count, which flipped a float32
  1-ULP-scale assertion in tests/test_masked.py (see
  ``test_masking_is_exact``: the RF-edge byte effect is ~1e-9 in
  float64, below float32 resolution, so ``d != 0`` there was a coin
  flip on the thread count).  This fixture snapshots the count before
  every test, applies the test module's intent via its module-level
  ``TORCH_THREADS`` constant (if it declares one), and restores the
  snapshot afterwards - so each file runs under its own thread count in
  any execution order and leaks nothing.

Files that run in an environment without torch (envs/corpus) are fine:
the fixture is a no-op when torch cannot be imported.
"""
from __future__ import annotations

import sys

import pytest


@pytest.fixture(autouse=True)
def _isolate_torch_threads(request):
    try:
        import torch
    except ImportError:  # pragma: no cover - envs/corpus has no torch
        yield
        return
    prev = torch.get_num_threads()
    want = getattr(request.module, "TORCH_THREADS", None)
    if want is not None:
        torch.set_num_threads(int(want))
    try:
        yield
    finally:
        torch.set_num_threads(prev)

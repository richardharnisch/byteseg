"""D34: opt-in ORT CUDA arena cap for the GPU labeller (no GPU needed)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from microsplit import fastinfer_gpu as fg  # noqa: E402


def test_unset_is_unchanged(monkeypatch):
    monkeypatch.delenv(fg.GPU_MEM_ENV, raising=False)
    assert fg.cuda_provider_list(fg.CUDA_PROVIDERS) == fg.CUDA_PROVIDERS
    assert fg.cuda_provider_list(["CPUExecutionProvider"]) == [
        "CPUExecutionProvider"]


def test_cap_sets_cuda_options(monkeypatch):
    monkeypatch.setenv(fg.GPU_MEM_ENV, "3000")
    out = fg.cuda_provider_list(fg.CUDA_PROVIDERS)
    assert out[0] == ("CUDAExecutionProvider",
                      {"gpu_mem_limit": 3000 << 20,
                       "arena_extend_strategy": "kSameAsRequested"})
    assert out[1] == "CPUExecutionProvider"
    # existing CUDA options are kept, the cap is added
    out = fg.cuda_provider_list([("CUDAExecutionProvider", {"device_id": 0})])
    assert out[0][1]["device_id"] == 0
    assert out[0][1]["gpu_mem_limit"] == 3000 << 20
    # CPU-only lists are untouched
    assert fg.cuda_provider_list(["CPUExecutionProvider"]) == [
        "CPUExecutionProvider"]


def test_bad_cap(monkeypatch):
    monkeypatch.setenv(fg.GPU_MEM_ENV, "0")
    with pytest.raises(ValueError):
        fg.cuda_provider_list(fg.CUDA_PROVIDERS)

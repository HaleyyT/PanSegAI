"""Tests for deterministic local/Kaggle demo device selection."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from pansegai.inference.backends import choose_device


def _torch(*, cuda: bool, mps: bool) -> ModuleType:
    module = ModuleType("torch")
    module.cuda = SimpleNamespace(is_available=lambda: cuda)  # type: ignore[attr-defined]
    module.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps))  # type: ignore[attr-defined]
    return module


def test_auto_prefers_cuda_then_mps_then_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _torch(cuda=True, mps=True))
    assert choose_device("auto", allow_mps=True) == "cuda"

    monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False, mps=True))
    assert choose_device("auto", allow_mps=True) == "mps"
    assert choose_device("auto", allow_mps=False) == "cpu"

    monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False, mps=False))
    assert choose_device("auto", allow_mps=True) == "cpu"


def test_explicit_unavailable_mps_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False, mps=False))
    with pytest.raises(RuntimeError, match="cannot access Apple Metal"):
        choose_device("mps", allow_mps=True)

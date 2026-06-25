from __future__ import annotations

import pytest

from src.device_utils import resolve_device


class _Device:
    def __init__(self, available: bool):
        self.available = available

    def is_available(self) -> bool:
        return self.available


class _Torch:
    def __init__(self, cuda: bool = False, xpu: bool = False):
        self.cuda = _Device(cuda)
        self.xpu = _Device(xpu)


def test_auto_prefers_cuda_when_both_are_available():
    assert resolve_device(_Torch(cuda=True, xpu=True)) == "cuda"


def test_auto_selects_xpu_without_cuda():
    assert resolve_device(_Torch(xpu=True)) == "xpu"


def test_explicit_xpu_requires_available_device():
    with pytest.raises(RuntimeError, match="Intel XPU"):
        resolve_device(_Torch(), "xpu")


def test_auto_can_fall_back_to_cpu_for_inference():
    assert resolve_device(_Torch(), allow_cpu=True) == "cpu"

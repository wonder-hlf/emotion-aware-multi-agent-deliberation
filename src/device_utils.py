from __future__ import annotations


def xpu_available(torch_module) -> bool:
    return bool(
        hasattr(torch_module, "xpu")
        and hasattr(torch_module.xpu, "is_available")
        and torch_module.xpu.is_available()
    )


def resolve_device(torch_module, requested: str = "auto", allow_cpu: bool = False) -> str:
    requested = str(requested or "auto").lower()
    if requested not in {"auto", "cuda", "xpu", "cpu"}:
        raise ValueError(f"不支持的设备：{requested}")

    if requested == "auto":
        if torch_module.cuda.is_available():
            return "cuda"
        if xpu_available(torch_module):
            return "xpu"
        if allow_cpu:
            return "cpu"
        raise RuntimeError("未检测到CUDA或Intel XPU。仅调试时可使用 --allow-cpu。")

    if requested == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("未检测到CUDA设备。NVIDIA显卡应使用CUDA版PyTorch。")
    if requested == "xpu" and not xpu_available(torch_module):
        raise RuntimeError("未检测到Intel XPU。torch.xpu仅支持Intel GPU，不能用于NVIDIA显卡。")
    if requested == "cpu" and not allow_cpu:
        raise RuntimeError("CPU训练默认关闭，仅调试时可加入 --allow-cpu。")
    return requested


def device_name(torch_module, device: str) -> str:
    if device == "cuda":
        return torch_module.cuda.get_device_name(0)
    if device == "xpu":
        return torch_module.xpu.get_device_name(0)
    return "CPU"


def bf16_supported(torch_module, device: str) -> bool:
    module = getattr(torch_module, device, None)
    return bool(
        module is not None
        and hasattr(module, "is_bf16_supported")
        and module.is_bf16_supported()
    )

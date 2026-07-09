"""GPU 检测与硬件配置档案。

支持 NVIDIA RTX 4090 / A100 / H100，自动匹配 batch size、精度等训练参数。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GPUProfile = Literal["rtx4090", "a100_40g", "a100_80g", "h100", "unknown"]


@dataclass(frozen=True)
class GPUInfo:
    """单卡信息。"""

    index: int
    name: str
    total_mem_gb: float
    profile: GPUProfile


@dataclass(frozen=True)
class HardwareProfile:
    """训练硬件档案，由 GPU 型号推导默认参数。"""

    name: GPUProfile
    batch_size: int
    grad_accum_steps: int
    num_workers: int
    precision: str  # fp32 | bf16 | fp16
    pin_memory: bool
    compile_model: bool


# 各 GPU 档案的默认训练参数（SigLIP + Lite Transformer）
_PROFILE_DEFAULTS: dict[GPUProfile, HardwareProfile] = {
    "rtx4090": HardwareProfile(
        name="rtx4090",
        batch_size=32,
        grad_accum_steps=1,
        num_workers=8,
        precision="bf16",
        pin_memory=True,
        compile_model=False,
    ),
    "a100_40g": HardwareProfile(
        name="a100_40g",
        batch_size=64,
        grad_accum_steps=1,
        num_workers=8,
        precision="bf16",
        pin_memory=True,
        compile_model=False,
    ),
    "a100_80g": HardwareProfile(
        name="a100_80g",
        batch_size=128,
        grad_accum_steps=1,
        num_workers=12,
        precision="bf16",
        pin_memory=True,
        compile_model=True,
    ),
    "h100": HardwareProfile(
        name="h100",
        batch_size=128,
        grad_accum_steps=1,
        num_workers=16,
        precision="bf16",
        pin_memory=True,
        compile_model=True,
    ),
    "unknown": HardwareProfile(
        name="unknown",
        batch_size=8,
        grad_accum_steps=2,
        num_workers=4,
        precision="fp32",
        pin_memory=True,
        compile_model=False,
    ),
}


def _classify_gpu(name: str, mem_gb: float) -> GPUProfile:
    upper = name.upper()
    if "H100" in upper or "H200" in upper:
        return "h100"
    if "A100" in upper:
        return "a100_80g" if mem_gb >= 70 else "a100_40g"
    if "4090" in upper or "RTX 4090" in upper:
        return "rtx4090"
    if "L40" in upper or "A6000" in upper or "A5000" in upper:
        return "rtx4090"  # 24GB 级显卡复用 4090 档案
    return "unknown"


def detect_gpus() -> list[GPUInfo]:
    """检测所有可用 NVIDIA GPU。"""
    import torch

    if not torch.cuda.is_available():
        return []

    gpus: list[GPUInfo] = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        mem_gb = props.total_memory / (1024**3)
        profile = _classify_gpu(props.name, mem_gb)
        gpus.append(GPUInfo(index=i, name=props.name, total_mem_gb=mem_gb, profile=profile))
    return gpus


def resolve_profile(profile: str = "auto") -> HardwareProfile:
    """解析硬件档案。profile=auto 时取最强 GPU 的档案。"""
    if profile != "auto" and profile in _PROFILE_DEFAULTS:
        return _PROFILE_DEFAULTS[profile]  # type: ignore[index]

    gpus = detect_gpus()
    if not gpus:
        return _PROFILE_DEFAULTS["unknown"]

    priority = {"h100": 4, "a100_80g": 3, "a100_40g": 2, "rtx4090": 1, "unknown": 0}
    best = max(gpus, key=lambda g: priority.get(g.profile, 0))
    return _PROFILE_DEFAULTS[best.profile]


def apply_hardware_overrides(config, profile: HardwareProfile) -> None:
    """将硬件档案参数写入 config（就地修改）。"""
    config.training.batch_size = profile.batch_size
    config.data.num_workers = profile.num_workers
    if hasattr(config, "hardware"):
        config.hardware.precision = profile.precision
        config.hardware.grad_accum_steps = profile.grad_accum_steps
        config.hardware.pin_memory = profile.pin_memory
        config.hardware.compile_model = profile.compile_model
        config.hardware.profile = profile.name

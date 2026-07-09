"""配置加载工具。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class VisionConfig:
    name: str = "google/siglip-base-patch16-224"
    image_size: int = 224
    freeze: bool = True


@dataclass
class LanguageConfig:
    name: str = "google/gemma-2-2b"
    max_text_length: int = 64
    hidden_size: int = 2048
    freeze: bool = False
    # lite 模式：使用内置小 Transformer，无需下载大模型
    use_lite: bool = False
    lite_hidden_size: int = 256
    lite_num_layers: int = 4
    lite_num_heads: int = 4


@dataclass
class ProprioConfig:
    state_dim: int = 7
    hidden_size: int = 256
    num_layers: int = 2


@dataclass
class ActionExpertConfig:
    hidden_size: int = 512
    num_layers: int = 4
    num_heads: int = 8
    action_dim: int = 7
    chunk_size: int = 16
    flow_steps: int = 10


@dataclass
class ModelConfig:
    vision: VisionConfig = field(default_factory=VisionConfig)
    language: LanguageConfig = field(default_factory=LanguageConfig)
    proprio: ProprioConfig = field(default_factory=ProprioConfig)
    action_expert: ActionExpertConfig = field(default_factory=ActionExpertConfig)


@dataclass
class TrainingConfig:
    batch_size: int = 8
    learning_rate: float = 1e-4
    num_epochs: int = 10
    warmup_steps: int = 100
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    save_every: int = 500
    log_every: int = 50


@dataclass
class DataConfig:
    dataset_path: str = "data/toy_pick_place"
    num_workers: int = 2
    train_split: float = 0.9
    norm_stats_path: str | None = None


@dataclass
class HardwareConfig:
    profile: str = "auto"  # auto | rtx4090 | a100_40g | a100_80g | h100
    auto_tune: bool = True
    precision: str = "bf16"  # fp32 | bf16 | fp16
    grad_accum_steps: int = 1
    pin_memory: bool = True
    compile_model: bool = False
    num_gpus: int = 1


@dataclass
class SimConfig:
    env_id: str = "FetchPickAndPlace-v4"
    max_episode_steps: int = 50
    policy: str = "heuristic"
    num_episodes: int = 20
    headless: bool = True
    render_res: int = 480


@dataclass
class IsaacConfig:
    """Isaac Sim / Isaac Lab 配置。"""

    task: str = "lift_cube"
    task_id: str = "Isaac-Lift-Cube-Franka-v0"
    presets: str = "single_camera,rgb128"
    enable_cameras: bool = True
    headless: bool = True
    device: str = "cuda:0"
    num_envs: int = 1
    num_episodes: int = 50
    max_episode_steps: int = 100


@dataclass
class InferenceConfig:
    device: str = "auto"
    flow_steps: int = 10


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    isaac: IsaacConfig = field(default_factory=IsaacConfig)


def _dict_to_dataclass(cls: type, data: dict[str, Any]) -> Any:
    """将嵌套 dict 递归转换为 dataclass。"""
    if not hasattr(cls, "__dataclass_fields__"):
        return data
    type_hints = get_type_hints(cls)
    kwargs = {}
    for key, value in data.items():
        if key not in type_hints:
            continue
        ft = type_hints[key]
        if isinstance(value, dict) and hasattr(ft, "__dataclass_fields__"):
            kwargs[key] = _dict_to_dataclass(ft, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> Config:
    """从 YAML 文件加载配置。"""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return _dict_to_dataclass(Config, raw)


def resolve_device(device: str = "auto") -> str:
    """解析推理/训练设备。"""
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

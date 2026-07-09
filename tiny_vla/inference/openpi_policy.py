"""openpi (π₀ / π₀.₅) 策略适配器 — 方案 B 集成。

将 Physical Intelligence 的 openpi 预训练模型接入 tiny-vla，支持:
  - 本地推理: 加载 π₀.₅ checkpoint，调用 policy.infer()
  - 远程推理: 通过 websocket 连接 GPU 服务器（适合 Mac 无 NVIDIA GPU 场景）

用法:
    from tiny_vla.inference import OpenPIPolicy

    policy = OpenPIPolicy.from_preset("pi05_droid")
    result = policy.infer(observation)
    actions = result["actions"]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from tiny_vla.inference.observations import ObsFormat, random_observation
from tiny_vla.utils.config import resolve_device

logger = logging.getLogger(__name__)


class OpenPINotInstalledError(ImportError):
    """openpi 未安装时抛出。"""


@dataclass(frozen=True)
class OpenPIPreset:
    """预训练模型预设。"""

    name: str
    config_name: str
    checkpoint: str
    obs_format: ObsFormat
    description: str


PRESETS: dict[str, OpenPIPreset] = {
    "pi05_droid": OpenPIPreset(
        name="pi05_droid",
        config_name="pi05_droid",
        checkpoint="gs://openpi-assets/checkpoints/pi05_droid",
        obs_format="droid",
        description="π₀.₅ fine-tuned on DROID, strong language following",
    ),
    "pi05_libero": OpenPIPreset(
        name="pi05_libero",
        config_name="pi05_libero",
        checkpoint="gs://openpi-assets/checkpoints/pi05_libero",
        obs_format="libero",
        description="π₀.₅ fine-tuned on LIBERO benchmark",
    ),
    "pi05_base": OpenPIPreset(
        name="pi05_base",
        config_name="pi05_libero",
        checkpoint="gs://openpi-assets/checkpoints/pi05_base",
        obs_format="libero",
        description="π₀.₅ base model for fine-tuning",
    ),
    "pi0_droid": OpenPIPreset(
        name="pi0_droid",
        config_name="pi0_droid",
        checkpoint="gs://openpi-assets/checkpoints/pi0_droid",
        obs_format="droid",
        description="π₀ fine-tuned on DROID",
    ),
    "pi0_aloha_towel": OpenPIPreset(
        name="pi0_aloha_towel",
        config_name="pi0_aloha_towel",
        checkpoint="gs://openpi-assets/checkpoints/pi0_aloha_towel",
        obs_format="aloha",
        description="π₀ fine-tuned for towel folding on ALOHA",
    ),
}


def _require_openpi():
    try:
        from openpi.policies import policy_config  # noqa: F401
        from openpi.training import config as openpi_config  # noqa: F401
    except ImportError as e:
        raise OpenPINotInstalledError(
            "openpi 未安装。请运行: bash scripts/setup_openpi.sh\n"
            "或参考 README「方案 B: openpi 集成」章节手动安装。"
        ) from e


def _resolve_pytorch_device(device: str = "auto") -> str:
    """将 tiny-vla 设备名映射为 openpi PyTorch 设备。"""
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


class OpenPIPolicy:
    """openpi π₀ / π₀.₅ 策略封装。

    本地模式加载完整模型；远程模式通过 websocket 调用 GPU 服务器。
    """

    def __init__(
        self,
        policy: Any,
        preset: OpenPIPreset,
        *,
        mode: Literal["local", "remote"] = "local",
        metadata: dict[str, Any] | None = None,
    ):
        self._policy = policy
        self.preset = preset
        self.mode = mode
        self.metadata = metadata or {}

    @property
    def obs_format(self) -> ObsFormat:
        return self.preset.obs_format

    def infer(self, observation: dict) -> dict:
        """运行推理，返回 openpi 标准输出 dict（含 actions、policy_timing 等）。"""
        return self._policy.infer(observation)

    def get_action(self, observation: dict) -> np.ndarray:
        """便捷接口：仅返回动作 chunk。"""
        return self.infer(observation)["actions"]

    def random_observation(self, seed: int | None = None) -> dict:
        """生成与当前 preset 匹配的随机观测。"""
        return random_observation(self.preset.obs_format, seed=seed)

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        checkpoint_dir: str | Path | None = None,
        device: str = "auto",
        default_prompt: str | None = None,
    ) -> "OpenPIPolicy":
        """从预设名称加载本地 openpi 策略。"""
        _require_openpi()
        from openpi.policies import policy_config
        from openpi.training import config as openpi_config

        if preset not in PRESETS:
            available = ", ".join(sorted(PRESETS))
            raise ValueError(f"未知 preset: {preset}，可选: {available}")

        spec = PRESETS[preset]
        train_config = openpi_config.get_config(spec.config_name)
        ckpt = checkpoint_dir or spec.checkpoint

        logger.info("加载 openpi 模型: preset=%s checkpoint=%s", preset, ckpt)
        policy = policy_config.create_trained_policy(
            train_config,
            ckpt,
            default_prompt=default_prompt,
            pytorch_device=_resolve_pytorch_device(device),
        )
        return cls(policy, spec, mode="local", metadata=getattr(policy, "metadata", {}))

    @classmethod
    def from_config(cls, config_path: str | Path = "configs/openpi_pi05_droid.yaml") -> "OpenPIPolicy":
        """从 YAML 配置加载策略。"""
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        openpi_cfg = cfg.get("openpi", cfg)
        mode = openpi_cfg.get("mode", "local")

        if mode == "remote":
            return cls.from_remote(
                host=openpi_cfg["remote"]["host"],
                port=openpi_cfg["remote"].get("port", 8000),
                preset=openpi_cfg.get("preset", "pi05_droid"),
                api_key=openpi_cfg["remote"].get("api_key"),
            )

        return cls.from_preset(
            preset=openpi_cfg.get("preset", "pi05_droid"),
            checkpoint_dir=openpi_cfg.get("checkpoint"),
            device=openpi_cfg.get("device", "auto"),
            default_prompt=openpi_cfg.get("default_prompt"),
        )

    @classmethod
    def from_remote(
        cls,
        host: str = "localhost",
        port: int = 8000,
        preset: str = "pi05_droid",
        api_key: str | None = None,
    ) -> "OpenPIPolicy":
        """连接远程 openpi policy server（无需本地 GPU）。"""
        try:
            from openpi_client import websocket_client_policy
        except ImportError as e:
            raise OpenPINotInstalledError(
                "openpi-client 未安装。请运行: pip install -e '.[openpi-remote]'"
            ) from e

        if preset not in PRESETS:
            raise ValueError(f"未知 preset: {preset}")

        spec = PRESETS[preset]
        client = websocket_client_policy.WebsocketClientPolicy(host=host, port=port, api_key=api_key)
        metadata = client.get_server_metadata()
        logger.info("已连接远程 openpi server: %s:%s metadata=%s", host, port, metadata)
        return cls(client, spec, mode="remote", metadata=metadata)

    @classmethod
    def list_presets(cls) -> list[dict[str, str]]:
        """列出所有可用预设。"""
        return [
            {
                "name": p.name,
                "config_name": p.config_name,
                "checkpoint": p.checkpoint,
                "obs_format": p.obs_format,
                "description": p.description,
            }
            for p in PRESETS.values()
        ]

"""推理策略封装。

将 TinyVLA 包装为机器人策略接口，便于接入仿真或真机。
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from tiny_vla.models.tiny_vla import TinyVLA
from tiny_vla.utils.config import Config, load_config, resolve_device


class VLAPolicy:
    """VLA 策略：观测 → 动作 chunk。

    用法:
        policy = VLAPolicy.from_checkpoint("checkpoints/final.pt")
        actions = policy.get_action(image, "pick up the red cube", proprio_state)
    """

    def __init__(self, model: TinyVLA, config: Config):
        self.model = model
        self.config = config
        self.device = resolve_device(config.inference.device)
        self.model.to(self.device)
        self.model.eval()

        image_size = config.model.vision.image_size
        self.image_transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def preprocess_image(self, image: Image.Image | torch.Tensor) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            return image.unsqueeze(0).to(self.device) if image.dim() == 3 else image.to(self.device)
        tensor = self.image_transform(image.convert("RGB"))
        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def get_action(
        self,
        image: Image.Image | torch.Tensor,
        instruction: str,
        proprio_state: torch.Tensor | list | None = None,
        num_flow_steps: int | None = None,
    ) -> torch.Tensor:
        """
        根据观测预测动作 chunk。

        Args:
            image:           相机图像
            instruction:     任务指令
            proprio_state:   机器人状态，shape (state_dim,)
            num_flow_steps:  flow matching 积分步数

        Returns:
            actions: shape (chunk_size, action_dim)
        """
        pixel_values = self.preprocess_image(image)

        if proprio_state is None:
            proprio = torch.zeros(1, self.config.model.proprio.state_dim, device=self.device)
        elif isinstance(proprio_state, list):
            proprio = torch.tensor([proprio_state], dtype=torch.float32, device=self.device)
        else:
            proprio = proprio_state.unsqueeze(0).to(self.device) if proprio_state.dim() == 1 else proprio_state.to(self.device)

        actions = self.model.predict(
            pixel_values=pixel_values,
            texts=[instruction],
            proprio_state=proprio,
            num_flow_steps=num_flow_steps or self.config.inference.flow_steps,
        )
        return actions.squeeze(0).cpu()

    @classmethod
    def from_checkpoint(cls, path: str | Path, config_path: str | Path | None = None) -> "VLAPolicy":
        cfg = load_config(config_path) if config_path else None
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        config = cfg or ckpt["config"]
        model = TinyVLA(config)
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(model, config)

    @classmethod
    def from_config(cls, config_path: str | Path = "configs/default.yaml") -> "VLAPolicy":
        """无需 checkpoint，用随机初始化模型做结构验证。"""
        config = load_config(config_path)
        model = TinyVLA(config)
        return cls(model, config)

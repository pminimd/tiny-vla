"""视觉编码器模块。

对应 π₀ 架构中的 Stage 1: SigLIP Vision Transformer。

职责:
  - 将相机 RGB 图像编码为 patch token 序列
  - 每个 16×16 patch 变成一个 token，供后续语言模型消费

π₀ 原版: SigLIP ViT (~400M)，每相机 256 个 token
本仓库:  使用 google/siglip-base-patch16-224 (~86M)，适合本地实验

数据流:
  image (B, 3, H, W)  →  vision_tokens (B, N_patches, D_vis)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoProcessor


def _vision_hidden_size(model) -> int:
    """从视觉模型配置中读取 hidden size（兼容 SigLIP 等结构）。"""
    config = model.config
    if hasattr(config, "vision_config"):
        return config.vision_config.hidden_size
    if hasattr(config, "hidden_size"):
        return config.hidden_size
    raise AttributeError(f"Cannot infer vision hidden_size from {type(config).__name__}")


class VisionEncoder(nn.Module):
    """基于 SigLIP 的视觉编码器封装。

    Example:
        >>> encoder = VisionEncoder("google/siglip-base-patch16-224")
        >>> tokens = encoder(pixel_values)  # (B, 196, 768)
    """

    def __init__(
        self,
        model_name: str = "google/siglip-base-patch16-224",
        freeze: bool = True,
        output_proj_dim: int | None = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.backbone = AutoModel.from_pretrained(model_name)
        self.hidden_size = _vision_hidden_size(self.backbone)  # SigLIP-base: 768

        # 可选：将视觉维度投影到语言模型维度
        self.proj: nn.Linear | None = None
        if output_proj_dim is not None and output_proj_dim != self.hidden_size:
            self.proj = nn.Linear(self.hidden_size, output_proj_dim)
            self.output_dim = output_proj_dim
        else:
            self.output_dim = self.hidden_size

        if freeze:
            self.freeze()

    def freeze(self) -> None:
        """冻结视觉塔权重（迁移学习常用策略）。"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def train(self, mode: bool = True) -> "VisionEncoder":
        super().train(mode)
        # 冻结时保持 backbone 为 eval 模式（关闭 dropout 等）
        if not any(p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
        return self

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: 预处理后的图像张量, shape (B, 3, H, W)
                          值域通常为 [-1, 1] 或 ImageNet 归一化

        Returns:
            vision_tokens: shape (B, num_patches, D)
                           SigLIP-base 224×224 → 14×14 = 196 patches
        """
        outputs = self.backbone.vision_model(pixel_values=pixel_values)
        tokens = outputs.last_hidden_state  # (B, N, D)

        if self.proj is not None:
            tokens = self.proj(tokens)
        return tokens

    @classmethod
    def build_processor(cls, model_name: str):
        """获取与模型配套的图像预处理器。"""
        return AutoProcessor.from_pretrained(model_name)

    def num_patches(self, image_size: int = 224) -> int:
        """计算给定分辨率下的 patch 数量。"""
        patch_size = self.backbone.config.vision_config.patch_size
        return (image_size // patch_size) ** 2

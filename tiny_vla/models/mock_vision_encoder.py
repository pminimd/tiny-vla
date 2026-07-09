"""极简 CNN 视觉编码器，无需下载预训练权重，适合离线演示。

教学用途: 理解 vision encoder 在 pipeline 中的角色。
生产环境请使用 models/vision_encoder.py 中的 SigLIP。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MockVisionEncoder(nn.Module):
    """轻量 CNN → patch tokens，约 1M 参数。"""

    def __init__(self, output_dim: int = 256, image_size: int = 224, patch_size: int = 16):
        super().__init__()
        self.output_dim = output_dim
        self.num_patches = (image_size // patch_size) ** 2

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((image_size // patch_size, image_size // patch_size)),
        )
        self.proj = nn.Linear(128, output_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(pixel_values)  # (B, 128, 14, 14)
        B, C, H, W = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # (B, H*W, C)
        return self.proj(tokens)

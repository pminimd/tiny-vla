#!/usr/bin/env python3
"""示例 01: 视觉编码器 — 理解 VLA 的第一站。

运行:
    python examples/01_vision_encoder_demo.py

你将看到:
  - SigLIP 如何将图像编码为 patch tokens
  - 或 MockVisionEncoder 的离线替代方案
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image
import numpy as np

from tiny_vla.models.mock_vision_encoder import MockVisionEncoder


def create_demo_image() -> Image.Image:
    """创建一张简单的红绿蓝方块图。"""
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[30:90, 30:90] = [200, 50, 50]    # 红
    arr[30:90, 130:190] = [50, 200, 50]  # 绿
    arr[130:190, 80:140] = [50, 50, 200] # 蓝
    return Image.fromarray(arr)


def main():
    print("=" * 60)
    print("示例 01: 视觉编码器 (Vision Encoder)")
    print("=" * 60)
    print()
    print("π₀ 使用 SigLIP ViT 将图像切分为 16×16 patch，每个 patch 变成一个 token。")
    print("这些 token 携带视觉语义，后续会与文本、机器人状态一起送入语言模型。")
    print()

    # 使用 Mock 编码器（无需下载），结构与 SigLIP 输出一致
    encoder = MockVisionEncoder(output_dim=256, image_size=224)
    encoder.eval()

    # 准备输入: 归一化到 [-1, 1]
    image = create_demo_image()
    arr = np.array(image).astype(np.float32) / 255.0
    pixel_values = torch.tensor(arr).permute(2, 0, 1).unsqueeze(0)
    pixel_values = pixel_values * 2 - 1  # [-1, 1]

    with torch.no_grad():
        tokens = encoder(pixel_values)

    print(f"输入图像: {tuple(pixel_values.shape)}  (B, C, H, W)")
    print(f"输出 tokens: {tuple(tokens.shape)}  (B, num_patches, hidden_dim)")
    print(f"Patch 数量: {encoder.num_patches} (= (224/16)² = 14²)")
    print(f"每个 token 维度: {encoder.output_dim}")
    print()
    print("→ 下一步: 这些 vision tokens 将与 text tokens、proprio token 拼接")
    print("  参见 examples/02_multimodal_fusion_demo.py")


if __name__ == "__main__":
    main()

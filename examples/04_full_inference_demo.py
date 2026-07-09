#!/usr/bin/env python3
"""示例 04: 完整 VLA 推理 — 从图像+指令到动作轨迹。

运行:
    python examples/04_full_inference_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from tiny_vla.inference.policy import VLAPolicy
from tiny_vla.utils.config import load_config


def create_scene() -> Image.Image:
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[80:140, 60:120] = [220, 60, 60]  # 红色物体
    arr[160:200, 140:200] = [80, 80, 80]  # 灰色桌面区域
    return Image.fromarray(arr)


def main():
    print("=" * 60)
    print("示例 04: 完整 VLA 推理")
    print("=" * 60)
    print()

    config = load_config("configs/lite.yaml")
    policy = VLAPolicy.from_config("configs/lite.yaml")

    image = create_scene()
    instruction = "pick up the red cube"
    proprio = [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]  # 初始末端位姿 + 夹爪张开

    print(f"指令: \"{instruction}\"")
    print(f"本体状态: {proprio}")
    print()

    actions = policy.get_action(image, instruction, proprio)
    print(f"预测动作轨迹: {tuple(actions.shape)}")
    print(f"  chunk_size={config.model.action_expert.chunk_size}")
    print(f"  action_dim={config.model.action_expert.action_dim}")
    print()
    print("前 3 步动作预览:")
    for i in range(min(3, actions.shape[0])):
        vals = ", ".join(f"{v:.3f}" for v in actions[i].tolist())
        print(f"  step {i}: [{vals}]")
    print()
    print("→ 训练模型见 examples/05_train_toy_task.py")


if __name__ == "__main__":
    main()

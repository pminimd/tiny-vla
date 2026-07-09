#!/usr/bin/env python3
"""生成玩具抓取-放置数据集。

运行:
    python scripts/generate_toy_data.py --output data/toy_pick_place --num-samples 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


INSTRUCTIONS = [
    "pick up the red cube",
    "place the object on the table",
    "move to the blue block",
    "grasp the green cylinder",
    "put the item in the box",
]

COLORS = {
    "red": (220, 60, 60),
    "blue": (60, 60, 220),
    "green": (60, 200, 60),
    "yellow": (220, 200, 60),
}


def generate_scene(rng: np.random.RandomState) -> tuple[Image.Image, list[float]]:
    """生成随机场景图和对应的目标位置。"""
    img = Image.new("RGB", (224, 224), (240, 240, 235))
    draw = ImageDraw.Draw(img)

    # 桌面
    draw.rectangle([20, 160, 204, 210], fill=(180, 170, 160))

    # 随机物体
    color_name = rng.choice(list(COLORS.keys()))
    color = COLORS[color_name]
    cx, cy = rng.randint(40, 180), rng.randint(40, 140)
    size = rng.randint(15, 35)
    draw.rectangle([cx - size, cy - size, cx + size, cy + size], fill=color)

    # 目标位置 (归一化到 [-1, 1])
    target = [
        (cx - 112) / 112,
        (cy - 112) / 112,
        0.3 + rng.rand() * 0.2,
        0.0, 0.0, 0.0,
        rng.choice([0.0, 1.0]),
    ]
    return img, target


def generate_trajectory(
    start: list[float],
    target: list[float],
    chunk_size: int,
) -> list[list[float]]:
    """生成从 start 到 target 的平滑插值轨迹。"""
    actions = []
    for t in range(1, chunk_size + 1):
        alpha = t / chunk_size
        step = [start[i] * (1 - alpha) + target[i] * alpha for i in range(len(start))]
        actions.append(step)
    return actions


def main():
    parser = argparse.ArgumentParser(description="生成玩具 VLA 数据集")
    parser.add_argument("--output", type=str, default="data/toy_pick_place")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=16)
    args = parser.parse_args()

    output_dir = Path(args.output)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.jsonl"
    with open(manifest_path, "w") as f:
        for i in range(args.num_samples):
            rng = np.random.RandomState(i)
            image, target = generate_scene(rng)
            image_name = f"{i:05d}.png"
            image.save(images_dir / image_name)

            proprio = [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]
            actions = generate_trajectory(proprio, target, args.chunk_size)

            sample = {
                "image": f"images/{image_name}",
                "instruction": INSTRUCTIONS[i % len(INSTRUCTIONS)],
                "proprio": proprio,
                "actions": actions,
            }
            f.write(json.dumps(sample) + "\n")

    print(f"已生成 {args.num_samples} 条样本 → {output_dir}")
    print(f"  manifest: {manifest_path}")
    print(f"  images:   {images_dir}/")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""服务器无头仿真数据采集（Linux + NVIDIA GPU 环境）。

使用 EGL 离屏渲染，无需显示器。输出格式与 ToyPickPlaceDataset 兼容。

用法:
    python scripts/server_collect_sim.py --episodes 200 --output data/sim_fetch
    python scripts/server_collect_sim.py --episodes 500 --policy heuristic --num-workers 4
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _setup_headless():
    """配置 MuJoCo 无头渲染（Linux 服务器）。"""
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def main():
    parser = argparse.ArgumentParser(description="服务器无头仿真数据采集")
    parser.add_argument("--output", type=str, default="data/sim_fetch")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--policy", choices=["heuristic", "random"], default="heuristic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true", default=True)
    args = parser.parse_args()

    _setup_headless()

    from tiny_vla.sim.collector import SimDataCollector

    collector = SimDataCollector(
        output_dir=args.output,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )
    count = collector.collect(
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        policy=args.policy,
    )
    print(f"已采集 {count} 条样本 → {args.output}")
    print(f"下一步: python scripts/server_train.py --config configs/server/rtx4090_sim_fetch.yaml")


if __name__ == "__main__":
    main()

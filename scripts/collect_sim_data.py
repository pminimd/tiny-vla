#!/usr/bin/env python3
"""从 Gymnasium FetchPickAndPlace 仿真采集训练数据。

MacBook 上运行:
    pip install -e ".[mac]"
    python scripts/collect_sim_data.py --episodes 20

预览（Mac 安全，导出 GIF）:
    python scripts/collect_sim_data.py --render

交互式 3D 窗口（需 mjpython）:
    mjpython scripts/collect_sim_data.py --viewer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tiny_vla.sim.collector import SimDataCollector
from tiny_vla.sim.preview import preview_episode_gif, preview_episode_interactive


def main():
    parser = argparse.ArgumentParser(description="从仿真环境采集 VLA 数据")
    parser.add_argument("--output", type=str, default="data/sim_fetch")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--policy", choices=["heuristic", "random"], default="heuristic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--render",
        action="store_true",
        help="录制一回合预览 GIF（Mac 安全，无需 GUI）",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="打开交互式 3D 窗口（必须用 mjpython 运行）",
    )
    parser.add_argument(
        "--gif-path",
        type=str,
        default="data/sim_fetch/preview.gif",
        help="--render 时 GIF 输出路径",
    )
    args = parser.parse_args()

    if args.render and args.viewer:
        parser.error("--render 和 --viewer 不能同时使用")

    if args.render:
        preview_episode_gif(
            output=args.gif_path,
            seed=args.seed,
            max_steps=args.max_steps,
        )
        return

    if args.viewer:
        preview_episode_interactive(seed=args.seed, max_steps=args.max_steps)
        return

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
    print("下一步: python examples/06_sim_train.py")


if __name__ == "__main__":
    main()

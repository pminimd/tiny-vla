#!/usr/bin/env python3
"""Isaac Sim 无头数据采集（Linux + NVIDIA GPU）。

需先安装 Isaac Lab: bash scripts/setup_isaac.sh

用法:
    python scripts/server_collect_isaac.py --task lift_cube --episodes 50
    python scripts/server_collect_isaac.py --task reach --episodes 100 --device cuda:0
    python scripts/server_collect_isaac.py --list-tasks
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description="Isaac Sim 数据采集")
    parser.add_argument("--task", type=str, default="lift_cube", help="任务别名或 task_id")
    parser.add_argument("--output", type=str, default=None, help="输出目录")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--policy", choices=["random", "sample"], default="random")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--no-headless", action="store_true", help="开启 GUI（调试用）")
    args = parser.parse_args()

    from tiny_vla.sim.isaac_launcher import IsaacSimContext, IsaacSimNotInstalledError
    from tiny_vla.sim.isaac_tasks import ISAAC_TASKS, resolve_task

    if args.list_tasks:
        print("可用 Isaac 任务:")
        for name, spec in ISAAC_TASKS.items():
            print(f"  {name:20s}  {spec.task_id}  presets={spec.presets or 'none'}")
            print(f"    {spec.description}")
        return

    spec = resolve_task(args.task)
    output = args.output or f"data/isaac_{args.task}"

    # EULA（Isaac Sim 无头模式需要）
    os.environ.setdefault("ACCEPT_EULA", "Y")

    try:
        ctx = IsaacSimContext(
            headless=not args.no_headless,
            enable_cameras=spec.enable_cameras,
            device=args.device,
        )
        ctx.launch()
    except IsaacSimNotInstalledError as e:
        print(f"错误: {e}")
        sys.exit(1)

    try:
        from tiny_vla.sim.isaac_collector import IsaacDataCollector

        collector = IsaacDataCollector(output_dir=output, chunk_size=args.chunk_size, seed=args.seed)
        count = collector.collect(
            spec,
            num_episodes=args.episodes,
            max_steps=args.max_steps,
            policy="sample" if args.policy == "sample" else "random",
            device=args.device,
        )
        print(f"已采集 {count} 条样本 → {output}")
        print(f"下一步: python scripts/server_train.py --config configs/server/rtx4090_isaac_lift.yaml")
    finally:
        ctx.close()


if __name__ == "__main__":
    main()

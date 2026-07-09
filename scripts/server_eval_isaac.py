#!/usr/bin/env python3
"""Isaac Sim 闭环评估 — 将训练好的 VLAPolicy 回灌 Isaac Lab 环境。

用法:
    python scripts/server_eval_isaac.py \\
        --checkpoint checkpoints/server/rtx4090_isaac_lift/final.pt \\
        --task lift_cube --episodes 10
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description="Isaac Sim 闭环评估")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--task", type=str, default="lift_cube")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save-images", action="store_true", help="保存每回合首帧")
    parser.add_argument("--output-dir", type=str, default="eval_isaac")
    args = parser.parse_args()

    os.environ.setdefault("ACCEPT_EULA", "Y")

    from tiny_vla.sim.isaac_launcher import IsaacSimContext, IsaacSimNotInstalledError
    from tiny_vla.sim.isaac_tasks import resolve_task

    spec = resolve_task(args.task)

    try:
        ctx = IsaacSimContext(headless=True, enable_cameras=spec.enable_cameras, device=args.device)
        ctx.launch()
    except IsaacSimNotInstalledError as e:
        print(f"错误: {e}")
        sys.exit(1)

    try:
        from tiny_vla.inference.policy import VLAPolicy
        from tiny_vla.sim.isaac_env import IsaacLabEnv
        from tiny_vla.training.normalizer import DatasetNormStats, NormStats

        policy = VLAPolicy.from_checkpoint(args.checkpoint, config_path=args.config)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        norm_stats = None
        if "norm_stats" in ckpt:
            ns = ckpt["norm_stats"]
            norm_stats = DatasetNormStats(
                proprio=NormStats(**ns["proprio"]),
                actions=NormStats(**ns["actions"]),
            )

        action_dim = policy.config.model.action_expert.action_dim
        successes = 0
        total_rewards = []
        out_dir = Path(args.output_dir)
        if args.save_images:
            out_dir.mkdir(parents=True, exist_ok=True)

        for ep in range(args.episodes):
            env = IsaacLabEnv(spec, device=args.device)
            _, first = env.reset(seed=ep)
            ep_reward = 0.0
            terminated = False

            if args.save_images:
                Image.fromarray(first.image).save(out_dir / f"ep_{ep:03d}_start.png")

            for step in range(args.max_steps):
                proprio = first.proprio if step == 0 else result.proprio
                if norm_stats:
                    p = norm_stats.proprio.normalize(torch.tensor([proprio], dtype=torch.float32))
                    proprio = p.squeeze(0).tolist()

                image = first.image if step == 0 else result.image
                action_chunk = policy.get_action(
                    image=Image.fromarray(image),
                    instruction=first.instruction,
                    proprio_state=proprio,
                )

                action = action_chunk[0].numpy()[:action_dim]
                action = np.clip(action, -1.0, 1.0).astype(np.float32)
                result = env.step(action)
                ep_reward += result.reward

                if result.terminated or result.truncated:
                    terminated = result.terminated
                    break
            else:
                terminated = False

            if terminated:
                successes += 1
            total_rewards.append(ep_reward)
            env.close()
            print(f"Episode {ep + 1}: reward={ep_reward:.3f} success={terminated}")

        n = args.episodes
        print(f"\n评估完成: {n} episodes")
        print(f"  成功率: {successes}/{n} ({100 * successes / n:.1f}%)")
        print(f"  平均 reward: {np.mean(total_rewards):.3f}")
    finally:
        ctx.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""闭环仿真评估 — 将训练好的 VLAPolicy 回灌 MuJoCo 环境。

用法:
    python scripts/server_eval_sim.py --checkpoint checkpoints/server/rtx4090_sim_fetch/final.pt
    python scripts/server_eval_sim.py --checkpoint checkpoints/server/rtx4090_sim_fetch/final.pt --episodes 20 --render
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


def _setup_headless():
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")


def main():
    parser = argparse.ArgumentParser(description="闭环仿真评估")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--render", action="store_true", help="保存评估 GIF")
    parser.add_argument("--gif-dir", type=str, default="eval_gifs")
    args = parser.parse_args()

    _setup_headless()

    from tiny_vla.inference.policy import VLAPolicy
    from tiny_vla.sim.fetch_env import FetchPickPlaceEnv, build_instruction, extract_proprio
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
    gif_dir = Path(args.gif_dir)
    if args.render:
        gif_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(args.episodes):
        env = FetchPickPlaceEnv(max_episode_steps=args.max_steps, seed=ep)
        obs, first = env.reset(seed=ep)
        ep_reward = 0.0
        frames: list[np.ndarray] = [first.image] if args.render else []
        instruction = first.instruction
        terminated = False

        for _ in range(args.max_steps):
            proprio = extract_proprio(obs)
            if norm_stats:
                proprio_t = norm_stats.proprio.normalize(torch.tensor([proprio], dtype=torch.float32))
                proprio = proprio_t.squeeze(0).tolist()

            action_chunk = policy.get_action(
                image=Image.fromarray(frames[-1] if frames else first.image),
                instruction=instruction,
                proprio_state=proprio,
            )

            action = action_chunk[0].numpy()[:action_dim]
            action = np.clip(action, -1.0, 1.0).astype(np.float32)

            result = env.step(action)
            obs = result.observation
            instruction = build_instruction(obs)
            ep_reward += result.reward
            if args.render:
                frames.append(result.image)

            if result.terminated or result.truncated:
                terminated = result.terminated
                break
        else:
            terminated = False

        if terminated:
            successes += 1
        total_rewards.append(ep_reward)
        env.close()

        if args.render and frames:
            try:
                import imageio
                imageio.mimsave(gif_dir / f"ep_{ep:03d}.gif", frames, fps=10)
            except ImportError:
                pass

        print(f"Episode {ep + 1}: reward={ep_reward:.3f} success={terminated}")

    n = args.episodes
    print(f"\n评估完成: {n} episodes")
    print(f"  成功率: {successes}/{n} ({100 * successes / n:.1f}%)")
    print(f"  平均 reward: {np.mean(total_rewards):.3f}")


if __name__ == "__main__":
    main()

"""从仿真环境采集 VLA 训练数据。

输出格式与 ToyPickPlaceDataset 兼容:
  data/sim_fetch/
    ├── manifest.jsonl
    └── images/
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from tiny_vla.sim.fetch_env import FetchPickPlaceEnv
from tiny_vla.sim.policy import heuristic_pick_place, random_action


class SimDataCollector:
    """仿真数据采集器。"""

    def __init__(
        self,
        output_dir: str | Path = "data/sim_fetch",
        chunk_size: int = 16,
        image_size: int = 224,
        seed: int = 42,
    ):
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.chunk_size = chunk_size
        self.image_size = image_size
        self.seed = seed

    def _save_image(self, image: np.ndarray, path: Path) -> None:
        img = Image.fromarray(image)
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        img.save(path)

    def _build_action_chunks(
        self,
        actions: list[list[float]],
        start_idx: int,
    ) -> list[list[float]] | None:
        """从轨迹中截取 action chunk。"""
        end = start_idx + self.chunk_size
        if end > len(actions):
            return None
        return actions[start_idx:end]

    def collect(
        self,
        num_episodes: int = 20,
        max_steps: int = 50,
        policy: str = "heuristic",
        env_id: str = "FetchPickAndPlace-v4",
    ) -> int:
        """
        采集仿真数据。

        Args:
            num_episodes: 采集回合数
            max_steps: 每回合最大步数
            policy: 'heuristic' 或 'random'
            env_id: Gymnasium 环境 ID

        Returns:
            采集的样本数量
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)

        manifest_path = self.output_dir / "manifest.jsonl"
        sample_idx = 0
        rng = np.random.RandomState(self.seed)

        with open(manifest_path, "w") as manifest:
            for ep in tqdm(range(num_episodes), desc="Collecting sim episodes"):
                env = FetchPickPlaceEnv(env_id=env_id, seed=self.seed + ep, max_episode_steps=max_steps)
                _, first = env.reset(seed=self.seed + ep)

                # 记录整条轨迹
                frames: list[dict] = [
                    {
                        "image": first.image,
                        "proprio": first.proprio,
                        "instruction": first.instruction,
                    }
                ]
                actions: list[list[float]] = []

                obs = first.observation
                done = False
                for _ in range(max_steps):
                    if policy == "heuristic":
                        action = heuristic_pick_place(obs)
                    else:
                        action = random_action(rng, env.action_dim)

                    result = env.step(action)
                    actions.append(action.tolist())
                    frames.append(
                        {
                            "image": result.image,
                            "proprio": result.proprio,
                            "instruction": result.instruction,
                        }
                    )
                    obs = result.observation
                    done = result.terminated or result.truncated
                    if done:
                        break

                env.close()

                # 滑动窗口切分为 (image, proprio, instruction) → future action chunk
                for t in range(len(actions)):
                    chunk = self._build_action_chunks(actions, t)
                    if chunk is None:
                        break

                    image_name = f"{sample_idx:05d}.png"
                    self._save_image(frames[t]["image"], self.images_dir / image_name)

                    sample = {
                        "image": f"images/{image_name}",
                        "instruction": frames[t]["instruction"],
                        "proprio": frames[t]["proprio"],
                        "actions": chunk,
                        "meta": {
                            "episode": ep,
                            "timestep": t,
                            "source": "sim",
                            "env": env_id,
                            "policy": policy,
                        },
                    }
                    manifest.write(json.dumps(sample) + "\n")
                    sample_idx += 1

        return sample_idx

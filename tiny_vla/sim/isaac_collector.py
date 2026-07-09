"""从 Isaac Sim 采集 VLA 训练数据。

输出格式与 ToyPickPlaceDataset 兼容:
  data/isaac_lift/
    ├── manifest.jsonl
    └── images/
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from tiny_vla.sim.isaac_env import IsaacLabEnv
from tiny_vla.sim.isaac_policy import random_action
from tiny_vla.sim.isaac_tasks import IsaacTaskSpec, resolve_task


class IsaacDataCollector:
    """Isaac Lab 数据采集器。"""

    def __init__(
        self,
        output_dir: str | Path = "data/isaac_lift",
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

    def _build_action_chunks(self, actions: list[list[float]], start_idx: int) -> list[list[float]] | None:
        end = start_idx + self.chunk_size
        if end > len(actions):
            return None
        return actions[start_idx:end]

    def collect(
        self,
        task_spec: IsaacTaskSpec,
        *,
        num_episodes: int = 50,
        max_steps: int = 100,
        policy: str = "random",
        device: str = "cuda:0",
    ) -> int:
        """采集 Isaac Sim 数据。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)

        manifest_path = self.output_dir / "manifest.jsonl"
        sample_idx = 0
        rng = np.random.RandomState(self.seed)

        with open(manifest_path, "w") as manifest:
            for ep in tqdm(range(num_episodes), desc=f"Isaac collect [{task_spec.task_id}]"):
                env = IsaacLabEnv(task_spec, device=device, num_envs=1)
                _, first = env.reset(seed=self.seed + ep)

                frames: list[dict] = [
                    {"image": first.image, "proprio": first.proprio, "instruction": first.instruction}
                ]
                actions: list[list[float]] = []
                done = False

                for _ in range(max_steps):
                    if policy == "random":
                        action = random_action(rng, env.action_dim)
                    else:
                        action = env.sample_action()

                    result = env.step(action)
                    actions.append(action.tolist())
                    frames.append(
                        {"image": result.image, "proprio": result.proprio, "instruction": result.instruction}
                    )
                    done = result.terminated or result.truncated
                    if done:
                        break

                env.close()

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
                            "source": "isaac_sim",
                            "task": task_spec.task_id,
                            "presets": task_spec.presets,
                            "policy": policy,
                        },
                    }
                    manifest.write(json.dumps(sample) + "\n")
                    sample_idx += 1

        return sample_idx

    def collect_by_name(
        self,
        task_name: str = "lift_cube",
        **kwargs,
    ) -> int:
        spec = resolve_task(task_name)
        return self.collect(spec, **kwargs)

"""仿真中的简单策略，用于自动生成演示数据。"""

from __future__ import annotations

import numpy as np


def heuristic_pick_place(obs: dict) -> np.ndarray:
    """朝向物体/目标的启发式策略（不保证成功，但可产生合理轨迹）。

    阶段逻辑:
      1. 接近物体 → 夹爪张开
      2. 抬起并移向目标 → 夹爪闭合
      3. 到达目标 → 夹爪张开
    """
    gripper = obs["observation"][:3]
    obj = obs["achieved_goal"]
    goal = obs["desired_goal"]

    dist_to_obj = np.linalg.norm(gripper[:2] - obj[:2])
    dist_to_goal = np.linalg.norm(gripper - goal)

    if dist_to_obj > 0.05:
        target = obj.copy()
        target[2] = max(target[2], 0.42)
        gripper_cmd = 1.0
    elif dist_to_goal > 0.05:
        target = goal + np.array([0.0, 0.0, 0.08])
        gripper_cmd = -1.0
    else:
        target = goal
        gripper_cmd = 1.0

    direction = target - gripper
    norm = np.linalg.norm(direction) + 1e-6
    delta = direction / norm
    action = np.array([delta[0], delta[1], delta[2], gripper_cmd], dtype=np.float32)
    return np.clip(action, -1.0, 1.0)


def random_action(rng: np.random.RandomState, action_dim: int = 4) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)

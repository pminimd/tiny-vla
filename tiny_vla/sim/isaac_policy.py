"""Isaac Sim 简单采集策略。"""

from __future__ import annotations

import numpy as np


def random_action(rng: np.random.RandomState, action_dim: int = 8) -> np.ndarray:
    """随机动作（用于 bootstrap 数据采集）。"""
    return rng.uniform(-1.0, 1.0, size=action_dim).astype(np.float32)


def zero_action(action_dim: int = 8) -> np.ndarray:
    return np.zeros(action_dim, dtype=np.float32)

"""动作与本体感知的归一化统计。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


@dataclass
class NormStats:
    """单个字段的归一化统计。"""

    mean: list[float]
    std: list[float]

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.mean, dtype=x.dtype, device=x.device)
        std = torch.tensor(self.std, dtype=x.dtype, device=x.device)
        return (x - mean) / (std + 1e-8)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.mean, dtype=x.dtype, device=x.device)
        std = torch.tensor(self.std, dtype=x.dtype, device=x.device)
        return x * (std + 1e-8) + mean


@dataclass
class DatasetNormStats:
    proprio: NormStats
    actions: NormStats

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(
                {
                    "proprio": {"mean": self.proprio.mean, "std": self.proprio.std},
                    "actions": {"mean": self.actions.mean, "std": self.actions.std},
                },
                f,
                indent=2,
            )

    @classmethod
    def load(cls, path: str | Path) -> "DatasetNormStats":
        with open(path) as f:
            data = json.load(f)
        return cls(
            proprio=NormStats(**data["proprio"]),
            actions=NormStats(**data["actions"]),
        )


def compute_norm_stats(dataloader: DataLoader) -> DatasetNormStats:
    """从 DataLoader 计算 proprio / actions 的 mean/std。"""
    proprio_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []

    for batch in dataloader:
        proprio_list.append(batch["proprio"].numpy())
        action_list.append(batch["actions"].numpy())

    proprio = np.concatenate(proprio_list, axis=0)
    actions = np.concatenate(action_list, axis=0)

    return DatasetNormStats(
        proprio=NormStats(mean=proprio.mean(0).tolist(), std=proprio.std(0).tolist()),
        actions=NormStats(mean=actions.mean(0).tolist(), std=actions.std(0).tolist()),
    )

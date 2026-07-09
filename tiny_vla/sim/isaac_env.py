"""Isaac Lab 环境封装。

将 Isaac Lab 的 ManagerBasedRLEnv 适配为 tiny-vla 统一的 StepResult 接口。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tiny_vla.sim.isaac_tasks import IsaacTaskSpec, build_task_name


@dataclass
class IsaacStepResult:
    """单步仿真结果（与 fetch_env.StepResult 对齐）。"""

    observation: dict | np.ndarray
    action: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    image: np.ndarray
    proprio: list[float]
    instruction: str


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _extract_image(obs: dict | np.ndarray, fallback_shape: tuple[int, int, int] = (128, 128, 3)) -> np.ndarray:
    """从 Isaac Lab 观测中提取 RGB 图像（HWC uint8）。"""
    if not isinstance(obs, dict):
        return np.zeros(fallback_shape, dtype=np.uint8)

    # 搜索常见图像 key
    candidates: list = []
    for key in ("image", "rgb", "camera", "tiled_camera"):
        if key in obs:
            candidates.append(obs[key])

    policy = obs.get("policy", {})
    if isinstance(policy, dict):
        for key in ("image", "rgb", "camera"):
            if key in policy:
                candidates.append(policy[key])

    for item in candidates:
        arr = _to_numpy(item)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim == 3:
            if arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=-1)
            if arr.dtype != np.uint8:
                if arr.max() <= 1.0:
                    arr = (arr * 255).astype(np.uint8)
                else:
                    arr = arr.astype(np.uint8)
            return arr

    return np.zeros(fallback_shape, dtype=np.uint8)


def _extract_proprio(obs: dict | np.ndarray, proprio_dim: int) -> list[float]:
    """从观测中提取 proprio 向量。"""
    if isinstance(obs, dict):
        policy = obs.get("policy", obs)
        if isinstance(policy, dict):
            # 拼接所有非图像状态项
            parts = []
            for k, v in policy.items():
                if k in ("image", "rgb", "camera", "tiled_camera"):
                    continue
                parts.append(_to_numpy(v).reshape(-1))
            if parts:
                vec = np.concatenate(parts).astype(np.float32)
                if len(vec) >= proprio_dim:
                    return vec[:proprio_dim].tolist()
                return np.pad(vec, (0, proprio_dim - len(vec))).tolist()
        arr = _to_numpy(policy).reshape(-1).astype(np.float32)
    else:
        arr = _to_numpy(obs).reshape(-1).astype(np.float32)

    if len(arr) >= proprio_dim:
        return arr[:proprio_dim].tolist()
    return np.pad(arr, (0, proprio_dim - len(arr))).tolist()


class IsaacLabEnv:
    """Isaac Lab 环境薄封装。"""

    def __init__(
        self,
        task_spec: IsaacTaskSpec,
        *,
        device: str = "cuda:0",
        num_envs: int = 1,
    ):
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        self.task_spec = task_spec
        self.device = device
        task_name = build_task_name(task_spec)

        env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs)
        self.env = gym.make(task_name, cfg=env_cfg).unwrapped
        self.action_dim = task_spec.action_dim
        self.proprio_dim = task_spec.proprio_dim
        self.instruction = task_spec.instruction

    def reset(self, seed: int | None = None) -> tuple[dict | np.ndarray, IsaacStepResult]:
        obs, _ = self.env.reset(seed=seed)
        image = _extract_image(obs)
        proprio = _extract_proprio(obs, self.proprio_dim)
        return obs, IsaacStepResult(
            observation=obs,
            action=np.zeros(self.action_dim, dtype=np.float32),
            reward=0.0,
            terminated=False,
            truncated=False,
            image=image,
            proprio=proprio,
            instruction=self.instruction,
        )

    def step(self, action: np.ndarray) -> IsaacStepResult:
        action = np.asarray(action, dtype=np.float32)
        if len(action) > self.action_dim:
            action = action[: self.action_dim]
        elif len(action) < self.action_dim:
            action = np.pad(action, (0, self.action_dim - len(action)))

        obs, reward, terminated, truncated, _ = self.env.step(action)
        image = _extract_image(obs)
        proprio = _extract_proprio(obs, self.proprio_dim)

        return IsaacStepResult(
            observation=obs,
            action=action,
            reward=float(reward) if np.isscalar(reward) else float(reward[0]),
            terminated=bool(terminated) if np.isscalar(terminated) else bool(terminated[0]),
            truncated=bool(truncated) if np.isscalar(truncated) else bool(truncated[0]),
            image=image,
            proprio=proprio,
            instruction=self.instruction,
        )

    def sample_action(self) -> np.ndarray:
        space = self.env.action_space
        sample = space.sample()
        return np.asarray(sample, dtype=np.float32).reshape(-1)[: self.action_dim]

    def close(self) -> None:
        self.env.close()

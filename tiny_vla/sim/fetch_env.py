"""FetchPickAndPlace 仿真环境封装。

基于 Gymnasium-Robotics 的 FetchPickAndPlace-v4，在 macOS / Apple Silicon 上
可通过 pip install mujoco gymnasium-robotics 直接运行。

观测Space:
  - observation: 25 维状态向量（夹爪位姿、速度、物体位置等）
  - achieved_goal: 物体当前位置 (3,)
  - desired_goal: 目标放置位置 (3,)

动作Space:
  - 4 维连续动作 [dx, dy, dz, gripper]，取值 [-1, 1]

渲染:
  - render_mode='rgb_array' 获取 480×480 RGB 图像（无 GUI，Mac 安全）
  - 交互式 3D 预览: mjpython + mujoco.viewer.launch_passive（见 tiny_vla/sim/preview.py）
  - 勿用 Gymnasium render_mode='human'，macOS 上会触发 NSWindow 线程崩溃
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _require_sim_deps():
    try:
        import gymnasium  # noqa: F401
        import gymnasium_robotics  # noqa: F401
        import mujoco  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "仿真依赖未安装。请运行: pip install -e '.[mac]'"
        ) from e


def extract_proprio(obs: dict) -> list[float]:
    """将 Gymnasium 观测映射为 7 维 proprio 向量。

    格式: [gripper_x, gripper_y, gripper_z, object_x, object_y, object_z, gripper_cmd]
    末维为夹爪开合趋势（由夹爪 z 速度近似）。
    """
    gripper_pos = obs["observation"][:3]
    object_pos = obs["achieved_goal"]
    gripper_vel_z = obs["observation"][5] if len(obs["observation"]) > 5 else 0.0
    gripper_state = float(np.tanh(gripper_vel_z * 10))
    return [
        float(gripper_pos[0]),
        float(gripper_pos[1]),
        float(gripper_pos[2]),
        float(object_pos[0]),
        float(object_pos[1]),
        float(object_pos[2]),
        gripper_state,
    ]


def build_instruction(obs: dict, template: str = "pick and place the object") -> str:
    """根据目标位置生成简单语言指令。"""
    goal = obs["desired_goal"]
    return f"{template} to position ({goal[0]:.2f}, {goal[1]:.2f}, {goal[2]:.2f})"


@dataclass
class StepResult:
    """单步仿真结果。"""

    observation: dict
    action: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    image: np.ndarray
    proprio: list[float]
    instruction: str


class FetchPickPlaceEnv:
    """Fetch 抓取-放置环境的薄封装。"""

    def __init__(
        self,
        env_id: str = "FetchPickAndPlace-v4",
        seed: int | None = None,
        max_episode_steps: int = 50,
        enable_render: bool = True,
    ):
        _require_sim_deps()
        import gymnasium as gym
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)

        self.env_id = env_id
        self.enable_render = enable_render
        render_mode = "rgb_array" if enable_render else None
        self.env = gym.make(env_id, render_mode=render_mode, max_episode_steps=max_episode_steps)
        self.action_dim = int(self.env.action_space.shape[0])
        self.seed = seed
        self._rng = np.random.RandomState(seed)

    def _render_image(self) -> np.ndarray:
        if not self.enable_render:
            return np.zeros((480, 480, 3), dtype=np.uint8)
        image = self.env.render()
        if image is None:
            raise RuntimeError("渲染失败，请确认已安装 mujoco 且 render_mode='rgb_array'")
        return image

    def reset(self, seed: int | None = None) -> tuple[dict, StepResult]:
        """重置环境并返回初始帧。"""
        obs, _ = self.env.reset(seed=seed if seed is not None else self.seed)
        image = self._render_image()
        return obs, StepResult(
            observation=obs,
            action=np.zeros(self.action_dim, dtype=np.float32),
            reward=0.0,
            terminated=False,
            truncated=False,
            image=image,
            proprio=extract_proprio(obs),
            instruction=build_instruction(obs),
        )

    def step(self, action: np.ndarray) -> StepResult:
        """执行动作并返回结果。"""
        obs, reward, terminated, truncated, _ = self.env.step(action)
        image = self._render_image()
        return StepResult(
            observation=obs,
            action=np.asarray(action, dtype=np.float32),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            image=image,
            proprio=extract_proprio(obs),
            instruction=build_instruction(obs),
        )

    def sample_action(self) -> np.ndarray:
        return self.env.action_space.sample()

    def close(self) -> None:
        self.env.close()

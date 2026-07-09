"""Isaac Lab 任务注册表。

任务名格式（Isaac Lab 2.x+）:
  Isaac-Lift-Cube-Franka-v0
  Isaac-Lift-Cube-Franka-v0:presets=single_camera,rgb128

参考: https://isaac-sim.github.io/IsaacLab/main/source/overview/environments.html
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IsaacTaskSpec:
    """任务元数据，用于 tiny-vla 数据格式对齐。"""

    task_id: str
    presets: str
    action_dim: int
    proprio_dim: int
    instruction: str
    description: str
    enable_cameras: bool = True


# 预置任务（Franka 操作，适合 VLA 训练入门）
ISAAC_TASKS: dict[str, IsaacTaskSpec] = {
    "lift_cube": IsaacTaskSpec(
        task_id="Isaac-Lift-Cube-Franka-v0",
        presets="single_camera,rgb128",
        action_dim=8,
        proprio_dim=32,
        instruction="lift the cube to the target position",
        description="Franka 抓取方块并抬升到目标位",
    ),
    "lift_cube_state": IsaacTaskSpec(
        task_id="Isaac-Lift-Cube-Franka-v0",
        presets="",
        action_dim=8,
        proprio_dim=32,
        instruction="lift the cube to the target position",
        description="Franka 抬升方块（纯状态观测，无相机）",
        enable_cameras=False,
    ),
    "reach": IsaacTaskSpec(
        task_id="Isaac-Reach-Franka-v0",
        presets="single_camera,rgb128",
        action_dim=8,
        proprio_dim=32,
        instruction="reach the target end-effector pose",
        description="Franka 末端到达目标位姿",
    ),
    "open_drawer": IsaacTaskSpec(
        task_id="Isaac-Open-Drawer-Franka-v0",
        presets="single_camera,rgb128",
        action_dim=8,
        proprio_dim=32,
        instruction="open the drawer",
        description="Franka 拉开抽屉",
    ),
}


def resolve_task(name: str) -> IsaacTaskSpec:
    """按别名或 task_id 查找任务。"""
    if name in ISAAC_TASKS:
        return ISAAC_TASKS[name]
    for spec in ISAAC_TASKS.values():
        if spec.task_id == name or name in spec.task_id:
            return spec
    raise ValueError(f"未知 Isaac 任务: {name}，可选: {list(ISAAC_TASKS)}")


def build_task_name(spec: IsaacTaskSpec) -> str:
    """构造 Isaac Lab gym 注册名（含 presets）。"""
    if spec.presets:
        return f"{spec.task_id}:presets={spec.presets}"
    return spec.task_id

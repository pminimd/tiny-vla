"""Mac 安全的仿真预览工具。

macOS 上 Gymnasium 的 rgb_array 渲染会在非主线程创建 GLFW 窗口导致崩溃。
mjpython 把 Python 跑在子线程，因此:
  - --render: 用 rgb_array 离屏渲染，导出 GIF（普通 python 即可）
  - --viewer: 禁用 Gymnasium 渲染，仅用 MuJoCo passive viewer（需 mjpython）
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio

from tiny_vla.sim.fetch_env import FetchPickPlaceEnv, build_instruction
from tiny_vla.sim.policy import heuristic_pick_place


def preview_episode_gif(
    output: str | Path = "data/sim_fetch/preview.gif",
    seed: int = 42,
    max_steps: int = 50,
    fps: int = 10,
) -> Path:
    """录制一回合为 GIF（无需 GUI，Mac 安全）。"""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    env = FetchPickPlaceEnv(seed=seed, enable_render=True)
    obs, first = env.reset(seed=seed)
    frames = [first.image]
    total_reward = 0.0

    print(f"Instruction: {first.instruction}")
    print(f"Proprio: {first.proprio}")

    for step in range(max_steps):
        action = heuristic_pick_place(obs)
        result = env.step(action)
        obs = result.observation
        frames.append(result.image)
        total_reward += result.reward
        if result.terminated or result.truncated:
            print(f"Episode ended at step {step}, total reward={total_reward:.1f}")
            break
    else:
        print(f"Episode reached max steps ({max_steps}), total reward={total_reward:.1f}")

    env.close()

    imageio.mimsave(output, frames, fps=fps)
    print(f"Preview GIF saved → {output} ({len(frames)} frames)")
    return output


def preview_episode_interactive(seed: int = 42, max_steps: int = 50) -> None:
    """交互式 3D 预览（必须用 mjpython 运行）。

    关键: 使用 enable_render=False，避免 Gymnasium 在子线程创建 GLFW 窗口。
    仿真结束后窗口保持打开，直到用户手动关闭。
    """
    import mujoco.viewer

    env = FetchPickPlaceEnv(seed=seed, enable_render=False, max_episode_steps=max_steps)
    unwrapped = env.env.unwrapped
    model, data = unwrapped.model, unwrapped.data

    obs, _ = env.env.reset(seed=seed)
    print(f"Instruction: {build_instruction(obs)}")
    print("Interactive viewer started. Close the window to exit.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        total_reward = 0.0
        for step in range(max_steps):
            if not viewer.is_running():
                break
            action = heuristic_pick_place(obs)
            obs, reward, terminated, truncated, _ = env.env.step(action)
            total_reward += reward
            viewer.sync()
            if terminated or truncated:
                reason = "success" if terminated else "max steps"
                print(f"Episode ended at step {step} ({reason}), total reward={total_reward:.1f}")
                break
        else:
            print(f"Episode reached max steps ({max_steps}), total reward={total_reward:.1f}")

        # 保持窗口打开，供用户观察最终状态
        if viewer.is_running():
            print("Simulation finished. Explore the scene, then close the window to exit.")
            while viewer.is_running():
                viewer.sync()

    env.close()

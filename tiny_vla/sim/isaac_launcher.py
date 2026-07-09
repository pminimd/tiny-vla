"""Isaac Sim AppLauncher 生命周期管理。

Isaac Lab 要求先启动 AppLauncher，再 import gym / isaaclab_tasks。
本模块封装该约束，供采集与评估脚本复用。
"""

from __future__ import annotations

import argparse
from typing import Any


class IsaacSimNotInstalledError(ImportError):
    """Isaac Lab / Isaac Sim 未安装。"""


class IsaacSimContext:
    """管理 Isaac Sim 应用生命周期。

    用法:
        ctx = IsaacSimContext(headless=True, enable_cameras=True)
        ctx.launch()
        # ... 使用 gym.make() ...
        ctx.close()
    """

    def __init__(
        self,
        *,
        headless: bool = True,
        enable_cameras: bool = True,
        device: str = "cuda:0",
        extra_args: list[str] | None = None,
    ):
        self.headless = headless
        self.enable_cameras = enable_cameras
        self.device = device
        self.extra_args = extra_args or []
        self._app_launcher = None
        self.simulation_app = None

    def launch(self) -> Any:
        """启动 Isaac Sim，返回 simulation_app。"""
        try:
            from isaaclab.app import AppLauncher
        except ImportError as e:
            raise IsaacSimNotInstalledError(
                "Isaac Lab 未安装。请运行: bash scripts/setup_isaac.sh\n"
                "文档: https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html"
            ) from e

        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args([
            *( ["--headless"] if self.headless else [] ),
            *( ["--enable_cameras"] if self.enable_cameras else [] ),
            *self.extra_args,
        ])
        self._app_launcher = AppLauncher(args)
        self.simulation_app = self._app_launcher.app
        return self.simulation_app

    def close(self) -> None:
        """关闭 Isaac Sim。"""
        if self.simulation_app is not None:
            self.simulation_app.close()
            self.simulation_app = None


def require_isaaclab() -> None:
    """检查 Isaac Lab 是否可用。"""
    try:
        import isaaclab  # noqa: F401
    except ImportError as e:
        raise IsaacSimNotInstalledError(
            "Isaac Lab 未安装。请运行: bash scripts/setup_isaac.sh"
        ) from e

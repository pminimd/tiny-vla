"""仿真模块。

- MuJoCo / Gymnasium: Mac 与服务器通用（fetch_env, collector）
- Isaac Sim: 服务器 GPU 分支（isaac_env, isaac_collector）
"""

from tiny_vla.sim.collector import SimDataCollector
from tiny_vla.sim.fetch_env import FetchPickPlaceEnv, extract_proprio
from tiny_vla.sim.preview import preview_episode_gif, preview_episode_interactive

__all__ = [
    "FetchPickPlaceEnv",
    "SimDataCollector",
    "extract_proprio",
    "preview_episode_gif",
    "preview_episode_interactive",
]

# Isaac Sim 模块延迟导入（仅服务器 + Isaac Lab 已安装时可用）
def __getattr__(name: str):
    _isaac_exports = {
        "IsaacLabEnv": ("tiny_vla.sim.isaac_env", "IsaacLabEnv"),
        "IsaacDataCollector": ("tiny_vla.sim.isaac_collector", "IsaacDataCollector"),
        "IsaacSimContext": ("tiny_vla.sim.isaac_launcher", "IsaacSimContext"),
        "ISAAC_TASKS": ("tiny_vla.sim.isaac_tasks", "ISAAC_TASKS"),
        "resolve_task": ("tiny_vla.sim.isaac_tasks", "resolve_task"),
    }
    if name in _isaac_exports:
        module, attr = _isaac_exports[name]
        import importlib
        return getattr(importlib.import_module(module), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

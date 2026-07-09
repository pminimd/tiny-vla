"""MacBook 友好的仿真模块（基于 MuJoCo + Gymnasium-Robotics）。"""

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

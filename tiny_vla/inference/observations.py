"""openpi 各机器人平台的观测格式构造器。

openpi 的 Policy.infer() 需要平台特定的观测 dict，本模块提供统一构造接口。
参考: https://github.com/Physical-Intelligence/openpi
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from PIL import Image

ObsFormat = Literal["droid", "libero", "aloha", "aloha_sim"]


def _to_uint8_hwc(image: Image.Image | np.ndarray, size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """将 PIL 或 ndarray 转为 openpi 期望的 uint8 HWC 格式。"""
    if isinstance(image, Image.Image):
        image = image.convert("RGB").resize(size)
        return np.asarray(image, dtype=np.uint8)

    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (arr * 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)

    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))

    if arr.shape[:2] != size:
        arr = np.asarray(Image.fromarray(arr).resize(size), dtype=np.uint8)
    return arr


def build_droid_observation(
    exterior_image: Image.Image | np.ndarray,
    wrist_image: Image.Image | np.ndarray,
    joint_position: np.ndarray | list[float],
    gripper_position: float | np.ndarray,
    prompt: str,
) -> dict:
    """构造 DROID 格式观测（适用于 pi05_droid / pi0_droid）。"""
    gripper = np.asarray(gripper_position, dtype=np.float32)
    if gripper.ndim == 0:
        gripper = gripper[np.newaxis]

    return {
        "observation/exterior_image_1_left": _to_uint8_hwc(exterior_image),
        "observation/wrist_image_left": _to_uint8_hwc(wrist_image),
        "observation/joint_position": np.asarray(joint_position, dtype=np.float32),
        "observation/gripper_position": gripper,
        "prompt": prompt,
    }


def build_libero_observation(
    image: Image.Image | np.ndarray,
    wrist_image: Image.Image | np.ndarray,
    state: np.ndarray | list[float],
    prompt: str,
) -> dict:
    """构造 LIBERO 格式观测（适用于 pi05_libero）。"""
    return {
        "observation/image": _to_uint8_hwc(image),
        "observation/wrist_image": _to_uint8_hwc(wrist_image),
        "observation/state": np.asarray(state, dtype=np.float32),
        "prompt": prompt,
    }


def build_aloha_observation(
    images: dict[str, Image.Image | np.ndarray],
    state: np.ndarray | list[float],
    prompt: str,
) -> dict:
    """构造 ALOHA 格式观测（适用于 pi0_aloha_* 系列）。"""
    return {
        "images": {name: _to_uint8_hwc(img) for name, img in images.items()},
        "state": np.asarray(state, dtype=np.float32),
        "prompt": prompt,
    }


def random_observation(fmt: ObsFormat, seed: int | None = None) -> dict:
    """生成随机观测，用于无机器人时的 smoke test。"""
    rng = np.random.RandomState(seed)

    if fmt == "droid":
        return build_droid_observation(
            exterior_image=rng.randint(0, 256, size=(224, 224, 3), dtype=np.uint8),
            wrist_image=rng.randint(0, 256, size=(224, 224, 3), dtype=np.uint8),
            joint_position=rng.rand(7).astype(np.float32),
            gripper_position=rng.rand(1).astype(np.float32),
            prompt="pick up the fork",
        )

    if fmt == "libero":
        return build_libero_observation(
            image=rng.randint(0, 256, size=(224, 224, 3), dtype=np.uint8),
            wrist_image=rng.randint(0, 256, size=(224, 224, 3), dtype=np.uint8),
            state=rng.rand(8).astype(np.float32),
            prompt="pick up the red block",
        )

    # aloha / aloha_sim
    return build_aloha_observation(
        images={
            "cam_high": rng.randint(0, 256, size=(224, 224, 3), dtype=np.uint8),
            "cam_low": rng.randint(0, 256, size=(224, 224, 3), dtype=np.uint8),
            "cam_left_wrist": rng.randint(0, 256, size=(224, 224, 3), dtype=np.uint8),
            "cam_right_wrist": rng.randint(0, 256, size=(224, 224, 3), dtype=np.uint8),
        },
        state=rng.rand(14).astype(np.float32),
        prompt="fold the towel",
    )

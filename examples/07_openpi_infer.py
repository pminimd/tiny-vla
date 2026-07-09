#!/usr/bin/env python3
"""示例 07: openpi π₀.₅ 推理（方案 B）。

支持两种模式:
  1. 本地推理 — 需安装 openpi + GPU/大内存
  2. 远程推理 — Mac 连接 GPU 服务器

快速体验（随机观测 smoke test）:
    python examples/07_openpi_infer.py --preset pi05_droid --dry-run

从配置加载:
    python examples/07_openpi_infer.py --config configs/openpi_pi05_droid.yaml

远程模式:
    # GPU 机器: bash scripts/openpi_serve.sh pi05_droid
    # 本地 Mac: python examples/07_openpi_infer.py --config configs/openpi_remote.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description="openpi π₀.₅ 推理示例")
    parser.add_argument("--config", type=str, default=None, help="YAML 配置文件路径")
    parser.add_argument("--preset", type=str, default="pi05_droid", help="模型预设名称")
    parser.add_argument("--device", type=str, default="auto", help="推理设备 auto/cuda/cpu/mps")
    parser.add_argument("--dry-run", action="store_true", help="使用随机观测做 smoke test")
    parser.add_argument("--num-steps", type=int, default=3, help="推理步数（dry-run 时）")
    parser.add_argument("--list-presets", action="store_true", help="列出所有可用预设")
    args = parser.parse_args()

    from tiny_vla.inference.openpi_policy import OpenPIPolicy, OpenPINotInstalledError

    if args.list_presets:
        print("可用 openpi 预设:")
        for p in OpenPIPolicy.list_presets():
            print(f"  {p['name']:20s}  [{p['obs_format']}]  {p['description']}")
        return

    print("=" * 60)
    print("示例 07: openpi π₀.₅ 推理")
    print("=" * 60)

    try:
        if args.config:
            print(f"从配置加载: {args.config}")
            policy = OpenPIPolicy.from_config(args.config)
        else:
            print(f"加载预设: {args.preset} (device={args.device})")
            policy = OpenPIPolicy.from_preset(args.preset, device=args.device)
    except OpenPINotInstalledError as e:
        print(f"\n错误: {e}")
        print("\n安装步骤:")
        print("  bash scripts/setup_openpi.sh")
        sys.exit(1)

    print(f"模式: {policy.mode}")
    print(f"观测格式: {policy.obs_format}")
    if policy.metadata:
        print(f"元数据: {policy.metadata}")

    if not args.dry_run:
        print("\n未指定 --dry-run，将使用随机观测进行 smoke test。")
        print("生产环境请构造真实观测 dict，参考 tiny_vla/inference/observations.py")

    print(f"\n运行 {args.num_steps} 步推理...")
    for step in range(args.num_steps):
        obs = policy.random_observation(seed=step)
        t0 = time.time()
        result = policy.infer(obs)
        elapsed_ms = (time.time() - t0) * 1000

        actions = result["actions"]
        timing = result.get("policy_timing", {})
        print(f"\nStep {step + 1}:")
        print(f"  actions shape: {actions.shape}")
        print(f"  actions[0]:    {actions[0]}")
        print(f"  latency:       {elapsed_ms:.1f} ms")
        if timing:
            print(f"  policy_timing: {timing}")

    print("\n推理完成。")


if __name__ == "__main__":
    main()

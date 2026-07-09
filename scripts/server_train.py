#!/usr/bin/env python3
"""服务器 GPU 训练入口。

自动检测 GPU 并选择训练配置，支持单卡与多卡 DDP。

用法:
    # 自动检测 GPU
    python scripts/server_train.py --config configs/server/rtx4090_siglip.yaml

    # 多卡 DDP (A100/H100)
    torchrun --standalone --nproc_per_node=4 scripts/server_train.py \\
        --config configs/server/a100_siglip.yaml

    # 查看 GPU 信息
    python scripts/server_train.py --detect-gpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tiny_vla.models.tiny_vla import TinyVLA
from tiny_vla.training.server_trainer import ServerTrainer, setup_distributed
from tiny_vla.utils.config import load_config
from tiny_vla.utils.gpu import detect_gpus, resolve_profile


def main():
    parser = argparse.ArgumentParser(description="服务器 GPU 训练")
    parser.add_argument("--config", type=str, default="configs/server/rtx4090_siglip.yaml")
    parser.add_argument("--output", type=str, default=None, help="checkpoint 输出目录")
    parser.add_argument("--detect-gpu", action="store_true", help="检测 GPU 并退出")
    args = parser.parse_args()

    if args.detect_gpu:
        gpus = detect_gpus()
        if not gpus:
            print("未检测到 NVIDIA GPU")
            sys.exit(1)
        for g in gpus:
            print(f"  GPU {g.index}: {g.name} ({g.total_mem_gb:.1f} GB) → 档案 {g.profile}")
        best = resolve_profile("auto")
        print(f"\n推荐档案: {best.name} | batch={best.batch_size} | precision={best.precision}")
        return

    if not torch.cuda.is_available():
        print("错误: 未检测到 CUDA。此脚本需在 NVIDIA GPU 服务器上运行。")
        sys.exit(1)

    local_rank = setup_distributed()
    is_main = local_rank <= 0

    config = load_config(args.config)
    config.inference.device = "cuda"

    model = TinyVLA(config)
    trainer = ServerTrainer(model, config, local_rank=local_rank)

    output = args.output or f"checkpoints/server/{Path(args.config).stem}"
    trainer.train(output_dir=output)


if __name__ == "__main__":
    main()

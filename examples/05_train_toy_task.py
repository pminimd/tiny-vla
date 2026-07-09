#!/usr/bin/env python3
"""示例 05: 在玩具数据集上训练 Tiny-VLA。

运行:
    python examples/05_train_toy_task.py

默认使用 configs/lite.yaml（完全离线，无需下载模型）。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tiny_vla.models.tiny_vla import TinyVLA
from tiny_vla.training.trainer import Trainer
from tiny_vla.utils.config import load_config


def main():
    print("=" * 60)
    print("示例 05: 训练 Tiny-VLA (玩具任务)")
    print("=" * 60)
    print()

    config = load_config("configs/lite.yaml")
    model = TinyVLA(config)
    trainer = Trainer(model, config)
    trainer.train(output_dir="checkpoints/lite")


if __name__ == "__main__":
    main()

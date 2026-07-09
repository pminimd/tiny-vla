#!/usr/bin/env python3
"""示例 06: 仿真数据采集 + 训练（macM4 分支）。

步骤:
    1. pip install -e ".[mac]"
    2. python scripts/collect_sim_data.py --episodes 20
    3. python examples/06_sim_train.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tiny_vla.models.tiny_vla import TinyVLA
from tiny_vla.training.trainer import Trainer
from tiny_vla.utils.config import load_config


def main():
    print("=" * 60)
    print("示例 06: 仿真数据训练 (FetchPickAndPlace)")
    print("=" * 60)

    config = load_config("configs/sim_fetch.yaml")
    model = TinyVLA(config)
    trainer = Trainer(model, config)
    trainer.train(output_dir="checkpoints/sim_fetch")


if __name__ == "__main__":
    main()

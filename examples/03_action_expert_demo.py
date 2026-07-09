#!/usr/bin/env python3
"""示例 03: 动作专家 + Flow Matching — π₀ 的核心创新。

运行:
    python examples/03_action_expert_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tiny_vla.models.action_expert import ActionExpert
from tiny_vla.utils.flow_matching import interpolate_actions, sample_timestep


def main():
    print("=" * 60)
    print("示例 03: 动作专家 (Action Expert) + Flow Matching")
    print("=" * 60)
    print()
    print("π₀ 的关键设计: 不用离散 token 表示动作，而是用 Flow Matching 生成连续轨迹。")
    print("相比 OpenVLA 的自回归离散动作，flow matching 更平滑、控制频率更高。")
    print()

    batch_size = 4
    chunk_size = 16
    action_dim = 7
    context_dim = 256
    context_len = 261  # 196 vis + 64 text + 1 proprio

    expert = ActionExpert(
        hidden_size=512,
        num_layers=4,
        num_heads=8,
        action_dim=action_dim,
        chunk_size=chunk_size,
        context_dim=context_dim,
    )

    # --- 训练阶段演示 ---
    print("[训练] Flow Matching 目标: 学习速度场 v(x_t, t)")
    context = torch.randn(batch_size, context_len, context_dim)
    true_actions = torch.randn(batch_size, chunk_size, action_dim)
    noise = torch.randn_like(true_actions)
    t = sample_timestep(batch_size, true_actions.device)
    x_t, v_target = interpolate_actions(noise, true_actions, t)

    v_pred = expert(x_t, t, context)
    loss = torch.nn.functional.mse_loss(v_pred, v_target)
    print(f"  插值动作 x_t: {tuple(x_t.shape)}")
    print(f"  目标速度 v:   {tuple(v_target.shape)}")
    print(f"  预测速度 v':  {tuple(v_pred.shape)}")
    print(f"  MSE Loss:     {loss.item():.4f}")
    print()

    # --- 推理阶段演示 ---
    print("[推理] 从噪声出发，Euler 积分 10 步生成动作")
    with torch.no_grad():
        pred_actions = expert.predict_actions(context, num_flow_steps=10)
    print(f"  预测动作轨迹: {tuple(pred_actions.shape)}")
    print(f"  = {chunk_size} 步 × {action_dim} 维 (action chunking)")
    print()
    print("→ 完整 pipeline 见 examples/04_full_inference_demo.py")


if __name__ == "__main__":
    main()

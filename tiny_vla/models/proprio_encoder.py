"""本体感知（Proprioception）编码器。

对应 π₀ 中输入给 Gemma 的机器人关节状态。

职责:
  - 将机器人当前状态（关节角、末端位姿、夹爪开合等）编码为 token
  - 与视觉 token、语言 token 拼接后送入语言骨干

常见状态向量 (7-DoF 机械臂):
  [x, y, z, roll, pitch, yaw, gripper_width]

数据流:
  proprio_state (B, D_state)  →  proprio_token (B, 1, D_hidden)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ProprioEncoder(nn.Module):
    """将机器人本体状态编码为单个 token 的 MLP。

    π₀ 将 proprio 作为特殊 token 插入 VLM 序列；
    这里用 2 层 MLP + LayerNorm，简单易懂。

    Example:
        >>> enc = ProprioEncoder(state_dim=7, hidden_size=256)
        >>> token = enc(torch.randn(4, 7))  # (4, 1, 256)
    """

    def __init__(
        self,
        state_dim: int = 7,
        hidden_size: int = 256,
        num_layers: int = 2,
        output_dim: int | None = None,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.hidden_size = hidden_size
        self.output_dim = output_dim or hidden_size

        layers: list[nn.Module] = []
        in_dim = state_dim
        for i in range(num_layers):
            out_dim = hidden_size if i < num_layers - 1 else self.output_dim
            layers.extend([nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU()])
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: 机器人状态, shape (B, state_dim)

        Returns:
            proprio_token: shape (B, 1, output_dim)
        """
        x = self.mlp(state)
        return x.unsqueeze(1)

"""Flow Matching 核心算法。

π₀ 使用 Flow Matching（流匹配）而非离散 token 来生成连续动作。
相比扩散模型，flow matching 训练更稳定、推理步数更少。

数学直觉（初学者版）:
  - 训练时: 在「噪声动作」和「真实动作」之间插值，让网络学习速度场 v(x, t)
  - 推理时: 从纯噪声出发，沿学到的速度场积分 10 步，得到最终动作轨迹

参考: Lipman et al. "Flow Matching for Generative Modeling" (2023)
      π₀ paper Section 3.2
"""

from __future__ import annotations

import torch
import torch.nn as nn


def sample_timestep(batch_size: int, device: torch.device) -> torch.Tensor:
    """采样 flow matching 时间步 t ~ Uniform(0, 1)。"""
    return torch.rand(batch_size, device=device)


def interpolate_actions(
    noise: torch.Tensor,
    actions: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在噪声与真实动作之间线性插值。

    Args:
        noise:  随机噪声动作, shape (B, T, D)
        actions: 真实动作轨迹, shape (B, T, D)
        t:      时间步, shape (B,) 或 (B, 1, 1)

    Returns:
        x_t:  插值后的动作, x_t = (1-t)*noise + t*actions
        v_t:  目标速度场, v_t = actions - noise
    """
    if t.dim() == 1:
        t = t.view(-1, 1, 1)
    x_t = (1 - t) * noise + t * actions
    v_t = actions - noise
    return x_t, v_t


def euler_integrate(
    velocity_fn,
    x_init: torch.Tensor,
    num_steps: int,
    condition: dict | None = None,
) -> torch.Tensor:
    """Euler 方法积分速度场，从噪声生成动作。

    推理时调用: 从 x_0 ~ N(0,I) 出发，迭代 num_steps 步得到 x_1。

    Args:
        velocity_fn:  callable(x_t, t) -> v_pred
        x_init:       初始噪声, shape (B, T, D)
        num_steps:    积分步数（π₀ 默认 10 步）
        condition:    传给 velocity_fn 的额外条件（如 VLM 隐状态）

    Returns:
        最终动作轨迹, shape (B, T, D)
    """
    dt = 1.0 / num_steps
    x = x_init
    for step in range(num_steps):
        t = torch.full((x.shape[0],), step * dt, device=x.device, dtype=x.dtype)
        v = velocity_fn(x, t, condition)
        x = x + dt * v
    return x


class SinusoidalTimeEmbedding(nn.Module):
    """将标量时间步 t 编码为向量，供 Transformer 使用。

    类似扩散模型中的 timestep embedding，让网络知道当前处于 flow 的哪个阶段。
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: shape (B,) 取值范围 [0, 1]
        Returns:
            embedding: shape (B, dim)
        """
        half = self.dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0, device=t.device))
            * torch.arange(half, device=t.device).float()
            / half
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)

"""动作专家模块 (Action Expert)。

对应 π₀ 架构中的 Stage 3: Flow Matching Action Expert (~300M)。

这是 π₀ 相对 OpenVLA / RT-2 的核心创新:
  - OpenVLA: 动作为离散 token，自回归生成 → 慢、不平滑
  - π₀:      独立 Action Expert + Flow Matching → 连续、高频 (50Hz)

架构:
  1. 噪声动作 x_t 与时间步 t 编码
  2. Transformer Decoder 层，通过 cross-attention 查询 VLM 隐状态
  3. 输出速度场 v(x_t, t | context)，训练时回归真实速度

Action Chunking:
  一次预测 chunk_size 步动作（如 16 步 × 50ms = 0.8s），
  减少推理频率，提高运动平滑性。

数据流:
  context (B, L, D_ctx) + noisy_actions (B, T, D_act)  →  velocity (B, T, D_act)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from tiny_vla.utils.flow_matching import SinusoidalTimeEmbedding


class CrossAttentionBlock(nn.Module):
    """带 cross-attention 的 Transformer 块。

    Self-attention:  动作序列内部交互（时序一致性）
    Cross-attention: 查询 VLM 情境表示（语义 grounding）
    """

    def __init__(self, hidden_size: int, num_heads: int, context_dim: int):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True, kdim=context_dim, vdim=context_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.norm3 = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # Self-attention on action tokens
        h, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + h
        # Cross-attention to VLM context
        h, _ = self.cross_attn(self.norm2(x), context, context)
        x = x + h
        # FFN
        x = x + self.ffn(self.norm3(x))
        return x


class ActionExpert(nn.Module):
    """Flow Matching 动作专家。

    Example:
        >>> expert = ActionExpert(hidden_size=512, action_dim=7, chunk_size=16)
        >>> v = expert(noisy_actions, t, context)
    """

    def __init__(
        self,
        hidden_size: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        action_dim: int = 7,
        chunk_size: int = 16,
        context_dim: int | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        context_dim = context_dim or hidden_size

        self.action_proj = nn.Linear(action_dim, hidden_size)
        self.time_embed = SinusoidalTimeEmbedding(hidden_size)
        self.context_proj = nn.Linear(context_dim, hidden_size) if context_dim != hidden_size else nn.Identity()

        self.layers = nn.ModuleList(
            [CrossAttentionBlock(hidden_size, num_heads, hidden_size) for _ in range(num_layers)]
        )
        self.output_norm = nn.LayerNorm(hidden_size)
        self.velocity_head = nn.Linear(hidden_size, action_dim)

    def forward(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        预测 flow matching 速度场。

        Args:
            noisy_actions: 插值后的噪声动作, shape (B, chunk_size, action_dim)
            timestep:      flow 时间步, shape (B,) 取值 [0, 1]
            context:       VLM 隐状态, shape (B, L, D_ctx)

        Returns:
            velocity: 预测速度场, shape (B, chunk_size, action_dim)
        """
        # 动作 token + 时间条件
        x = self.action_proj(noisy_actions)  # (B, T, D)
        t_emb = self.time_embed(timestep)    # (B, D)
        x = x + t_emb.unsqueeze(1)           # 广播时间嵌入到每个动作步

        ctx = self.context_proj(context)

        for layer in self.layers:
            x = layer(x, ctx)

        x = self.output_norm(x)
        return self.velocity_head(x)

    def predict_actions(
        self,
        context: torch.Tensor,
        num_flow_steps: int = 10,
    ) -> torch.Tensor:
        """推理：从噪声积分生成动作轨迹。

        Args:
            context: VLM 隐状态, shape (B, L, D)
            num_flow_steps: Euler 积分步数

        Returns:
            actions: shape (B, chunk_size, action_dim)
        """
        batch_size = context.shape[0]
        device = context.device
        dtype = context.dtype

        x = torch.randn(batch_size, self.chunk_size, self.action_dim, device=device, dtype=dtype)
        dt = 1.0 / num_flow_steps

        for step in range(num_flow_steps):
            t = torch.full((batch_size,), step * dt, device=device, dtype=dtype)
            v = self.forward(x, t, context)
            x = x + dt * v

        return x

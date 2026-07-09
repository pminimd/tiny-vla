"""多模态融合模块。

将 VLA 的三个输入源拼接为统一 token 序列:

  [VISUAL tokens] + [TEXT tokens] + [PROPRIO token]
       ↓
  语言骨干 (自注意力)
       ↓
  情境表示 (供 Action Expert cross-attend)

π₀ 中这一步骤发生在 PaliGemma 的 prefill 阶段。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiModalFusion(nn.Module):
    """拼接多模态 token 并生成 attention mask。

    Token 排列顺序（与 π₀ 一致）:
      [image_patch_1, ..., image_patch_N, text_1, ..., text_M, proprio]
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        vision_tokens: torch.Tensor,
        text_embeds: torch.Tensor,
        proprio_token: torch.Tensor,
        text_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            vision_tokens:  (B, N_vis, D)
            text_embeds:    (B, N_txt, D)
            proprio_token:  (B, 1, D)
            text_attention_mask: (B, N_txt), 1=有效

        Returns:
            fused_embeds: (B, N_vis + N_txt + 1, D)
            attention_mask: (B, total_len), 全 1（无 padding 时）
        """
        fused = torch.cat([vision_tokens, text_embeds, proprio_token], dim=1)
        batch_size, seq_len, _ = fused.shape

        if text_attention_mask is not None:
            vis_mask = torch.ones(
                batch_size, vision_tokens.shape[1], device=fused.device, dtype=text_attention_mask.dtype
            )
            proprio_mask = torch.ones(batch_size, 1, device=fused.device, dtype=text_attention_mask.dtype)
            attention_mask = torch.cat([vis_mask, text_attention_mask, proprio_mask], dim=1)
        else:
            attention_mask = torch.ones(batch_size, seq_len, device=fused.device)

        return fused, attention_mask


class ModalityProjection(nn.Module):
    """将不同模态投影到统一隐藏维度。

    π₀ 中视觉 (768/1152) 和语言 (2048) 维度不同，需要投影对齐。
    """

    def __init__(self, vision_dim: int, text_dim: int, proprio_dim: int, unified_dim: int):
        super().__init__()
        self.vision_proj = nn.Linear(vision_dim, unified_dim) if vision_dim != unified_dim else nn.Identity()
        self.text_proj = nn.Linear(text_dim, unified_dim) if text_dim != unified_dim else nn.Identity()
        self.proprio_proj = nn.Linear(proprio_dim, unified_dim) if proprio_dim != unified_dim else nn.Identity()

    def forward(
        self,
        vision_tokens: torch.Tensor,
        text_embeds: torch.Tensor,
        proprio_token: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.vision_proj(vision_tokens),
            self.text_proj(text_embeds),
            self.proprio_proj(proprio_token),
        )

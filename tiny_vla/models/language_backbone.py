"""语言骨干模块。

对应 π₀ 架构中的 Stage 2: PaliGemma / Gemma 2B 语言模型。

职责:
  - 融合视觉 token、文本指令 token、本体感知 token
  - 输出富含语义的情境表示 (situational representation)
  - 供动作专家 (Action Expert) 通过 cross-attention 查询

π₀ 原版: PaliGemma-Mix-3B (2.6B 参数)
本仓库提供两种模式:
  1. GemmaBackbone  — 使用 google/gemma-2-2b，更接近 π₀
  2. LiteBackbone   — 内置 ~5M 参数小 Transformer，无需下载大模型

数据流:
  [vision_tokens | text_tokens | proprio_token]  →  hidden_states (B, L, D)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class LiteBackbone(nn.Module):
    """轻量级 Transformer 骨干，适合 CPU / 小显存快速实验。

    参数量约 5M，结构清晰，便于理解 VLA 中「语言模型在做什么」。
    """

    def __init__(
        self,
        hidden_size: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.pos_embed = nn.Parameter(torch.randn(1, max_seq_len, hidden_size) * 0.02)
        self.max_seq_len = max_seq_len

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            inputs_embeds: 拼接后的多模态 embedding, shape (B, L, D)
            attention_mask: 可选, shape (B, L), 1=有效 0=padding

        Returns:
            hidden_states: shape (B, L, D)
        """
        seq_len = inputs_embeds.shape[1]
        x = inputs_embeds + self.pos_embed[:, :seq_len, :]

        # nn.TransformerEncoder 需要 key_padding_mask: True 表示忽略
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0

        return self.transformer(x, src_key_padding_mask=key_padding_mask)


class GemmaBackbone(nn.Module):
    """基于 Gemma-2 的语言骨干（更接近 π₀ 的 PaliGemma）。"""

    def __init__(
        self,
        model_name: str = "google/gemma-2-2b",
        freeze: bool = False,
        output_dim: int | None = None,
    ):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.model.config.hidden_size

        self.proj: nn.Linear | None = None
        if output_dim is not None and output_dim != self.hidden_size:
            self.proj = nn.Linear(self.hidden_size, output_dim)
            self.output_dim = output_dim
        else:
            self.output_dim = self.hidden_size

        if freeze:
            for p in self.model.parameters():
                p.requires_grad = False

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state
        if self.proj is not None:
            hidden = self.proj(hidden)
        return hidden


class LanguageBackbone(nn.Module):
    """统一接口：根据配置选择 Lite 或 Gemma 骨干。

    同时负责文本 tokenization 与 embedding 查找。
    """

    def __init__(
        self,
        model_name: str = "google/gemma-2-2b",
        use_lite: bool = True,
        hidden_size: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        max_text_length: int = 64,
        freeze: bool = False,
        input_dim: int | None = None,
    ):
        super().__init__()
        self.use_lite = use_lite
        self.max_text_length = max_text_length

        if use_lite:
            self.hidden_size = hidden_size
            self.backbone = LiteBackbone(hidden_size, num_layers, num_heads, max_seq_len=512)
            # Lite 模式用简单词表 embedding（教学用）
            self.vocab_size = 32000
            self.token_embed = nn.Embedding(self.vocab_size, hidden_size)
            self.tokenizer = None
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.backbone = GemmaBackbone(model_name, freeze=freeze, output_dim=input_dim)
            self.hidden_size = self.backbone.output_dim
            self.token_embed = self.backbone.model.embed_tokens

        # 将外部模态（视觉/本体）投影到语言空间
        self.input_proj: nn.Linear | None = None
        if input_dim is not None and input_dim != self.hidden_size:
            self.input_proj = nn.Linear(input_dim, self.hidden_size)

    def tokenize(self, texts: list[str], device: torch.device) -> torch.Tensor:
        """将文本指令转为 token id。"""
        if self.use_lite:
            # 简易 hash tokenization（教学演示用，非生产级）
            ids = []
            for text in texts:
                tokens = [min(abs(hash(c)) % self.vocab_size, self.vocab_size - 1) for c in text[: self.max_text_length]]
                tokens = tokens + [0] * (self.max_text_length - len(tokens))
                ids.append(tokens[: self.max_text_length])
            return torch.tensor(ids, device=device, dtype=torch.long)
        else:
            encoded = self.tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_text_length,
                return_tensors="pt",
            )
            return encoded["input_ids"].to(device)

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token ID → embedding。"""
        return self.token_embed(input_ids)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            inputs_embeds: 多模态拼接后的 embedding
            attention_mask: padding mask

        Returns:
            contextualized hidden states for action expert
        """
        if self.input_proj is not None:
            inputs_embeds = self.input_proj(inputs_embeds)
        return self.backbone(inputs_embeds, attention_mask)

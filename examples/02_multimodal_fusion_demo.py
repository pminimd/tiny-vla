#!/usr/bin/env python3
"""示例 02: 多模态融合 — 视觉 + 语言 + 本体感知。

运行:
    python examples/02_multimodal_fusion_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from tiny_vla.models.fusion import ModalityProjection, MultiModalFusion
from tiny_vla.models.language_backbone import LanguageBackbone
from tiny_vla.models.mock_vision_encoder import MockVisionEncoder
from tiny_vla.models.proprio_encoder import ProprioEncoder


def main():
    print("=" * 60)
    print("示例 02: 多模态融合 (Multi-Modal Fusion)")
    print("=" * 60)
    print()

    hidden_dim = 256
    batch_size = 2

    # 三个输入源
    vision_enc = MockVisionEncoder(output_dim=hidden_dim)
    lang_backbone = LanguageBackbone(use_lite=True, hidden_size=hidden_dim)
    proprio_enc = ProprioEncoder(state_dim=7, hidden_size=hidden_dim, output_dim=hidden_dim)

    fusion = MultiModalFusion()
    proj = ModalityProjection(hidden_dim, hidden_dim, hidden_dim, hidden_dim)

    # 模拟输入
    pixel_values = torch.randn(batch_size, 3, 224, 224)
    texts = ["pick up the red cube", "place the object on the table"]
    proprio_state = torch.randn(batch_size, 7)

    vision_tokens = vision_enc(pixel_values)           # (B, 196, 256)
    input_ids = lang_backbone.tokenize(texts, pixel_values.device)
    text_embeds = lang_backbone.embed_tokens(input_ids)  # (B, 64, 256)
    proprio_token = proprio_enc(proprio_state)           # (B, 1, 256)

    vision_tokens, text_embeds, proprio_token = proj(vision_tokens, text_embeds, proprio_token)
    fused, attn_mask = fusion(vision_tokens, text_embeds, proprio_token)

    print("Token 拼接顺序 (与 π₀ 一致):")
    print(f"  视觉 tokens:  {tuple(vision_tokens.shape)}  ← SigLIP patch tokens")
    print(f"  文本 tokens:  {tuple(text_embeds.shape)}    ← 指令 embedding")
    print(f"  本体 token:   {tuple(proprio_token.shape)}     ← 关节状态")
    print(f"  融合后序列:   {tuple(fused.shape)}")
    print()

    # 送入语言骨干 contextualize
    context = lang_backbone(fused, attn_mask)
    print(f"语言骨干输出 (context): {tuple(context.shape)}")
    print("→ 此 context 供 Action Expert 通过 cross-attention 查询")
    print("  参见 examples/03_action_expert_demo.py")


if __name__ == "__main__":
    main()

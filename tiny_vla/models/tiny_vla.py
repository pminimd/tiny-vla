"""Tiny-VLA 完整模型组装。

将各模块按 π₀ 数据流串联:

  ┌─────────────┐   ┌──────────────┐   ┌───────────────┐
  │ VisionEncoder│   │ LanguageBack │   │ ProprioEncoder│
  │  (SigLIP)   │   │   bone       │   │    (MLP)      │
  └──────┬──────┘   └──────┬───────┘   └───────┬───────┘
         │                 │                    │
         └────────────┬────┴────────────────────┘
                      ▼
              ┌───────────────┐
              │ MultiModalFusion │
              └───────┬───────┘
                      ▼
              ┌───────────────┐
              │ LanguageBackbone│  (contextualize)
              └───────┬───────┘
                      ▼
              ┌───────────────┐
              │  ActionExpert  │  (flow matching)
              └───────────────┘
                      ▼
              action chunk (B, T, D)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tiny_vla.models.action_expert import ActionExpert
from tiny_vla.models.fusion import ModalityProjection, MultiModalFusion
from tiny_vla.models.language_backbone import LanguageBackbone
from tiny_vla.models.mock_vision_encoder import MockVisionEncoder
from tiny_vla.models.proprio_encoder import ProprioEncoder
from tiny_vla.models.vision_encoder import VisionEncoder
from tiny_vla.utils.config import Config, ModelConfig
from tiny_vla.utils.flow_matching import interpolate_actions, sample_timestep


@dataclass
class TinyVLAOutput:
    """模型输出容器。"""

    loss: torch.Tensor | None = None
    predicted_velocity: torch.Tensor | None = None
    predicted_actions: torch.Tensor | None = None
    context: torch.Tensor | None = None


class TinyVLA(nn.Module):
    """面向初学者的完整 VLA 模型。

    支持两种运行模式:
      - training:  输入真实动作，计算 flow matching loss
      - inference: 从噪声采样动作轨迹
    """

    def __init__(self, config: ModelConfig | Config):
        super().__init__()
        if isinstance(config, Config):
            config = config.model

        self.config = config
        lang_cfg = config.language
        vis_cfg = config.vision
        prop_cfg = config.proprio
        act_cfg = config.action_expert

        # 统一隐藏维度（Lite 模式用较小维度）
        self.unified_dim = lang_cfg.lite_hidden_size if lang_cfg.use_lite else lang_cfg.hidden_size

        # --- 模块 1: 视觉编码器 ---
        if vis_cfg.name == "mock":
            self.vision_encoder = MockVisionEncoder(output_dim=self.unified_dim, image_size=vis_cfg.image_size)
        else:
            self.vision_encoder = VisionEncoder(
                model_name=vis_cfg.name,
                freeze=vis_cfg.freeze,
                output_proj_dim=self.unified_dim,
            )

        # --- 模块 2: 本体感知编码器 ---
        self.proprio_encoder = ProprioEncoder(
            state_dim=prop_cfg.state_dim,
            hidden_size=prop_cfg.hidden_size,
            num_layers=prop_cfg.num_layers,
            output_dim=self.unified_dim,
        )

        # --- 模块 3: 语言骨干 ---
        self.language_backbone = LanguageBackbone(
            model_name=lang_cfg.name,
            use_lite=lang_cfg.use_lite,
            hidden_size=lang_cfg.lite_hidden_size,
            num_layers=lang_cfg.lite_num_layers,
            num_heads=lang_cfg.lite_num_heads,
            max_text_length=lang_cfg.max_text_length,
            freeze=lang_cfg.freeze,
            input_dim=self.unified_dim,
        )

        # --- 模块 4: 多模态融合 ---
        self.fusion = MultiModalFusion()
        self.modality_proj = ModalityProjection(
            vision_dim=self.unified_dim,
            text_dim=self.unified_dim,
            proprio_dim=self.unified_dim,
            unified_dim=self.unified_dim,
        )

        # --- 模块 5: 动作专家 ---
        self.action_expert = ActionExpert(
            hidden_size=act_cfg.hidden_size,
            num_layers=act_cfg.num_layers,
            num_heads=act_cfg.num_heads,
            action_dim=act_cfg.action_dim,
            chunk_size=act_cfg.chunk_size,
            context_dim=self.unified_dim,
        )

        self.action_dim = act_cfg.action_dim
        self.chunk_size = act_cfg.chunk_size
        self.flow_steps = act_cfg.flow_steps

    def encode_context(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        proprio_state: torch.Tensor,
        text_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """编码多模态输入，得到供 Action Expert 查询的 context。

        这是 π₀ prefill 阶段的核心逻辑。
        """
        vision_tokens = self.vision_encoder(pixel_values)
        text_embeds = self.language_backbone.embed_tokens(input_ids)
        proprio_token = self.proprio_encoder(proprio_state)

        vision_tokens, text_embeds, proprio_token = self.modality_proj(
            vision_tokens, text_embeds, proprio_token
        )

        fused, attn_mask = self.fusion(vision_tokens, text_embeds, proprio_token, text_attention_mask)
        context = self.language_backbone(fused, attn_mask)
        return context

    def forward(
        self,
        pixel_values: torch.Tensor,
        texts: list[str] | None = None,
        input_ids: torch.Tensor | None = None,
        proprio_state: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        text_attention_mask: torch.Tensor | None = None,
    ) -> TinyVLAOutput:
        """
        Args:
            pixel_values:  (B, 3, H, W)
            texts:         指令文本列表，与 input_ids 二选一
            input_ids:     已 tokenize 的文本
            proprio_state: (B, state_dim)
            actions:       训练时的真实动作 (B, chunk_size, action_dim)

        Returns:
            TinyVLAOutput，训练时含 loss，推理时含 predicted_actions
        """
        device = pixel_values.device

        if input_ids is None:
            assert texts is not None, "需要提供 texts 或 input_ids"
            input_ids = self.language_backbone.tokenize(texts, device)

        if proprio_state is None:
            proprio_state = torch.zeros(pixel_values.shape[0], self.config.proprio.state_dim, device=device)

        context = self.encode_context(pixel_values, input_ids, proprio_state, text_attention_mask)

        # 推理模式
        if actions is None:
            pred = self.action_expert.predict_actions(context, self.flow_steps)
            return TinyVLAOutput(predicted_actions=pred, context=context)

        # 训练模式: flow matching loss
        batch_size = actions.shape[0]
        noise = torch.randn_like(actions)
        t = sample_timestep(batch_size, device)
        x_t, v_target = interpolate_actions(noise, actions, t)
        v_pred = self.action_expert(x_t, t, context)
        loss = F.mse_loss(v_pred, v_target)

        return TinyVLAOutput(
            loss=loss,
            predicted_velocity=v_pred,
            context=context,
        )

    @torch.no_grad()
    def predict(
        self,
        pixel_values: torch.Tensor,
        texts: list[str],
        proprio_state: torch.Tensor | None = None,
        num_flow_steps: int | None = None,
    ) -> torch.Tensor:
        """便捷推理接口。

        Returns:
            actions: (B, chunk_size, action_dim)
        """
        self.eval()
        input_ids = self.language_backbone.tokenize(texts, pixel_values.device)
        if proprio_state is None:
            proprio_state = torch.zeros(
                pixel_values.shape[0], self.config.proprio.state_dim, device=pixel_values.device
            )
        context = self.encode_context(pixel_values, input_ids, proprio_state)
        steps = num_flow_steps or self.flow_steps
        return self.action_expert.predict_actions(context, steps)

    @classmethod
    def from_config(cls, config: Config | str) -> "TinyVLA":
        """从 Config 对象或 YAML 路径构建模型。"""
        if isinstance(config, str):
            from tiny_vla.utils.config import load_config
            config = load_config(config)
        return cls(config)

    def count_parameters(self) -> dict[str, int]:
        """统计各模块参数量，便于理解模型组成。"""
        modules = {
            "vision_encoder": self.vision_encoder,
            "proprio_encoder": self.proprio_encoder,
            "language_backbone": self.language_backbone,
            "action_expert": self.action_expert,
        }
        counts = {}
        for name, module in modules.items():
            counts[name] = sum(p.numel() for p in module.parameters())
        counts["total"] = sum(p.numel() for p in self.parameters())
        counts["trainable"] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return counts

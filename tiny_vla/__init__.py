"""Tiny-VLA: 面向初学者的 Vision-Language-Action 学习框架。

架构参考 Physical Intelligence 的 π₀:
  视觉编码器 → 语言骨干 → 多模态融合 → Flow Matching 动作专家

模块划分与 π₀ 论文 Appendix 对应关系见各子模块文档。
"""

from tiny_vla.models.tiny_vla import TinyVLA

__version__ = "0.1.0"
__all__ = ["TinyVLA"]

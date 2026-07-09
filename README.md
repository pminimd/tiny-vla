# Tiny-VLA

面向初学者的 **Vision-Language-Action (VLA)** 学习代码库。架构参考 [Physical Intelligence π₀](https://www.physicalintelligence.company/blog/pi0)，使用开源小模型，模块清晰、注释详尽，便于快速上手实验。

## 为什么选择 Tiny-VLA？

| 特性 | Tiny-VLA | openpi (π₀ 官方) |
|------|----------|------------------|
| 定位 | 教学 / 快速实验 | 生产级机器人部署 |
| 模型规模 | ~10M (lite) / ~100M (default) | ~3.3B |
| 显存需求 | CPU 可运行 | 需高端 GPU |
| 代码结构 | 每模块独立文件 + 中文注释 | 完整但复杂 |
| 数据 | 内置玩具数据集 | 需真实机器人数据 |

## 架构概览

Tiny-VLA 遵循 π₀ 的三阶段设计：

```
┌─────────────────────────────────────────────────────────────┐
│  Stage 1: Vision Encoder (SigLIP / Mock CNN)                │
│  图像 → patch tokens                                         │
├─────────────────────────────────────────────────────────────┤
│  Stage 2: Language Backbone (Lite Transformer / Gemma 2B)   │
│  [vision tokens | text tokens | proprio token] → context    │
├─────────────────────────────────────────────────────────────┤
│  Stage 3: Action Expert (Flow Matching)                     │
│  context + noise → 连续动作轨迹 (action chunk)               │
└─────────────────────────────────────────────────────────────┘
```

与 OpenVLA / RT-2 的关键区别：π₀ 用 **Flow Matching** 生成连续动作，而非离散 token 自回归。

## 快速开始

### 1. 安装

```bash
git clone <your-repo-url> tiny-vla
cd tiny-vla
pip install -e .
```

### 2. 零配置体验（完全离线）

```bash
# 按顺序运行 5 个教学示例
python examples/01_vision_encoder_demo.py
python examples/02_multimodal_fusion_demo.py
python examples/03_action_expert_demo.py
python examples/04_full_inference_demo.py
python examples/05_train_toy_task.py   # 训练约 1-3 分钟 (CPU)
```

`configs/lite.yaml` 使用内置 Mock 视觉编码器 + Lite Transformer，**无需下载任何 HuggingFace 模型**。

### 3. 使用 SigLIP 视觉塔（更接近 π₀）

```bash
# 中国大陆使用前运行export HF_ENDPOINT=https://hf-mirror.com
# 首次运行会下载 google/siglip-base-patch16-224 (~350MB)
python -c "
from tiny_vla import TinyVLA
from tiny_vla.utils.config import load_config
model = TinyVLA(load_config('configs/default.yaml'))
print(model.count_parameters())
"
```

### 4. 生成并训练自定义玩具数据

```bash
python scripts/generate_toy_data.py --num-samples 200
python examples/05_train_toy_task.py
```

## macM4 分支：MacBook 仿真接入

> 分支 `macM4` 专为 Apple Silicon（M1/M2/M3/M4）MacBook 开发，通过 MuJoCo + Gymnasium-Robotics 接入仿真，无需 NVIDIA GPU。

### 安装仿真依赖

```bash
git checkout macM4
pip install -e ".[mac]"
```

### 从仿真采集数据

使用 `FetchPickAndPlace-v4`（7-DoF 机械臂抓取-放置），自动渲染相机图像并保存为 VLA 训练格式：

```bash
# 采集 20 回合（无 GUI，适合终端直接跑）
python scripts/collect_sim_data.py --episodes 20

# 预览一回合（导出 GIF，Mac 安全）
python scripts/collect_sim_data.py --render

# 交互式 3D 窗口（必须用 mjpython）
mjpython scripts/collect_sim_data.py --viewer
```

输出目录 `data/sim_fetch/`：

```
data/sim_fetch/
├── manifest.jsonl    # 每条样本: image, instruction, proprio, actions
└── images/           # 224×224 仿真渲染图
```

### 用仿真数据训练

```bash
python examples/06_sim_train.py
```

配置文件 `configs/sim_fetch.yaml` 针对仿真环境调整了动作维度：

| 字段 | 玩具数据 | 仿真数据 |
|------|----------|----------|
| `action_dim` | 7 | 4（dx, dy, dz, gripper） |
| `proprio` | 末端位姿 + 夹爪 | 夹爪位置 + 物体位置 + 夹爪状态 |
| `image` | 程序化方块图 | MuJoCo 渲染 |

### 仿真模块结构

| 文件 | 说明 |
|------|------|
| `tiny_vla/sim/fetch_env.py` | Gymnasium 环境封装 |
| `tiny_vla/sim/policy.py` | 启发式采集策略 |
| `tiny_vla/sim/collector.py` | 轨迹 → manifest 转换 |
| `scripts/collect_sim_data.py` | 采集 CLI |


建议按以下顺序阅读源码：

| 顺序 | 文件 | 对应 π₀ 组件 | 说明 |
|------|------|-------------|------|
| 1 | `tiny_vla/models/vision_encoder.py` | SigLIP ViT | 图像 → patch tokens |
| 2 | `tiny_vla/models/proprio_encoder.py` | Proprio token | 关节状态编码 |
| 3 | `tiny_vla/models/language_backbone.py` | PaliGemma/Gemma | 多模态情境理解 |
| 4 | `tiny_vla/models/fusion.py` | Token 拼接 | 三模态融合 |
| 5 | `tiny_vla/models/action_expert.py` | Action Expert | Flow matching 动作生成 |
| 6 | `tiny_vla/utils/flow_matching.py` | — | 流匹配算法细节 |
| 7 | `tiny_vla/models/tiny_vla.py` | 完整模型 | 组装与训练/推理接口 |

## 配置说明

- `configs/lite.yaml` — 离线轻量模式，CPU 友好（推荐初学者）
- `configs/default.yaml` — 使用 SigLIP + Lite Transformer，需联网下载视觉模型
- `configs/sim_fetch.yaml` — macM4 分支仿真配置（FetchPickAndPlace，action_dim=4）

关键超参数（与 π₀ 对应）：

```yaml
action_expert:
  chunk_size: 16      # 一次预测的动作步数 (action chunking)
  flow_steps: 10      # 推理时 flow matching 积分步数
  action_dim: 7       # 动作维度 [x,y,z,r,p,y,gripper]
```

## 推理 API

```python
from tiny_vla.inference import VLAPolicy
from PIL import Image

policy = VLAPolicy.from_config("configs/lite.yaml")
image = Image.open("scene.png")
actions = policy.get_action(
    image=image,
    instruction="pick up the red cube",
    proprio_state=[0, 0, 0.5, 0, 0, 0, 1.0],
)
# actions.shape = (16, 7)  → 16 步动作轨迹
```

## 进阶方向

1. **换用 Gemma 2B 语言骨干** — 在 `configs/default.yaml` 中设置 `language.use_lite: false`
2. **接入真实机器人数据** — 参考 `tiny_vla/data/dataset.py` 的 manifest 格式
3. **对比离散动作 baseline** — 可自行实现 autoregressive action head 与 flow matching 对比
4. **阅读 π₀ 论文** — [π₀: A Vision-Language-Action Flow Model](https://arxiv.org/html/2410.24164v1)

## 参考资料

- [openpi (Physical Intelligence 官方开源)](https://github.com/Physical-Intelligence/openpi)
- [π₀ 论文](https://arxiv.org/html/2410.24164v1)
- [Flow Matching 原论文](https://arxiv.org/abs/2210.02747)
- [OpenVLA](https://github.com/openvla/openvla)

## License

[MIT](LICENSE)

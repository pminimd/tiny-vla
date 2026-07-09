<p align="center">
  <strong>Tiny-VLA</strong><br>
  面向初学者的 Vision-Language-Action 学习框架 · 架构参考 π₀
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-green.svg" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Platform-macOS%20%7C%20Linux-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/Branch-macM4-orange.svg" alt="macM4 branch">
</p>

---

**Tiny-VLA** 是一个模块清晰、注释详尽的开源 VLA 教学代码库。使用小模型即可在本地跑通完整 pipeline，并支持在 MacBook 上接入 MuJoCo 仿真。

<p align="center">
  <img src="docs/assets/sim_preview.gif" alt="FetchPickAndPlace simulation preview" width="480">
  <br>
  <sub><code>python scripts/collect_sim_data.py --render</code> · FetchPickAndPlace 仿真预览</sub>
</p>

## 亮点

| | Tiny-VLA | openpi (π₀ 官方) |
|---|----------|-------------------|
| **定位** | 教学 / 快速实验 | 生产级机器人部署 |
| **模型规模** | ~10M (lite) / ~100M (default) | ~3.3B |
| **硬件** | CPU / Apple Silicon 可运行 | 需高端 GPU |
| **代码** | 每模块独立 + 中文注释 | 完整但复杂 |
| **数据** | 玩具数据 + MuJoCo 仿真 | 需真实机器人数据 |

## 架构

Tiny-VLA 遵循 π₀ 的三阶段设计，核心区别是用 **Flow Matching** 生成连续动作，而非离散 token 自回归。

```
┌──────────────────────────────────────────────────────────────┐
│  Stage 1   Vision Encoder     SigLIP / Mock CNN              │
│            图像 → patch tokens                                │
├──────────────────────────────────────────────────────────────┤
│  Stage 2   Language Backbone    Lite Transformer / Gemma 2B  │
│            [vision | text | proprio] → context               │
├──────────────────────────────────────────────────────────────┤
│  Stage 3   Action Expert        Flow Matching                │
│            context + noise → 连续动作轨迹 (action chunk)      │
└──────────────────────────────────────────────────────────────┘
```

## 快速开始

### 安装

```bash
git clone https://github.com/pminimd/tiny-vla.git
cd tiny-vla
pip install -e .
```

### 路径 A：零配置离线体验

无需下载任何模型，5 个示例循序渐进：

```bash
python examples/01_vision_encoder_demo.py      # 视觉编码器
python examples/02_multimodal_fusion_demo.py   # 多模态融合
python examples/03_action_expert_demo.py       # Flow Matching
python examples/04_full_inference_demo.py      # 完整推理
python examples/05_train_toy_task.py           # 玩具任务训练 (~1 min)
```

使用 `configs/lite.yaml`，内置 Mock 视觉塔 + Lite Transformer。

### 路径 B：MacBook 仿真（macM4 分支）

> 专为 Apple Silicon 设计，通过 MuJoCo + Gymnasium-Robotics 接入仿真，无需 NVIDIA GPU。

```bash
git checkout macM4
pip install -e ".[mac]"
```

**采集数据**

```bash
python scripts/collect_sim_data.py --episodes 20   # 采集训练数据
python scripts/collect_sim_data.py --render          # 导出预览 GIF
mjpython scripts/collect_sim_data.py --viewer      # 交互式 3D 窗口
```

**训练**

```bash
python examples/06_sim_train.py
```

输出格式 `data/sim_fetch/`：

```
data/sim_fetch/
├── manifest.jsonl    # image, instruction, proprio, actions
└── images/           # 224×224 仿真渲染图
```

仿真 vs 玩具数据：

| 字段 | 玩具数据 | 仿真数据 |
|------|----------|----------|
| `action_dim` | 7 | 4（dx, dy, dz, gripper） |
| `proprio` | 末端位姿 + 夹爪 | 夹爪位置 + 物体位置 + 夹爪状态 |
| `image` | 程序化方块图 | MuJoCo 渲染 |

### 路径 C：SigLIP 视觉塔（更接近 π₀）

```bash
# 中国大陆建议先设置镜像
export HF_ENDPOINT=https://hf-mirror.com

# 首次运行会下载 google/siglip-base-patch16-224 (~350MB)
python -c "
from tiny_vla import TinyVLA
from tiny_vla.utils.config import load_config
model = TinyVLA(load_config('configs/default.yaml'))
print(model.count_parameters())
"
```

## 模块导读

| # | 文件 | π₀ 对应 | 说明 |
|---|------|---------|------|
| 1 | `models/vision_encoder.py` | SigLIP ViT | 图像 → patch tokens |
| 2 | `models/proprio_encoder.py` | Proprio token | 关节状态编码 |
| 3 | `models/language_backbone.py` | PaliGemma/Gemma | 多模态情境理解 |
| 4 | `models/fusion.py` | Token 拼接 | 三模态融合 |
| 5 | `models/action_expert.py` | Action Expert | Flow matching 动作生成 |
| 6 | `utils/flow_matching.py` | — | 流匹配算法 |
| 7 | `models/tiny_vla.py` | 完整模型 | 组装与训练/推理 |

macM4 仿真模块：

| 文件 | 说明 |
|------|------|
| `sim/fetch_env.py` | Gymnasium 环境封装 |
| `sim/policy.py` | 启发式采集策略 |
| `sim/collector.py` | 轨迹 → manifest |
| `sim/preview.py` | GIF / 3D 预览 |
| `scripts/collect_sim_data.py` | 采集 CLI |

## 配置

| 配置文件 | 用途 |
|----------|------|
| `configs/lite.yaml` | 离线轻量，CPU 友好（推荐入门） |
| `configs/default.yaml` | SigLIP + Lite Transformer |
| `configs/sim_fetch.yaml` | macM4 仿真（action_dim=4） |

```yaml
action_expert:
  chunk_size: 16      # 一次预测的动作步数
  flow_steps: 10      # 推理时 flow matching 积分步数
  action_dim: 7       # 玩具: 7  仿真: 4
```

## 推理 API

### 教学向：自有 TinyVLA

```python
from tiny_vla.inference import VLAPolicy
from PIL import Image

policy = VLAPolicy.from_config("configs/lite.yaml")
actions = policy.get_action(
    image=Image.open("scene.png"),
    instruction="pick up the red cube",
    proprio_state=[0, 0, 0.5, 0, 0, 0, 1.0],
)
# actions.shape = (16, 7)
```

### 方案 B：openpi π₀.₅（SOTA 预训练模型）

接入 [Physical Intelligence openpi](https://github.com/Physical-Intelligence/openpi)，直接加载 π₀.₅ 预训练权重。

**安装**

```bash
bash scripts/setup_openpi.sh          # 克隆 openpi 到 third_party/ 并安装
pip install -e ".[openpi-remote]"     # 远程推理客户端（Mac 推荐）
```

**本地推理**（需 NVIDIA GPU ≥8GB 显存）

```bash
python examples/07_openpi_infer.py --preset pi05_droid --dry-run
```

```python
from tiny_vla.inference import OpenPIPolicy
from tiny_vla.inference.observations import build_droid_observation

policy = OpenPIPolicy.from_preset("pi05_droid")
obs = build_droid_observation(
    exterior_image="scene.png",
    wrist_image="wrist.png",
    joint_position=[0.0] * 7,
    gripper_position=[0.5],
    prompt="pick up the fork",
)
result = policy.infer(obs)
actions = result["actions"]  # shape: (horizon, action_dim)
```

**远程推理**（Mac / 无 GPU 推荐）

```bash
# GPU 机器上启动 server
bash scripts/openpi_serve.sh pi05_droid

# 本地连接
python examples/07_openpi_infer.py --config configs/openpi_remote.yaml --dry-run
```

**可用预设**

| Preset | 平台 | 说明 |
|--------|------|------|
| `pi05_droid` | DROID Franka | π₀.₅，语言跟随强（推荐） |
| `pi05_libero` | LIBERO | π₀.₅，仿真 benchmark SOTA |
| `pi0_droid` | DROID | π₀ 基线 |
| `pi0_aloha_towel` | ALOHA | 折毛巾任务 |

```bash
python examples/07_openpi_infer.py --list-presets
```

**微调**

```bash
bash scripts/openpi_finetune.sh compute-norm-stats pi05_libero
bash scripts/openpi_finetune.sh train pi05_libero --exp-name=my_exp --overwrite
```

## 服务器 GPU 训练（`server-gpu` 分支）

面向 NVIDIA RTX 4090 / A100 / H100 的训练调优与仿真 pipeline。

### 环境安装

```bash
git checkout server-gpu
bash scripts/setup_server.sh              # 基础环境 (MuJoCo)
bash scripts/setup_server.sh --with-openpi  # 含 openpi CUDA 版
bash scripts/setup_isaac.sh               # Isaac Sim + Isaac Lab
```

### GPU 档案

| GPU | 显存 | 推荐配置 | batch_size | 模型 |
|-----|------|----------|------------|------|
| RTX 4090 | 24GB | `configs/server/rtx4090_siglip.yaml` | 32 | SigLIP + Lite |
| A100 40GB | 40GB | `configs/server/a100_siglip.yaml` | 64 | SigLIP + Lite (更大) |
| A100 80GB / H100 | 80GB | `configs/server/a100_gemma.yaml` | 16 | SigLIP + Gemma 2B |

```bash
python scripts/server_train.py --detect-gpu
```

### 训练流程

```bash
# 1. 无头仿真采集（Linux EGL 离屏渲染）
python scripts/server_collect_sim.py --episodes 200

# 2. 单卡训练
python scripts/server_train.py --config configs/server/rtx4090_siglip.yaml
python scripts/server_train.py --config configs/server/rtx4090_sim_fetch.yaml

# 3. 多卡 DDP
torchrun --standalone --nproc_per_node=4 scripts/server_train.py \
    --config configs/server/a100_siglip.yaml

# 4. 闭环评估
python scripts/server_eval_sim.py \
    --checkpoint checkpoints/server/rtx4090_sim_fetch/final.pt --render
```

### 服务器训练特性

- **AMP 混合精度** — bf16/fp16 自动切换
- **LR Warmup + Cosine** — 稳定收敛
- **动作/本体归一化** — 训练时自动计算 `norm_stats.json`
- **DDP 多卡** — `torchrun` 一键启动
- **GPU 档案自动匹配** — 根据 `nvidia-smi` 选择 batch size

### openpi π₀.₅ 服务器微调

```bash
bash scripts/openpi_finetune.sh compute-norm-stats pi05_libero
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
  bash scripts/openpi_finetune.sh train pi05_libero --exp-name=server_exp --overwrite
```

### Isaac Sim 仿真（NVIDIA GPU 推荐）

基于 [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) 的 Franka 操作任务，支持无头 GPU 渲染与相机观测，适合 4090/A100/H100 服务器。

> 完整安装步骤、环境变量、故障排查见 **[docs/isaac_sim.md](docs/isaac_sim.md)**。

**安装**

```bash
bash scripts/setup_isaac.sh
pip install -e ".[server,isaac]"
```

**前置条件**：Ubuntu 22.04+、NVIDIA 驱动 ≥ 535、Python 3.10/3.11、磁盘 ≥ 30GB。无头运行需 `export ACCEPT_EULA=Y`。

**可用任务**

| 别名 | 环境 | 说明 |
|------|------|------|
| `lift_cube` | Isaac-Lift-Cube-Franka-v0 | 抓取抬升方块（推荐入门） |
| `reach` | Isaac-Reach-Franka-v0 | 末端到达目标 |
| `open_drawer` | Isaac-Open-Drawer-Franka-v0 | 拉开抽屉 |

```bash
python scripts/server_collect_isaac.py --list-tasks
```

**采集 → 训练 → 评估**

```bash
# 1. 无头采集（需 ACCEPT_EULA=Y）
ACCEPT_EULA=Y python scripts/server_collect_isaac.py \
    --task lift_cube --episodes 200 --output data/isaac_lift_cube

# 2. 训练
python scripts/server_train.py --config configs/server/rtx4090_isaac_lift.yaml
python scripts/server_train.py --config configs/server/a100_isaac_lift.yaml

# 3. 闭环评估
python scripts/server_eval_isaac.py \
    --checkpoint checkpoints/server/rtx4090_isaac_lift/final.pt \
    --task lift_cube --episodes 10
```

**与 MuJoCo 仿真的对比**

| | MuJoCo (Fetch) | Isaac Sim (Franka) |
|---|----------------|-------------------|
| 安装 | `pip install -e ".[server]"` | 需 Isaac Sim + Isaac Lab (~30GB) |
| 渲染 | EGL 离屏 | RTX GPU 光追 |
| 机器人 | Fetch 夹爪 (4 DoF) | Franka 7+1 DoF |
| 场景 | 简单 pick-place | 工业级物理 + 多任务 |
| 适合 | 快速验证 pipeline | 高保真训练 / 部署前验证 |

## 进阶

- 换用 Gemma 2B：`configs/default.yaml` 中设 `language.use_lite: false`
- 接入真实机器人数据：参考 `tiny_vla/data/dataset.py` 的 manifest 格式
- 闭环仿真评估：将训练好的 policy 回灌 `tiny_vla/sim/`
- 阅读 π₀ 论文：[π₀: A Vision-Language-Action Flow Model](https://arxiv.org/html/2410.24164v1)

## 参考

- [openpi](https://github.com/Physical-Intelligence/openpi) — Physical Intelligence 官方开源
- [π₀ 论文](https://arxiv.org/html/2410.24164v1)
- [Flow Matching](https://arxiv.org/abs/2210.02747)
- [OpenVLA](https://github.com/openvla/openvla)
- [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics)
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) — NVIDIA GPU 仿真（见 [docs/isaac_sim.md](docs/isaac_sim.md)）

## License

[MIT](LICENSE)

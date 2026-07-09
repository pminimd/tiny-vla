# Isaac Sim 仿真配置指南

本文档记录 `server-gpu` 分支上 Isaac Sim / Isaac Lab 的完整安装与使用步骤。

## 前置要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Ubuntu 22.04 / 24.04（推荐） |
| GPU | NVIDIA RTX 4090 / A100 / H100 |
| 驱动 | ≥ 535（`nvidia-smi` 可正常输出） |
| Python | 3.10 或 3.11 |
| 磁盘 | ≥ 30GB（Isaac Sim + 资产缓存） |
| 内存 | ≥ 32GB 推荐 |

### 版本兼容

| Isaac Lab | Isaac Sim |
|-----------|-----------|
| main / v2.3.x | 4.5 / 5.0 / 5.1 |

安装脚本默认使用 `ISAAC_SIM_VERSION=4.5.0`，可通过环境变量覆盖：

```bash
ISAAC_SIM_VERSION=5.0.0 bash scripts/setup_isaac.sh
```

## 安装步骤

### 方式 A：一键脚本（推荐）

```bash
git checkout server-gpu

# 1. 基础 server 依赖
bash scripts/setup_server.sh

# 2. Isaac Sim + Isaac Lab
bash scripts/setup_isaac.sh

# 3. tiny-vla Isaac 扩展
pip install -e ".[server,isaac]"
```

或合并安装：

```bash
bash scripts/setup_server.sh --with-isaac
```

### 方式 B：手动安装（脚本失败时）

```bash
# 1. 安装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. 克隆 Isaac Lab
git clone https://github.com/isaac-sim/IsaacLab.git third_party/IsaacLab
cd third_party/IsaacLab

# 3. 创建虚拟环境
uv venv --python 3.11 --seed .venv
source .venv/bin/activate

# 4. 安装 Isaac Sim（需 NVIDIA PyPI 源）
uv pip install "isaacsim[all]==4.5.0" \
  --extra-index-url https://pypi.nvidia.com \
  --index-strategy unsafe-best-match

# 5. 安装 Isaac Lab
./isaaclab.sh --install

# 6. 回到 tiny-vla 根目录
cd ../..
pip install -e ".[server,isaac]"
```

若 pip 安装 Isaac Sim 失败，改用[二进制安装](https://docs.isaacsim.omniverse.nvidia.com/)后再执行 `./isaaclab.sh --install`。

## 环境变量

| 变量 | 说明 | 示例 |
|------|------|------|
| `ACCEPT_EULA` | 无头模式必须设为 `Y` | `export ACCEPT_EULA=Y` |
| `ISAAC_SIM_VERSION` | 安装脚本中的 Sim 版本 | `export ISAAC_SIM_VERSION=4.5.0` |
| `CUDA_VISIBLE_DEVICES` | 指定 GPU | `export CUDA_VISIBLE_DEVICES=0` |

建议在 `~/.bashrc` 或作业脚本中写入：

```bash
export ACCEPT_EULA=Y
export CUDA_VISIBLE_DEVICES=0
```

## 验证安装

```bash
# 列出可用任务（无需启动 Isaac Sim）
python scripts/server_collect_isaac.py --list-tasks

# 冒烟测试：采集 2 个 episode
ACCEPT_EULA=Y python scripts/server_collect_isaac.py \
  --task lift_cube --episodes 2 --output /tmp/isaac_test
```

成功时输出目录结构：

```
data/isaac_lift_cube/
├── manifest.jsonl
└── images/
    ├── 00000.png
    └── ...
```

## 完整工作流

### 1. 数据采集

```bash
ACCEPT_EULA=Y python scripts/server_collect_isaac.py \
  --task lift_cube \
  --episodes 200 \
  --output data/isaac_lift_cube \
  --device cuda:0
```

参数说明：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--task` | `lift_cube` | 任务别名，见下表 |
| `--episodes` | 50 | 采集回合数 |
| `--max-steps` | 100 | 每回合最大步数 |
| `--policy` | `random` | 采集策略：`random` / `sample` |
| `--device` | `cuda:0` | Isaac Sim 运行设备 |

### 2. 训练

按 GPU 选择配置：

| GPU | 配置文件 | batch_size |
|-----|----------|------------|
| RTX 4090 | `configs/server/rtx4090_isaac_lift.yaml` | 32 |
| A100 / H100 | `configs/server/a100_isaac_lift.yaml` | 64 |

```bash
python scripts/server_train.py --config configs/server/rtx4090_isaac_lift.yaml
```

多卡 DDP：

```bash
torchrun --standalone --nproc_per_node=2 scripts/server_train.py \
  --config configs/server/a100_isaac_lift.yaml
```

### 3. 闭环评估

```bash
python scripts/server_eval_isaac.py \
  --checkpoint checkpoints/server/rtx4090_isaac_lift/final.pt \
  --task lift_cube \
  --episodes 10 \
  --save-images
```

## 可用任务

| 别名 | Gym ID | presets | action_dim | 说明 |
|------|--------|---------|------------|------|
| `lift_cube` | Isaac-Lift-Cube-Franka-v0 | single_camera,rgb128 | 8 | 抓取抬升（推荐） |
| `lift_cube_state` | Isaac-Lift-Cube-Franka-v0 | 无（纯状态） | 8 | 无相机，调试用 |
| `reach` | Isaac-Reach-Franka-v0 | single_camera,rgb128 | 8 | 末端到达 |
| `open_drawer` | Isaac-Open-Drawer-Franka-v0 | single_camera,rgb128 | 8 | 开抽屉 |

任务定义见 `tiny_vla/sim/isaac_tasks.py`，新增任务在此注册。

## 配置文件说明

`configs/server/rtx4090_isaac_lift.yaml` 关键字段：

```yaml
model:
  proprio:
    state_dim: 32          # Isaac 状态向量维度
  action_expert:
    action_dim: 8          # Franka 7 关节 + 1 夹爪

data:
  dataset_path: "data/isaac_lift_cube"   # 与 --output 对齐

isaac:
  task: lift_cube
  presets: "single_camera,rgb128"
  enable_cameras: true
  headless: true
  device: "cuda:0"
```

修改 `data.dataset_path` 须与采集时的 `--output` 一致。

## 常见问题

### `Isaac Lab 未安装`

```bash
bash scripts/setup_isaac.sh
source third_party/IsaacLab/.venv/bin/activate   # 若使用 Isaac Lab 自带 venv
```

### `ACCEPT_EULA` 报错

无头模式必须设置：

```bash
export ACCEPT_EULA=Y
```

### 首次运行卡在资产下载

Isaac Lab 首次启动会从 AWS S3 下载 USD 资产，耗时较长。可开启[资产缓存](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)加速后续启动。

### 显存不足（OOM）

- 减少 `--episodes` 分批采集
- 使用 `presets=single_camera,rgb128` 而非 `rgb256`
- 训练时降低 `training.batch_size`

### 相机图像全黑

确认启动时启用了相机：

- 采集脚本默认 `enable_cameras=True`
- 任务须使用带 `single_camera` preset 的别名（如 `lift_cube`，而非 `lift_cube_state`）

## 参考链接

- [Isaac Lab 安装文档](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)
- [Isaac Lab 可用环境列表](https://isaac-sim.github.io/IsaacLab/main/source/overview/environments.html)
- [Isaac Sim 文档](https://docs.isaacsim.omniverse.nvidia.com/)

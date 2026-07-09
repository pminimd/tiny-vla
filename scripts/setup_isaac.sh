#!/usr/bin/env bash
# Isaac Sim + Isaac Lab 安装脚本（Linux + NVIDIA GPU 服务器）
#
# 用法:
#   bash scripts/setup_isaac.sh
#   bash scripts/setup_isaac.sh --isaac-sim-version 4.5.0
#
# 要求:
#   - Ubuntu 22.04 / 24.04
#   - NVIDIA GPU (4090 / A100 / H100) + 驱动 ≥ 535
#   - Python 3.10 / 3.11
#   - 磁盘空间 ≥ 30GB（Isaac Sim + 资产缓存）

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ISAACLAB_DIR="$ROOT/third_party/IsaacLab"
ISAAC_SIM_VERSION="${ISAAC_SIM_VERSION:-4.5.0}"

echo "==> Tiny-VLA Isaac Sim 安装"
echo "    项目根目录: $ROOT"

# 检查 NVIDIA GPU
if command -v nvidia-smi &>/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
  echo "警告: 未检测到 nvidia-smi"
fi

# 克隆 Isaac Lab
if [ ! -d "$ISAACLAB_DIR/.git" ]; then
  echo "==> 克隆 Isaac Lab 到 third_party/IsaacLab ..."
  mkdir -p "$ROOT/third_party"
  git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR"
else
  echo "==> Isaac Lab 已存在"
fi

cd "$ISAACLAB_DIR"

# 安装方式 1: uv（推荐）
if command -v uv &>/dev/null; then
  echo "==> 使用 uv 安装 Isaac Lab ..."
  uv venv --python 3.11 --seed .venv
  source .venv/bin/activate
  uv pip install --upgrade pip
  # Isaac Sim pip 包（需 NVIDIA PyPI 源）
  uv pip install "isaacsim[all]==${ISAAC_SIM_VERSION}" \
    --extra-index-url https://pypi.nvidia.com \
    --index-strategy unsafe-best-match || {
      echo "注意: isaacsim pip 安装失败，尝试二进制安装方式"
      echo "请参考: https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html"
    }
  ./isaaclab.sh --install
else
  echo "==> 建议安装 uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
  echo "    然后重新运行本脚本"
  echo ""
  echo "手动安装步骤:"
  echo "  1. 安装 Isaac Sim: https://docs.isaacsim.omniverse.nvidia.com/"
  echo "  2. cd third_party/IsaacLab && ./isaaclab.sh --install"
fi

# 安装 tiny-vla server 依赖
echo "==> 安装 tiny-vla [server,isaac] ..."
pip install -e "$ROOT[server,isaac]" 2>/dev/null || pip install -e "$ROOT[server]"

echo ""
echo "==> 安装完成！"
echo ""
echo "验证:"
echo "  python scripts/server_collect_isaac.py --list-tasks"
echo ""
echo "采集数据:"
echo "  ACCEPT_EULA=Y python scripts/server_collect_isaac.py --task lift_cube --episodes 50"
echo ""
echo "训练:"
echo "  python scripts/server_train.py --config configs/server/rtx4090_isaac_lift.yaml"
echo ""
echo "闭环评估:"
echo "  python scripts/server_eval_isaac.py --checkpoint checkpoints/server/rtx4090_isaac_lift/final.pt --task lift_cube"

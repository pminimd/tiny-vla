#!/usr/bin/env bash
# 服务器环境安装（Linux + NVIDIA GPU: 4090 / A100 / H100）
#
# 用法:
#   bash scripts/setup_server.sh
#   bash scripts/setup_server.sh --with-openpi   # 同时安装 openpi CUDA 版
#   bash scripts/setup_isaac.sh                  # 安装 Isaac Sim + Isaac Lab

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WITH_OPENPI=false
WITH_ISAAC=false

for arg in "$@"; do
  case "$arg" in
    --with-openpi) WITH_OPENPI=true ;;
    --with-isaac) WITH_ISAAC=true ;;
  esac
done

echo "==> Tiny-VLA 服务器环境安装"
echo "    项目根目录: $ROOT"

# 检查 NVIDIA 驱动
if ! command -v nvidia-smi &>/dev/null; then
  echo "警告: 未检测到 nvidia-smi，请确认 NVIDIA 驱动已安装"
else
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi

# 检查 Python
PY_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python 版本: $PY_VERSION"

# 安装 tiny-vla + server 依赖
echo "==> 安装 tiny-vla [server] ..."
pip install -e "$ROOT[server]"

# 检测 GPU 并打印推荐配置
echo "==> 检测 GPU ..."
python3 "$ROOT/scripts/server_train.py" --detect-gpu || true

# 可选: 安装 openpi（Linux + CUDA）
if [ "$WITH_OPENPI" = true ]; then
  echo "==> 安装 openpi (CUDA) ..."
  if command -v uv &>/dev/null; then
    bash "$ROOT/scripts/setup_openpi.sh"
  else
    echo "建议安装 uv 后运行: bash scripts/setup_openpi.sh"
  fi
fi

# 可选: 安装 Isaac Sim + Isaac Lab
if [ "$WITH_ISAAC" = true ]; then
  echo "==> 安装 Isaac Sim + Isaac Lab ..."
  bash "$ROOT/scripts/setup_isaac.sh"
fi

echo ""
echo "==> 安装完成！"
echo ""
echo "快速开始:"
echo "  # 1. 采集仿真数据"
echo "  python scripts/server_collect_sim.py --episodes 200"
echo ""
echo "  # 2. 训练 (按 GPU 选择配置)"
echo "  python scripts/server_train.py --config configs/server/rtx4090_siglip.yaml"
echo "  python scripts/server_train.py --config configs/server/a100_siglip.yaml"
echo "  python scripts/server_train.py --config configs/server/a100_gemma.yaml"
echo ""
echo "  # 3. 多卡 DDP"
echo "  torchrun --standalone --nproc_per_node=4 scripts/server_train.py \\"
echo "      --config configs/server/a100_siglip.yaml"
echo ""
echo "  # 4. 闭环评估"
echo "  python scripts/server_eval_sim.py --checkpoint checkpoints/server/rtx4090_sim_fetch/final.pt"
echo ""
echo "  # 5. openpi π₀.₅ 微调"
echo "  bash scripts/openpi_finetune.sh train pi05_libero --exp-name=server_exp --overwrite"
echo ""
echo "  # 6. Isaac Sim 仿真"
echo "  bash scripts/setup_isaac.sh"
echo "  ACCEPT_EULA=Y python scripts/server_collect_isaac.py --task lift_cube --episodes 200"
echo "  python scripts/server_train.py --config configs/server/rtx4090_isaac_lift.yaml"

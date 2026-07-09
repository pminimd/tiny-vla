#!/usr/bin/env bash
# 安装 openpi 到 third_party/openpi 并配置 Python 环境
#
# 用法:
#   bash scripts/setup_openpi.sh
#   bash scripts/setup_openpi.sh --pytorch-only   # Mac 推荐：跳过 JAX CUDA 依赖
#
# 要求:
#   - Python >= 3.11
#   - git, pip
#   - 本地推理: NVIDIA GPU ≥8GB；Mac 推荐远程模式

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="$ROOT/third_party/openpi"
PYTORCH_ONLY=false

for arg in "$@"; do
  case "$arg" in
    --pytorch-only) PYTORCH_ONLY=true ;;
  esac
done

echo "==> Tiny-VLA openpi 安装脚本"
echo "    项目根目录: $ROOT"

# 检查 Python 版本
PY_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 11 ]; }; then
  echo "错误: openpi 需要 Python >= 3.11，当前版本: $PY_VERSION"
  echo "建议: conda create -n openpi python=3.11 && conda activate openpi"
  exit 1
fi

# macOS 默认走 pytorch-only（jax[cuda12] 在 Mac 上不可用）
if [ "$(uname -s)" = "Darwin" ] && [ "$PYTORCH_ONLY" = false ]; then
  echo "==> 检测到 macOS，自动启用 --pytorch-only 模式"
  PYTORCH_ONLY=true
fi

# 克隆 openpi
if [ ! -d "$OPENPI_DIR/.git" ]; then
  echo "==> 克隆 openpi 到 third_party/openpi ..."
  mkdir -p "$ROOT/third_party"
  GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules \
    https://github.com/Physical-Intelligence/openpi.git "$OPENPI_DIR"
else
  echo "==> openpi 已存在，更新子模块 ..."
  cd "$OPENPI_DIR"
  git pull --ff-only || true
  git submodule update --init --recursive
fi

cd "$OPENPI_DIR"

install_openpi_mac_pytorch() {
  echo "==> macOS PyTorch-only 安装路径 ..."
  pip install "jax[cpu]==0.5.3" "flax==0.10.2" "chex==0.1.90" \
    "orbax-checkpoint==0.11.13" "augmax>=0.3.4" "equinox>=0.11.8" \
    "fsspec[gcs]>=2024.6.0" "jaxtyping==0.2.36" "ml_collections==1.0.0" \
    "numpydantic>=1.6.6" "opencv-python>=4.10.0.84" "sentencepiece>=0.2.0" \
    "torch==2.7.1" "transformers==4.53.2" "tyro>=0.9.5" "beartype==0.19.0" \
    "treescope>=0.1.7" "flatbuffers>=24.3.25" "tqdm-loggable>=0.2" \
    "polars>=1.30.0" "rich>=14.0.0" "filelock>=3.16.1" "typing-extensions>=4.12.2" \
    "pillow>=11.0.0" "einops>=0.8.0" "dm-tree>=0.1.8" "numpy>=1.22.4,<2.0.0" \
    "wandb>=0.19.1" "gym-aloha>=0.1.1"

  # lerobot（openpi training 模块依赖）
  pip install "lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"

  # openpi-client workspace package
  pip install -e "$OPENPI_DIR/packages/openpi-client"

  # 安装 openpi 本体（跳过自动解析的 jax[cuda12]）
  pip install -e "$OPENPI_DIR" --no-deps
}

if [ "$PYTORCH_ONLY" = true ]; then
  install_openpi_mac_pytorch
elif command -v uv &>/dev/null; then
  echo "==> 使用 uv 安装 openpi（Linux + CUDA 推荐）..."
  GIT_LFS_SKIP_SMUDGE=1 uv sync
  GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
else
  echo "==> uv 未找到，使用 pip 安装 openpi ..."
  echo "    建议安装 uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
  pip install -e "$OPENPI_DIR"
fi

# PyTorch 推理需要 patch transformers
if [ -d "$OPENPI_DIR/src/openpi/models_pytorch/transformers_replace" ]; then
  echo "==> 应用 transformers patch（PyTorch 推理必需）..."
  TRANSFORMERS_DIR=$(python3 -c "import transformers, os; print(os.path.dirname(transformers.__file__))")
  cp -r "$OPENPI_DIR/src/openpi/models_pytorch/transformers_replace/"* "$TRANSFORMERS_DIR/"
  echo "    已 patch: $TRANSFORMERS_DIR"
fi

# 安装 tiny-vla openpi 扩展依赖
echo "==> 安装 tiny-vla openpi 扩展依赖 ..."
pip install -e "$ROOT[openpi-remote]" 2>/dev/null || pip install -e "$ROOT"

echo ""
echo "==> 安装完成！"
echo ""
if [ "$PYTORCH_ONLY" = true ]; then
  echo "注意: 当前为 PyTorch-only / CPU-JAX 模式。"
  echo "  - 本地推理需先将 JAX checkpoint 转为 PyTorch 格式"
  echo "  - Mac 上更推荐使用远程推理模式（configs/openpi_remote.yaml）"
  echo ""
fi
echo "验证安装:"
echo "  python -c \"import openpi; print('openpi OK')\""
echo "  python examples/07_openpi_infer.py --list-presets"
echo ""
echo "本地推理（需 GPU + PyTorch checkpoint）:"
echo "  python examples/07_openpi_infer.py --preset pi05_droid --dry-run"
echo ""
echo "远程推理（Mac 推荐）:"
echo "  # GPU 机器: bash scripts/openpi_serve.sh pi05_droid"
echo "  python examples/07_openpi_infer.py --config configs/openpi_remote.yaml --dry-run"
echo ""
echo "微调指南:"
echo "  bash scripts/openpi_finetune.sh"

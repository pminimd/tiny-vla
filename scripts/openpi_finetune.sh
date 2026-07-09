#!/usr/bin/env bash
# openpi 微调入口（将 tiny-vla 数据转为 LeRobot 格式后微调 π₀.₅）
#
# 完整微调流程:
#   1. 将数据转为 LeRobot 格式（见下方 convert 步骤）
#   2. 计算 norm stats
#   3. 启动训练
#
# 用法:
#   bash scripts/openpi_finetune.sh compute-norm-stats pi05_libero
#   bash scripts/openpi_finetune.sh train pi05_libero --exp-name my_run
#   bash scripts/openpi_finetune.sh train-pytorch pi05_libero --exp-name my_run

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="$ROOT/third_party/openpi"

if [ ! -d "$OPENPI_DIR" ]; then
  echo "错误: openpi 未安装，请先运行: bash scripts/setup_openpi.sh"
  exit 1
fi

cd "$OPENPI_DIR"
RUNNER="python"
command -v uv &>/dev/null && RUNNER="uv run"

CMD="${1:-}"
shift || true

case "$CMD" in
  compute-norm-stats)
    CONFIG="${1:?用法: openpi_finetune.sh compute-norm-stats <config_name>}"
    echo "==> 计算 norm stats: $CONFIG"
    $RUNNER scripts/compute_norm_stats.py --config-name "$CONFIG"
    ;;
  train)
    CONFIG="${1:?用法: openpi_finetune.sh train <config_name> --exp-name NAME}"
    shift
    echo "==> JAX 微调: $CONFIG"
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 $RUNNER scripts/train.py "$CONFIG" "$@"
    ;;
  train-pytorch)
    CONFIG="${1:?用法: openpi_finetune.sh train-pytorch <config_name> --exp-name NAME}"
    shift
    echo "==> PyTorch 微调: $CONFIG"
    $RUNNER scripts/train_pytorch.py "$CONFIG" "$@"
    ;;
  convert-jax-to-pytorch)
    echo "==> 转换 JAX checkpoint 到 PyTorch"
    $RUNNER examples/convert_jax_model_to_pytorch.py "$@"
    ;;
  serve)
    CONFIG="${1:?用法: openpi_finetune.sh serve <config_name> --policy.dir PATH}"
    shift
    $RUNNER scripts/serve_policy.py policy:checkpoint --policy.config="$CONFIG" "$@"
    ;;
  *)
    echo "openpi 微调辅助脚本"
    echo ""
    echo "用法:"
    echo "  bash scripts/openpi_finetune.sh compute-norm-stats <config_name>"
    echo "  bash scripts/openpi_finetune.sh train <config_name> --exp-name NAME [--overwrite]"
    echo "  bash scripts/openpi_finetune.sh train-pytorch <config_name> --exp-name NAME"
    echo "  bash scripts/openpi_finetune.sh convert-jax-to-pytorch --config_name NAME --checkpoint_dir PATH --output_path PATH"
    echo "  bash scripts/openpi_finetune.sh serve <config_name> --policy.dir PATH"
    echo ""
    echo "示例（LIBERO 微调）:"
    echo "  bash scripts/openpi_finetune.sh compute-norm-stats pi05_libero"
    echo "  bash scripts/openpi_finetune.sh train pi05_libero --exp-name=tiny_vla_exp --overwrite"
    echo ""
    echo "数据转换:"
    echo "  参考 openpi/examples/libero/convert_libero_data_to_lerobot.py"
    echo "  或 tiny-vla 未来的 scripts/convert_to_lerobot.py"
    exit 1
    ;;
esac

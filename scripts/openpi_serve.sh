#!/usr/bin/env bash
# 启动 openpi policy server（在 GPU 机器上运行）
#
# 用法:
#   bash scripts/openpi_serve.sh pi05_droid
#   bash scripts/openpi_serve.sh pi05_libero --port 8000
#   bash scripts/openpi_serve.sh --checkpoint /path/to/checkpoint pi05_droid

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="$ROOT/third_party/openpi"
PRESET=""
PORT=8000
CHECKPOINT=""
STEP=20000

usage() {
  echo "用法: bash scripts/openpi_serve.sh <preset> [--port PORT] [--checkpoint PATH] [--step N]"
  echo ""
  echo "预设:"
  echo "  pi05_droid    π₀.₅ DROID（推荐）"
  echo "  pi05_libero   π₀.₅ LIBERO"
  echo "  pi0_droid     π₀ DROID"
  echo ""
  echo "示例:"
  echo "  bash scripts/openpi_serve.sh pi05_droid"
  echo "  bash scripts/openpi_serve.sh pi05_libero --port 8001"
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --step) STEP="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) PRESET="$1"; shift ;;
  esac
done

[ -z "$PRESET" ] && usage

if [ ! -d "$OPENPI_DIR" ]; then
  echo "错误: openpi 未安装，请先运行: bash scripts/setup_openpi.sh"
  exit 1
fi

cd "$OPENPI_DIR"

if [ -n "$CHECKPOINT" ]; then
  echo "==> 启动 policy server: preset=$PRESET checkpoint=$CHECKPOINT port=$PORT"
  if command -v uv &>/dev/null; then
    uv run scripts/serve_policy.py policy:checkpoint \
      --policy.config="$PRESET" \
      --policy.dir="$CHECKPOINT" \
      --port="$PORT"
  else
    python scripts/serve_policy.py policy:checkpoint \
      --policy.config="$PRESET" \
      --policy.dir="$CHECKPOINT" \
      --port="$PORT"
  fi
else
  echo "==> 启动 policy server: preset=$PRESET (自动下载 checkpoint) port=$PORT"
  if command -v uv &>/dev/null; then
    uv run scripts/serve_policy.py policy:default \
      --policy.config="$PRESET" \
      --port="$PORT"
  else
    python scripts/serve_policy.py policy:default \
      --policy.config="$PRESET" \
      --port="$PORT"
  fi
fi

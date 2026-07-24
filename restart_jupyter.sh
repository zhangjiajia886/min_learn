#!/usr/bin/env bash
# 一键重启 JupyterLab：关闭旧进程 -> 重新启动 -> 打开教程 notebook
set -euo pipefail

# ── 可配置项 ─────────────────────────────────────────────
PORT=8888
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVE_DIR="${PROJECT_DIR}/agent"
NOTEBOOK="agent_minimal_tutorial.ipynb"
LOG_FILE="${PROJECT_DIR}/.jupyter.log"

echo "==> 项目目录: ${PROJECT_DIR}"

# ── 1. 关闭占用端口的旧 Jupyter 进程 ─────────────────────
echo "==> 关闭端口 ${PORT} 上的旧进程..."
PIDS="$(lsof -ti tcp:"${PORT}" 2>/dev/null || true)"
if [ -n "${PIDS}" ]; then
  echo "${PIDS}" | xargs kill -9 2>/dev/null || true
  echo "    已终止进程: ${PIDS}"
  sleep 1
else
  echo "    端口 ${PORT} 上没有运行中的进程"
fi

# ── 2. 定位 jupyter 可执行文件 ───────────────────────────
if ! command -v jupyter >/dev/null 2>&1; then
  echo "错误: 未找到 jupyter，请先安装: pip install jupyterlab" >&2
  exit 1
fi

# ── 3. 后台启动 JupyterLab ───────────────────────────────
echo "==> 启动 JupyterLab (端口 ${PORT})..."
nohup jupyter lab "${SERVE_DIR}/${NOTEBOOK}" \
  --no-browser \
  --port "${PORT}" \
  --ServerApp.root_dir="${SERVE_DIR}" \
  > "${LOG_FILE}" 2>&1 &

# ── 4. 等待服务就绪并打印访问地址 ────────────────────────
echo "==> 等待服务启动..."
for i in $(seq 1 20); do
  URL="$(grep -Eo "http://localhost:${PORT}/lab\?token=[a-f0-9]+" "${LOG_FILE}" 2>/dev/null | head -1 || true)"
  if [ -n "${URL}" ]; then
    break
  fi
  sleep 0.5
done

if [ -n "${URL:-}" ]; then
  echo ""
  echo "✅ JupyterLab 已启动！访问地址："
  echo "   ${URL}"
  echo ""
  echo "   日志文件: ${LOG_FILE}"
  # macOS 自动用默认浏览器打开
  command -v open >/dev/null 2>&1 && open "${URL}"
else
  echo "⚠️  启动超时，请查看日志: ${LOG_FILE}"
  tail -20 "${LOG_FILE}"
  exit 1
fi

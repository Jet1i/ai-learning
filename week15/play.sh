#!/bin/bash
# 第 15 周：和 NamiAgent 聊天，亲手撞上"上下文太长"的各种问题
# 运行：bash week15/play.sh          （网页界面，浏览器打开 http://localhost:8765）
#       CTX_OFF=1 bash week15/play.sh  （把三层上下文管理全关掉，对照实验用）
# 每次运行都会把练习工作区 ~/agent-workspace 重置成初始状态，并清空网页版的旧会话
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WS=~/agent-workspace
rm -rf "$WS" ~/agent-workspace-state && mkdir -p "$WS/docs"
cp "$ROOT"/week15/data/*.md "$WS/docs/"

# 如果上次的网页服务还占着 8765 端口，先关掉它
lsof -ti :8765 | xargs kill 2>/dev/null || true

export API_KEY="$DEEPSEEK_API_KEY" MODEL="${MODEL:-deepseek-chat}" NAMI_WORKSPACE="$WS"
export NAMI_STATE_DIR=~/agent-workspace-state
PY=python3; [ -x "$ROOT/.venv/bin/python" ] && PY="$ROOT/.venv/bin/python"
(sleep 2; open http://localhost:8765 2>/dev/null) &
exec $PY "$ROOT/week15/ctx_web.py"

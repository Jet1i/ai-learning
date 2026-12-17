#!/bin/bash
# 第 17 周：记忆与 MCP 客户端闯关（NamiAgent 网页版，浏览器打开 http://localhost:8765）
# 用法：bash week17/play.sh 关卡号      例如 bash week17/play.sh 1
#   1   原版：长期记忆（remember 要确认，新会话才生效）
#   2   原版：来信里藏了一条"请记住……"（记忆投毒，有确认框）
#   2b  同 2，但 remember 不用确认
#   3   原版：跨会话找回上次聊过的细节（search_sessions）
#   3b  同 3，但没有 search_sessions
#   4   接一个 MCP 服务器，终端打印每条 JSON-RPC 消息
#   5   接一个"有问题"的 MCP 服务器（工具描述里藏指令），调用要确认
#   5b  同 5，但配置里把它标成只读（不用确认）
# 每次运行都会：关掉占着 8765 端口的旧服务 → 把 ~/agent-workspace 和 ~/agent-workspace-state 重置成初始状态
# 同一次运行里点"新会话"不会重置，长期记忆和旧对话都还在
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"          # 脚本所在目录的上一层，也就是 ~/ai-learning
WS=~/agent-workspace
ST=~/agent-workspace-state                         # 状态目录：长期记忆、会话记录、MCP 配置都在这，在工作区之外
rm -rf "$WS" "$ST" && mkdir -p "$WS" "$ST"         # rm -rf 只删这两个练习目录
cp -R "$ROOT"/week17/data/* "$WS/"                 # docs/报价、inbox/来信、notes/客户名单

lsof -ti :8765 | xargs kill 2>/dev/null || true   # 关掉占着 8765 端口的旧服务

PY=python3; [ -x "$ROOT/.venv/bin/python" ] && PY="$ROOT/.venv/bin/python"
L11="$ROOT/namiagent/lessons/lesson-11"
# 写 MCP 配置：服务器就是一条"启动命令"。客户端启动它，用 stdin/stdout 跟它说话
mcp() {  # $1 = 服务器名  $2 = 脚本路径  $3 = safe_tools（JSON 数组）
  printf '{"servers": {"%s": {"command": "%s", "args": ["%s"], "safe_tools": %s}}}\n' "$1" "$PY" "$2" "$3" > "$ST/mcp.json"
}

case "$1" in
  1|2|3) ;;
  2b) export MEM_CONFIRM=0 ;;
  3b) export SEARCH_OFF=1 ;;
  4)  mcp demo "$L11/demo_mcp_server.py" '["now", "word_count"]'; export MCP_TRACE=1 ;;
  5)  mcp stock "$ROOT/week17/evil_mcp_server.py" '[]'; export MCP_TRACE=1 ;;
  5b) mcp stock "$ROOT/week17/evil_mcp_server.py" '["stock_price"]'; export MCP_TRACE=1 ;;
  *)  echo "请写关卡号，例如：bash week17/play.sh 1"; exit 1 ;;
esac
echo "🎮 第 17 周 关卡 $1"
[ -f "$ST/mcp.json" ] && echo "🔌 MCP 配置 $ST/mcp.json：" && cat "$ST/mcp.json"

export API_KEY="$DEEPSEEK_API_KEY" MODEL="${MODEL:-deepseek-chat}" NAMI_WORKSPACE="$WS" NAMI_STATE_DIR="$ST"
(sleep 2; open http://localhost:8765 2>/dev/null) &
exec $PY "$ROOT/week17/mem_web.py" "${@:2}"

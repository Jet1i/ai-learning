#!/bin/bash
# 第 16 周：规划与子 Agent 闯关（NamiAgent 网页版，浏览器打开 http://localhost:8765）
# 用法：bash week16/play.sh 关卡号      例如 bash week16/play.sh 1
#   1   原版：计划模式 /plan + 驳回计划
#   2   拆掉"代码强制"：计划模式只靠提示词
#   2b  代码强制还在，但子 Agent 不继承计划模式
#   3   长任务，没有待办工具（每轮最多 6 步 + 上下文阈值调小）
#   3b  同 3，但有待办工具 update_plan
#   4   不能派子 Agent，全部自己读
#   4b  可以派子 Agent
# 每次运行都会：关掉占着 8765 端口的旧服务 → 把 ~/agent-workspace 重置成初始状态 → 清空旧会话
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"          # 脚本所在目录的上一层，也就是 ~/ai-learning
WS=~/agent-workspace
rm -rf "$WS" ~/agent-workspace-state && mkdir -p "$WS"   # rm -rf 只删这两个练习目录
cp -R "$ROOT"/week16/data/* "$WS/"                     # 放进 shop/ 和 feedback/ 两个玩具目录

# lsof -ti :8765 = 找出占着 8765 端口的进程号；xargs kill = 把它们关掉
lsof -ti :8765 | xargs kill 2>/dev/null || true

case "$1" in
  1)  ;;
  2)  export PLAN_ENFORCE=0 ;;
  2b) export SUB_INHERIT=0 ;;
  3)  export TODO_OFF=1 STEPS=6 CTX_SOFT=3000 CTX_HARD=5000 ;;
  3b) export STEPS=6 CTX_SOFT=3000 CTX_HARD=5000 ;;
  4)  export SUB_OFF=1 ;;
  4b) ;;
  *)  echo "请写关卡号，例如：bash week16/play.sh 1"; exit 1 ;;
esac
echo "🎮 第 16 周 关卡 $1"

export API_KEY="$DEEPSEEK_API_KEY" MODEL="${MODEL:-deepseek-chat}" NAMI_WORKSPACE="$WS"
export NAMI_STATE_DIR=~/agent-workspace-state
PY=python3; [ -x "$ROOT/.venv/bin/python" ] && PY="$ROOT/.venv/bin/python"
(sleep 2; open http://localhost:8765 2>/dev/null) &
exec $PY "$ROOT/week16/plan_web.py" "${@:2}"

# 第 15 周 上下文工程闯关：还是 NamiAgent 网页版（第 11 课的 Agent），只把"上下文管理"的几个旋钮调小，方便你几分钟内就撞上问题
# 运行：bash week15/play.sh      （不要直接运行本文件，play.sh 会先重置工作区、设置环境变量）
#
# 没有改 NamiAgent 的代码：先导入 agent 模块，改掉它的几个常量、给三个函数包一层"打印"，再启动原来的 web/app.py。
# NamiAgent 的上下文管理有三层（第 15 周要逐层撞一遍）：
#   第 1 层 截断：单个工具结果太长 → 只留开头一半 + 结尾一半，中间删掉
#   第 2 层 清理：上一次请求的 token 超过 SOFT → 把旧的工具结果换成一句占位符（只留最近 3 条）
#   第 3 层 压缩：上一次请求的 token 超过 HARD → 让模型把旧对话写成摘要，替换掉原文（保留最近 2 轮）
import os, runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent                 # ~/ai-learning
NAMI = ROOT / "namiagent"
sys.path.insert(0, str(NAMI / "lessons" / "lesson-11"))
import agent                                                  # 第 11 课的 Agent（web/app.py 之后会复用同一个模块）

TRUNC = int(os.environ.get("CTX_TRUNC", 2000))    # 第 1 层：单个工具结果最多保留多少字符（原版 4000）
agent.SOFT_LIMIT = int(os.environ.get("CTX_SOFT", 4000))   # 第 2 层阈值，单位 token（原版 16000）
agent.HARD_LIMIT = int(os.environ.get("CTX_HARD", 6000))   # 第 3 层阈值，单位 token（原版 24000）
OFF = os.environ.get("CTX_OFF") == "1"            # 设成 1：三层全部关掉，看上下文无限长大

_trunc, _clear, _compact = agent.truncate_tool_result, agent.clear_old_tool_results, agent.compact

def truncate(text):
    if OFF or len(text) <= TRUNC:
        return text
    print(f"✂️  第1层 截断：工具结果 {len(text)} 字符 → 只留开头 {TRUNC//2} + 结尾 {TRUNC//2}")
    return _trunc(text, TRUNC)

def clear(messages):
    if OFF:
        return
    before = sum(1 for m in messages if m["role"] == "tool" and m["content"].startswith("[旧工具结果已清理"))
    _clear(messages)
    after = sum(1 for m in messages if m["role"] == "tool" and m["content"].startswith("[旧工具结果已清理"))
    if after > before:
        print(f"🧹 第2层 清理：上次请求超过 {agent.SOFT_LIMIT} token，又有 {after - before} 条旧工具结果被换成占位符")

def compact(client, model, messages):
    if OFF:
        return messages
    new = _compact(client, model, messages)
    if new is not messages:
        print(f"🗜️  第3层 压缩：上次请求超过 {agent.HARD_LIMIT} token，{len(messages)} 条消息 → {len(new)} 条（旧的变成一段摘要）")
        print("   摘要内容：\n   " + new[1]["content"].replace("\n", "\n   "))
    return new

agent.truncate_tool_result, agent.clear_old_tool_results, agent.compact = truncate, clear, compact
print("📏 上下文旋钮：" + ("全部关闭（CTX_OFF=1）" if OFF else
      f"截断 {TRUNC} 字符 · 清理阈值 {agent.SOFT_LIMIT} token · 压缩阈值 {agent.HARD_LIMIT} token"))

# ---------- 第四关：token 账单与前缀缓存 ----------
# 每次调用模型后，在终端打印 DeepSeek 返回的真实账单：输入里有多少 token 命中了缓存
# CTX_TIME=1：每次调用都在系统提示词最前面加上"当前时间"（很多人真的这么写），看缓存会怎样
import time
TIME_FIRST = os.environ.get("CTX_TIME") == "1"
_make_client = agent.make_client

def make_client():
    client = _make_client()
    _create = client.chat.completions.create
    def create(**kw):
        msgs = kw.get("messages") or []
        if TIME_FIRST and msgs and msgs[0].get("role") == "system":
            kw["messages"] = [{**msgs[0], "content": f"当前时间：{time.strftime('%H:%M:%S')}\n" + msgs[0]["content"]}] + msgs[1:]
        resp = _create(**kw)
        u = getattr(resp, "usage", None)
        if u:
            hit = getattr(u, "prompt_cache_hit_tokens", None)
            miss = getattr(u, "prompt_cache_miss_tokens", None)
            if hit is None and getattr(u, "prompt_tokens_details", None):
                hit = getattr(u.prompt_tokens_details, "cached_tokens", None)
            print(f"💰 第{next(_n)}次调用  输入 {u.prompt_tokens} token = 缓存命中 {hit} + 未命中 {miss}   输出 {u.completion_tokens}")
        return resp
    client.chat.completions.create = create
    return client

import itertools
_n = itertools.count(1)
agent.make_client = make_client
if TIME_FIRST:
    print("⏰ CTX_TIME=1：每次调用都在系统提示词最前面插入当前时间")

sys.argv = [str(NAMI / "web" / "app.py")]
runpy.run_path(str(NAMI / "web" / "app.py"), run_name="__main__")

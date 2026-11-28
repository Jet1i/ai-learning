# 第 13 周 L3：Trace 日志 —— 把 Agent 每一步"看见了什么、做了什么"记下来
# 运行：python week13/trace.py            （跑 L1 的 B、D 和 L2 的 E、H，写 week13/traces/*.jsonl）
#       python week13/trace_view.py       （把所有 trace 做成 week13/trace_view.html，双击打开播放）
#
# 为什么要 trace：L1、L2 你只看到 print 出来的一行行结果，看不到"模型那一刻收到的上下文长什么样"。
# 出了问题（模型乱调工具、钱花多了），没有 trace 就只能猜。trace = Agent 的黑匣子。
#
# 格式用 JSONL：每行一个 JSON，一个事件一行，边跑边追加写入。
# 三种事件：
#   llm  —— 一次模型调用：发了多少 token（其中多少是重发的旧内容、多少是新增的）、上下文里有哪几块、模型输出了什么
#   tool —— 一次工具执行：名字、参数、结果、耗时、是否出错
#   end  —— 结束：停止原因、总 token、最终回答
#
# ⚠️ 故意的坑：tool 事件把参数和结果原样写进了日志，见练习 3。

import json
import os
import sys
import time

import harness
from budget import BUDGET, script_E, script_H
from harness import TOOLS, run_tool, script_B, script_D

TRACE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traces")


def tok(obj):  # 和 L2 一样的粗估：字符数 / 2
    return len(json.dumps(obj, ensure_ascii=False)) // 2


def block(m):
    """把一条 message 压成播放器要的一块：角色、短文本、token 数。"""
    if m.get("tool_calls"):
        f = m["tool_calls"][0]["function"]
        role, text = "tool_call", f"{f['name']}({f['arguments']})" + (f" 等 {len(m['tool_calls'])} 个" if len(m["tool_calls"]) > 1 else "")
    else:
        role, text = m["role"], m.get("content") or ""
    return {"role": role, "text": text[:80], "tokens": tok(m)}


class Tracer:
    def __init__(self, name):
        os.makedirs(TRACE_DIR, exist_ok=True)
        self.path = os.path.join(TRACE_DIR, f"{name}.jsonl")
        self.f = open(self.path, "w", encoding="utf-8")
        self.t0 = time.time()
        self.prev_sent = 0
        self.prev_reply = 0

    def log(self, **event):
        event["t"] = round(time.time() - self.t0, 3)
        self.f.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.f.flush()  # 每行立刻落盘：程序中途崩了，前面的记录也还在

    def llm(self, step, messages, output, usage=None):
        # L4 起柱子分三段：上次的输入（可命中缓存）| 模型上次的回复 | 这次新加的（工具结果等）
        sent = tok(messages) + tok(TOOLS)
        reply = self.prev_reply
        self.log(type="llm", step=step, sent=sent, resent=self.prev_sent, reply=reply,
                 new=sent - self.prev_sent - reply,
                 context=[{"role": "tools", "text": f"{len(TOOLS)} 个工具说明书", "tokens": tok(TOOLS)}]
                         + [block(m) for m in messages],
                 output=block(output), usage=usage)  # usage = 真模型 API 返回的真实 token 数（假模型为 None）
        self.prev_sent, self.prev_reply = sent, tok(output)
        return sent


def run_agent(llm, question, tracer, budget=BUDGET):
    messages = [{"role": "system", "content": "你是助手，需要事实或计算时用工具。"},
                {"role": "user", "content": question}]
    tracer.log(type="start", question=question, error_detail=harness.ERROR_DETAIL, budget=budget)
    seen, total = {}, 0
    for step in range(1, budget["max_steps"] + 1):
        msg = llm(messages, TOOLS)
        total += tracer.llm(step, messages, msg, getattr(llm, "last_usage", None))
        messages.append(msg)
        if total > budget["max_tokens"]:
            return finish(tracer, None, f"token 预算用完（累计 {total}）", total)
        if not msg.get("tool_calls"):
            return finish(tracer, msg["content"], "正常结束", total)
        for c in msg["tool_calls"]:
            fp = c["function"]["name"] + "|" + c["function"]["arguments"]
            seen[fp] = seen.get(fp, 0) + 1
            if seen[fp] >= budget["max_repeats"]:
                return finish(tracer, None, f"死循环：{fp} 出现 {seen[fp]} 次", total)
            t = time.time()
            result = run_tool(c)
            tracer.log(type="tool", step=step, name=c["function"]["name"], args=c["function"]["arguments"],
                       result=result, ms=round((time.time() - t) * 1000, 2), error=result.startswith(("错误", "工具出错")))
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    return finish(tracer, None, "步数上限", total)


def finish(tracer, answer, reason, total):
    tracer.log(type="end", stop_reason=reason, total_tokens=total, answer=answer)
    tracer.f.close()
    print(f"  {os.path.basename(tracer.path):28s} 停止原因：{reason:24s} 累计 {total} token")
    return answer


RUNS = {
    "B_好报错": (script_B, "北京天气怎样？", True),
    "B_坏报错": (script_B, "北京天气怎样？", False),
    "D_除以0": (script_D, "12 除以 0 等于几？", True),
    "E_原样重试": (script_E, "北京天气？", False),
    "H_并行查两城": (script_H, "北京和上海哪个暖和？", True),
}

if __name__ == "__main__":
    for name, (script, q, detail) in RUNS.items():
        harness.ERROR_DETAIL = detail  # 不用再手动改 harness.py 了
        run_agent(script, q, Tracer(name))
    print(f"\ntrace 写在 {TRACE_DIR}/ 。用文本编辑器打开任意一个看看，再运行 python week13/trace_view.py 播放。")

# ================= 练习（结论 → 依据 → 所以） =================
# 1. 打开 traces/B_好报错.jsonl 和 B_坏报错.jsonl，只看日志不看代码：
#    坏报错那份从第几次 llm 调用开始"没有进展"？你是根据哪几个字段判断的？
#    如果你是线上值班的工程师，凭什么字段能在不读代码的情况下写一条告警规则？
# 2. 为什么用 JSONL（每个事件一行、边跑边写），而不是跑完后把整个过程存成一个大 JSON？
#    想想：程序跑到一半崩了 / 一天跑 10 万个任务 / 想用 grep 找所有出错的工具调用。
# 3. ⚠️ 现在 tool 事件把参数和结果原样写进日志。如果这是第 11 周的银行客服 Agent，
#    工具是 query_card(card_no)，日志里会出现什么？谁能看到日志？该怎么改？（联系第 11 周 PII 脱敏 + 审计）
# 4. 每个 llm 事件只存了每块的前 80 个字。好处是什么？代价是什么——哪类问题只靠这个 trace 查不出来？

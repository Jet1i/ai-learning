# 第 13 周 L2：预算与停止条件 —— Agent 什么时候该停？
# 运行：python week13/budget.py        （跑全部场景，假模型，不花钱）
#       python week13/budget.py F
#
# L1 里报错信息模糊时，模型原样重试，一直烧到 MAX_STEPS=6 才停。真实产品里这意味着：
#   用户干等、每一圈都把全部上下文重发一遍（第 7 周：调用越多越贵）、最后还没答案。
# 只有"步数上限"一个刹车是不够的。这课给 harness 装 3 个刹车，并且每次都说清楚"为什么停"（stop_reason）：
#   1. 步数上限 max_steps      —— 最粗的兜底
#   2. token 预算 max_tokens   —— 管钱：累计发给模型的 token 超了就停
#   3. 死循环检测 max_repeats  —— 同一个调用（同工具 + 同参数）出现太多次就停
#
# ⚠️ 死循环检测里故意留了一个坑，见练习 2。

import json
import sys

from harness import REGISTRY, TOOLS, call, last_obs, run_tool, say

BUDGET = {"max_steps": 10, "max_tokens": 3000, "max_repeats": 3}


def est_tokens(messages):
    # 粗估：中文约 1 字 ≈ 1 token，英文/符号约 4 字符 ≈ 1 token。这里统一按 字符数/2 估，够用来比大小。
    text = json.dumps(messages, ensure_ascii=False) + json.dumps(TOOLS, ensure_ascii=False)
    return len(text) // 2


def run_agent(llm, question, budget=BUDGET):
    messages = [{"role": "system", "content": "你是助手，需要事实或计算时用工具。"},
                {"role": "user", "content": question}]
    seen = {}          # 调用指纹 → 出现次数
    total_tokens = 0   # 累计发送的 token（每一圈都把整个 messages 重发一遍）

    for step in range(1, budget["max_steps"] + 1):
        sent = est_tokens(messages)
        total_tokens += sent
        if total_tokens > budget["max_tokens"]:
            return None, step - 1, f"token 预算用完（累计 {total_tokens} > {budget['max_tokens']}）"

        msg = llm(messages, TOOLS)
        messages.append(msg)
        if not msg.get("tool_calls"):
            return msg["content"], step, f"正常结束（累计约 {total_tokens} token）"

        for c in msg["tool_calls"]:
            fp = c["function"]["name"] + "|" + c["function"]["arguments"]   # 调用指纹
            seen[fp] = seen.get(fp, 0) + 1
            if seen[fp] >= budget["max_repeats"]:
                return None, step, f"死循环：{fp} 已出现 {seen[fp]} 次"
            result = run_tool(c)
            print(f"    [第 {step} 步，本次发送约 {sent} token] {c['function']['name']}({c['function']['arguments']}) → {result[:50]}")
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})

    return None, budget["max_steps"], "步数上限"


# ================= 假模型剧本 =================
def script_E(messages, tools=None):
    # 原样重试型：报错看不懂，一模一样地再调
    return call("get_wether", '{"city": "北京"}', len(messages))


def script_F(messages, tools=None):
    # 换个写法重试型：参数内容一样，只是空格、键顺序不同 —— 真模型很常见
    variants = ['{"city": "北京"}', '{"city":"北京"}', '{ "city": "北京" }', '{"city" : "北京"}']
    n = sum(1 for m in messages if m["role"] == "tool")
    return call("get_wether", variants[n % len(variants)], n)


def script_G(messages, tools=None):
    # 东查西查型：每次参数都不同（不算重复），但一直不收尾
    cities = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安", "南京", "重庆"]
    n = sum(1 for m in messages if m["role"] == "tool")
    return call("get_weather", json.dumps({"city": cities[n % 10]}, ensure_ascii=False), n)


def script_H(messages, tools=None):
    # 正常型：用来确认刹车不会误伤正常任务
    obs = last_obs(messages)
    if not obs:
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "北京"}'}},
            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "上海"}'}}]}
    return say("北京晴 12°C，上海小雨 16°C，上海高 4 度。")


SCENARIOS = {
    "E": ("原样重试", script_E, "北京天气？"),
    "F": ("换个写法重试", script_F, "北京天气？"),
    "G": ("东查西查不收尾", script_G, "哪个城市最适合周末去？"),
    "H": ("正常任务", script_H, "北京和上海哪个暖和？"),
}

if __name__ == "__main__":
    for key in sys.argv[1:] or list(SCENARIOS):
        title, script, q = SCENARIOS[key]
        print(f"=== 场景 {key}：{title}")
        answer, steps, reason = run_agent(script, q)
        print(f"    停止原因：{reason}   模型调用 {steps} 次   回答：{answer}\n")

# ================= 练习（结论 → 依据 → 所以） =================
# 1. 跑一遍，填表：E/F/G/H 分别被哪个刹车停下、第几步？如果只有 max_steps=10 这一个刹车，
#    E 和 G 会多花多少次调用？每一圈的"本次发送 token"是越来越多还是不变？为什么？（联系第 7 周）
# 2. F 和 E 本质上是同一件事（同工具、同参数），为什么 F 没被死循环检测抓住、最后靠别的刹车才停？
#    改一行代码让 F 也在第 3 次被抓住。（提示：指纹应该比较"意思"，而不是"字符串"）
# 3. 停下来之后怎么办？现在是直接返回 None。比较两种做法：
#    (a) 第 2 次重复时不停，而是往 messages 里塞一条提醒"你在重复同一个失败的调用，换个办法或直接回答用户"
#    (b) 直接停，告诉用户"没办成，原因是……"
#    各适合什么场景？为什么 max_tokens 这种"花钱上限"不能交给模型自己判断？
# 4.（售前）客户问"你们的 Agent 会不会陷入死循环把我的 token 烧光？"用结论 → 依据 → 所以回答，
#    不许说"不会"。

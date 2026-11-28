# 第 13 周 L1：Harness 骨架 —— 工具注册表 + 假模型 + "工具出错也当观察结果"
# 运行：python week13/harness.py        （跑全部 4 个场景，不需要 API key，不花钱）
#       python week13/harness.py B      （只跑场景 B）
#
# 第 4 周 agent.py 已经有"模型 + 工具 + 循环"。这周把它拆成可测试的骨架（harness = 套在模型外面的那层代码）：
#   1. 注册表：写一个普通函数 + @tool，JSON Schema 自动生成 → 函数和"给模型看的说明书"永远一致
#   2. 假模型：按剧本回复的 FakeLLM，和真模型接口一样 → 免费、每次结果相同，专门用来测 harness
#   3. 出错处理：工具名拼错 / 参数 JSON 坏了 / 工具内部报错，都不让程序崩，而是变成一条 tool 消息发回给模型
#
# ⚠️ 两个开关故意留着给你做实验：CATCH_ERRORS、ERROR_DETAIL（见文件底部练习）

import inspect
import json
import sys

CATCH_ERRORS = True   # 练习 1：改成 False 再跑
ERROR_DETAIL = True   # 练习 2：改成 False 再跑
MAX_STEPS = 6

# ================= 1. 工具注册表 =================
REGISTRY = {}  # 名字 → {"fn": 函数, "schema": 给模型看的 JSON Schema}


def tool(fn):
    """装饰器：读函数的参数名和 docstring，自动生成 schema 并登记。"""
    params = list(inspect.signature(fn).parameters)
    doc = (fn.__doc__ or "").strip().splitlines()
    desc = doc[0] if doc else fn.__name__
    # docstring 第 2 行起，格式 "参数名: 说明"
    arg_desc = dict(line.strip().split(":", 1) for line in doc[1:] if ":" in line)
    REGISTRY[fn.__name__] = {"fn": fn, "schema": {"type": "function", "function": {
        "name": fn.__name__, "description": desc,
        "parameters": {"type": "object",
                       "properties": {p: {"type": "string", "description": arg_desc.get(p, "").strip()} for p in params},
                       "required": params}}}}
    return fn


@tool
def get_weather(city):
    """查询某个城市今天的天气
    city: 城市名，如 北京"""
    fake = {"北京": "晴，12°C", "上海": "小雨，16°C"}
    return fake.get(city, "未知城市")


@tool
def calculator(expression):
    """计算四则运算表达式，涉及数字计算时必须用它
    expression: 如 (16-12)*2"""
    if not set(expression) <= set("0123456789+-*/(). "):
        return "错误：只支持四则运算"
    return str(eval(expression))  # 12/0 会在这里抛 ZeroDivisionError


TOOLS = [t["schema"] for t in REGISTRY.values()]  # 发给模型的工具列表，直接从注册表来


# ================= 2. 执行一次工具调用（出错处理都在这） =================
def run_tool(call):
    name, raw_args = call["function"]["name"], call["function"]["arguments"]
    if not CATCH_ERRORS:  # 天真版：什么都不检查
        return REGISTRY[name]["fn"](**json.loads(raw_args))

    if name not in REGISTRY:
        return f"错误：没有叫 {name} 的工具。可用工具：{', '.join(REGISTRY)}" if ERROR_DETAIL else "工具出错"
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as e:
        return f"错误：参数不是合法 JSON（{e.msg}，位置 {e.pos}）。你传的是：{raw_args}" if ERROR_DETAIL else "工具出错"
    try:
        return str(REGISTRY[name]["fn"](**args))
    except Exception as e:
        return f"错误：{name} 执行失败，{type(e).__name__}: {e}" if ERROR_DETAIL else "工具出错"


# ================= 3. 主循环：和第 4 周一样，只是模型换成了参数 llm =================
def run_agent(llm, question):
    messages = [{"role": "system", "content": "你是助手，需要事实或计算时用工具。"},
                {"role": "user", "content": question}]
    for step in range(1, MAX_STEPS + 1):
        msg = llm(messages, TOOLS)          # 真模型和假模型都是这个接口
        messages.append(msg)
        if not msg.get("tool_calls"):
            return msg["content"], step
        for call in msg["tool_calls"]:
            result = run_tool(call)
            print(f"    [第 {step} 步] {call['function']['name']}({call['function']['arguments']}) → {result}")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return "（超过最大步数，停止）", MAX_STEPS


# ================= 4. 假模型：按剧本说话，但会"看"上一条工具结果 =================
def call(name, args_json, i=1):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": args_json}}]}


def say(text):
    return {"role": "assistant", "content": text}


def last_obs(messages):
    return messages[-1]["content"] if messages[-1]["role"] == "tool" else ""


# 每个剧本 = 一个函数：输入目前的 messages，输出模型下一条消息。
# 它模拟的是一个"会看报错信息改正"的模型：报错里有线索就改对，没线索就只能原样再试。
def script_A(messages, tools=None):  # 正常
    obs = last_obs(messages)
    return call("get_weather", '{"city": "北京"}') if not obs else say(f"北京今天{obs}。")


def script_B(messages, tools=None):  # 工具名拼错
    obs = last_obs(messages)
    if not obs:
        return call("get_wether", '{"city": "北京"}')
    if obs.startswith("错误：没有叫"):
        return call("get_weather", '{"city": "北京"}', 2) if "get_weather" in obs else say("出错了")
    if obs == "工具出错":
        return call("get_wether", '{"city": "北京"}', 2)  # 不知道错在哪，只好原样再试
    return say(f"北京今天{obs}。")


def script_C(messages, tools=None):  # 参数 JSON 少了右括号
    obs = last_obs(messages)
    if not obs:
        return call("get_weather", '{"city": "北京"')
    if "不是合法 JSON" in obs:
        return call("get_weather", '{"city": "北京"}', 2)
    if obs == "工具出错":
        return call("get_weather", '{"city": "北京"', 2)
    return say(f"北京今天{obs}。")


def script_D(messages, tools=None):  # 工具内部报错（除以 0）
    obs = last_obs(messages)
    if not obs:
        return call("calculator", '{"expression": "12/0"}')
    if "ZeroDivisionError" in obs:
        return say("12 除以 0 没有意义（除数不能为 0），你是不是想算别的？")
    if obs == "工具出错":
        return call("calculator", '{"expression": "12/0"}', 2)
    return say(f"结果是 {obs}")


SCENARIOS = {
    "A": ("正常查天气", script_A, "北京天气怎样？"),
    "B": ("工具名拼错", script_B, "北京天气怎样？"),
    "C": ("参数 JSON 坏了", script_C, "北京天气怎样？"),
    "D": ("工具内部报错", script_D, "12 除以 0 等于几？"),
}

if __name__ == "__main__":
    print("给模型看的工具说明书（自动生成）：")
    print(json.dumps(TOOLS[0], ensure_ascii=False, indent=2), "\n")
    picks = sys.argv[1:] or list(SCENARIOS)
    for key in picks:
        title, script, q = SCENARIOS[key]
        print(f"=== 场景 {key}：{title}   CATCH_ERRORS={CATCH_ERRORS} ERROR_DETAIL={ERROR_DETAIL}")
        answer, steps = run_agent(script, q)
        print(f"    最终回答（{steps} 次模型调用）：{answer}\n")

# ================= 练习（答案用"结论 → 依据 → 所以"） =================
# 1. 把 CATCH_ERRORS 改成 False，逐个跑 A B C D。哪些崩了、崩在哪一行、报什么异常？
#    如果这是给客户用的产品，用户看到什么？为什么"把错误当观察结果发回模型"比"程序崩掉"好，
#    也比"代码里自己 try 三次"好？（提示：B 和 D 的正确处理方式完全不同，谁知道该怎么处理？）
# 2. 改回 True，再把 ERROR_DETAIL 改成 False。哪几个场景结果变了、用了几次模型调用？
#    为什么同一个模型，报错信息写得好不好会决定它能不能自己改对？好的报错信息应该包含哪几样东西？
# 3. 第 4 周 agent.py 里，函数在 FUNCTIONS 字典，说明书在 TOOLS 列表，分开手写。
#    如果有人加了个新函数，只加进 FUNCTIONS 忘了加 TOOLS（或反过来），模型分别会看到什么、会发生什么？
#    @tool 注册表是怎么把这类错误从根上消灭的？

# 第 13 周 L4：同一套 harness，换上真 DeepSeek
# 运行：python week13/real.py weather          （北京和上海哪个暖和？跑 3 遍，看每次是否一样）
#       python week13/real.py stock            （查茅台股价：报错模糊 vs 报错清楚，各跑 1 遍）
#       python week13/trace_view.py            （再生成播放器，真 trace 和 L3 的假 trace 放在一起）
# 需要环境变量 DEEPSEEK_API_KEY。每次运行大约花几分钱。
#
# 这课想让你看到 3 件事：
#   1. harness 一行没改，只是把 llm 参数从"剧本函数"换成"真模型函数"，L1-L3 的出错处理、预算、trace 全部照常工作。
#      这就是 L1 说"真模型和假模型同一个接口"的用处。
#   2. 真模型每次结果不一样（调用顺序、次数、措辞）。所以测 harness 本身要用假模型，测"模型行为好不好"才用真模型。
#   3. 真实 token：API 会返回 usage（真实输入/输出 token、缓存命中多少）。拿它对比我们 L2 的"字符数/2"估算。
#
# ⚠️ 本课代码我没法在我这边连 DeepSeek 实测（我的环境访问不了 api.deepseek.com），只用模拟数据测过流程。
#    跑出报错把输出发我，我们一起修。

import datetime
import os
import re
import sys

from openai import OpenAI

import harness
from harness import REGISTRY, tool
from trace import Tracer, run_agent

client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY", "missing"), base_url="https://api.deepseek.com")
MODEL = os.environ.get("MODEL", "deepseek-chat")


# ---------- 新工具：股票查询。故意用一个模型猜不到的内部代码格式 ----------
@tool
def get_stock(code):
    """查询股票当前价格
    code: 股票代码"""
    if not re.fullmatch(r"CN-\d{6}", code):
        raise ValueError(f"code 格式错误：收到 {code!r}，必须是 CN- 加 6 位数字，例如 贵州茅台 = CN-600519")
    return {"CN-600519": "1520.00 元（模拟数据）"}.get(code, "未找到该股票")


# ⚠️ 坑：harness.TOOLS 是在 harness.py 被 import 那一刻生成的"快照"，之后再 @tool 注册的工具不会自动进去。
#    不加下面这行，模型根本看不到 get_stock —— 正是 L1 练习 3 说的"函数有了、说明书没发"。
harness.TOOLS.append(REGISTRY["get_stock"]["schema"])


# ---------- 真模型：和假模型同一个接口 llm(messages, tools) -> dict ----------
def deepseek(messages, tools):
    resp = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    m = resp.choices[0].message
    deepseek.last_usage = resp.usage.model_dump() if resp.usage else None  # 真实 token 账单，trace 会记下来
    out = {"role": "assistant", "content": m.content}
    if m.tool_calls:
        out["tool_calls"] = [{"id": c.id, "type": "function",
                              "function": {"name": c.function.name, "arguments": c.function.arguments}}
                             for c in m.tool_calls]
    return out


def run(name, question, detail=True):
    harness.ERROR_DETAIL = detail
    stamp = datetime.datetime.now().strftime("%H%M%S")
    print(f"\n=== 真模型 {name}（ERROR_DETAIL={detail}）：{question}")
    answer = run_agent(deepseek, question, Tracer(f"real_{name}_{stamp}"))
    print(f"  回答：{answer}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "weather"
    if which == "weather":
        for i in range(1, 4):
            run(f"weather{i}", "北京和上海今天哪个暖和？暖和几度？")
    elif which == "stock":
        run("stock_vague", "帮我查一下贵州茅台现在的股价", detail=False)
        run("stock_good", "帮我查一下贵州茅台现在的股价", detail=True)
    print("\n现在运行 python week13/trace_view.py，在播放器里选 real_ 开头的 trace。")

# ================= 练习（结论 → 依据 → 所以） =================
# 1. weather 跑了 3 遍：每遍调用了几次模型、工具调用顺序一样吗（并行查两城？先查一个再查一个？用没用 calculator）？
#    既然每次不一样，为什么 L1-L3 测出错处理/预算/trace 时坚持用假模型？什么时候必须用真模型？
# 2. stock：报错模糊那遍，模型试了哪些代码、最后被哪个刹车停下（或者自己放弃了）？报错清楚那遍第几次就对了？
#    再进一步：只改 get_stock 的 docstring（不改报错），能不能让模型第一次就传对？改完跑一遍验证。
# 3. 在播放器里看真实 trace 的"真实账单"一行：我们的估算（字符数/2）误差多大，偏高还是偏低？
#    缓存命中的 token 数，和柱子的哪一段对得上？（联系 L3 你问的"浅色为什么不等于上次深色"）

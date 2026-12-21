# 云平台实操 第 2 关：同一段代码，换个 base_url 就能调通义千问
# 运行：python cloud1/qwen1.py              （默认两家都跑，做对比）
#       python cloud1/qwen1.py qwen          （只跑千问）
#
# 核心事实：百炼提供"OpenAI 兼容接口"。你第 4 周写的 openai SDK 代码，
# 只要换三样东西就能用：api_key、base_url、model。
# 这就是售前常说的"迁移成本低"——但要验证，不能只听宣传。

import json
import os
import sys
import time

from openai import OpenAI

# ---------- 1. 两家"供应商"的配置：只有这三样不同 ----------
PROVIDERS = {
    "deepseek": dict(
        key_env="DEEPSEEK_API_KEY",
        base_url="https://api.deepseek.com",
        model="deepseek-chat",
    ),
    "qwen": dict(
        key_env="DASHSCOPE_API_KEY",
        # 官方现在推荐"业务空间专属域名"（控制台能看到 WorkspaceId），
        # 设了 DASHSCOPE_BASE_URL 就用它；没设就用老的通用域名（官方说仍可用）。
        base_url=os.environ.get("DASHSCOPE_BASE_URL",
                                "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        model="qwen-plus",
    ),
}


# ---------- 2. 和第 4 周一模一样的工具 ----------
def get_weather(city):
    fake = {"北京": "晴，12°C", "上海": "小雨，16°C", "深圳": "多云，24°C"}
    return fake.get(city, "未知城市")


FUNCTIONS = {"get_weather": get_weather}
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询某个城市今天的天气",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名，如 北京"}},
            "required": ["city"],
        },
    },
}]

QUESTIONS = [
    "你是谁？一句话回答。",                 # 测试 1：普通对话
    "北京和上海今天哪个更暖和？",            # 测试 2：需要调两次工具（第 4 周的老题）
]


def run(name, question):
    cfg = PROVIDERS[name]
    key = os.environ.get(cfg["key_env"])
    if not key:
        print(f"[{name}] 没找到环境变量 {cfg['key_env']}，跳过")
        return
    client = OpenAI(api_key=key, base_url=cfg["base_url"])
    messages = [{"role": "user", "content": question}]
    t0 = time.time()
    total_in = total_out = 0
    for step in range(5):  # 最多 5 轮，防止死循环（第 4 周的停止条件）
        resp = client.chat.completions.create(model=cfg["model"], messages=messages,
                                              tools=TOOLS, temperature=0)
        total_in += resp.usage.prompt_tokens
        total_out += resp.usage.completion_tokens
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            break
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            result = FUNCTIONS[call.function.name](**args)
            print(f"  [{name}] 第 {step+1} 轮调用 {call.function.name}({args}) → {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    secs = time.time() - t0
    print(f"  [{name}] 回答: {msg.content}")
    print(f"  [{name}] 用时 {secs:.1f} 秒，输入 {total_in} tokens，输出 {total_out} tokens，"
          f"共 {step+1} 次请求")


if __name__ == "__main__":
    names = sys.argv[1:] or ["deepseek", "qwen"]
    for q in QUESTIONS:
        print("=" * 60)
        print("问题:", q)
        for n in names:
            run(n, q)

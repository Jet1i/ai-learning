# 云平台实操 第 3 关：用百炼"知识问答"应用重做项目 1
# 运行：python cloud1/kb_app.py            跑全部 14 道评测题（和 week5/project1/eval.py 同一批）
#       python cloud1/kb_app.py "你的问题"  只问一句
#       DEBUG=1 python cloud1/kb_app.py "你的问题"   打印平台返回的原始数据（排查用）
#
# 对比第 5 周：
#   手写版：你自己切块、算 bge 向量、BM25、RRF 融合、写 MCP server、写 agent 循环
#   平台版：上传文件 → 点几下 → 拿到一个应用 ID（aid-...），下面这个 HTTP 请求就是全部代码
#
# 需要三个环境变量：
#   DASHSCOPE_API_KEY      第 1 关已设
#   BAILIAN_APP_ID         应用 ID（aid-...）
#   BAILIAN_WORKSPACE_ID   业务空间 ID（控制台右上角「默认业务空间」里能看到）
#
# 知识问答 API 的特点（来自官方文档）：
#   - 只支持流式（stream=true）：回答一小段一小段地推过来，每段一行 "data: {...}"
#   - 服务器不记会话：多轮对话要自己把历史 messages 每次都发过去
#   - 检索到的文档片段会在 tool_return 那一帧里返回 → 我们能看到"它查到了什么"

import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request  # Python 自带的发 HTTP 请求的库，不用另外安装

KEY = os.environ["DASHSCOPE_API_KEY"]
APP_ID = os.environ["BAILIAN_APP_ID"]
WS = os.environ["BAILIAN_WORKSPACE_ID"]
URL = f"https://{WS}.cn-beijing.maas.aliyuncs.com/api/v2/apps/knowledge/chat"
DEBUG = os.environ.get("DEBUG") == "1"

try:  # Mac 上官网装的 Python 有时缺根证书，有 certifi 就用它
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = None

# 和 week5/project1/eval.py 一模一样的题。expect=None 表示知识库里没有，应该回答"没有"
TESTS = [
    {"q": "为什么多轮对话的 token 会越来越多", "expect": "week1"},
    {"q": "zero_grad 为什么要放在每一步训练里", "expect": "week2"},
    {"q": "学习率和模型参数有什么区别", "expect": "week2"},
    {"q": "注意力分数为什么要除以根号 d", "expect": "week3"},
    {"q": "残差连接有什么用", "expect": "week3"},
    {"q": "GPT-2 的参数量怎么估算", "expect": "week3"},
    {"q": "tool 消息要用哪个字段和调用对上", "expect": "week4"},
    {"q": "去掉 stop 以后模型会怎样", "expect": "week4"},
    {"q": "agent 循环有哪两个停止条件", "expect": "week4"},
    {"q": "向量数据库是不是把数据变成结构化了", "expect": "week5"},
    {"q": "CLS token 是什么", "expect": "week5"},
    {"q": "stdio 和 HTTP 两种 MCP 传输有什么区别", "expect": "week5"},
    {"q": "怎么用 Docker 部署 vLLM", "expect": None},
    {"q": "LoRA 微调的原理是什么", "expect": None},
]


def ask(prompt):
    """调用一次知识问答应用。返回 (回答, 查到的文档名列表, 输入tokens, 输出tokens, 秒数)"""
    t0 = time.time()
    body = json.dumps({
        "input": {"messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}]},
        "parameters": {"agent_options": {"agent_id": APP_ID}},
        "stream": True,
    }).encode()
    req = urllib.request.Request(URL, data=body, method="POST", headers={
        "Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
        "Accept": "text/event-stream"})
    text, docs, tin, tout = "", [], 0, 0
    try:
        with urllib.request.urlopen(req, timeout=180, context=SSL_CTX) as r:
            for raw in r:  # 流式：一行一行地读
                line = raw.decode("utf-8", "replace").strip()
                if DEBUG and line:
                    print("  原始:", line[:400])
                if not line.startswith("data:"):
                    continue
                frame = json.loads(line[5:])
                if frame.get("code") not in (None, 200, "200"):  # 平台在流里报错
                    return f"❌ {frame.get('code')}: {frame.get('message')}", docs, tin, tout, time.time() - t0
                for ch in (frame.get("output") or {}).get("choices", []):
                    msg = ch.get("message") or {}
                    # ① 检索结果：tool_return 帧里带着查到的文档片段
                    found = ((msg.get("additional_kwargs") or {}).get("extra_json") or {}).get("docs") or []
                    for d in found:
                        name = d.get("doc_name") or d.get("title") or d.get("file_name") or str(d)[:40]
                        if name not in docs:
                            docs.append(name)
                    # ② 回答正文：只收"生成"阶段的文字
                    c = msg.get("content")
                    step = str((msg.get("extra") or {}).get("step", ""))
                    if isinstance(c, str) and c and "generat" in step:
                        text = c if c.startswith(text) else text + c  # 兼容"整段重发"和"只发增量"两种推法
                u = frame.get("usage") or {}
                tin += u.get("input_tokens", 0)
                tout += u.get("output_tokens", 0)
    except urllib.error.HTTPError as e:  # 出错时把平台返回的错误原样打出来，方便排查
        return f"❌ HTTP {e.code}: {e.read().decode()}", docs, tin, tout, time.time() - t0
    return text or "（没解析到回答，用 DEBUG=1 看原始数据）", docs, tin, tout, time.time() - t0


if __name__ == "__main__":
    if len(sys.argv) > 1:
        text, docs, tin, tout, secs = ask(sys.argv[1])
        print(text)
        print(f"\n查到的文档: {docs}")
        print(f"用时 {secs:.1f} 秒，输入 {tin} tokens，输出 {tout} tokens")
        sys.exit()

    total_in = total_out = total_secs = 0
    for i, t in enumerate(TESTS, 1):
        text, docs, tin, tout, secs = ask(t["q"])
        total_in += tin; total_out += tout; total_secs += secs
        tag = f"应在 {t['expect']}" if t["expect"] else "知识库里没有，应拒答"
        print("=" * 60)
        print(f"[{i}] {t['q']}   （{tag}）")
        print(text[:300] + ("…" if len(text) > 300 else ""))
        print(f"    查到: {docs[:4]}")
        print(f"    {secs:.1f} 秒，输入 {tin}，输出 {tout} tokens")
    n = len(TESTS)
    print("=" * 60)
    print(f"合计 {n} 题：平均 {total_secs/n:.1f} 秒/题，平均输入 {total_in//n} tokens/题，"
          f"平均输出 {total_out//n} tokens/题")
    print("👉 请你自己判断每题：答对了吗？查到的文档对不对？该拒答的拒了吗？")

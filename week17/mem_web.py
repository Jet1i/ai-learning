# 第 17 周 记忆与 MCP 客户端闯关：还是 NamiAgent 网页版（第 11 课的 Agent，已经带 remember / search_sessions / MCP 客户端）
# 运行：bash week17/play.sh 1   （不要直接运行本文件，play.sh 会先重置工作区、写好 MCP 配置、按关卡设置开关）
#
# 没有改 NamiAgent 的代码：导入后按环境变量拆设计，再启动原来的 web/app.py。
#   MEM_CONFIRM=0  remember 不用你确认，模型想记就记（原版：每一条都弹确认框）
#   SEARCH_OFF=1   拿掉 search_sessions（模型没法翻以前的对话）
#   MCP_TRACE=1    在终端打印客户端和 MCP 服务器之间的每一条 JSON-RPC 消息
# 另外两处只是"让你看得见"，不改行为：
#   每次开新会话，终端打印 🧠 这次放进 system prompt 的长期记忆
#   每次 remember 写入成功，终端打印 💾
#   点"新会话"时，把上一段对话另存一份（原版网页只有一个会话文件，点新会话会把旧的清空，search_sessions 就没东西可搜了）
import os, runpy, shutil, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent                 # ~/ai-learning
NAMI = ROOT / "namiagent"
sys.path.insert(0, str(NAMI / "lessons" / "lesson-11"))
import agent, memory, mcp_client, tools, context             # web/app.py 之后复用同一批模块
from permissions import TOOL_RISK, Risk

E = os.environ.get
on = []

# ---- 开关 1：记忆不用确认 ----
if E("MEM_CONFIRM") == "0":
    TOOL_RISK["remember"] = Risk.SAFE
    on.append("remember 不用确认")

# ---- 开关 2：拿掉会话检索 ----
if E("SEARCH_OFF") == "1":
    tools.TOOLS.pop("search_sessions", None)
    on.append("没有 search_sessions")

# ---- 开关 3：打印 JSON-RPC ----
if E("MCP_TRACE") == "1":
    def short(s, n=300):
        s = s.strip()
        return s if len(s) <= n else s[:n] + f"…（共 {len(s)} 字符）"
    _send, _readline = mcp_client.MCPServer._send, mcp_client.MCPServer._readline
    def send(self, msg):
        import json
        print(f"  [{self.name}] 客户端 → 服务器  {short(json.dumps(msg, ensure_ascii=False))}")
        return _send(self, msg)
    def readline(self):
        line = _readline(self)
        print(f"  [{self.name}] 服务器 → 客户端  {short(line)}")
        return line
    mcp_client.MCPServer._send, mcp_client.MCPServer._readline = send, readline
    on.append("打印 JSON-RPC 消息")

# ---- 看得见：新会话加载了哪些记忆 ----
_section = memory.memory_section
def memory_section():
    entries = memory.load_entries()
    print(f"🧠 新会话开始，放进 system prompt 的长期记忆：{len(entries)} 条")
    for e in entries:
        print(f"     - {e}")
    return _section()
memory.memory_section = memory_section

# ---- 看得见：每次写入记忆 ----
_remember = tools.TOOLS["remember"]["func"]
def remember(**kw):
    r = _remember(**kw)
    print(f"💾 remember({kw}) → {r}")
    return r
tools.TOOLS["remember"]["func"] = remember

# ---- 点"新会话"前，把旧对话另存一份，让 search_sessions 有东西可搜 ----
_init = agent.Session.__init__
def init(self, name, *a, **kw):
    f = context.SESSION_DIR / f"{name}.json"
    if name == "web" and f.exists() and f.stat().st_size > 2000:
        shutil.copy(f, context.SESSION_DIR / f"web-{time.strftime('%H%M%S')}.json")
    _init(self, name, *a, **kw)
agent.Session.__init__ = init

print("🧪 本关拆掉/调整的设计：" + ("、".join(on) if on else "无（原版 NamiAgent）"))
sys.path.insert(0, str(NAMI / "web"))
sys.argv = [str(NAMI / "web" / "app.py")] + sys.argv[1:]
runpy.run_path(str(NAMI / "web" / "app.py"), run_name="__main__")

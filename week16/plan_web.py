# 第 16 周 规划与子 Agent 闯关：还是 NamiAgent 网页版（第 11 课的 Agent，已经带 update_plan / 计划模式 / delegate）
# 运行：bash week16/play.sh 1   （不要直接运行本文件，play.sh 会先重置工作区、按关卡设置下面这些开关）
#
# 没有改 NamiAgent 的代码：先导入 agent 模块，按环境变量"拆掉"某个设计，再启动原来的 web/app.py。
# 每个开关 = 一个设计决定。关掉它，你就能亲眼看到这个设计在防什么。
#   PLAN_ENFORCE=0  计划模式只靠提示词（原版：权限层用代码拒绝一切写操作）
#   SUB_INHERIT=0   子 Agent 不继承计划模式（原版 subagent.py 里有一行 sub.perms.mode = parent.perms.mode）
#   TODO_OFF=1      拿掉 update_plan 工具（模型没地方写待办清单）
#   SUB_OFF=1       拿掉 delegate / delegate_parallel（不能派子 Agent，所有东西都读进主 Agent 自己的上下文）
#   STEPS=6         主 Agent 每轮最多几步（原版 20），用来让长任务中途停下、你说"继续"
#   CTX_SOFT / CTX_HARD  上下文清理 / 压缩阈值，单位 token（原版 16000 / 24000），第 15 周讲过的第 2、3 层
import os, runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent                 # ~/ai-learning
NAMI = ROOT / "namiagent"
sys.path.insert(0, str(NAMI / "lessons" / "lesson-11"))
import agent, subagent, tools                                 # 第 11 课的 Agent（web/app.py 之后复用同一个模块）
from permissions import PermissionManager

E = os.environ.get
on = []

# ---- 开关 1：计划模式只靠提示词 ----
if E("PLAN_ENFORCE") == "0":
    _check = PermissionManager.check
    def check(self, name, args):
        if self.mode == "plan" and name != "submit_plan":
            self.mode = "normal"                 # 检查时假装不在计划模式 = 代码不管，只剩提示词那句"不要修改"
            try:
                d = _check(self, name, args)
            finally:
                self.mode = "plan"
            if name in ("write_file", "run_shell"):
                print(f"⚠️  计划模式中，模型想调用 {name}（代码没拦，交给你确认）")
            return d
        return _check(self, name, args)
    PermissionManager.check = check
    on.append("计划模式只靠提示词")

# ---- 开关 2：子 Agent 不继承计划模式 ----
if E("SUB_INHERIT") == "0":
    _spawn = subagent._spawn
    def spawn(task, kind, parent, *a, **kw):
        saved = parent.perms.mode
        parent.perms.mode = "normal"             # 派生那一刻让子 Agent "看到" normal，相当于删掉继承那一行
        try:
            return _spawn(task, kind, parent, *a, **kw)
        finally:
            parent.perms.mode = saved
    subagent._spawn = spawn
    on.append("子 Agent 不继承计划模式")

# ---- 开关 3、4：拿掉工具 ----
if E("TODO_OFF") == "1":
    tools.TOOLS.pop("update_plan", None)
    on.append("没有 update_plan 待办工具")
if E("SUB_OFF") == "1":
    tools.TOOLS.pop("delegate", None); tools.TOOLS.pop("delegate_parallel", None)
    on.append("不能派子 Agent")

# ---- 开关 5：每轮步数上限 ----
STEPS = int(E("STEPS", agent.MAX_STEPS))
_run = agent.run
def run(session, user_input, client, model=agent.MODEL, log=print, max_steps=None):
    return _run(session, user_input, client, model, log, max_steps or STEPS)
agent.run = run
if STEPS != 20:
    on.append(f"每轮最多 {STEPS} 步")

# ---- 开关 6：上下文阈值（第 15 周），压缩时把摘要打印出来 ----
agent.SOFT_LIMIT = int(E("CTX_SOFT", agent.SOFT_LIMIT))
agent.HARD_LIMIT = int(E("CTX_HARD", agent.HARD_LIMIT))
_compact = agent.compact
def compact(client, model, messages):
    new = _compact(client, model, messages)
    if new is not messages:
        print(f"🗜️  压缩：上次请求超过 {agent.HARD_LIMIT} token，{len(messages)} 条消息 → {len(new)} 条，旧对话变成下面这段摘要：")
        print("   " + new[1]["content"].replace("\n", "\n   "))
    return new
agent.compact = compact
if agent.HARD_LIMIT != 24000:
    on.append(f"清理阈值 {agent.SOFT_LIMIT} / 压缩阈值 {agent.HARD_LIMIT} token")

# 子 Agent 每次结束时，在终端打印它交回去的东西有多长
_spawn2 = subagent._spawn
def spawn_log(task, kind, parent, *a, **kw):
    r = _spawn2(task, kind, parent, *a, **kw)
    print(f"📦 子 Agent 交回 {len(r)} 字符（它读过的原文都没进主 Agent 的上下文）")
    return r
subagent._spawn = spawn_log

print("🧪 本关拆掉/调整的设计：" + ("、".join(on) if on else "无（原版 NamiAgent）"))
sys.path.insert(0, str(NAMI / "web"))
sys.argv = [str(NAMI / "web" / "app.py")] + sys.argv[1:]
runpy.run_path(str(NAMI / "web" / "app.py"), run_name="__main__")

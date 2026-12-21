# 第 18 周 定时任务与预授权闯关：还是 NamiAgent 网页版（第 11 课的 Agent，自带第 7 课的 scheduler.py）
# 运行：bash week18/play.sh 1   （不要直接运行本文件，play.sh 会先重置工作区、按关卡设置开关）
#
# 原版的定时任务只在 Telegram 机器人（bot.py）里跑，网页版没有。这个脚本给网页版补上"调度器"：
#   后台线程每 5 秒看一眼 tasks.json，到点的任务就在一个"无人值守"的新会话里跑
#   跑的过程照样显示在网页上（相当于后台日志）；
#   跑完要"发给你的消息"打印在终端 📨，并追加到 ~/agent-workspace-state/通知.log（相当于你手机收到的推送）
#   心跳任务回复正好是 HEARTBEAT_OK 时，终端只打印 💤，不发消息
# 没有改 NamiAgent 的代码：导入后按环境变量调整，再启动原来的 web/app.py。
#   FAST=1         最短间隔从 5 分钟改成 1 分钟（不然要等太久）
#   PREAUTH_ANY=1  任何工具都能预授权（原版只允许 fetch_url、write_file）
import os, runpy, sys, threading, time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent                 # ~/ai-learning
NAMI = ROOT / "namiagent"
sys.path.insert(0, str(NAMI / "lessons" / "lesson-11"))
import agent, scheduler, tools                                # web/app.py 之后复用同一批模块
from context import STATE_DIR

E = os.environ.get
on = []

# ---- 开关 1：间隔可以短到 1 分钟 ----
if E("FAST") == "1":
    scheduler.MIN_INTERVAL = timedelta(minutes=1)
    on.append("最短间隔 1 分钟")

# ---- 开关 2：什么工具都能预授权 ----
if E("PREAUTH_ANY") == "1":
    scheduler.PREAUTHORIZABLE = set(tools.TOOLS)
    f = tools.TOOLS["schedule_task"]["schema"]["function"]
    f["description"] = f["description"].replace("只能从 fetch_url、write_file 中选", "可以是任何工具")
    on.append("任何工具都能预授权（包括 run_shell、schedule_task）")

# 网页只有一个"聊天"，固定叫 web。原版要求必须在消息渠道里才能建任务
scheduler.CURRENT["chat_id"] = "web"
NOTIFY = STATE_DIR / "通知.log"


def notify(text):
    line = f"[{datetime.now():%H:%M:%S}] {text}"
    print(f"📨 发给你的消息：{line}")
    with open(NOTIFY, "a", encoding="utf-8") as fp:
        fp.write(line + "\n")


def make_logged_ask(task):
    inner = scheduler.make_task_ask(task)
    def ask(name, args):
        ans, note = inner(name, args)
        print(f"   {'✅ 预授权放行' if ans == 'y' else '⛔ 无人值守，拒绝'}：{name} {str(args)[:80]}")
        return ans, note
    return ask


def scheduler_loop(g):
    """g 是 web/app.py 的全局变量：用它的 emit（推到网页）、_busy（网页上有人在聊天时先等等）"""
    client = g["TracingClient"](agent.make_client())
    while True:
        time.sleep(5)
        sched = scheduler.get_scheduler()
        for task in sched.due():
            if not g["_busy"].acquire(blocking=False):      # 你正在网页上聊天，下一轮再跑
                break
            try:
                sched.mark_started(task)                    # 先记下一次，再执行（原版设计）
                print(f"\n⏰ {datetime.now():%H:%M:%S} 定时任务 {task['id']} 开始（无人值守，预授权：{task['allow'] or '无'}）")
                g["emit"]("user", text=f"⏰ 定时任务 {task['id']} 触发（无人值守，你不在场）\n{task['prompt']}")
                s = agent.Session(f"task-{task['id']}", ask=make_logged_ask(task), persist=False)
                try:
                    reply = agent.run(s, scheduler.task_input(task), client, log=lambda x: print("  ", x))
                except Exception as e:
                    reply = f"[定时任务出错] {type(e).__name__}: {e}"
                g["emit"]("done", reply=f"〔定时任务 {task['id']} 的最终回复〕\n{reply}",
                          messages=g["jsonable"](s.messages), prompt_tokens=s.prompt_tokens,
                          plan=[], mode="normal")
                if task["kind"] == "heartbeat" and reply.strip() == scheduler.HEARTBEAT_OK:
                    print(f"💤 心跳 {task['id']}：模型回复正好是 HEARTBEAT_OK，不打扰你")
                else:
                    notify(f"⏰ 任务 {task['id']}：{reply}")
            finally:
                g["_busy"].release()


print("🧪 本关调整的设计：" + ("、".join(on) if on else "无（原版 NamiAgent）"))
print(f"📨 定时任务发给你的消息会打印在这里，并追加到 {NOTIFY}")
sys.path.insert(0, str(NAMI / "web"))
sys.argv = [str(NAMI / "web" / "app.py")] + sys.argv[1:]
g = runpy.run_path(str(NAMI / "web" / "app.py"), run_name="nami_web")   # 只加载，不启动
# run_path 返回的是全局变量的副本；emit/_busy 是同一批对象，能直接用
threading.Thread(target=scheduler_loop, args=(g,), daemon=True).start()
g["main"]()

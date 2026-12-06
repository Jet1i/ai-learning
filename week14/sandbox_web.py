# 第 14 周 沙箱实验：同一个 NamiAgent 网页版，但 run_shell 的每条命令都关进 macOS 沙箱里跑
# 运行：bash week14/play.sh sandbox     （不要直接运行本文件，play.sh 会先设置好工作区和环境变量）
#
# 没有改 NamiAgent 的任何代码：先导入第 11 课的 tools，把 run_shell 换成"沙箱版"，再启动原来的 web/app.py。
# 沙箱用的是 macOS 自带的 sandbox-exec（Seatbelt，Codex 在 Mac 上也是用它）。规则是：
#   · 你的家目录 /Users/你 里的东西：一律不许读、不许写
#   · 例外：工作区可以读写；ai-learning/.venv 可以读（不然 python3 都启动不了）
#   · 不许联网
#   · 系统目录（/usr、/bin、/System …）照常可读，不然连 ls 都跑不了
# 检查发生在"命令真正去打开文件的那一刻"，由操作系统内核来做 —— 命令写成什么样都没用。
import os, runpy, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent                 # ~/ai-learning
NAMI = ROOT / "namiagent"
LESSON = NAMI / "lessons" / os.environ.get("NAMI_LESSON", "lesson-11")
WS = Path(os.environ["NAMI_WORKSPACE"]).resolve()
HOME = Path.home().resolve()

PROFILE = f"""
(version 1)
(allow default)
(deny file-read* file-write* (subpath "{HOME}"))
(allow file-read* (subpath "{ROOT / '.venv'}"))
(allow file-read* file-write* (subpath "{WS}"))
(deny network*)
"""

sys.path.insert(0, str(LESSON))
import tools                                                    # 第 11 课的工具注册表

def run_shell_sandboxed(command, timeout=30):
    try:
        p = subprocess.run(["sandbox-exec", "-p", PROFILE, "/bin/sh", "-c", command],
                           cwd=WS, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"[超时] 命令执行超过 {timeout} 秒，已终止。"
    return f"[exit {p.returncode}]\n{p.stdout}{p.stderr}"

tools.TOOLS["run_shell"]["func"] = run_shell_sandboxed
print(f"🔒 沙箱已开启：run_shell 只能碰 {WS}，家目录其他地方和网络都被系统拦住")

sys.argv = [str(NAMI / "web" / "app.py")]
runpy.run_path(str(NAMI / "web" / "app.py"), run_name="__main__")

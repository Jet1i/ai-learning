# 第 13 周 L3：把 traces/*.jsonl 做成一个可以一步步播放的网页（上下文播放器的"真数据版"）
# 运行：python week13/trace_view.py   → 生成 week13/trace_view.html，双击用浏览器打开
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
runs = {}
for p in sorted(glob.glob(os.path.join(HERE, "traces", "*.jsonl"))):
    runs[os.path.basename(p)[:-6]] = [json.loads(line) for line in open(p, encoding="utf-8")]

HTML = r"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>Trace 播放器</title>
<style>
body{font-family:-apple-system,"PingFang SC",sans-serif;margin:24px;background:#fafaf7;color:#222;max-width:980px}
h1{font-size:20px;margin:0 0 4px} .sub{color:#666;font-size:13px;margin-bottom:16px}
select,button{font-size:14px;padding:6px 12px;margin-right:6px;border:1px solid #bbb;border-radius:6px;background:#fff;cursor:pointer}
.row{display:flex;gap:20px;margin-top:16px} .col{flex:1;min-width:0}
.blk{border-radius:6px;padding:6px 10px;margin:4px 0;font-size:13px;display:flex;justify-content:space-between;gap:10px}
.blk span.t{color:#555;white-space:nowrap;font-variant-numeric:tabular-nums}
.tools{background:#eee} .system{background:#e3e8f4} .user{background:#dcefdc} .assistant{background:#f6e7c8}
.tool_call{background:#f3d9b8} .tool{background:#e6dcf3} .err{outline:2px solid #c0392b}
.new{border-left:5px solid #222}
.narr{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;font-size:14px;line-height:1.6;min-height:90px}
.bars{display:flex;align-items:flex-end;gap:6px;height:140px;border-bottom:1px solid #999;margin-top:8px}
.bar{width:34px;display:flex;flex-direction:column-reverse;cursor:pointer} .bar div{width:100%}
.old{background:#c9d4e8} .rep{background:#e8b04b} .fresh{background:#2f4f8a} .cur{outline:2px solid #e67e22}
.lbl{font-size:11px;text-align:center;color:#666}
.legend{font-size:12px;color:#555;margin-top:6px}
</style></head><body>
<h1>Trace 播放器：你的 Agent 每一圈看见了什么</h1>
<div class="sub">数据来自 week13/traces/*.jsonl（你自己跑出来的，不是脚本）。每一格 = 一次模型调用前那一刻的完整上下文。</div>
<select id="run"></select><button id="prev">◀ 上一格</button><button id="next">下一格 ▶</button><span id="pos"></span>
<div class="row">
 <div class="col"><b>这一刻发给模型的上下文</b><div id="ctx"></div></div>
 <div class="col"><b>旁白</b><div class="narr" id="narr"></div>
  <b style="display:block;margin-top:16px">每次调用发送的 token</b>
  <div class="bars" id="bars"></div><div class="legend">浅蓝 = 上次的输入（能命中缓存）　黄 = 模型上次的回复　深蓝 = 这次新加的　（点柱子跳转）</div>
  <div id="end" class="narr" style="margin-top:12px;min-height:0"></div></div>
</div>
<script>
const RUNS = __DATA__;
const sel = document.getElementById('run'); let frames = [], i = 0, run = null;
for (const k in RUNS) sel.add(new Option(k, k));
function load(k){ run = RUNS[k]; frames = run.filter(e => e.type === 'llm'); i = 0; draw(); }
function toolsAfter(step){ return run.filter(e => e.type === 'tool' && e.step === step); }
function draw(){
  const f = frames[i]; if (!f) return;
  document.getElementById('pos').textContent = ` 第 ${i+1} / ${frames.length} 次调用`;
  const prevLen = i ? frames[i-1].context.length : 0;
  const errs = new Set(run.filter(e=>e.type==='tool'&&e.error).map(e=>e.result.slice(0,80)));
  document.getElementById('ctx').innerHTML = f.context.map((b, j) =>
    `<div class="blk ${b.role} ${j >= prevLen && i ? 'new' : ''} ${b.role==='tool' && errs.has(b.text) ? 'err' : ''}">
       <span><b>${b.role}</b>　${esc(b.text)}</span><span class="t">${b.tokens} tok</span></div>`).join('');
  const tl = toolsAfter(f.step);
  let n = `<b>第 ${i+1} 次调用</b>：共发送约 <b>${f.sent}</b> token，其中上次的输入 ${f.resent}，模型上次的回复 ${f.reply||0}，新加 ${f.new}。<br>`;
  if (f.usage) n += `<span style="color:#2f4f8a">真实账单：输入 ${f.usage.prompt_tokens} token（缓存命中 ${f.usage.prompt_cache_hit_tokens ?? '?'}），输出 ${f.usage.completion_tokens}。估算 ${f.sent}，误差 ${Math.round(100*(f.sent-f.usage.prompt_tokens)/f.usage.prompt_tokens)}%</span><br>`;
  n += f.output.role === 'tool_call' ? `模型决定调用工具：<code>${esc(f.output.text)}</code><br>` : `模型直接回答：「${esc(f.output.text)}」<br>`;
  tl.forEach(t => n += `→ 执行 ${t.name}，${t.ms} ms，${t.error ? '<b style="color:#c0392b">出错</b>' : '成功'}：${esc(t.result.slice(0,60))}<br>`);
  document.getElementById('narr').innerHTML = n;
  const max = Math.max(...frames.map(x => x.sent));
  document.getElementById('bars').innerHTML = frames.map((x, j) =>
    `<div><div class="bar ${j===i?'cur':''}" onclick="i=${j};draw()" style="height:${130*x.sent/max}px">
      <div class="old" style="height:${100*x.resent/x.sent}%"></div><div class="rep" style="height:${100*(x.reply||0)/x.sent}%"></div><div class="fresh" style="height:${100*x.new/x.sent}%"></div></div>
      <div class="lbl">${x.sent}</div></div>`).join('');
  const end = run.find(e => e.type === 'end'), st = run.find(e => e.type === 'start');
  document.getElementById('end').innerHTML = `ERROR_DETAIL=${st.error_detail}　停止原因：<b>${end.stop_reason}</b>　累计 ${end.total_tokens} token<br>最终回答：${esc(end.answer || '（无）')}`;
}
function esc(s){ return String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])); }
sel.onchange = () => load(sel.value);
document.getElementById('prev').onclick = () => { if (i > 0) { i--; draw(); } };
document.getElementById('next').onclick = () => { if (i < frames.length-1) { i++; draw(); } };
document.onkeydown = e => { if (e.key==='ArrowRight') document.getElementById('next').click(); if (e.key==='ArrowLeft') document.getElementById('prev').click(); };
load(sel.value);
</script></body></html>"""

out = os.path.join(HERE, "trace_view.html")
open(out, "w", encoding="utf-8").write(HTML.replace("__DATA__", json.dumps(runs, ensure_ascii=False)))
print(f"已生成 {out}（{len(runs)} 个 trace）。双击打开，← → 键逐格播放。")

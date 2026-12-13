# 第 15 周 提问记录

- 分页读（offset/limit）不也是不断塞内容进上下文吗？→ 是；省在按需读一小段（grep 后读几行）、旧页被清理、整份交给子 Agent。
- 为什么读完客户A就不继续了？→ 模型回了纯文字没有 tool_calls，循环 return；只有调用工具才多转一圈。
- 不能连续发多个"已读"吗，不是 while 循环吗？→ 每次调用模型只返回一条消息：有工具调用就继续，纯文字就结束；文字和工具调用可以放在同一条里。
- 现在 Codex / Claude Code 还有这个问题吗？→ 规则一样；训练、提示词、TodoWrite、Stop hook 让它少发生。
- 帮我在 VS Code 打开摘要提示词 → `open -a "Visual Studio Code" namiagent/lessons/lesson-11/context.py`；SUMMARY_PROMPT 没要求保留"规矩"。
- compact 算不算清理 KV cache？→ 不算；我们的消息变了，服务器缓存对不上；摘要调用换了系统提示词所以全价。
- summary 之后 KV cache 存的就是 summary 的 KV 了吗？→ 压缩后第 1 次调用算好并存入，第 2 次起命中；旧前缀没人用，自然过期。

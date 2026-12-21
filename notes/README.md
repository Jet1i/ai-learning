# 大模型与 AI Agent 学习笔记

学习计划（12 周）：https://claude.ai/artifact/GUyzTsikooCCRA4nzdvtma

| 周 | 主题 | 笔记 | 小测 | 待回顾 |
|---|---|---|---|---|
| 1 | API 调用、多轮对话、Prompt、JSON、eval | [week01](week01-api-basics.md) | 练习全部完成 | chat2.py 截断作业 |
| 2 | 梯度下降、反向传播、Adam | [week02](week02-backprop-adam.md) | 3.5/5 | 参数 vs 学习率、zero_grad、手推反向传播 |
| 3 | 自注意力、Transformer block、交叉熵、迷你 GPT、GPT-2 | [week03](week03-transformer.md) | 3.2/5 | 参数估算公式、上下文长度 vs 参数 vs 显存、残差的作用 |
| 4 | Function Calling、ReAct 循环、Agent harness、MCP | [week04](week04-agent-react-mcp.md) | 3.3/5 | tool_call_id、Agent 循环两个结束条件、排查看工具日志、softmax e⁰=1 |
| 5 | Embedding、RAG、检索 MCP Server、评测、项目 1 | [week05](week05-rag-mcp-eval.md) · [项目 1](../week5/project1/README.md) | 3.6/5 | RAG 最后一步是生成、门槛只防跑题、选型回答用数据 + 替代方案 |
| 6 | Scaling Laws、LLaMA 架构（RMSNorm/SwiGLU）、RoPE、GQA 与 KV Cache | [week06](week06-modern-arch.md) | 约 1/5 | 参数量四步算法、显存估算（权重 + KV Cache）、算力 ×100 → N、D 各 ×10、e⁰=1 |
| 7 | 推理优化：屋顶线、FlashAttention、vLLM（PagedAttention/连续批处理/chunked prefill）、量化 | [week07](week07-inference-optimization.md) | 约 1.8/5 | softmax 最后除总和、售前题先算数字、连续批处理 vs chunked prefill、量化快是因为搬得少 |
| 8 | MoE（路由器、负载均衡偏置、DeepSeekMoE）、MLA（压缩 KV + 吸收技巧 + 解耦 RoPE）、DeepSeek-V3 参数与部署账 | [week08](week08-moe-mla-deepseek.md) | 约 3.0/5 | 数字算到底（128K=131072、int4=0.5 字节）、MoE 省算力不省显存、权重 vs KV cache、售前回答带数字 |
| 9 | SFT、奖励模型、RLHF/PPO（KL 绳子、GAE、clip）、DPO（失败与修复）、GRPO、DeepSeek-R1 与蒸馏 | [week09](week09-rlhf-dpo-grpo-r1.md) | 约 2.7/5 | 答题写机制不只写结论、训练谁冻结谁、DPO loss 低 ≠ 行为对（看生成指标）、GRPO 组平均是基线不是逐 token 功劳、显存别忘梯度和 Adam |
| 10 | LoRA 原理与实操（学习率、遗忘与 replay）、合并、QLoRA 显存、Prompt / RAG / 微调选型 | [week10](week10-lora-selection.md) | 约 2.8/5 | 冻住 W 也会遗忘（补丁对所有输入生效）、LoRA 快不了几百倍但省显存、量化 ≠ 低秩、判断瓶颈要控制变量、选型写理由和风险 |
| 11 | TCO（API vs 自建）、GPU 选型、云上 4 层、Prompt 注入与代码护栏、租户隔离/脱敏/审计、项目 2 方案书 | [week11](week11-tco-security.md) | 约 1.7/5 | 写依据和数字、prefill 看算力、私有化按峰值买、自建便宜要说跟谁比、三要素漏不可信内容 |
| 12 | 多模态（图片 token、CLIP vs VLM）、多 Agent（拆不拆、交接）、上线监控（P99、分类别、灰度样本、回归）、客户版方案书 + 演示 | [week12](week12-multimodal-multiagent-launch.md) · [客户版方案书](https://claude.ai/artifact/LYNdk3P7pT6V3iHWNTnvrB) | 约 2.5/5 | 每句结论跟依据、合规检查在回答之后、防呆不是格式校验、小样本灰度不可靠、不承诺模型不犯错 |
| 13 | Harness 骨架：@tool 注册表、工具出错当观察结果、三个刹车（步数/token/死循环）、JSONL trace + 播放器、假模型 vs 真 DeepSeek、前缀缓存 | [week13](week13-harness.md) · [Trace 播放器](https://claude.ai/artifact/CyMgxt9mv9GgfmG2wPiSiN) | 约 1.3/5 | 每题带字段/数字依据、好报错 4 要素、放弃也是失败（trace 显示正常结束）、日志写入前脱敏、假模型能指定故障 |
| 14 | 权限三道关（硬规则/风险分级/人工确认）、resolve 与软链接、黑名单 vs 白名单、macOS 沙箱实测、审批与沙箱两根轴、提示词注入与致命三件套（跟 NamiAgent 网页版闯关） | [week14](week14-permissions-sandbox.md) · [三道关动画](https://claude.ai/artifact/KewQoZiAFvZEoDn8A8QMgS) | 约 2.6/5 | 说清被哪一关哪条规则拦下、黑名单拦不住 cat、沙箱是内核执行检查、沙箱保底看规则单、售前回答要有最坏情况 + 恢复 |
| 15 | 上下文工程三层：截断（留记号 + 回头路）、清理旧工具结果（要点写进 assistant）、摘要压缩（规矩会丢，工具层打码最可靠）、循环何时停、前缀缓存与账单（时间放最后、攒批清理）（跟 NamiAgent 网页版闯关） | [week15](week15-context-engineering.md) | 约 2.9/5 | 截断要留记号、清理 ≠ 压缩、压缩保留规矩靠运气、输出检查是黑名单、前缀从第一个 token 比、两种 KV cache 别混 |
| 16 | 计划模式（/plan、只读由代码强制、审批复用确认）、子 Agent 继承计划模式、待办清单 update_plan、子 Agent 上下文隔离与交接丢约束、模型出错时 harness 的三层（跟 NamiAgent 网页版拆设计闯关） | [week16](week16-planning-subagents.md) | 约 2.0/5 | 第一个弹窗是什么、退出计划模式由代码按人的动作决定、补洞要守所有等价路径、子 Agent 结构化交回、精确字段用代码核对、售前讲最坏情况 + 恢复 |
| 17 | 长期记忆（remember 确认、工作区外、快照生效）、记忆投毒与来源标注、会话检索（逐字匹配 vs 向量）、三种记忆与何时开新会话、手写 MCP 客户端（JSON-RPC 握手、stdio vs HTTP）、工具描述投毒与"只读"陷阱（跟 NamiAgent 网页版闯关） | [week17](week17-memory-mcp.md) | 约 2.5/5 | 工作区外是为堵 write_file、识破注入 ≠ 防住、标注会变假话、协议是格式不是代码、调用 MCP 工具本身就是外发、售前讲最坏情况 + 恢复 |
| 18 | 定时任务（创建时预授权、执行时只按边界、run_shell/建任务不能预授权）、心跳 HEARTBEAT_OK 的脆弱、无状态新会话、Agent 评测（pass@1 vs pass^k、成本长尾、判卷太严/太松、环境污染、评测环境要和真实一致）、公开榜单（Terminal-Bench/HAL/τ²-bench）、作品集项目 3 复盘表 | [week18](week18-scheduler-eval.md) · [项目 3](../project3/README.md) | 约 0.7/5 | 说清"什么风险"、新会话的问题是没状态、不及格先看明细、识破 ≠ 拦住、复盘先讲现象再讲解法 |
| 云1 | 阿里云百炼实操：免费额度与用完即停、OpenAI 兼容接口（改 base_url 调千问）、平台知识问答重做项目 1（12/12 vs 手写 11/12，测试集泄漏）、智能体应用 + 联网搜索 MCP（模型自选工具 vs 工作流）、Managed Agents 沙箱的网络与数据 | [cloud01](cloud01-bailian.md) | 未测 | 结论要带依据、跑 1 次不能比快慢、只比单价会误导、评测题别进知识库、stdio MCP 云端连不到 |

## 每篇笔记的固定结构
一句话总结 → 核心概念 → 关键代码 → 实验结果 → 我的提问与解答 → 易错点 → 复习题

## 每周的沉淀习惯
1. 学习过程中随时提问，不用自己记。
2. 每周小测讲评后，Claude 自动生成 `weekNN-主题.md` 放进这里，并更新上表。
3. 下一周开课前，先用上一周的“复习题”和“易错点”做 5 分钟回顾。

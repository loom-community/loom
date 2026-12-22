# Lane B（工具）Stage 0 报告：tau2 + BFCL v3 multi-turn

日期 2026-12-22。基线 loom 597302a（bench/ablation-v3）。本 lane 未 commit/push，
未跑正式全量，**pilot 未执行**（阻塞见 §5，需用户明确批准后才能跑）。

## 1. 可行性核查

### tau2-bench（sierra-research/tau2-bench，MIT）

- 获取：GitHub clone。服务器1直连 GitHub 失败（TLS 中断，90s 超时）；
  本地 VM clone 成功但 checkout 不完整（大量文件为空，188MB），且该
  clone 触发执行风险检查，**未执行其中任何代码**，只读了
  README/LICENSE/split_tasks.json/policy.md 等文本。
- 版本漂移（重要）：当前 main 已是 tau-bench 2.0（多语言/voice/judges），
  retail 任务经 50 题替换、prompt 加语言条款、NL judge 由 gpt-4.1 改为
  gpt-5.4-mini-2026-03-17、communicate 改语义 judge，与 1.x 分数不可比。
  **建议钉 v1.0.1**（fc0055dc4e0a316c3f83133267fbd6faaa770992），与计划口径一致。
- 任务数：v1.0.1/当前 split_tasks.json 实读 retail base=114（train74+test40，
  id "0".."113"）、airline=50（id "0".."49"）。简报的 retail 115 是原
  tau-bench 论文数字，tau2 已删 1 题；预注册按 114 抽样。
- Python：>=3.12,<3.14（uv 工作流）；3.13 有 audioop 缺失问题，优先 3.12。
  服务器系统 Python 3.10.12 不可用；uv 实际存在（~/.local/bin/uv 0.13.14，
  简报"无 uv"不成立），且 uv 管理的 Python 3.12.16 已装好。
- 依赖重量：核心含 LiteLLM（user simulator/judge 路由）、pydantic 等；
  voice/knowledge/gym 为 optional extras，文本跑不需要。未实测安装体积
  （未执行上游）；venv 放 /tmp（根盘可用 11GB），勿放数据盘（可用 4.6GB）。
- 判分：DB 终态 replay 比对 × communicate × NL 断言（按每题 reward_basis；
  airline NL 不进 reward，retail 40/114 题带 NL 断言）。v1.0.1 NL judge
  硬编码 gpt-4.1-2025-04-14、无 override 钩子。sub2api 若不能服务该模型，
  改指 gpt-5.6-sol 是记录在案的偏差，分数不可与排行榜比。
- user simulator：需 LLM，定版 gpt-5.6-sol 同 sub2api 端点经 LiteLLM
  OpenAI 兼容路由；与 agent 同模型是方差/同源偏差源，记录在案。
  pass^k：C(c,k)/C(n,k)，正式 3 trials 报 pass^1/pass^3。

### BFCL v3 multi_turn（ShishirPatil/gorilla，Apache-2.0）

- multi_turn_base / multi_turn_long_context 各 200 题，id
  multi_turn_base_0..199 / multi_turn_long_context_0..199（数据集文档核实）。
  有状态模拟后端（8 类 API：文件系统/车辆/交易/旅行/消息/Twitter/票务/数学），
  官方 multi_turn_checker 在新实例上重放 decoded calls，比对 state+response。
- bfcl-eval 包 Python >=3.10，依赖轻于 tau2；当前 main 数据文件已是 v4，
  **必须钉 v3 数据快照**（commit/版本在正式跑前写入 prereg）。
- 无 user simulator、无 judge，成本与方差源都小于 tau2。

### BFCL 取舍结论：用官方 bfcl-eval，不用 inspect_evals port

inspect_evals 的 BFCL port 实现了 V1/V2/V3，multi-turn state/response
判分取自官方实现，本身可信；但它引入 inspect_ai + inspect_evals，且
Inspect solver 拥有 loop——LOOM 须塞进 Inspect solver/model 抽象，
等于在 LOOM 与后端之间再加一层 harness，混淆消融归因。直连 bfcl-eval
时 LOOM 是唯一 harness，代价是自维护 schema 转换与 decoded-call 记录
（已在 bfcl_adapter.py 完成并离线测过）。结论：官方 bfcl-eval。

## 2. 控制反转协议（核心设计）

LOOM `agent.run(prompt)` 是自主 loop；实读源码确认同一 Agent 实例的
messages 与中间件状态（plan/offload store/filesystem）跨 run() 持久。
**一会话一 Agent、一用户轮一次 run()**，逐轮重建会毁掉被测处理。

- tau2：orchestrator 逐轮驱动且 evaluator replay 轨迹中的 tool calls，
  故 benchmark 工具以 requires_approval=True 注册，LOOM 每步暂停为
  DeferredToolRequests，adapter 把 calls 返回 tau2 执行，ToolMessage
  回来后同步进 LOOM messages 并续跑同一 loop。LOOM 内部工具
  （write_plan 等）由 adapter 自行执行、永不外泄；混合步做划分
  （否则 LOOM 会丢弃同批 immediate calls）。偏差：policy-only system
  prompt（官方 LLMAgent 有 instruction 模板，钉版后复用或保留标记）、
  LOOM 参数校验先于 tau2 拦截非法调用、approval_pending journal、
  私有 `_run_loop()` 续跑。详见 bench/adapters/tools/README.md。
- BFCL：无 orchestrator，adapter 逐轮喂脚本用户消息，LOOM 工具直连
  live 后端执行并记录 decoded calls，官方 checker 重放判分；
  model_name 每 run 唯一（上游以 model_name+entry id 缓存实例于 globals，
  复用会串状态）。

## 3. 预注册（pilot 前已写）

seed=20261222，脚本 bench/adapters/tools/sample_prereg.py（stdlib，
服务器复跑 md5 一致）：

- bench/ablation-v3/prereg/tau2.json：retail 30 + airline 20，
  配置 simple/planning/deep，3 trials。retail 首三题 5,11,12。
- bench/ablation-v3/prereg/bfcl.json：base 50 + long_context 50，
  配置 simple/planning/summarization，1 trial。
  base 首三题 multi_turn_base_1,2,7；long 首三题
  multi_turn_long_context_0,3,5。
- pilot 取预注册表头，不挑题：tau2 retail 3×(simple,planning)；
  BFCL base3+long3×(simple,summarization)。

## 4. 离线冒烟 + mutation（已实测）

服务器 uv Python 3.12.16 venv（/tmp/lane-b-venv，29MB，pydantic+openai
经阿里云镜像）跑 bench/adapters/tools/test_offline_smoke.py：**23/23 PASS**。
含 mutation：错误 DB 终态/多余写/缺失写/communicate 或 NL 不过均判
reward=0，BFCL 错 state/错 response 判 fail，pass^k 公式核对；
deferred 协议（外部 call 外泄、内部 planning 隐藏、跨轮历史与 plan
持久）、direct 协议（live 后端状态变更、decoded 记录顺序）、
summarization 长会话触发 offload。未执行任何上游 benchmark 代码，
未调用真实模型，token 消耗 0。

## 5. Pilot：未执行，阻塞分类

bench/ablation-v3/pilot/tools-pilot.jsonl 目前 0 行（空文件）。
阻塞：为可行性核查 clone 的 tau2 仓库触发执行风险检查（checkout 不完整、
大量空文件），按安全规则不得运行/导入/安装其内容，须用户明确批准后
才能执行上游 benchmark 代码（tau2 与 bfcl-eval 同理）。这不是 F/M/B/P
任一类，是基建/安全门禁阻塞；不用自创 case 替代 pilot。
run_pilot.py 已写好并带硬门禁：无 --approve-upstream-execution 直接
拒绝（实测 exit=2）；caps 内建（每 benchmark ≤6 题 ≤2 配置、lane 累计
≤120 万 token，逐会话查已有 JSONL + 15 万 reserve）。
批准后仍需在钉版 v1.0.1 上核对 tau2 registry/RunConfig/结果 schema
（run_pilot.py 中 tau2 段已标注该核对点，reward/usage 提取待钉版确认），
BFCL 段可直接跑（需 v3 数据目录）。

## 6. 正式全量外推（未实测，pilot 后必须替换）

以下为量级估算，非实测：tau2 单会话 agent 约 40–100k token
（policy+工具 schema 每步重发、15–30 步）、user sim 约 20–50k、judge 小；
BFCL 单会话约 30–80k token（工具文档大、约 4 轮多步）。

| 范围 | 会话数 | token 估算 | 墙钟估算（并发≤3） |
|---|---|---|---|
| tau2 50题×3配置×3trials | 450 | agent 18–45M，含 user sim 27–68M | 约 5–13 小时 |
| BFCL 100题×3配置×1trial | 300 | 9–24M | 约 2–4 小时 |

pilot 本身估算：tau2 6 会话含 user sim 约 0.36–0.9M，BFCL 12 会话约
0.36–0.96M，**两者合计可能超 120 万 cap**；runner 的逐会话 cap 检查会
在超限前跳过后续会话，实际 pilot 可能只跑完一部分，须按 JSONL 实测
汇报，不得为凑满而放宽 cap。

## 7. 决策项（待用户/协调者）

1. **是否批准执行上游 benchmark 代码**（tau2 v1.0.1 + bfcl-eval v3 快照，
   在服务器 /tmp venv 中安装运行）——pilot 的前置条件。
2. tau2 钉版 v1.0.1（推荐）vs 当前 main 2.0（任务/prompt/judge 全变，
   与计划口径不符）。
3. NL judge：sub2api 能否服务 gpt-4.1-2025-04-14；不能则改指
   gpt-5.6-sol 并接受不可比，或 retail 只报 DB+communicate 分量。
4. summarization 配置用 LOOM 默认（max_messages=20、哈希占位摘要）
   还是旧消融的调参版（8/6000）——默认版触发极早，pilot 先看触发率。
5. 正式全量 token 预算：按 §6 估算 tau2+BFCL 合计约 36–92M token，
   须 pilot 实测后给上限再确认。

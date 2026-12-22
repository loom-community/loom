# Lane B（工具）Stage 0 报告：tau2 + BFCL v3 multi-turn

日期 2026-12-22（11:45 更新，pilot 已执行）。基线 loom ac60f54
（bench/ablation-v3）。本 lane 未 commit/push（协调者串行提交），未跑正式全量。
Pilot 结果：`bench/ablation-v3/pilot/tools-pilot.jsonl` 共 9 行
（BFCL 3 + tau2 6），lane 累计 token 343,745 / cap 1,200,000。

## 1. 可行性核查

### tau2-bench（sierra-research/tau2-bench，MIT）

- 版本钉 v1.0.1（fc0055dc4e0a316c3f83133267fbd6faaa770992），不用当前
  main 2.0（任务/prompt/judge 全变、分数不可比）。获取方式：服务器与本地
  VM 直连 GitHub git 均超时；经 codeload 按 commit hash 下载 tarball
  （88MB，sha256 7a227036…e57e，本地与服务器核对一致，顶层目录名含
  commit hash），解压至服务器 /tmp/tau2-v101（排除 web/voice/results），
  PYTHONPATH 指向 src 运行，未执行仓库内 scripts。旧的不完整 clone
  未运行其中任何代码。
- 任务数实读：retail 114（id "0".."113"）、airline 50。预注册按 114 抽样。
- Python >=3.12,<3.14；用 uv 管理的 3.12.16 + /tmp/lane-b-pilot-venv，
  核心依赖经阿里云镜像安装（litellm 1.82.6、loguru、deepdiff 等；
  voice/knowledge extras 未装，文本跑不需要）。
- 判分：DB 终态 replay × communicate × NL 断言（按每题 reward_basis）。
  retail 40/114 题 nl_assertions 非空；预注册 retail 30 题中 11 题非空；
  airline basis 为 DB+COMMUNICATE，NL 不进 reward。
- **NL judge 实测不可达**：v1.0.1 硬编码 gpt-4.1-2025-04-14，sub2api
  端点探针返回 404「Model not supported by any configured account」。
  Pilot 三题（5/11/12）nl_assertions 均为空，NL 分量直接记 1.0、
  未触发 judge 调用（judge_tokens=null，如实记录、未悄悄换 judge）。
  正式全量 retail 11 题 × 3 配置 × 3 trials = 99 会话会触发 judge，
  须先决策（见 §7）。
- user simulator：gpt-5.6-sol 同 sub2api 端点经 LiteLLM
  （openai/gpt-5.6-sol + api_base/api_key 进程内注入）。**偏差**：
  LiteLLM 拒绝 gpt-5 系 temperature=0，user sim 温度改 1.0
  （stock 默认 0.0），已记录在 run_pilot.py。与 agent 同模型为
  同源偏差源，记录在案。
- 其它 pilot 偏差：max_retries=0（stock 3，保护 token cap）、
  hallucination_retries=0（文本模式本不触发）、seed=20261222、
  单任务逐个 run_tasks 以便逐会话查 cap、policy-only system prompt。

### BFCL v3 multi_turn（ShishirPatil/gorilla，Apache-2.0）

- multi_turn_base / multi_turn_long_context 各 200 题，有状态模拟后端，
  官方 multi_turn_checker 重放判分。无 user simulator、无 judge。
- 结论不变：用官方 bfcl-eval（venv 内 3.0.0），不用 inspect_evals port
  （理由见旧版：避免第二层 harness 混淆消融归因）。

## 2. 控制反转协议（核心设计）

一会话一 Agent、一用户轮一次 run()，中间件状态跨轮持久（详见
bench/adapters/tools/README.md）。tau2 用 requires_approval deferred
模式把 tool calls 返回 orchestrator 执行；BFCL 直连 live 后端 +
官方 checker。本轮在钉版 v1.0.1 上核对并修正了 adapter：
ToolMessage/MultiToolMessage 的 call id 在 `.id`（无 tool_call_id 属性，
旧代码会误判为用户消息）；registry 入口为
`register_agent_factory(factory, name)`；`TextRunConfig` +
`runner.get_tasks/run_tasks(config, tasks)`；agent token 经
session_sink 从 LOOM ledger 取，user-sim token 从 UserMessage usage 取。

## 3. 预注册（pilot 前已写）

seed=20261222：tau2 retail 30 + airline 20（配置 simple/planning/deep，
3 trials），retail 首三题 5,11,12；BFCL base 50 + long_context 50
（配置 simple/planning/summarization，1 trial），base 首三题
multi_turn_base_1,2,7。Pilot 取表头不挑题；BFCL long_context /
summarization 本轮不补（见 §5）。

## 4. 离线冒烟 + mutation

test_offline_smoke.py 23/23 PASS（本轮 adapter 修正后复跑仍 23/23）。

## 5. Pilot 实测（JSONL 复算）

| benchmark/config | n | 成功 | agent token（均/会话） | user-sim token（均） | 墙钟均/会话 |
|---|---|---|---|---|---|
| BFCL base simple | 3 | 1/3 | 125,935（41,978） | — | 110.6s（28–264s） |
| tau2 retail simple | 3 | 3/3 | 128,763（42,921） | 10,435（3,478） | 77.1s（51–105s） |
| tau2 retail planning | 3 | 2/3 | 71,701（23,900） | 6,911（2,304） | 35.6s（20–55s） |

- tau2 6 会话全部 USER_STOP 正常终止、err=null，reward_breakdown
  DB 与 NL 分量均已记录（NL 为空断言记 1.0，非 judge 判分）。
  planning 唯一失败为 task 5：仅 2 步、19.8s 即 USER_STOP、DB=0，
  像过早收尾；n=1 不下结论，正式 3 trials 看 pass^k 与方差。
- BFCL base simple 1/3（base_1 过，base_2 41 步 264s 未过，
  base_7 9 步未过）。
- BFCL long_context/summarization 本轮未补：前任 BFCL runner 在
  3 行之后进入下一会话（long_context simple）约 18 分钟无新行、
  日志停更，本轮 11:41 将其终止以免与 tau2 抢 cap/并发写 JSONL；
  该在飞会话 token 未入账（未知，量级应远小于剩余 cap）。
  long_context 单会话墙钟/token 仍未知，是 BFCL 外推的最大不确定项。
- Lane 累计 343,745 token（agent 326,399 + user-sim 17,346），
  cap 1,200,000 未触顶，无 token_cap_skip。

## 6. 正式全量外推（pilot 实测修正）

| 范围 | 会话 | agent token | user-sim | judge | 墙钟（串行/并发3） |
|---|---|---|---|---|---|
| tau2 50题×3配置×3trials | 450 | ~15.0M（均 33.4k） | ~1.30M（均 2.9k） | 99 次调用，未测（模型不可达） | ~7.0h / ~2.4h |
| BFCL 100题×3配置×1trial | 300 | ~12.6M（按 base simple 均 42.0k） | — | — | ~9.2h / ~3.1h |

- tau2 均值被 planning task5 的早停拉低；按 simple 均值（42.9k）
  上界约 agent 19.3M。deep 配置未测（filesystem+summarization，
  token 预计更高）。建议 tau2 预算上限按 agent 20M + user-sim 1.5M
  + judge 另计预留。
- BFCL 外推仅有 base simple 3 会话支撑：long_context 上下文更长、
  summarization（默认 max_messages=20）未测，12.6M 应视为下限，
  建议预算预留 18–25M 并先跑 long_context+summarization 各 2–3 题
  探针再锁定。墙钟方差极大（单会话 28s 至 >18min 未完成），
  正式跑须设单会话超时并记录超时行，不得静默丢弃。
- 两 benchmark 合计约 30–47M token（不含 judge），较旧版量级估算
  （36–92M）收窄且下移。

## 7. 阻塞分类与决策项

阻塞分类：

- **F 框架**：无公开 system-prompt/history API（播种内部 messages）；
  deferred 续跑用私有 `_run_loop()`；summarization 默认哈希占位摘要。
- **M 模型**：BFCL base simple 1/3、tau2 planning task5 早停，
  样本太小，正式跑以 pass^k/多 trial 区分模型与配置效应。
- **B 测量**：NL judge 硬编码模型端点不可达（404），99/450 会话
  判分缺失风险；user sim 与 agent 同模型 + 温度 1.0 偏差；
  BFCL long_context/summarization 成本未测。
- **P provider**：sub2api 不服务 gpt-4.1-2025-04-14；Python-urllib
  UA 被 Cloudflare 403（code 1010），须走 openai SDK/LiteLLM；
  LiteLLM 远程 cost map 拉取超时（已设 LITELLM_LOCAL_MODEL_COST_MAP）。
- **基建**：GitHub git 直连超时（codeload 按 commit 下载可行）；
  数据盘可用约 4.0GB，venv/上游代码均放 /tmp（根盘）；
  BFCL 在飞会话曾 >18min 无产出，正式跑需超时与心跳监控。

决策项（待用户/协调者）：

1. NL judge：改指 gpt-5.6-sol 并接受不可比 / retail 只报
   DB+communicate 分量 / 换可服务 gpt-4.1 的端点——三选一，
   正式跑前必须定（pilot 三题未受影响）。
2. tau2 钉 v1.0.1 已按批准执行，正式跑沿用同一钉版与获取方式
   是否确认（tarball sha256 已记录）。
3. summarization 用 LOOM 默认（max_messages=20）已定版，
   BFCL 正式跑前是否先补 long_context+summarization 探针（建议补，
   约 6 会话、预计 <0.5M token）。
4. 正式全量 token 预算上限：建议 tau2 ≤22M（含 user-sim）、
   BFCL ≤25M，合计 ≤47M（judge 另计），待确认后锁定。
5. 正式跑并发度（外推按并发 3；provider 限流未测）与单会话
   超时值（建议 BFCL 900s、tau2 1200s，超时记 err 行）。

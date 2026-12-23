# Lane B 正式运行 protocol deviations（工具：tau2 + BFCL）

日期 2026-12-22。基线 bench/ablation-v3 @ef7a664，独立 worktree
/data/disk/loom-ablation-v3-tools（本地分支 bench/ablation-v3-tools，
push HEAD:bench/ablation-v3）。预注册题单 seed=20261222 未换题：
tau2 retail30+airline20 × simple/planning/deep × 3 trials = 450；
BFCL base50+long_context50 × simple/planning/summarization × 1 = 300。
分数口径：「benchmark 子集（n=…）under LOOM harness」，非官方排行榜分。

## 1. NL judge 未判（主要偏差，B 类测量）

- tau2 v1.0.1（fc0055dc）NL judge 硬编码 gpt-4.1-2025-04-14，
  sub2api 端点不可达（pilot 探针 404）。按用户/协调者定版：不换 judge、
  不冒充官方分，只报 DB+communicate 分。
- 实现：runner 进程内 monkeypatch NLAssertionsEvaluator.calculate_reward：
  nl_assertions 非空且 NL_ASSERTION 在 reward_basis 时返回占位 1.0，
  该占位**不进入**上报 reward。逐行标注：subscores.nl=null、
  subscores.nl_unjudged=true、reward_official=null。
- 受影响：retail 11/30 题 nl 非空（basis=DB+NL）→ 11×3 配置×3 trials
  = 99/450 会话。retail 上报 reward = DB；airline basis=DB+COMMUNICATE，
  NL 不在 basis（虽 nl_assertions 非空，上游 ALL 也不评），
  上报 reward = DB×COMMUNICATE，reward_official 同值。
- communicate 子分：basis 内取 reward_breakdown；basis 外（retail）
  由 communicate_checks 推导（全 met=1），无 checks 时 null。
  communicate 不进入 retail 上报 reward（与 basis 一致）。
- judge_tokens 恒 null（无 judge 调用），账本 judge 合计 0。

## 2. 沿用 pilot 偏差（见 adapters/tools/README.md、LANE-B-REPORT.md）

- agent/user-sim 均 gpt-5.6-sol 同 sub2api 端点（同源偏差）；
  user-sim temperature=1.0（LiteLLM 拒 gpt-5 系 temp=0，上游默认 0.0）。
- max_retries=0（上游 3）、hallucination_retries=0、policy-only system
  prompt（未套上游 AGENT_INSTRUCTION 模板）、LOOM 内部 messages 播种、
  deferred 续跑私有 _run_loop()、LOOM 顶层参数校验拦截非法调用
  （tau2 不可见 / BFCL 不记 decoded call）。
- BFCL schema 类型转换、decoded calls 按用户轮分组为单 step、
  summarization 用 LOOM 默认（max_messages=20 哈希占位摘要）。
- BFCL checker 唯一 model_name/会话，判后清上游 globals 实例缓存防内存泄漏。

## 3. 正式运行新增决定

- 队列：12 个 (benchmark,domain,config) cell 按比例交错，
  任一时点停跑各 cell 进度均衡；域内题序为 seed=20261222 确定性 shuffle，
  三配置同序（配对比较）；tau2 同题 3 trials 连续。题单本身未换。
- tau2 seed=20261222+trial（pilot 单 trial 用 20261222）。
- 超时：tau2 1200s/会话（TextRunConfig.timeout，同 pilot）、
  BFCL 900s/会话；超时/错误均记行（err+failure_class），不静默丢弃、
  不重试（断点续跑去重含错误行）。
- 失败分类：ok→null；err 含 timeout/429/5xx/connection 等→P（provider）；
  checker/evaluator/reward 类 err→B（测量）；其它 err→F（框架）；
  无 err 而 reward<1 或提前终止→M（模型/配置）。tau2 timeout 终止→P。
- token：用户 2026-12-22 取消 token 上限（原 lane 40M/总 96M 硬停取消），
  只保留完整记账：agent in/out、user-sim in/out、judge 分列，
  ledger-tools.json 含 pilot 先行支出 343,745。并发 1。
  磁盘守卫：每会话前查 /data/disk，free<1.5GB 停跑汇报。
- traces：formal/traces-tools/*.json.gz（tau2 全 messages+reward_info；
  BFCL decoded+recorded_calls+verdict，不含 initial_config/question 原文）。
- 上游钉版：tau2 v1.0.1 tarball /tmp/tau2-v101（sha256 见 LANE-B-REPORT），
  bfcl-eval 3.0.0（venv /tmp/lane-b-pilot-venv，Python 3.12.16，
  BFCL 数据 site-packages/data 的 v3 文件）。venv/上游均在根盘 /tmp。

## 4. 2026-12-22 15:16 追加：summarization/deep 502 = 框架缺陷（F）

- 前 29 会话中 deep tau2 4/5、summarization BFCL 2/4 以 provider 502
  终止（simple 1/9、planning 0/9），与其它配置成功交错，非时段故障。
- 复现（retail 97 deep，队列外诊断会话，agent token 26,392 未入正式
  JSONL）：异常在 agent 侧 openai.InternalServerError 502，发生时
  LOOM messages 12 条/14,428 chars。
- 根因：SummarizationMiddleware 触发条件为 messages>20 **或**
  chars>max_messages*200=4000，工具结果使 chars 很快超限，压缩频繁
  触发；tail 切片（最后 6 条）可始于 tool message，其 assistant
  tool_calls 已被移入 offload 中段，形成 orphan tool message。
- 探针实测（同端点最小请求）：plain/extra_key（offloaded_history
  额外字段）/mid_system 均 OK，**orphan_tool → 502**。故此类 502
  归 F（框架），非 P。runner classify 已按 config 区分
  （deep/summarization 的 502/overloaded/infrastructure_error → F），
  既有 6 行已回溯改类并留 failure_class_note。
- 处置：不修 LOOM 源码、不改 adapter 净化、不重试——中途改 treatment
  会使已跑行与他 lane 不可比；deep/summarization 的 F 失败率本身即
  消融结论的一部分，正式跑照常完成并如实报告。修复建议（供 LOOM
  后续）：tail 边界向后对齐到非 tool message，或压缩时成对保留
  assistant tool_calls+tool results；openai_compatible 发送前剥离
  非标准字段。

## 5. 2026-12-23 追加：provider outage 行隔离重跑

- 2026-12-22 19:33-19:39 UTC provider outage（BFCL 503x66，6 分钟内
  快速失败；同小时 P 类共 132 行）。runner 无 outage 熔断，队列在
  outage 中烧穿，绝对成功率与 pass^k 被污染。
- 处置（与 Lane A/C 先例一致）：P 类中 503/overloaded/
  infrastructure_error 行（137 行）移入
  formal/tools-outage-archive.jsonl（traces 复制到
  formal/traces-tools-outage-archive/），从主 JSONL 移除后由同一
  runner 断点续跑补齐；账本 cumulative 含 archive token。
  BFCL 900s 超时 8 行（模型循环爆炸，单行最高 2.78M token/523 步）
  与 missing-basis 1 行不重跑，保留原行。
- runner 新增 outage guard：连续 6 行 err 睡眠 600s。

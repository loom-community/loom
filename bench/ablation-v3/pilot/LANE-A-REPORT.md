# Lane A（记忆）Stage 0 报告 — LongMemEval-S + LoCoMo

分支 `bench/ablation-v3`（基线 597302a，loom-runtime 0.0.10），worktree
`/data/disk/loom-ablation-v3`。未 commit/push，未跑正式全量。
模型 gpt-5.6-sol（sub2api）兼 agent 与 judge；key 仅进程内从 CCR config 读入。

## 1. 可行性（已实测获取）

| 数据集 | 来源 | license | 大小 | 获取方式（服务器1实测） |
|---|---|---|---|---|
| LongMemEval-S cleaned | HF `xiaowu0162/longmemeval-cleaned` | MIT | 277,383,467 B（500 题） | huggingface.co 直连超时；**hf-mirror.com** 带浏览器 UA 可达，~5–7 MB/s，<1 min，字节数与 `x-linked-size` 精确一致。sha256 `d6f21ea9…c3a442` |
| LoCoMo | GitHub `snap-research/locomo` `data/locomo10.json` | CC BY-NC 4.0 | 2,805,274 B（10 对话） | raw.githubusercontent.com 大文件挂死 0 字节（小文件正常）；**api.github.com raw**（`Accept: application/vnd.github.raw+json`）23 s 成功，字节数与 API `size` 一致。sha256 `79fa87e9…698ff4` |

数据在 `bench/ablation-v3/data/`，`bench/ablation-v3/.gitignore` 排除 `data/`，
`git status` 不出现数据集。数据盘余 4.1 GB。

环境阻塞：系统 Python 3.10.12 **无法 import loom 0.0.10**
（`datetime.UTC` 需 ≥3.11，pyproject 亦声明 ≥3.11）。借用既有
`/data/disk/loom/.venv`（Python 3.15.2 + openai 3.69.1）只读运行，
`PYTHONPATH=<worktree>/src`。277 MB JSON 用流式 `raw_decode` 解析防 OOM。

## 2. 预注册题单（pilot 前生成，seed=20261222）

- `bench/ablation-v3/prereg/longmemeval.json`：60 题，6 类 ×10
  （pool: knowledge-update 78 / multi-session 133 / single-session-assistant 56 /
  single-session-preference 30 / single-session-user 70 / temporal-reasoning 133），
  含 question_id/type/abstention；文件内按类 round-robin。
- `bench/ablation-v3/prereg/locomo.json`：200 题，cat1–4 各 50（pool cat1–4 共 1540），
  按对话摊销目标 20/对话（实际 15–23，conv-30 题量不足由余池补齐），
  含 conv_id/qa_index/category；文件内对话×类别交错排序。
- 抽样脚本 `bench/adapters/memory/sample_prereg.py` 可复现（同 seed 同题单）。

## 3. 适配器与 ingestion 协议

`bench/adapters/memory/`：`common.py`（key/BM25/judge）、`datasets.py`、
`sample_prereg.py`、`runner.py`（六配置统一入口）、`smoke.py`、`README.md`（协议全文）。

六配置：no-memory / full-history（整史塞 user prompt）/ raw-retrieval
（BM25 session 级 top-5，报 recall@5 证据命中）/ filesystem /
summarization（默认参数 = deep 内一致：max_messages=20、tail=6、sha256 占位 summarizer）/ deep（默认栈）。

核心协议决策：`Agent.run(prompt: str)` 是唯一公开入口，**无 history/多轮 API**；
逐轮 `run()` 灌入会产生二次方 token。故 ingestion 为适配器侧状态播种：
filesystem 把整史写入 `.loom/memory.md`（virtual FS = deep 无 workspace 时默认），
靠中间件每轮注入 `[loom:memory]` system 消息；summarization/deep 把历史轮次
播种进 `agent.loop.messages` 后 `run(question)` 触发 compaction。
测量硬化（非被测行为，已记录）：`stream=False`（流式路径不请求 usage）、
SDK `max_retries=0`、`Budget(steps=8, wall_s=900)`；adapter 无 temperature
参数，记为未控变量。judge 偏差：官方 LongMemEval judge 为 gpt-4o、LoCoMo
官方为 token-F1/EM；本 lane 用 gpt-5.6-sol yes/no judge（LoCoMo 行内另记 `f1`）。

框架限制（离线冒烟实证，`bench/ablation-v3/pilot/smoke.json`）：

1. **单 prompt 塞历史永远触发不了 summarization**：塞入的 prompt 是首条 user
   消息（protected 且在 tail 内），可压缩 middle 为空（200K chars 实测
   compaction_events=[]）。消息播种是唯一触发路径（60 条播种 → removed=54，
   占位摘要 `[loom:summary deterministic-offline] … sha256:…` + offload key）。
2. **Disk filesystem 默认装不下 LongMemEval 历史**：`DiskFileSystem`
   max_bytes=64,000，460K 写入直接 `ValueError`；且注入/read_memory 只暴露
   单文件 `.loom/memory.md`，无列目录/读任意文件工具，分片落盘也读不回。
   `deep_agent(workspace=…)` 在此 benchmark 上 ingestion 即失败/截断；
   本 lane 用 virtual FS（deep 默认）跑通，差异须在正式报告中明示。
3. filesystem 注入 = 整史进 system 且每轮重发，多轮工具调用时 token 线性放大；
   它不省 token（与 full-history 等量），价值只在跨会话持久化语义。

## 4. 冒烟 + mutation

离线（ScriptedModel，0 token）：filesystem 注入到达 system 消息 ✓；
summarization 播种触发 compaction ✓；塞 prompt 不触发 ✓（上条）；
disk 64K cap 拒绝 ✓；BM25 top1 ✓；F1 正/错 = 1.0/0.0 ✓。
在线（313 token）：usage 探针 tokens_in=13/out=5 ✓（stream=False 捕获正常）；
judge mutation：正答判 yes、错答判 no ✓。

## 5. Pilot 实测（题单内前 N 题，可从 JSONL 复算）

原始行：`bench/ablation-v3/pilot/memory-pilot.jsonl`（20 行，run_id=pilot-20261222）。
LongMemEval 前 4 题 ×（full-history + raw-retrieval）；
LoCoMo 前 6 题 ×（filesystem + raw-retrieval）。零 err、零 usage_missing。

| benchmark × config | n | ok | tokens_in 均值 | tokens_out 均值 | wall 均值/中位 (s) | recall@5 |
|---|---|---|---|---|---|---|
| longmemeval × full-history | 4 | 3 | 104,365 | 166 | 8.42 / 7.24 | 1.0×4 |
| longmemeval × raw-retrieval | 4 | 3 | 15,148 | 123 | 10.20 / 3.39 | 1.0×4 |
| locomo × filesystem | 6 | 4 | 17,846 | 41 | 3.34 / 3.46 | 1.0×6 |
| locomo × raw-retrieval | 6 | 3 | 3,526 | 52 | 7.08 / 2.46 | 1.0×5, 0.0×1 |

Pilot 总 token（含 judge）612,571 + 冒烟 313 = **612,884**，远低于 150 万上限。
观察：preference 题 caf03d32 两配置皆错（模型侧）；conv-44#qa13 retrieval
recall=0 且答错、filesystem 答对（检索漏证据的干净样本）；conv-26/43 两配置
皆错但 recall=1（证据在场仍答错，模型推理问题）。provider 延迟方差大
（两行 29–32 s 离群，其余 1.6–13 s）。

## 6. 正式全量线性外推（60×6 + 200×6 = 1,560 行）

按 pilot 均值外推；未测配置（no-memory/summarization/deep 及 LME filesystem、
LoCoMo full）按协议估算并标注不确定性：

| | no-memory | full | retrieval | filesystem | summarization | deep | 小计 |
|---|---|---|---|---|---|---|---|
| LongMemEval 60 题 | ~0.01M | 6.27M | 0.92M | ~6.29M（≈full） | 0.12M 起* | ~0.15M 起* | **~13.8M 起** |
| LoCoMo 200 题 | ~0.03M | ~3.58M | 0.72M | 3.58M | 0.30M 起* | ~0.35M 起* | **~8.6M 起** |

\* summarization/deep 的下限假设 agent 不调用 `read_offloaded_history`；
若每题都取回 offloaded 历史，单题变 ~210K（LME）/~37K（LoCoMo）token，
两 benchmark 小计升至 ~38M / ~23M。**正式预算锁定前建议先做
summarization+deep 各 2 题探针**（本 lane 受 ≤2 配置/benchmark 上限未测）。
含 judge（~0.16K/行）全量总 token **约 22M（下限）至 61M（上限）**。
墙钟串行估算：已测配置按均值、未测按 3–20 s/题，合计 **约 1.5–3 小时**；
并行度受 provider 限流未知约束，未测。

## 7. 阻塞分类

- **F 框架**：无 history/多轮公开 API（ingestion 只能播种内部状态）；
  disk filesystem 64K cap + 单文件暴露，装不下长历史；
  summarization 默认摘要为 sha256 占位（非语义），且单 prompt 协议下永不触发；
  adapter 无 temperature。
- **M 模型**：preference 与部分 cat1 题证据在场仍答错（pilot 3/20）。
- **B 测量**：judge 与官方偏差（gpt-5.6-sol vs gpt-4o；LoCoMo F1 仅作辅记）；
  stream=False/max_retries=0/Budget 上限为测量硬化；summarization/deep
  token 成本未测（探针建议见上）；recall_hit 对 summarization/deep 记 null。
- **P provider**：sub2api 延迟离群（29–32 s）；CCR config 的 api_base_url
  含完整 `/v1/chat/completions` 路径，须剥后缀否则 404（适配器已处理）。
- **基建**：HF 直连超时（hf-mirror 可用）、raw.githubusercontent 大文件挂死
  （GitHub API raw 可用）；系统 Python 3.10 与 loom ≥3.11 不兼容（借 venv）；
  数据盘余 4.1 GB，数据集 280 MB 已占。

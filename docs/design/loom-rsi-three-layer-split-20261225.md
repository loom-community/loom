# LOOM RSI 架构决策记录：机制 / 引擎 / 决策三层切分

版本：v1.0，2026-12-26。状态：**已采纳**（用户 2026-12-26 确认 canonical=loom-evolve，
退役 loom-rsi 本地仓与 extract-rsi 分支）。R1 治理边界 hook 已实现：`loom.workflow.governance`
（`SpecBoundary`/`MutationPolicy`/`SealedEval`，确定性测试 `tests/workflow/test_governance.py`）。
决策范围：`loom`（本仓，Apache-2.0）、拟新建 `loom-evolve`（Apache-2.0）、`loom-agent`（GPL-3.0）。
配套：抽取草案 `docs/plans/2026-12-25-loom-evolve-extraction.md`。

---

## 1. 背景与问题

RSI（recursive self-improvement）当前以 `loom.extensions.rsi` 形式存在于框架内，是一个**受治理的 WorkflowSpec scaffold 进化实验**：只允许在白名单内改工作流/prompt/harness 参数，宪法层（policy/预算/评估器/journal/密封集/晋升门禁）不可进化，晋升必须人工审批。默认关闭，Core 零依赖。真实模型实验（M4/R2）为**阴性结果**，已如实记录。

用户另有 `loom-agent`（多端 personal agent，GPL-3.0），提出疑问：是否应把 RSI 整体移入 loom-agent 更合适？本 ADR 回答该问题并给出目标架构。

## 2. 决策（TL;DR）

**不整体搬迁，按"机制 / 引擎 / 决策"三层切分：**

1. **loom（运行时，保持极简）**：只保留并强化治理*机制*——可重放 journal、Policy 三态审批、硬预算，新增一个稳定的**自修改边界 hook**（任何 WorkflowSpec/prompt/harness 变更必须经此走校验+审批+记录，agent 不可绕过）。通用评测原语（密封集执行、防污染探针接口）可留作机制；**任务内容/任务集不留**。
2. **loom-evolve（独立可选包，Apache-2.0）**：进化循环 / archive / 选择策略 / 实验协议（安慰剂臂、预算匹配基线、预注册判据）+ 全部阴性证据 artifacts。只依赖 loom 公共接口；adapter 向 GEPA 两方法（`evaluate` + `make_reflective_dataset`）看齐，日后可对接 gepa/OpenEvolve。
3. **loom-agent（应用层，GPL-3.0）**：持有"何时进化、学什么、用哪些数据、晋升 UX"的决策权；默认关闭、用户 opt-in、带遗忘/修剪；**复用 loom-agent 已有治理内核**，而非 RSI 的平行治理栈。

一句话：**宪法层不可进化 + 人工晋升不是移动的障碍，而是移动的边界条件——它必须留在 loom，成为外置引擎不可绕过的 hook。**

## 3. 本地代码证据（决策依据）

| 事实 | 证据 | 含义 |
|---|---|---|
| RSI 引擎只耦合框架 IR | `src/loom/extensions/rsi` 全部 import 仅来自 `loom.workflow`（`WorkflowSpec/NodeBase/EdgeSpec/canonical_json/Runner/Registry/BudgetSpec`）+ `loom.extensions.registry`（`genotype.py:12`、`runner_adapter.py:11`） | 引擎是框架级基础设施，不是个人 agent 逻辑；外置不丢能力 |
| Core 零依赖 RSI | `src/loom/core` 无 rsi import；core 共 1266 行（红线 <3000） | 架构红线已满足，抽取面干净 |
| 引用方有限 | 仅 14 个 `scripts/run_rsi_*`、11 个 `tests/extensions/rsi`、`examples/rsi_spec_evolution.py`、rsi 自身 cli/`__init__` | 迁移波及面可控 |
| loom-agent 已有重叠治理内核 | `memory.py`（claim 账本：external 强制隔离、inferred 置信 <0.8 隔离、冲突需 confirmation、`supersedes`）、`approvals.py`（效果分级 read/propose/write/external/irreversible）、`policy_ext.py`（RuleOfTwo+能力授权，扩展 `loom.core.policy.Policy`）、`budget_ext.py`（DualBudget）、`kill_switch.py`、`journal.py` | 整体搬入 RSI 会重复造轮子；应用层应复用此内核 |
| loom-agent 无进化循环 | `src/loom_agent` 无 evolve/mutate/pareto/candidate/proposer 实现 | 应用层自改进是*新增*价值，不是搬迁既有功能 |
| 许可证方向 | loom 与 loom-code 均 Apache-2.0；loom-agent GPL-3.0-only；Apache→GPL 单向兼容 | 引擎随 RSI 进 GPL 应用侧会被 GPL 化，loom-code 无法宽松复用；引擎保持独立 Apache 包复用面最大 |
| 体量与性质 | 引擎 ~2766 行；scripts 116K + evidence 2.5M + bench 16M 多为 M4/R2 阴性研究资产；README examples 表未列 RSI 示例 | 研究性资产不应占据框架稳定 API |
| 现有可复用机制 | `loom.core.policy.Policy`（allow/deny/require_approval，单调 deny，精确 payload 审批）、`loom.workflow.validate`（稳定机器可读码）、`BudgetLedger`、`Journal`、`canonical_json/spec_hash`、`ExtensionRegistry`（trust/scope/permissions） | 边界 hook 可直接复用这些机制，无需新造治理栈 |

## 4. 外部检索结论（简述，详见小助手卡片）

- 已核实的 13 个主流系统中，**没有任何生产级 agent 运行时框架内置重进化循环**；主流是独立优化器库（gepa/DSPy/OpenEvolve/ShinkaEvolve/LangMem）、科研 harness（DGM/HGM）、平台功能或薄 CLI 入口（算法外置）。
- 耦合面收敛为"候选表示 + evaluate + trace/反馈"两方法（GEPAAdapter）——loom 的 journal 恰是理想 adapter 数据源，引擎天然可外置。
- 门禁归属有标准定论：OWASP AISVS 1.01 §9.2.5 要求自修改能力受**运行时强制、agent 不可更改或绕过**的边界约束。即审批/预算/journal/自修改边界必须留 loom，进化算法外置。
- 个人 agent 持续学习收益普遍偏阴性（MemPABench 等），且记忆写路径是已实锤的长期攻击面（SpAIware/Sleeper Poisoning）——应用层进化应默认关闭、opt-in、可审计可回滚。

## 5. 目标架构

### 5.1 三层职责

| 层 | 仓库/包 | 许可证 | 职责 | 不做 |
|---|---|---|---|---|
| 机制 | loom（`loom.workflow.governance` 新增） | Apache-2.0 | 自修改边界 hook、密封评测原语、防污染探针接口、journal/Policy/预算 | 不放进化策略、不放任务集 |
| 引擎 | loom-evolve（`import loom_evolve`） | Apache-2.0 | patch 代数、proposer、级联评测编排、Pareto/新颖性选择、archive 谱系、实验协议、证据 | 不自带治理强制（经 loom hook）、不持用户数据 |
| 决策 | loom-agent（应用层） | GPL-3.0 | 何时/学什么/用哪些数据、opt-in、晋升 UX、遗忘修剪、用户数据隔离 | 不重写治理机制（复用内核+loom hook） |

### 5.2 自修改边界 hook（机制，留 loom）

拟新增 `loom.workflow.governance`（草案接口，待评审）：

- `MutationPolicy`（frozen，host 配置，agent 不可改）：`immutable_fields`（宪法层）、`allowed_node_types`、`allowed_tools`、`param_bounds`、`structure_limits`、`sealed_markers`。
- `SpecBoundary`：
  - `check(spec, harness, patch) -> StaticValidation`：复用 `workflow.validate` + 宪法/白名单/防污染校验。
  - `submit(candidate, *, journal, budget, policy) -> Submission`：**先预留预算**→journal 记录提案→Policy 三态门禁（晋升走 `require_approval`）。
  - `promote(candidate_id, *, decided_by, approved, journal)`：具名人工审批，绝不自动晋升。
- `SealedEval`（任务无关机制）：`sealed_commitment`/`verify`、`sanitized_failure` 白名单、污染探针接口。

不变量：任何候选变更只能经 `SpecBoundary.submit` 进入运行态；绕过即被运行时拒绝。外置引擎的管辖权不随算法外移而丢失。

### 5.3 引擎 adapter（loom-evolve）

向 GEPA 两方法看齐：`evaluate(batch, candidate, capture_traces)` + `make_reflective_dataset(...)`，数据源为 loom journal/trace。未来可换用/对接 gepa、OpenEvolve 而不重写。

## 6. 备选方案对比

| 方案 | 优点 | 缺点 | 结论 |
|---|---|---|---|
| A 整体搬入 loom-agent | 框架变瘦；技术可行（loom-agent 已依赖 loom-runtime） | 引擎 GPL 化失去 loom-code 复用；与 loom-agent 内核重复；可复用能力埋进单一应用；仍背 18M 证据 | 不推荐 |
| B 维持现状 | 红线已满足；零迁移成本 | 框架背实验性阴性 harness+重证据；成熟度误导；个人 agent 价值未兑现 | 不推荐 |
| C 三层切分 | 与主流一致；引擎可复用生态；门禁留运行时；应用层兑现价值 | 三仓协调+独立发布节奏；hook API 需稳定 | **采纳** |

## 7. 后果与风险

- 正面：框架更精简、卖点（可重放/可门禁/有预算）更聚焦；引擎可被 loom-agent/loom-code 及外部复用；阴性证据按 research repo 惯例独立演进、保留不删。
- 负面/成本：三仓协调、版本摩擦、hook 公共接口稳定性责任。
- 风险与缓解：
  - 迁移期不得弱化任何硬门（先加 hook+测试，再迁引擎，最后删旧 extension）。
  - 许可证：loom-evolve 保持 Apache-2.0；严禁 GPL 片段混入 loom/loom-evolve；AI 重写代码须人类审查+溯源（ASF Generative Tooling Guidance）。
  - 用户数据：框架层评测只用合成/脱敏任务；用户数据只进 loom-agent 应用侧循环（GDPR 目的限定/最小化）。
- 反方（Letta/MemOS 学派：学习基础设施内置系统层）：其内置的是*状态/记忆管理*（loom journal 已覆盖），非 scaffold 进化算法；若需共享，可在 loom 加确定性写入/合并/版本化原语，仍不放进化策略。

## 8. 验收标准

- loom core 仍 <3000 行，且不 import `loom_evolve`。
- loom CI 在无 RSI 情况下全绿；`loom.workflow.governance` 有确定性测试（宪法字段拒改、调用前预留预算、晋升需具名人工、journal 篡改可检）。
- loom-evolve 零 key 示例（ScriptedModel）经 hook 跑通；真实模型路径 host 注入 key，绝不入 journal/代码。
- 阴性证据完整保留（移出核心≠删除）。
- docs 仓教程中英两版同步（公共 API 变更时，按 AGENTS.md）。

## 9. 参考

- 本仓：`docs/extensions/rsi.md`、`src/loom/extensions/rsi/`、`src/loom/core/policy.py`、`src/loom/workflow/validate.py`、`src/loom/extensions/registry.py`。
- loom-agent：`src/loom_agent/{memory,approvals,policy_ext,budget_ext,journal,kill_switch}.py`。
- 外部检索：小助手"RSI 架构归属深检报告"（2026-12-25，含 OWASP AISVS §9.2.5、GEPAAdapter、Letta/LangMem、许可证兼容性等来源）。

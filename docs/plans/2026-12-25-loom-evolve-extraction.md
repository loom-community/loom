# loom-evolve 抽取草案（2026-12-25）

状态：**草案，待评审**。本轮只产出文档，不移动代码、不提交、不推送、不改兄弟仓库、不碰服务器。
依据：`docs/design/loom-rsi-three-layer-split-20261225.md`（ADR，方案 C 三层切分）。
工作区：`/Users/shechengying/orca/workspaces/loom/dorado`（loom-runtime 0.0.11）。

## 0. 范围与成功判据

- 把 RSI 引擎从 `loom.extensions.rsi` 抽为独立 Apache-2.0 包 `loom-evolve`（`import loom_evolve`）；loom 只留治理机制 + 自修改边界 hook；研究资产随包归档（移出核心≠删除）。
- 成功判据：loom 无 RSI 仍全绿且 core <3000 行、不 import loom_evolve；loom-evolve 零 key 示例经 hook 跑通；阴性证据完整保留；硬门不被弱化。

## 1. 目标包结构（loom-evolve，新建仓库）

```
loom-evolve/
  pyproject.toml            # name=loom-evolve, Apache-2.0, py>=3.11, dep loom-runtime>=0.0.11,<0.1
  LICENSE                   # Apache-2.0
  README.md / README.zh-CN.md
  src/loom_evolve/
    __init__.py config.py genotype.py proposer.py governor.py evaluator.py
    selector.py archive.py ledger.py calibration.py experiment_stats.py
    real_client.py runner_adapter.py report.py experiment.py cli.py __main__.py
    suites/{protocols,tasks,builtin,sandbox,sealed}.py
    adapters/gepa.py        # GEPAAdapter 兼容：evaluate + make_reflective_dataset
  examples/rsi_spec_evolution.py
  scripts/                  # run_rsi_* / verify_rsi / rsi_checker / claude_code_baseline
  evidence/                 # rsi-r2* / rsi-r2-probe* / claude-code-baseline（阴性证据）
  tests/                    # 原 tests/extensions/rsi
  docs/                     # 原 docs/extensions/rsi.md
```

## 2. 模块迁移映射

| 现模块（`src/loom/extensions/rsi/`） | 去向 | 说明 |
|---|---|---|
| `genotype.py`：Candidate/PatchOp/apply_patch | `loom_evolve/genotype.py` | patch 代数留引擎 |
| `genotype.py`：`_CONSTITUTIONAL`/static_validate 强制 | **loom** `workflow/governance.py` | 宪法/白名单/防污染*机制*留运行时；实验 allow-list 由 host 配置 |
| `governor.py`：per-run 硬预算 | **loom** `BudgetLedger`（复用） | 不新造 |
| `governor.py`：实验级 caps/stop 条件 | `loom_evolve/governor.py` | 实验策略留引擎 |
| `evaluator.py`：sealed_commitment/sanitized_failure/白名单 context | **loom** `workflow/governance.py` `SealedEval` | 任务无关机制留运行时 |
| `evaluator.py`：CascadeEvaluator 编排 | `loom_evolve/evaluator.py` | 级联策略留引擎 |
| `proposer.py`：ProposalEngine/三模式/ScriptedModel | `loom_evolve/proposer.py` | `ProposalEngine.run` 改调 `SpecBoundary.submit`（先预留→journal→Policy） |
| `selector.py` | `loom_evolve/selector.py` | Pareto/新颖性 |
| `archive.py`：谱系/record_* | `loom_evolve/archive.py` | 关键事件经 loom `Journal`；`decide_promotion`→`SpecBoundary.promote` |
| `ledger.py`：哈希链断点 | `loom_evolve/ledger.py` | 实验断点续跑 |
| `config.py`/`calibration.py`/`experiment_stats.py`/`real_client.py`/`runner_adapter.py`/`report.py`/`experiment.py`/`cli.py`/`__main__.py` | `loom_evolve/` 同名 | real_client key 由 host 注入 |
| `suites/*`（含 sandbox/sealed） | `loom_evolve/suites/*` | 任务内容+沙箱留引擎 |
| `__init__.py:register` + entry-point | **删除**（loom 不再注册 rsi） | 引擎是独立优化器库，非框架内置 extension |
| `scripts/run_rsi_*` 等 14 个 | `loom-evolve/scripts/` | 研究 runner |
| `evidence/rsi-*`、`evidence/claude-code-baseline` | `loom-evolve/evidence/` | 阴性证据归档 |
| `tests/extensions/rsi/*`（11 个） | `loom-evolve/tests/` | 含 Linux-only 沙箱测试（macOS skip 保留） |
| `examples/rsi_spec_evolution.py` | `loom-evolve/examples/` | 零 key 示例 |
| `bench/` 中 RSI 相关部分 | `loom-evolve/bench/`（评审界定） | 通用 bench 留 loom |
| `docs/extensions/rsi.md` | `loom-evolve/docs/` + docs 仓教程 | 中英两版同步 |

## 3. 边界 hook 接口草案（loom 新增 `src/loom/workflow/governance.py`）

复用 `loom.core.policy.Policy`、`loom.workflow.validate`、`BudgetLedger`、`Journal`、`canonical_json`。**草案签名，待评审**：

```python
@dataclass(frozen=True)
class MutationPolicy:
    immutable_fields: frozenset[str]          # 宪法层，host 配置，agent 不可改
    allowed_node_types: frozenset[str]
    allowed_tools: frozenset[str]
    param_bounds: dict[str, tuple]
    structure_limits: StructureLimits
    sealed_markers: frozenset[str]

class SpecBoundary:
    def __init__(self, policy: MutationPolicy, *, journal: Journal,
                 budget: BudgetLedger, gate: Policy): ...
    def check(self, spec, harness, patch) -> StaticValidation: ...
    def submit(self, candidate, *, projected) -> Submission: ...   # 先预留→journal→Policy 三态
    def promote(self, candidate_id, *, decided_by: str, approved: bool, note=""): ...

class SealedEval:
    def commitment(self, files) -> str: ...
    def verify(self, files, expected) -> bool: ...
    def sanitized_failure(self, task, seed, output, result) -> dict: ...   # 仅 dev、白名单字段
```

不变量：候选只能经 `submit` 进入运行态；`promote` 必须具名人工；预算先预留后调用；journal 篡改可检。

## 4. 分阶段 PR 计划

- **PR-1（loom，机制）**：新增 `workflow/governance.py` + 确定性测试。暂不删 RSI。验证 core 行数、ruff、pytest。
- **PR-2（loom-evolve，新仓）**：脚手架 + 迁引擎模块；`ProposalEngine→SpecBoundary.submit`、`evaluator→SealedEval`、`archive.promote→SpecBoundary.promote`；迁 tests；零 key 示例绿；`adapters/gepa.py`。
- **PR-3（loom，清理）**：删 `loom.extensions.rsi` + entry-point + `rsi=[]` extra；迁出 scripts/evidence/bench/tests/examples；更新 CI（examples 循环去掉 rsi 示例，加 hook 冒烟）、README、docs；docs 仓教程中英同步。
- **PR-4（loom-agent，后续独立）**：应用层反思/固化循环，用 loom-evolve 引擎 + 自身内核；默认关闭、opt-in、用户数据隔离、遗忘修剪。

顺序约束：PR-1 绿 → PR-2 绿 → 才做 PR-3。迁移期 RSI 保持可用，硬门不弱化。

## 5. CI / README / docs 更新点

- `.github/workflows/ci.yml:23`：examples 循环 `examples/[0-9]*.py examples/rsi_spec_evolution.py` → 去掉 rsi 示例（迁往 loom-evolve CI）。
- `pyproject.toml:33-34`：删 `[project.entry-points."loom.extensions"] rsi`；删 `rsi = []` extra。
- README/README.zh-CN：examples 表（当前未列 RSI，确认无需删行）；extensions 章节若提及 RSI 改为指向 loom-evolve。
- docs 仓（loom-community/docs）：RSI 教程中英两版迁/改（公共 API 变更，按 AGENTS.md 必须同步）。
- `docs/design/README.md`：登记本 ADR。

## 6. 许可证与合规

- loom-evolve 保持 Apache-2.0；保留原始版权/许可头，新增 THIRD_PARTY_NOTICES（如引入外部代码）。
- 严禁 GPL 片段混入 loom/loom-evolve；loom-agent(GPL) 依赖 loom-evolve(Apache) 合法单向。
- AI 辅助重写须人类审查 + 溯源（ASF Generative Tooling Guidance）；凭据永不入 spec/state/journal/代码/提交。

## 7. 验收 / 验证命令

- loom：`uv run --extra dev pytest -q`、`uv run ruff check .`、core 行数 <3000、`LOOM_REAL_MODEL=0` 编号示例循环（无 rsi）。
- loom-evolve：`uv run --extra dev pytest -q`、`uv run ruff check .`、`LOOM_REAL_MODEL=0 PYTHONPATH=src python examples/rsi_spec_evolution.py`。
- hook 专项测试：宪法字段拒改、调用前预留预算、晋升需具名人工、journal 篡改可检、sealed commitment 校验、防污染探针拦截。
- 干净环境独立复跑（不采信执行者自报，按 AGENTS.md）。

## 8. 风险与回滚

- 三仓协调/版本摩擦：先机制后引擎再清理，PR-2 绿前不删旧 extension。
- 回滚：PR-3 可 revert 恢复 extension（git 历史保留）；证据只迁不删。
- 发布：loom-runtime 拟 0.0.11→0.0.12（新增公共 API）；改版本+`uv lock`+CHANGELOG→推 main→tag 触发 Trusted Publishing，**发布与 tag 须用户点头**。

## 9. 待评审开放问题

1. loom-evolve 仓库归属（`loom-community/loom-evolve`？）与 PyPI 名预留。
2. hook 落点：`loom.workflow.governance`（需 WorkflowSpec，倾向）vs `loom.core.governance`。
3. 是否保留薄 `loom.extensions.rsi` 兼容 shim（re-export loom_evolve + DeprecationWarning）还是硬删。
4. archive/ledger：复用 loom Journal/checkpoint 还是引擎自持谱系库（草案：谱系留引擎，关键事件经 loom Journal）。
5. bench 中 RSI 相关部分的精确边界。
6. 方法学补强（安慰剂臂/预算匹配基线/任务区分度清洗）放 PR-2 还是独立 PR。

# LOOM 调试与完善计划（2026-12-23）

工作区：`/Users/shechengying/orca/workspaces/loom/threadfin`（main @ `597302a`，loom-runtime 0.0.10）。
本轮只做调试与最小完善：不提交、不推送、不开 PR、不改兄弟仓库。

## 基线实测（本轮真实运行）

| 检查 | 命令 | 结果 |
|---|---|---|
| 依赖安装 | `uv sync --extra dev` | PyPI TLS 握手失败（网络受限）；`uv sync --extra dev --offline` 用本地缓存成功 |
| 全量测试 | `uv run --no-sync pytest -q` | **2 failed, 451 passed, 6 skipped**（616.84s） |
| Lint | `uv run --no-sync ruff check .` | All checks passed |
| 类型检查 | `uv run --no-sync pyright` | 0 errors, 59 warnings（均为既有 warning 级别配置） |
| 构建 | `uv build --offline` | sdist + wheel 0.0.10 构建成功 |
| 编号示例 + RSI | `LOOM_REAL_MODEL=0 PYTHONPATH=src uv run --no-sync python examples/[0-9]*.py` 及 `rsi_spec_evolution.py` | 11 个入口全部 exit 0 |
| 完整应用示例 | `LOOM_REAL_MODEL=0 ... python -m examples.deep_research_agent.research` / `examples.medical_assistant.medical_assistant` / `examples.sell_outreach_agent` | 3 个入口全部 exit 0 |
| 工程探针 | `PYTHONPATH=src uv run --no-sync python bench/engineering_suite.py` | PASS（replay/crash/budget/gate 4 probes） |
| GitHub | `gh issue list` / `gh pr list` | 无 open issue、无 open PR |
| CI | `gh run list --branch main` | HEAD（0.0.10 release）CI success |

### 环境限制（如实记录，不冒充通过）

- PyPI 直连被断（TLS handshake EOF）；本轮全部用 uv 本地缓存离线安装/构建。全新 venv 装 wheel 的发布验收无法联网复跑。
- 本机环境注入 `LOOM_MODEL_API_KEY` / `LOOM_MODEL_BASE_URL`（指向第三方网关），key 无效（真实调用返回 401）。真实 LLM 路径本轮不可验证；示例与测试一律以 `LOOM_REAL_MODEL=0` 脚本模式验收。
- 6 个 skip：RSI 沙箱测试 Linux-only（macOS host 无 unprivileged user namespaces，`tests/extensions/rsi/conftest.py` 显式 skip）+ sell 官方 API adapter 无 key 跳过。属预期环境跳过，非缺陷。
- `bench/ablation-v3` 分支 CI 失败：`bench/adapters/memory/common.py` FURB188、`formal_runner.py` RUF100 等 lint 错误。该文件只存在于 bench lane 分支，不在 main 工作区，本轮不修（不改其他 lane 的分支）。

## 未完成项与修复计划

### 1. medical_assistant 测试未强制脚本模式（真实失败）

- **证据**：全量 pytest 中 `tests/examples/test_medical_assistant.py::test_disclaimer_always_present` 失败，`openai.AuthenticationError: 401`，stdout 显示 `[model] real: ... @ sub2api.chengying-she.top`。该测试经 `answer()` → `build_model()` → `make_model()` 走自动选择：环境有 key 即真实模式。同目录 `test_deep_research_agent.py` 已用 `monkeypatch.setenv("LOOM_REAL_MODEL", "0")` 强制脚本模式。
- **目标**：测试符合 AGENTS.md「examples 零 key 必须能跑通」契约，在任意环境（有/无 key）下确定性通过。
- **步骤**：给 `test_disclaimer_always_present` 与 `test_budget_stop_is_structured`（同样构造模型）加 `monkeypatch.setenv("LOOM_REAL_MODEL", "0")`，对齐相邻测试的既有写法。不改 src。
- **验收**：带无效 key 的环境与 `LOOM_REAL_MODEL=0` 下 `pytest tests/examples/test_medical_assistant.py` 全过。
- **风险**：低；仅测试隔离环境变量，不改产品语义。

### 2. 硬杀崩溃恢复测试存在竞态（真实失败，可复现机制）

- **证据**：全量 pytest 中 `tests/workflow/test_checkpoint_recovery.py::test_subprocess_hard_kill_resumes_from_checkpoint_without_rerunning_done_node` 失败；单独跑通过。测试只等 `crash.jsonl` 出现且 deadline 固定 3s；高负载下子进程（macOS spawn + import loom）可能 3s 内未完成首节点，kill 落在 checkpoint 之前。已用最小脚本复现：提前 kill 后 `calls.txt` 不存在 → `FileNotFoundError`，与全量失败一致。
- **目标**：测试只在「首节点 checkpoint 已持久化」这一确定前置条件下 kill，任意负载下确定通过；契约断言（resume 完成、`first` 恰好执行一次）不变。
- **步骤**：等待条件改为 `crash.jsonl` 中存在 `done` 包含 `"first"` 的完整快照行；deadline 放宽到 30s 并在超时/子进程早退时显式 fail；kill 后 `join` 并断言 exitcode 为 SIGKILL（-9）。不改 src。
- **验收**：单测通过；CPU 满载压力下重复跑通过；全量 pytest 不再出现该失败。
- **风险**：低；等待条件更严格可能拉长极端慢环境下的用时，但语义断言不变。

### 3. CI 未实跑三个完整应用示例（违反仓库约定）

- **证据**：AGENTS.md 明确「新增非编号入口（如完整应用目录 `examples/<name>_agent/`）要显式加进 CI 实跑」；`.github/workflows/ci.yml` 的 examples 循环只覆盖 `examples/[0-9]*.py` 与 `rsi_spec_evolution.py`，未覆盖 `deep_research_agent` / `medical_assistant` / `sell_outreach_agent`。
- **目标**：CI 零 key 实跑三个应用入口，兑现仓库约定。
- **步骤**：在 ci.yml examples 步骤追加三条 `LOOM_REAL_MODEL=0 PYTHONPATH=src uv run python -m ...`。三者已验证可离线降级（deep_research 搜索失败返回空源并出 "No sources" 报告；medical 用本地知识库；sell 默认 fixture 零网络）。
- **验收**：本地按 CI 同样命令三条全部 exit 0；workflow YAML 可被 `yaml.safe_load` 解析。推送后 CI 实跑由主线验证（本轮不推送）。
- **风险**：低；deep_research 在 CI 网络受限时走空源路径，仍确定性完成。

### 4. README 安装命令钉死过期版本（文档缺陷）

- **证据**：`README.md:40` 写 `pip install loom-runtime==0.0.5`，当前版本 0.0.10（pyproject/CHANGELOG）；中文版与英文其余段落均为不钉版本的 `pip install loom-runtime`。
- **目标**：英文 quickstart 与中文版一致，不再随发布过期。
- **步骤**：改为 `pip install loom-runtime`。
- **验收**：中英 README 安装命令一致。
- **风险**：无。

## 明确不做（及原因）

- bench/ablation-v3 分支 lint 失败：文件不在本工作区，属其他 lane，不越界。
- pyright 59 个 warning：既有配置为 warning 级（basic 模式），非本轮回归，不顺手重构。
- 真实 LLM / 全新 venv 发布验收：环境 key 无效 + PyPI 断网，无法真实验证，如实记录。
- docs 兄弟仓同步：本轮无新功能/公共 API/example 语义变化（仅测试、CI、README 修正），且任务禁止修改兄弟仓库。

## 实施结果（实测回填）

- 修复 1–4 全部实施，改动仅 4 个文件（`tests/examples/test_medical_assistant.py`、
  `tests/workflow/test_checkpoint_recovery.py`、`.github/workflows/ci.yml`、`README.md`），
  未改 `src/loom/`，未提交/推送。
- 复跑（均为本轮真实运行）：
  - `uv run --no-sync pytest tests/examples/test_medical_assistant.py tests/workflow/test_checkpoint_recovery.py -q`：**10 passed**（环境仍注入无效 key，测试已确定性隔离）。
  - 压力复跑：12 个 CPU 忙循环进程下，硬杀崩溃恢复测试连跑 3 次均 **1 passed**。
  - `uv run --no-sync pytest -q`：**453 passed, 6 skipped, 0 failed**（29.76s；基线那轮 616s 系机器高负载，也解释了竞态失败只在全量跑出现）。
  - `uv run --no-sync ruff check .`：**All checks passed**。
  - CI 同款命令实跑三个应用入口（`LOOM_REAL_MODEL=0 PYTHONPATH=src uv run python -m ...`）：全部 **exit 0**；两个 workflow YAML `yaml.safe_load` 解析通过。
  - `uv build --offline`：sdist + wheel 构建成功（修复前后均可构建，src 未变）。
- 未完成项（原因见「明确不做」）：bench lane 分支 lint、真实 LLM 路径验证、全新 venv 联网发布验收、pyright 既有 warnings。

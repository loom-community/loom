# AGENTS.md — LOOM 项目记忆

给在本仓库工作的所有 agent（Claude Code / DeepSeek Harness / 其他执行者）的长期约定。
改代码前先读本文件；约定变化时同步更新本文件。

## 项目定位

- LOOM = 极简可扩展的 Agent 运行时（warp=确定性 workflow，weft=agent 运行），
  差异化：可重放（journal）、可门禁（policy 审批）、有预算（hard budget）。
- PyPI 包 `loom-runtime`，`import loom`，Python >=3.11，Apache-2.0。
- 组织 loom-community：`loom`（本仓，框架）、`loom-code`（Rust coding agent）、
  `loom-agent`（多端 personal agent，GPL-3.0）、`docs`（全部工具教程站）。

## 架构红线（CI 强制）

- `src/loom/core` 总行数 < 3000；运行时依赖只能是 `pydantic>=2.5`、`ddgs>=9.0` + `openai>=1.30`。
- Core 不 import extensions。RSI 进化引擎已迁出到独立项目 loom-evolve（包 `loom_evolve`，依赖 loom-runtime）；
  本仓保留治理机制：`loom.workflow.governance` 自修改边界（`SpecBoundary`/`SealedEval`，
  运行时强制、agent 不可绕过）。候选晋升必须人工审批，绝不自动晋升/自动部署。
- 凭据永不进入 spec/state/journal/代码/日志/提交。
- 预算参数可选：不传 = 不限额只记账，传了 = 硬门。

## Examples 约定

- examples 是可执行规格：每个示例零 key 必须能跑通（ScriptedModel 固定流程），
  配了环境变量（`LOOM_MODEL_API_KEY`/`OPENAI_API_KEY`，可选
  `LOOM_MODEL_BASE_URL`/`LOOM_MODEL`）才用真实 LLM API；
  `LOOM_REAL_MODEL=0` 强制脚本模式（CI 用），`=1` 要求真实配置、缺 key 明确报错。
  启动打印模式行，绝不打印 key。禁止硬编码任何机器上的 env 文件路径。
- **新增或修改 example 时必须同步：**
  1. `.github/workflows/ci.yml` 的 examples 实跑步骤——编号示例
     （`examples/[0-9]*.py`）已由循环覆盖，
     新增非编号入口（如完整应用目录 `examples/<name>_agent/`）要显式加进 CI 实跑；
  2. 根 README 的 examples 表格；
  3. docs 仓（loom-community/docs）对应教程页（见下）。
- 完整应用型示例（`deep_research_agent` / `medical_assistant` /
  `sell_outreach_agent`）统一范式：单主模块 + `__init__.py` + README + fixture，
  管线写在 docstring，工具 `@tool(side_effect="read")`，Budget + journal 收尾，
  模型不可用时有确定性 fallback。

## Docs 同步约定

- 教程文档在独立仓 **loom-community/docs**（https://loom-community.github.io/docs/，
  中英双语），本仓只保留 `docs/design/` 内部设计文档。
- **新增功能、改公共 API、加/改 example、改预设或扩展启用方式时，必须同步修改
  docs 仓对应教程**（中英两版都要），不要只改本仓 README 就算完。
- docs 不写未发布/未实现的功能；数字（测试数、版本、benchmark）以实测为准，
  探索性结果如实标注，不夸大。

## 开发与验收流程

- 并行开发用独立 lane 分支 + 独立 worktree，一条线一个分支；
  不直接推 main，完成并验收后由主线合并、删分支。
- 执行者自报不算验收：合并前在干净环境独立复跑
  `uv run --extra dev pytest -q` + `uv run ruff check .` + 相关 example 实跑。
- 测试照契约写，不照实现写：断言语义终值（如账本 used/reserved 终值、
  审批后参数一致、崩溃恢复不重复副作用），不许硬编码假指标。
- 自动返工上限 2 轮；两轮未收敛停下来请用户定（接管或破例第 3 轮）。
- 发布：改版本号（pyproject）+ `uv lock` + CHANGELOG → 推 main → 打 tag `vX.Y.Z`
  触发 Trusted Publishing（attestations 关闭，勿擅自打开）→ 核 PyPI 与全新 venv 安装。
  发布与打 tag 须用户点头。

## 安全与合规

- sell 相关示例默认 fake backend，不碰 sell 生产、不发真实邮件；
  真实发送须人工逐封确认收件人与文案，带退订与抑制名单。
- 密钥只走环境变量/安全存储，不写进聊天、文件、前端、提交。

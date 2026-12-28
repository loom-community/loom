# LOOM

<p align="center"><img src="docs/design/loom-icon.png" width="120" alt="LOOM logo"></p>

[English](README.md) | [简体中文](README.zh-CN.md)

**LOOM — Loop Orchestration & Operations Management（循环编排与运行管理）。**

**可重放、可门禁、有预算的治理型 Agent。**

LOOM 是一个极简可扩展的 Agent 运行时，像织机一样把 Agent 编织进工作流。

经线是确定性的 workflow 结构，纬线是 Agent 运行：极小核心 loop、可编排的确定性流程、开箱即用的 harness 预设、MCP/Skills 扩展与可视化 Studio。每一次运行都**可重放、可门禁、有预算**。

## 为什么做它

生产级 Agent 的难点不在一次模型调用，而在它周围的一切：长任务崩溃后能恢复、写操作未经批准绝不执行、token 预算不能悄悄爆掉、出问题时轨迹能在 CI 里重放。多数框架为 demo 优化，LOOM 为这些工程保证优化，同时核心小到一个下午能读完。

## 设计原则

- **可重放（Replayable）**：journal 记录全部非确定性事件（模型输出、工具结果、人工决定、时钟、ID），重放逐字节一致，可进 CI 与 eval。
- **可门禁（Gated）**：代码层 Policy 返回 Allow / Deny / RequireApproval；审批展示的是已校验参数——你批准的正是将要执行的。Prompt 永远不是安全边界。
- **有预算（Budgeted）**：步数、token、费用、墙钟、单工具调用的硬上限由调用方声明；超限结构化终止且可续跑，内核不藏小上限。
- **极小核心、分层生长**：Core 控制在 3000 行内，运行时依赖只有 Pydantic、DDGS 与 OpenAI 官方 SDK；编排、预设、MCP/Skills、Studio 都是上层，不进 loop。
- **一个 IR、三个入口**：代码 Builder、可视化画布、预设产出同一份 WorkflowSpec；布局不影响语义 hash，工作流像代码一样进 git 与 CI。

## 架构

| 层 | 职责 |
| --- | --- |
| `loom.core` | async Agent loop、类型化 Tool 契约、事件流、Policy 门禁、Budget 账本、journal/checkpoint、deferred 审批、replay/fork、Model 窄协议。 |
| `loom.workflow` | WorkflowSpec IR、静态校验、确定性 Runner、节点级 checkpoint、暂停恢复、Builder API 与代码导出。 |
| `loom.workflow.governance` | 运行时强制的自修改边界：`SpecBoundary`、`MutationPolicy`、`SealedEval`。候选 spec 必须通过校验、预算预留、journal 记录，并由具名人工晋升。 |
| `loom.harness` | 开箱预设（`simple_agent`、`deep_agent`、`coding_agent`、`research_agent`）与治理范式（`react_agent`、`plan_execute_agent`、`reflexion_agent`、`debate_agent`）。 |
| `loom.extensions` | MCP client/server、Skills（`SKILL.md`）加载、外部工具三级信任与 hash 锁定、受治理的多智能体团队。已完成 P1。 |
| Studio | WorkflowSpec 可视化编辑/调试：AST 导入已有 Python Agent 代码、拖拽编排、导出可运行 Python 脚本。已完成。 |

## 快速开始

需要 Python 3.11 或更新。直接安装已发布的 PyPI 包：

```bash
pip install loom-runtime
```

从源码开发：

```bash
git clone https://github.com/loom-community/loom.git
cd loom
uv sync --extra dev
uv run python examples/01_hello_agent.py   # 零 key，确定性 ScriptedModel
uv run --extra dev pytest -x -q
```

### 示例模型环境变量

示例使用 `LOOM_MODEL_API_KEY`（或 `OPENAI_API_KEY`）连接 OpenAI-compatible 模型。`LOOM_REAL_MODEL` 未设置或为空时，非空 key 自动选择真实模式，没有 key 则使用确定性的 `ScriptedModel`；`LOOM_REAL_MODEL=0` 强制脚本模式，`=1` 要求 key，其他值报错。`LOOM_MODEL_API_KEY` 优先。可选 `LOOM_MODEL_BASE_URL` 与 `LOOM_MODEL` 指定端点和模型。启动模式行只显示模型名与主机，绝不显示凭据。

| 变量 | 必填 | 默认 | 示例 |
| --- | --- | --- | --- |
| `LOOM_MODEL_API_KEY` | 真实模式时 | 未设置 | `LOOM_MODEL_API_KEY=sk-...` |
| `OPENAI_API_KEY` | 备用 key | 未设置 | `OPENAI_API_KEY=sk-...` |
| `LOOM_REAL_MODEL` | 否 | 按 key 自动选择 | `LOOM_REAL_MODEL=0` |
| `LOOM_MODEL_BASE_URL` | 否 | `https://api.openai.com/v1` | `LOOM_MODEL_BASE_URL=https://api.example/v1` |
| `LOOM_MODEL` | 否 | `gpt-4o-mini` | `LOOM_MODEL=my-model` |

```bash
LOOM_MODEL_API_KEY=sk-... uv run python examples/01_hello_agent.py
```

示例 05 与 06 不使用 LLM；06 的子进程演示强制脚本模式。

最小 Agent：

```python
from loom import Budget, ScriptedModel, simple_agent, tool

@tool(side_effect="read")
async def search(query: str) -> list[str]:
    """Return a small set of search results."""
    return [f"result for {query}"]

agent = simple_agent(model=ScriptedModel([...]), tools=[search],
                     budget=Budget(tokens=20_000, steps=10))
result = await agent.run("查一下 LOOM 框架的设计要点")
```

### 代码内模型配置

预设（`loom.harness` 的 `simple_agent`、`deep_agent`、`research_agent`、
`coding_agent`）与 `OpenAICompatibleModel` 支持直接传入 `api_key`、`base_url`、
`model`，无需环境变量：

```python
from loom.harness import simple_agent

agent = simple_agent(model="gpt-4o-mini", api_key="sk-your-key",
                     base_url="https://api.openai.com/v1")
agent = simple_agent()  # 环境变量回退：LOOM_MODEL_API_KEY / OPENAI_API_KEY、
                        # LOOM_MODEL_BASE_URL、LOOM_MODEL
```

显式参数优先；未传的字段逐项回退环境变量（`LOOM_MODEL_API_KEY` 优先于
`OPENAI_API_KEY`，其次 `LOOM_MODEL_BASE_URL`、`LOOM_MODEL`），再回退默认值
`https://api.openai.com/v1` / `gpt-4o-mini`。传入模型实例（如 `ScriptedModel`）
的用法完全不变；实例与 `api_key`/`base_url` 同时传入会明确报错，任何来源都
没有 key 时构建真实模型 agent 也会给出清晰错误。key 绝不写入 journal 或日志。
`OpenAICompatibleModel.from_env()` 继续可用。

### 运行 Studio

Studio 是同一份 WorkflowSpec 的可视化入口。先在仓库根目录启动本地 API，再启动画布：

```bash
uv run --extra studio uvicorn loom.studio.server.app:app --port 8765
cd studio/web && npm install && npm run dev   # http://localhost:5173
```

`examples/06_studio_roundtrip.py` 在零 key 条件下走完导入、编辑、导出与独立执行。

### Agent 范式预设

所有预设共用核心 loop 的 journal、policy 门禁与用量账本。选择能让运行可审计的最小语义：

审批停驻可在范式边界续跑：用返回的 pause token 调用 `resume()`，继续完整的计划、反思或辩论控制循环。第二次审批停驻返回新的 token；终态结果会清空续跑状态，此后再 resume 或 token 不匹配会显式报错。拒绝仍然可审计，并以明确的停止原因结束。

| 预设 | 何时使用 | 相比 `simple_agent` | 代价 |
| --- | --- | --- | --- |
| `simple_agent` | 直接的模型/工具循环足够 | 隐式循环、最少中间件 | 最低 |
| `react_agent` | 需要显式 thought/action/observation 轨迹 | 增加显式轨迹与硬 `max_steps` | 更多 journal 事件 |
| `plan_execute_agent` | 任务适合先批准多步计划 | 增加计划版本、步骤状态、审批与有界重规划 | 规划轮次与状态 |
| `reflexion_agent` | 结果需要评估驱动的重试 | 在两次尝试之间加入评估与反思上下文 | 额外尝试与预算 |
| `debate_agent` | 决策需要多视角 | 增加有界视角轮次与 journaled 主持人裁决 | 多次模型调用 |

短、低风险任务用 `simple_agent`；当某个范式额外的审计或收敛契约值回额外轮次与账本用量时再选它。零 key 确定性演示见 `examples/10_agent_paradigms.py`。

第四个范式是 `debate_agent` 而不是 `tree_search_agent`：辩论复用已有的受治理循环，轮次与裁决边界清晰，容易做确定性测试；树搜索需要新的分支状态隔离、打分与回溯语义，不适配当前 loop 状态模型。该理由同样同步到外部 `loom-community/docs` 的 harness 文档。

Examples 是可执行规格，先于框架实现编写：

- `examples/01_hello_agent.py` — 极小核心、Tool 契约、预算终止。
- `examples/02_approval_agent.py` — 确定性的写工具审批：停驻、批准、续跑；拒绝后改道。
- `examples/03_research_workflow.py` — Builder 编排：并行汇聚、gate 重试、人工确认；JSON spec 同 hash。
- `examples/04_deep_agent_task.py` — 已完成的 P1 deep-agent 预设：确定性规划与文件系统记忆。
- `examples/05_mcp_and_skills.py` — 已完成的 P1 MCP/Skills 发现、信任与沙箱示例。
- `examples/06_studio_roundtrip.py` — 已完成的 Studio 导入、编辑、导出与独立执行往返。
- `examples/07_sell_outreach.py` — sell outreach agent 的薄入口（定向来源发现与草稿准备）。
- `examples/08_deep_agent_middleware.py` — deep-agent 中间件栈（规划、文件系统记忆、摘要压缩、子 agent）的离线证据。
- `examples/09_harness_extensions.py` — 零 key 在 harness 上挂载 MCP 与 Skills，带审批与 journal 证据。
- `examples/10_agent_paradigms.py` — ReAct、plan-execute、reflexion、debate 四种范式的确定性运行。
- `examples/11_multiagent_team.py` — 零 key 多智能体团队：supervisor 委派、对等 handoff、顺序流水线、并行汇聚，共享预算与 journal。
- `examples/deep_research_agent/` — 已完成的深度研究 demo，使用本地知识夹具。
- `examples/medical_assistant/` — 已完成的医疗助手 demo，使用本地知识库与安全边界。
- `examples/sell_outreach_agent/` — 定向来源发现与 KOL/产品情报，草稿准备受合规门禁；零 key 夹具模式、可选 ddgs 搜索、官方 API 适配协议。

### 在 harness 中启用 MCP 与 Skills

扩展通过 `extensions=` 参数增量挂载，已有的 `tools=` 调用保持有效。需要单个工具时用 `extension_to_tool` 转换发现的 MCP 工具或加载的 Skill，也可以直接传扩展对象：

```python
from loom import ScriptedModel, simple_agent
from loom.extensions import extension_to_tool

agent = simple_agent(model=ScriptedModel([...]), extensions=[extension])
```

外部扩展一律视为不可信并受审批门禁。MCP 描述 hash 与 Skill 内容/脚本 pin 在执行前校验；pin 变化需要重新审批。Skill 只在被调用时披露正文，脚本继续走配置的沙箱。

### 多智能体团队（extension）

`loom.extensions.multiagent` 在不改动 core 的前提下提供四种受治理团队形态：
`supervisor_team`（orchestrator-workers，经 `delegate_<worker>` 工具委派）、
`handoff_team`（swarm 式对等路由，经 `transfer_to_<peer>`）、
`pipeline_team`（顺序阶段）、`parallel_team`（并发分工 + reducer/judge 汇聚）。
每个团队共享一个硬预算账本（worker 用量精确记账一次）和一个 append-only journal；
worker 默认只读，仅 `supervisor_team(read_only=False)` 可触达写工具，且走正常审批停驻/续跑契约。

```python
from loom import Budget, ScriptedModel
from loom.extensions.multiagent import AgentSpec, supervisor_team

researcher = AgentSpec(name="researcher", model=ScriptedModel(["findings"]))
lead = AgentSpec(name="lead", model=ScriptedModel([
    {"tool_call": {"name": "delegate_researcher", "arguments": {"task": "look up X"}}},
    "synthesis",
]))
team = supervisor_team(supervisor=lead, workers=[researcher], budget=Budget(steps=12))
result = await team.run("answer X")
```

### 自修改边界

`loom.workflow.governance` 是让自我改进保持受治理的机制。候选 `WorkflowSpec` 必须通过 `SpecBoundary`：静态校验、拒绝修改不可变字段、调用前预留预算、提交进 journal，并由具名人工审批者晋升。`SealedEval` 让评测任务对候选保持密封。不可变字段、白名单与边界由宿主通过 `MutationPolicy` 提供，Agent 不能修改或绕过。

进化算法刻意放在运行时之外：它们位于 [`loom-evolve`](https://github.com/loom-community/loom-evolve)，只能通过该边界提交候选。绝不自动晋升、自动部署。

## 文档

双语文档发布在 [LOOM 文档站](https://loom-community.github.io/docs/)，从[中文快速开始](https://loom-community.github.io/docs/zh/quickstart/)或 [English quickstart](https://loom-community.github.io/docs/quickstart/) 开始。

当前发布版本：PyPI 上的 `loom-runtime` 0.0.13。评测报告见[外部 harness 结果](bench/EXTERNAL-RESULTS.md)、[对抗治理结果](bench/ADVERSARIAL-RESULTS.md)与[中间件消融结果](bench/ABLATION-RESULTS.md)；预注册方法见 [bench/PREREGISTRATION.md](bench/PREREGISTRATION.md)。

## 生态

- [`loom-runtime`](https://pypi.org/project/loom-runtime/) —— 极简可扩展运行时，安装 `pip install loom-runtime`，导入名为 `loom`。
- [`loom-code`](https://github.com/loom-community/loom-code) —— 治理型 Rust coding agent。v0.1.1 GitHub Release 提供 macOS（dmg）、Windows（NSIS）、Linux（deb/tar.gz）安装包与裸二进制及 SHA256SUMS（未签名、未公证）。
- [`loom-agent`](https://github.com/loom-community/loom-agent) —— 带 LOOM 治理内核的多端 personal agent，仍在开发中。
- [`loom-evolve`](https://github.com/loom-community/loom-evolve) —— 受治理的 scaffold 进化引擎（RSI 实验），放在运行时之外；实验性质，阴性结果如实保留。
- [`loomia`](https://github.com/loom-community/loomia) 与 [`loomia-train`](https://github.com/loom-community/loomia-train) —— 手写微型 LLM 教学双仓：模型本体与训练配套。
- [`docs`](https://loom-community.github.io/docs/) —— 生态的双语教程站。

设计文档（中文）在 [`docs/design/`](docs/design/)：PRD、完整设计、WorkflowSpec IR、评测计划、开发计划。

## 状态与路线图

- **P0 Core + Workflow** — 已完成：Example 1–3、崩溃恢复和 100 次 replay 检查均通过。
- **P1 Harness + 扩展** — 已完成：预设、MCP/Skills、三级信任、深度研究和医疗 demo，以及人工确认发送验证。
- **Studio** — 已完成：AST 导入、画布编排、脚本导出和往返示例。
- **治理边界** — 已完成：`loom.workflow.governance` 在运行时强制自修改边界，RSI 引擎已迁出到 `loom-evolve`。
- **P3 发布** — `loom-runtime` 0.0.13 已发布到 PyPI（`import loom`），并完成预注册的主流 harness 对比。

## 参与贡献

先读 [CONTRIBUTING.md](CONTRIBUTING.md)，跑通测试，并守住核心体量：新能力默认放 loop 之上的层，除非有 Example 证明它必须在里面。

## 设计参考与致谢

LOOM 是在研究优秀开源 Agent 项目如何解决同类问题之后从零设计的：借鉴思想，
不复制代码。值得点名的师承：

- [pi](https://github.com/badlogic/pi-mono)——骨架老师：极小 agent core、
  扩展优先、append-only 轨迹日志、steering/follow-up 队列。LOOM 把 core
  保持小也是同一个理由：读者应该能读完它，然后自己手写一个 harness。
- [deepagents](https://github.com/langchain-ai/deepagents)——能力清单老师：
  规划、文件系统记忆、子代理、上下文压缩/卸载作为 harness 中间件。LOOM 把
  同一份清单实现为带治理的中间件，而不是在更大框架之上做组装。
- [LangGraph](https://github.com/langchain-ai/langgraph)——workflow 状态的
  checkpoint 与时间旅行；LOOM 在幂等恢复上走得更远（写意图无结果时绝不
  静默重跑）。
- [Dify](https://github.com/langgenius/dify)——可视化拖拽搭建工作流；LOOM
  Studio 编辑的与代码 Builder 产出的是同一份 WorkflowSpec，画布是入口，
  不是第二套运行时。
- [smolagents](https://github.com/huggingface/smolagents) 与
  [OpenAI Agents SDK](https://github.com/openai/openai-agents-python)——
  证明小表面也能有能力；两者都在我们的
  [外部 harness 对比](bench/EXTERNAL-RESULTS.md) 里。
- 拥抱协议而非重复造轮子：工具用 [MCP](https://modelcontextprotocol.io/)，
  经验打包用 Agent Skills（`SKILL.md`），模型适配用 OpenAI 官方 SDK。

LOOM 的不同之处在治理层——这些项目把治理留给应用层，LOOM 把可重放 journal、
代码强制的审批门禁、硬预算做成内核语义，而不是外挂。

## 许可证

Apache-2.0 © Maxime SHE，见 [LICENSE](LICENSE)。

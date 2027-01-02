# LOOM WorkflowSpec IR 完整设计方案

日期：2026-12-12。状态：设计定版稿，未开始编码。
上位文档：《Agent 框架设计：极简 Core + Workflow 编排 + Harness 预设 + 扩展 + 可视化》（agent-framework-design-20261212.md）。
项目：LOOM，包名 `loomai`，`import loom`。

---

## 0. 一句话定义

WorkflowSpec IR 是 LOOM 的中间表示（Intermediate Representation）：代码 Builder、Studio 画布、Harness 预设三者产出的同一种可序列化规格，由同一个确定性 Runner 执行。它是全系统的枢纽——所有入口编译到它，所有运行从它出发，所有轨迹以它的节点为坐标。

```
Python Builder ──┐
Studio 画布 ─────┼──▶ WorkflowSpec (JSON, 版本化, 可 diff) ──▶ Runner ──▶ Journal/Trajectory
预设/模板 ───────┘            ▲                                  │
                             └── 代码导出（IR → Builder 代码）◀──┘ fork/replay
```

## 1. 设计目标与非目标

### 1.1 目标

1. **单一真相源**：语义只存在于 IR。画布不发明语义，代码不绕过语义；两边产出的 spec 字节级等价（canonical JSON）。
2. **可序列化、可版本化、可 diff**：spec 是纯 JSON，能进 git、能 code review、能签名、能 hash。运行记录绑定 spec_hash，任何一次运行都能回答「跑的是哪一版图」。
3. **确定性执行**：给定 spec + 输入 + journal 中记录的非确定事件（LLM 输出、工具结果、人工决定、时钟），重放结果逐字节一致。
4. **静态可验证**：运行前完成图结构、类型、预算、权限的全部静态检查；错误在 build 期暴露，不在生产运行中途暴露。
5. **安全边界内建**：spec 里没有任意代码。代码能力通过注册表按名引用（rule 函数、工具、agent 预设），spec 只能组合已被审查过的积木。
6. **渐进复杂度**：最小 spec 只有一个节点；简单线性流不需要理解状态机；复杂编排（并行、循环、人工审批、子工作流）是增量加的字段，不是另一套 API。

### 1.2 非目标

- 不做通用编程语言：条件表达式是受限子集（见 §7），复杂逻辑写 rule 节点的 Python 函数。
- 不做分布式调度器：Runner 是单进程确定性运行时；跨进程靠 checkpoint+token 恢复（见 §11），不做任务分发、抢占、公平调度。需要 Temporal 级耐久执行时，IR 可被编译/适配到外部引擎，但不内建。
- 不做数据管道 ETL：状态是控制流状态，不是大数据载体；大对象走 artifact 引用（见 §6.4）。
- 不兼容 LangGraph/Dify 的图格式：提供导入转换器是 P2 之后的事，IR 本身不为兼容妥协。

## 2. 设计原则

1. **语义与表现分离**：画布坐标、颜色、分组存独立 Layout 文档（§13），永不进 spec。spec diff 只反映语义变化。
2. **声明式优先，命令式兜底**：路由、重试、预算、审批都是声明字段；只有 rule/agent 节点内部是命令式代码，且被注册表边界包住。
3. **显式优于隐式**：节点读写哪些状态字段必须声明；并行合并必须声明 reducer；循环必须声明最大轮次。没有隐式全局变量池（与 Dify 的根本区别）。
4. **失败是数据**：错误、暂停、审批、预算耗尽都是结构化状态进 journal，不是异常穿越进程。Runner 的每一步都可恢复。
5. **小核心，扩展节点**：内建节点类型固定 10 种；新能力通过扩展注册新节点类型（带 schema），不改 IR 核心字段。
6. **向前兼容**：spec_version 整数版本 + 两段式导入（先迁移后校验）；未知字段默认拒绝（fail-closed），扩展字段走 `x-` 前缀命名空间。

## 3. 四种文档的边界

系统里有四种数据，严格分离，不许混装：

| 文档 | 内容 | 生命周期 | 存储 |
|---|---|---|---|
| **WorkflowSpec** | 图语义：节点、边、状态 schema、预算、策略引用 | 版本化，进 git | 文件/DB，hash 寻址 |
| **Layout** | 画布坐标、折叠、颜色、注释 | 随编辑变化 | 与 spec 分开存，弱一致 |
| **RunState** | 一次运行的状态快照 + 节点激活状态 | 运行期 | checkpoint 存储 |
| **Journal** | append-only 事件流（轨迹真相源） | 运行后只读 | JSONL/DB，seq 单调 |

混装的教训：Dify DSL 把坐标与语义耦合，spec 无法干净 diff；LangGraph 把运行状态与图定义耦合在同一对象里，无法跨进程恢复。LOOM 四者分离。

## 4. WorkflowSpec 顶层结构

```python
class WorkflowSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_version: int = 1                 # IR 版本，整数递增
    name: str                             # ^[a-z][a-z0-9_-]{0,63}$
    description: str = ""
    metadata: SpecMetadata = ...          # 作者、标签、来源（builder/studio/import）
    inputs: dict[str, FieldSpec] = {}     # 工作流入参 schema
    outputs: dict[str, FieldSpec] = {}    # 工作流出参 schema（从 state 投影）
    state: dict[str, StateField] = {}     # 状态字段声明（见 §6）
    nodes: list[NodeSpec]                 # 至少 1 个
    edges: list[EdgeSpec] = []
    entry: str                            # 入口节点 id
    budget: BudgetSpec | None = None      # 全局预算（见 §10）
    policy: PolicyRef | None = None       # 默认策略引用
    extensions: list[ExtensionRef] = []   # 依赖的扩展及版本/hash 锁定
```

```python
class SpecMetadata(BaseModel):
    author: str | None = None
    tags: list[str] = []
    origin: Literal["builder", "studio", "import", "preset"] = "builder"
    created_from: str | None = None       # 模板/父 spec 的 hash（fork 血统）
```

要点：

- `entry` 显式声明，不靠「没有入边的节点」推断（推断在回边存在时歧义）。
- 没有显式 `end` 节点：无出边且已完成的节点即终点；工作流完成条件见 §9.2。
- `inputs` 与 `state` 分离：inputs 是外部契约，运行开始时校验后写入 state 的同名字段（或经 `input_map` 投影）；outputs 是 state 到外部契约的投影。内部状态字段可以比对外契约多。

## 5. 节点模型

### 5.1 通用字段

节点是 discriminated union，以 `type` 为判别字段，每种类型有自己的 config schema，静态校验按类型分派：

```python
class NodeBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str                               # ^[a-z][a-z0-9_]{0,63}$，图内唯一
    type: str                             # 判别字段
    label: str = ""                       # 展示名（画布/轨迹），不参与语义
    inputs: dict[str, ValueRef] = {}      # 输入映射（见 §6.3）
    outputs: dict[str, str] = {}          # 输出映射：节点输出字段 -> state 字段
    reads: list[str] = []                 # 声明读取的 state 字段（可由 inputs 推导时省略）
    writes: list[str] = []                # 声明写入的 state 字段（由 outputs 推导，显式时校验一致）
    retry: RetryPolicy | None = None
    timeout_s: float | None = None
    on_error: ErrorPolicy = ErrorPolicy(mode="fail")
    budget: BudgetSpec | None = None      # 节点级预算（agent/llm 节点有意义）
    policy: PolicyRef | None = None       # 节点级策略覆盖（只能收紧）
    when: str | None = None               # 节点级前置条件表达式，为假则跳过（skip 语义见 §9.4）
```

### 5.2 十种内建节点

| type | config 核心字段 | 语义 | 确定性 |
|---|---|---|---|
| `rule` | `fn: str`（注册名） | 调用已注册 Python 函数 `(ctx, inputs) -> outputs` | 确定（函数须纯或声明副作用） |
| `skill` | `tool: str`, `args: dict[str, ValueRef]` | 调用注册表工具，走 Policy 门禁与审批 | 由工具契约声明 |
| `llm` | `model: ModelRef`, `prompt: PromptSpec`, `output_schema: dict` | 单次结构化生成，无工具无循环 | 记录后重放 |
| `agent` | `preset: str` 或 `agent_ref: str`, `task: ValueRef`, `tools: list[str]` | 一次完整 harness run，子预算划拨、独立 ctx | 记录后重放 |
| `gate` | `checks: list[GateCheck]`, `on_fail: Literal["retry","fallback","fail"]` | 验证门：schema/规则/轨迹断言 | 确定 |
| `human` | `prompt: str`, `form: dict`（JSON Schema）, `assignee: str \| None`, `expires_s` | 人工输入/审批，暂停落库 | 事件驱动 |
| `branch` | 无 config（纯路由） | 条件在出边上，节点本身直通 | 确定 |
| `parallel` | `join: Literal["all","any","quorum"]`, `quorum: int \| None` | 并行扇出/汇聚标记（见 §9.5） | 确定 |
| `loop` | `body: SubgraphRef`, `max_rounds: int`, `until: str \| None` | 显式循环容器，子图每轮 frame 隔离 | 确定 |
| `subworkflow` | `spec_ref: SpecRef`（hash 或注册名）, `input_map`, `output_map` | 嵌套另一份 WorkflowSpec | 随子图 |

设计取舍说明：

- **`branch` 与边条件二选一**：简单条件路由直接写在边上（`edge.when`），不需要 branch 节点；branch 节点只在画布上需要显式菱形、或多路互斥需要静态完备性检查时使用（其出边条件必须互斥且完备，校验器检查）。两种写法语义等价，Builder 统一产出边条件，画布可选择渲染方式。
- **`parallel` 是标记不是容器**：并行结构由图拓扑表达（一个节点多条无条件出边即扇出），parallel 节点只声明汇聚语义（join 策略）放在汇聚点。避免 Dify 式容器嵌套带来的作用域复杂性。`loop` 例外——循环需要 frame 隔离与轮次计数，必须是容器。
- **`agent` 节点的两种引用**：`preset`（官方 harness 预设名+参数）或 `agent_ref`（应用注册的 agent 实例名）。spec 里不出现模型 API key、工具实现，只有名字与参数——可移植、可审查。
- **`llm` 与 `agent` 分开**：单次结构化生成是编排里最高频的 LLM 用法（分类、抽取、规划），给它一等节点避免每次都起完整 loop；两者预算与轨迹格式统一。

### 5.3 各节点 config schema（要点）

```python
class RuleConfig(BaseModel):
    fn: str                               # 注册表函数名，如 "app.diagnose"
    # inputs/outputs 走 NodeBase 映射；函数签名与映射在 build 期对齐校验

class SkillConfig(BaseModel):
    tool: str                             # 注册表工具名
    args: dict[str, ValueRef] = {}        # 参数映射；未映射参数取 inputs 同名
    approval: Literal["inherit", "always", "never"] = "inherit"
    # never 只能用于 read 副作用工具，校验器强制

class LLMConfig(BaseModel):
    model: ModelRef                       # {provider, name} 或注册别名
    prompt: PromptSpec                    # system + user 模板，变量引用 state/inputs
    output_schema: dict | None = None     # JSON Schema；None 表示纯文本输出到 outputs.text
    temperature: float | None = None
    max_tokens: int | None = None
    structured_retries: int = 2           # 结构化校验失败的模型重试次数（独立计数）

class AgentConfig(BaseModel):
    preset: str | None = None             # simple/deep/coding/research 或扩展预设
    agent_ref: str | None = None          # 与 preset 二选一
    task: ValueRef                        # 任务描述来源（通常引用 state 字段或模板）
    tools: list[str] = []                 # 工具白名单（注册名）；空 = 预设默认集
    output_schema: dict | None = None     # 结构化结果 schema
    # budget 走 NodeBase.budget，必须声明（无预算的 agent 节点校验失败）

class GateConfig(BaseModel):
    checks: list[GateCheck]               # 每项: {kind: schema|expr|fn|trajectory, ...}
    on_fail: Literal["retry", "fallback", "fail"] = "fail"
    max_retries: int = 0                  # on_fail=retry 时回跳目标由边声明（见 §9.6）

class HumanConfig(BaseModel):
    prompt: str                           # 展示给人的说明（可含模板变量）
    form: dict                            # JSON Schema，人工填写/审批的结构
    assignee: str | None = None           # 角色或用户引用；None = 任意有权限者
    expires_s: float | None = None        # 超时后走 on_error / timeout 边
    show: list[str] = []                  # 向审批人展示的 state 字段（validated payload）

class ParallelConfig(BaseModel):
    join: Literal["all", "any", "quorum"] = "all"
    quorum: int | None = None             # join=quorum 时必填

class LoopConfig(BaseModel):
    body: SubgraphRef                     # 内嵌子图 spec 或注册名
    max_rounds: int                       # 硬闸，必填，>=1
    until: str | None = None              # 提前退出条件表达式
    carry: list[str] = []                 # 跨轮携带的 state 字段（其余每轮重置）

class SubworkflowConfig(BaseModel):
    spec_ref: SpecRef                     # {hash} 或 {name, version}
    # input_map/output_map 走 NodeBase.inputs/outputs
```

### 5.4 边模型

```python
class EdgeSpec(BaseModel):
    source: str
    target: str
    when: str | None = None               # 条件表达式（§7）；None = 无条件
    label: str = ""                       # 画布边标签，如 "通过"/"重试"
    kind: Literal["flow", "retry", "error", "timeout"] = "flow"
```

- `kind=retry` 的回边必须指向祖先节点且受目标 gate 的 `max_retries` 或 loop 的 `max_rounds` 约束；无约束回边校验失败（防无界循环）。
- `kind=error` 边在节点 on_error.mode=branch 时走；`kind=timeout` 边在 human/节点超时时走。
- 同一 source 的多条 flow 边：带条件的是选择路由（按声明顺序求值，首个为真者走；`branch` 节点要求完备），无条件多边是并行扇出。混合（一条无条件 + 若干条件）校验失败，语义歧义。


## 6. 状态模型

### 6.1 StateField 声明

```python
class StateField(BaseModel):
    type: str                             # JSON Schema 类型或 {"$ref": ...} 复合 schema
    schema_: dict | None = None           # 完整 JSON Schema（type 的展开形，二选一）
    default: Any = None                   # 缺省值；无 default 且未被 inputs 填充 = 必填
    reducer: str = "replace"              # 并行合并策略（§6.2）
    description: str = ""
    sensitive: bool = False               # 敏感字段：轨迹中打码、Studio 默认隐藏
```

状态是带 schema 的 typed dict，不是任意对象图。字段类型以 JSON Schema 表达，与画布表单、LLM 结构化输出共用同一套 schema 语言——一份 schema 三处消费（状态校验、节点表单生成、结构化输出约束）。

### 6.2 Reducer（并行合并）

并行分支写同一字段时必须有确定合并语义。内建 reducer：

| reducer | 语义 | 适用 |
|---|---|---|
| `replace` | 后写覆盖；并行同写校验期警告、运行期按节点 id 字典序定序 | 标量（默认） |
| `append` | 列表追加，顺序 = 分支完成序（journal seq 定序，重放一致） | findings、日志 |
| `merge` | dict 浅合并，键冲突按节点 id 定序 | 结构化累积 |
| `sum` / `max` / `min` | 数值归约 | 计数、评分 |
| `first` / `last` | 首个/末个非空 | 抢答、兜底 |
| `custom:<name>` | 注册表函数 `(old, new) -> merged`，须声明结合律 | 特殊合并 |

定序规则是确定性的关键：一切「谁先谁后」都以 journal seq 或节点 id 字典序裁决，不以墙钟裁决。

### 6.3 数据映射 ValueRef

节点输入不直接读全局状态，经映射声明来源。ValueRef 三种形态：

```jsonc
"inputs": {
  "query":    {"$state": "user_query"},              // 状态字段引用（支持点路径 a.b.c）
  "limit":    {"$const": 20},                        // 常量
  "prompt":   {"$template": "分析 {{state.topic}}，上限 {{inputs.limit}}"},  // 模板；inputs.limit 读运行级入参 limit（§6.1），非上方兄弟映射 limit
  "history":  {"$node": "search", "path": "results"} // 上游节点输出直引（绕过 state，画布连线语义）
}
```

- `$node` 直引对应画布上节点间的数据连线；它在静态校验时要求 source 是 target 的祖先（拓扑可达），运行期从 journal 的节点输出快照取值。
- 模板语法极简：`{{path}}` 插值 + `{{path | json}}` 过滤器，无逻辑、无循环。复杂拼装写 rule 节点。
  命名空间为 `state.` / `inputs.`（合并上下文 lookup，缺失键渲染空串，非字符串经 `str()`）；
  `| json` 以 `json.dumps(value, ensure_ascii=False, sort_keys=True)` 序列化，未知过滤器显式报错。
  字面花括号用反斜杠转义：`\{{` → `{{`、`\}}` → `}}`、`\\` → `\`（仅此三种转义，其余反斜杠保持字面）。
- 模板命名空间：`state.` 取 state 字段；`inputs.` 取**运行级入参契约**（§6.1，运行开始校验后写入 state 同名字段），**不是**节点自身的兄弟映射 inputs；节点输出经 `$node` 引用。兄弟映射输入不构成模板命名空间，`{{inputs.X}}` 与 `{{state.X}}` 对运行级入参 X 等价（入参已写入 state）。
- outputs 映射把节点输出字段写入 state；未映射的输出只进 journal（可被 $node 引用），不污染状态。

### 6.4 Artifact 引用

大对象（文件、图片、长文本、数据集）不进 state。state 字段类型可声明为 `artifact`，值是引用：

```jsonc
{"$artifact": "art_01J...", "media_type": "image/png", "bytes": 204800, "sha256": "..."}
```

节点读写 artifact 经 ctx 的 artifact store；journal 只记引用与 hash。重放时 artifact 按 hash 校验，缺失则该节点标记不可重放（诚实降级，不伪造）。

### 6.5 作用域

- 顶层 state 全图可见，但节点只能写 `writes` 声明的字段（运行期执法，越界写 = 节点失败）。
- `loop` 子图与 `subworkflow` 有独立 frame：子图 state 由 input_map 注入、output_map 回写；loop 跨轮只携带 `carry` 字段。
- 没有全局变量池、没有环境变量直读；外部配置经 deps 注入（Core 的 RunContext），不进 spec、不进轨迹明文。

## 7. 条件表达式语言

边条件、`when`、`until`、gate 的 expr 检查共用同一门受限表达式语言。设计目标：够表达路由判断，绝不成为代码执行通道。

### 7.1 语法（EBNF 摘要）

```
expr    := or_expr
or_expr := and_expr ("or" and_expr)*
and_expr:= not_expr ("and" not_expr)*
not_expr:= "not" not_expr | comparison
comparison := arith (("=="|"!="|"<"|"<="|">"|">="|"in"|"not in") arith)?
arith   := term (("+"|"-") term)*
term    := factor (("*"|"/"|"%") factor)*
factor  := literal | path | call | "(" expr ")" | "-" factor
path    := ("state"|"inputs"|"node") ("." ident)+
call    := ident "(" [expr ("," expr)*] ")"     # 仅白名单函数
literal := number | string | true | false | null | "[" [literal ("," literal)*] "]"
```

白名单函数（纯函数，无副作用）：`len, abs, min, max, round, lower, upper, contains, startswith, endswith, is_empty, coalesce`。

明确禁止：属性访问 dunder、任意函数调用、下标切片、字符串拼接执行、日期/随机（非确定源）、正则（ReDoS 面，复杂匹配写 rule）。

### 7.2 双表示

表达式在 spec 中存字符串（人读、画布编辑）；编译期解析为 AST 并做静态检查（引用字段存在、类型相容、函数在白名单）。AST 不落盘——字符串是真相源，避免双写漂移。解析失败 = build 期错误，附位置信息。

### 7.3 类型规则

- 比较运算两侧类型须相容（number/string/bool 同类，或与 null 比较）。
- `in` 右侧须为列表字面量或 list 型 state 字段。
- 算术仅 number；除零运行期返回结构化错误走 on_error，不抛穿 Runner。
- 条件结果必须为 bool；非 bool 静态拒绝（不做真值强制转换）。

## 8. 静态校验（build 期）

`spec.validate(registry)` 在运行前完成全部检查，错误分级：error 阻止运行，warning 允许但记录。校验清单：

**结构**
1. 节点 id 唯一、格式合法；entry 存在；边端点存在。
2. 从 entry 可达所有节点（不可达 = error，画布草稿模式可降级 warning）。
3. 存在至少一条到终点的路径；无出口的强连通分量 = error。
4. 回边（构成环的 flow 边）必须被 loop 容器或 retry 约束覆盖；裸环 = error。
5. 同一 source 出边形态合法（全条件选择 / 全无条件扇出 / 单边），不混合。

**类型与数据流**
6. inputs/outputs/state 字段的 schema 合法；outputs 投影字段存在于 state。
7. ValueRef 引用的 state 字段、节点、路径存在且类型相容；`$node` 引用拓扑可达。
8. 节点 writes 与 outputs 映射一致；并行分支同写字段有非 replace reducer 或显式定序声明。
9. 表达式解析成功、引用存在、类型相容（§7.3）。
10. llm/agent 的 output_schema 是合法 JSON Schema；gate checks 引用字段存在。

**注册表与权限**
11. rule.fn / skill.tool / agent.preset|agent_ref / subworkflow.spec_ref 在注册表中存在（或声明为扩展依赖）。
12. skill.approval=never 仅当工具副作用为 read；external 信任级工具必须 approval=always 或 inherit 到需审批策略。
13. 节点 policy 只能收紧全局 policy（规则包含性检查）。
14. 扩展依赖的版本/hash 锁定齐全；external 节点类型来自已锁定扩展。

**预算与终止**
15. agent 节点必须声明 budget；节点预算之和不超过全局预算的声明上限（并行按求和、串行按求和，保守估计）。
16. loop.max_rounds、gate.max_retries、retry.max_attempts 均为有限正整数。
17. human 节点有 expires_s 或显式声明可无限等待（warning）。

校验器是独立模块，可在 CI 中对 spec 文件单独运行（`loom validate spec.json`），不依赖运行环境——画布保存、代码 build、PR 检查共用同一校验器。

## 9. 执行语义

### 9.1 激活模型

Runner 维护「节点激活实例」（activation）：节点每被触发一次产生一个实例，带 `(node_id, frame_path, round, attempt)` 坐标。调度是就绪队列：入边条件满足且前置依赖完成的实例进入就绪集，按 `(拓扑层级, node_id)` 定序取出执行——定序保证同输入同 journal。

不用 LangGraph 的 super-step/BSP 屏障：无依赖关系的分支不互相等待；汇聚只在 parallel join 点同步。

### 9.2 完成条件

工作流完成 ⟺ 就绪集为空 ∧ 无运行中实例 ∧ 无暂停等待（human/审批）。完成时校验 outputs 投影并产出结果信封：

```python
class WorkflowResult(BaseModel):
    status: Literal["completed", "failed", "paused", "budget_exceeded", "cancelled"]
    outputs: dict
    state: dict                    # 终态快照（sensitive 字段打码版另行提供）
    usage: Usage                   # token/金额/墙钟汇总
    journal_ref: str               # 轨迹引用
    pause_token: str | None        # status=paused 时的恢复令牌
    error: StructuredError | None
```

### 9.3 边触发语义

- 无条件边：source 完成即触发 target。
- 条件边组（选择路由）：source 完成后按声明顺序求值，首个为真触发；全为假且无默认边（`when: "true"` 兜底）= 运行期结构化错误（静态完备性检查只对 branch 节点强制，普通节点建议写兜底边，校验 warning）。
- 多入边节点：默认 OR 语义（任一入边触发即激活）；需要 AND 汇聚时前置 parallel join 节点声明。OR 默认与画布直觉一致（多条线汇入 = 任一路径到达），AND 必须显式——这是与 LangGraph（默认 AND 等待）的有意区别，避免画布用户画出死锁图。

### 9.4 Skip 语义

节点 `when` 为假或上游选择路由未选中时，节点标记 `skipped`（进 journal），其出边按「已完成但无输出」传播：条件边照常求值（引用 skipped 节点输出的表达式得 null，配合 coalesce 使用），无条件边触发下游。skip 不是失败，不触发 on_error。

### 9.5 并行与汇聚

- 扇出：无条件多出边，分支实例并发执行（asyncio 任务），各自读同一 state 快照版本，写经 reducer 合并（§6.2）。
- 汇聚：parallel 节点按 join 策略等待：`all` 全部完成；`any` 首个完成即触发下游、其余分支取消（取消进 journal，已产生的副作用不回滚——副作用工具在 any 分支中校验 warning）；`quorum` 达到 k 个完成。
- 分支失败：join=all 时任一分支终局失败 → 汇聚节点失败走 on_error，其余分支跑完或按 policy 取消（默认跑完，保留轨迹完整性）。

### 9.6 重试与回跳

- 节点内重试：`retry: {max_attempts, backoff_s, retry_on: [error_kinds]}`，只重试可重试错误（超时、限流、临时不可用）；写副作用工具重试要求工具声明 idempotent，否则不自动重试、转人工。
- gate 回跳：gate on_fail=retry 时走 kind=retry 边回目标节点（如 agent 节点重做），轮次计数进 frame，超 max_retries 走 fallback 边或失败。回跳重跑的节点产生新 activation，旧轨迹保留——轨迹是树不是覆盖。
- loop 容器：子图整轮重跑，carry 字段跨轮传递，until 条件在每轮结束求值。

### 9.7 超时与取消

- 节点 timeout_s 到期：实例取消，on_error.mode 决定走 error/timeout 边、默认值或失败。agent 节点超时保留其内部 journal，可凭 pause_token 续跑而非重跑。
- 外部取消：`runner.cancel(run_id)` 协作式取消——运行中节点收到取消信号，写工具不强杀（等其返回或超时），状态落 checkpoint，可恢复。


## 10. 预算与策略贯穿

### 10.1 BudgetSpec

```python
class BudgetSpec(BaseModel):
    max_steps: int | None = None          # 节点激活总次数
    max_tokens: int | None = None         # LLM token 总量（入+出）
    max_cost_usd: float | None = None     # 按模型价目表折算
    max_wall_s: float | None = None       # 墙钟
    per_tool: dict[str, int] = {}         # per-tool 调用上限
```

- 全局预算向下划拨：agent/llm 节点启动时从全局余量中预留其声明预算，结束时按实际 usage 结算退还余量。预留制防并行分支各自按全局余量超支。
- 超限是结构化终止：status=budget_exceeded，带已完成部分的 state 与 journal，可调高预算后凭 checkpoint 续跑（不重跑已完成节点）。
- 预算执法在代码层（Runner/Core），不依赖 prompt 自觉——LOOM 招牌能力在编排层的延伸。

### 10.2 PolicyRef

```python
class PolicyRef(BaseModel):
    name: str                             # 注册策略名，如 "default"/"explore"/"unattended"
    overrides: dict = {}                  # 只能收紧的参数覆盖
```

策略决定 skill/agent 节点内工具调用的 Allow/Deny/RequireApproval。审批冒泡：agent 节点内部工具需审批时，整个工作流暂停（Deferred 模式），审批请求带 validated_args 快照进审批收件箱；批准后从该工具调用处续跑，不重跑模型、不重跑上游节点。

## 11. Checkpoint、Journal 与恢复

### 11.1 Journal 事件（编排层）

与 Core agent 事件同一 journal、同一 seq 空间。编排层事件类型：

```
workflow_started / workflow_completed / workflow_failed / workflow_paused / workflow_resumed
node_activated / node_started / node_completed / node_failed / node_skipped / node_retried
edge_taken            # 含条件求值结果（路由可审计）
state_written         # 字段、旧值 hash、新值（sensitive 打码）
budget_reserved / budget_settled / budget_exceeded
human_requested / human_responded / human_expired
gate_evaluated        # 每项 check 结果
checkpoint_saved
```

每条事件带 `seq, ts, run_id, frame_path, node_id, activation_id, spec_hash`。ts 来自注入时钟（重放时用记录值）。

### 11.2 Checkpoint 粒度

- 节点完成即落 checkpoint（state 快照 + 激活状态 + 预算账本），pending-writes 思想：节点输出先写 journal 再合并 state，崩溃在合并中途可由 journal 重演恢复。
- agent 节点内部由 Core journal 管工具级恢复；编排层只认节点级完成。两层恢复各管一段，接口是 activation_id。
- checkpoint 存储接口：`save(run_id, snapshot) / load(run_id) / list(run_id)`；内建内存与文件（JSONL）实现，Postgres/Redis 走 contrib。

### 11.3 暂停与跨进程恢复

human 节点、审批冒泡、预算超限、外部取消都产生暂停：状态快照落库 + pause_token（签名令牌，绑定 run_id + spec_hash + 过期时间）。任意进程凭 token + 人工响应/新预算恢复。恢复时校验 spec_hash：图已变更则拒绝恢复并给出 diff（不静默按新图跑旧状态）。

### 11.4 崩溃恢复矩阵

| 崩溃时点 | 恢复行为 |
|---|---|
| 节点执行前 | 直接重新调度 |
| rule/llm 节点中 | 重跑该节点（llm 结果未记录则重新调用，usage 可能重复计费——journal 记 intent，恢复时先查 outcome） |
| skill 写工具中 | intent 已记、outcome 未记 → 不自动重跑，转人工确认（工具声明 idempotent 时可自动重跑） |
| agent 节点中 | Core journal 恢复到工具级，未完成写工具同上 |
| state 合并中 | journal 重演合并，幂等 |
| human 等待中 | 暂停状态本就落库，响应到达即恢复 |

工具级 intent/outcome 记录是 Core 契约，编排层恢复语义建立在其上——这是「checkpoint ≠ durable execution」教训的正面回应。

### 11.5 Replay 与 Fork

- **Replay**：用 journal 记录的非确定事件（LLM 输出、工具结果、人工决定、时钟）重演 Runner，断言每步决策与记录一致。用于回归测试与事故复盘，零模型费用。
- **Fork**：从任意 checkpoint 分叉新 run（可改 state、可换 spec 版本），原轨迹保留。Studio 调试「从这里重跑」即 fork。
- **Live-rerun**：同 spec 同输入真实重跑，用于 eval 多次采样测稳定性。

## 12. 编译与互通

### 12.1 三个方向

1. **Builder → IR**：Python Builder API 产出 WorkflowSpec 对象，build() 时跑全部静态校验。Builder 是 IR 的语法糖，不持有额外语义。
2. **Studio → IR**：画布状态序列化为 spec JSON + layout JSON；保存时跑同一校验器，错误定位到节点/边 id 回显画布。
3. **IR → Builder 代码**：代码生成器把 spec 导出为可读 Python（节点逐个声明、边逐条声明），导出代码重新 build 的 spec 与原 spec canonical 等价（往返无损，P2 验收项）。

### 12.2 Canonical JSON 与 Hash

- canonical 形式：键排序、节点按 id 排序、边按 (source,target,kind) 排序、浮点规范化、省略默认值。
- `spec_hash = sha256(canonical_json)`。运行、checkpoint、pause_token、轨迹全部绑定 spec_hash。
- 语义等价判定 = canonical 字节等价；画布拖动节点（layout 变化）不改变 spec_hash。

### 12.3 版本与迁移

- `spec_version` 整数。导入时两段式：先按版本链迁移到当前版（迁移函数逐版注册，纯函数），再校验。
- 旧版 spec 可只读运行（Runner 支持最近 N 版语义）或迁移后运行，二选一由部署配置决定，默认迁移。
- 扩展节点类型带自己的 `config_version`，随扩展包演进，不绑架 IR 版本。

## 13. Layout 文档（画布表现层）

```python
class Layout(BaseModel):
    spec_hash: str                        # 绑定的语义版本
    nodes: dict[str, NodeLayout]          # {x, y, collapsed, color}
    edges: dict[str, EdgeLayout]          # key = "source->target:kind"，{points, label_pos}
    groups: list[GroupLayout]             # 视觉分组（不影响语义作用域）
    viewport: dict
```

layout 与 spec 弱一致：spec 增删节点后 layout 出现孤儿条目时画布自动清理；layout 缺失时自动布局（拓扑分层）。layout 永不参与校验、hash、运行。

## 14. 完整示例

场景：研究报告流水线——规划 → 并行检索（agent）+ 数据拉取（skill）→ 汇聚 → 撰写（llm）→ 引用校验 gate（失败回跳重写，最多 2 次）→ 人工审批 → 发布（skill，需审批）。

### 14.1 Builder 代码

```python
wf = (Workflow("research_report")
    .inputs(topic=str)
    .state(plan=dict, findings=list, raw_data=dict,
           draft=str, quality=float, published_url=str)
    .budget(Budget(tokens=200_000, wall_s=1800))
    .node("plan", llm("gpt-5.6-sol", output=Plan,
                      prompt="为主题 {{state.topic}} 制定检索计划"))
    .node("search", agent(preset="research", task="{{state.plan}}",
                          budget=Budget(tokens=80_000)),
          outputs={"result": "findings"})
    .node("fetch", skill("data.fetch", args={"topic": ref("state.topic")}),
          outputs={"data": "raw_data"})
    .node("join", parallel(join="all"))
    .node("write", llm("gpt-5.6-sol", output=Draft,
                       prompt="基于 {{state.findings}} 与 {{state.raw_data}} 撰写报告"),
          outputs={"text": "draft", "quality": "quality"})
    .node("check", gate([expr("state.quality >= 0.8"), fn("app.citations_ok")],
                        on_fail="retry", max_retries=2))
    .node("approve", human(prompt="确认发布？", form=ApprovalForm,
                           show=["draft", "quality"]))
    .node("publish", skill("cms.publish", approval="always"),
          outputs={"url": "published_url"})
    .edge("plan", "search").edge("plan", "fetch")
    .edge("search", "join").edge("fetch", "join")
    .edge("join", "write").edge("write", "check")
    .edge("check", "approve", when="state.quality >= 0.8")
    .edge("check", "write", kind="retry", when="state.quality < 0.8")
    .edge("approve", "publish", when="state.approved == true")
    .outputs(report="draft", url="published_url")
    .build())
result = await wf.run({"topic": "..."}, deps=deps)
```

### 14.2 对应 IR（节选）

```json
{
  "spec_version": 1,
  "name": "research_report",
  "inputs": {"topic": {"type": "string"}},
  "state": {
    "topic":   {"type": "string"},
    "plan":    {"type": "object"},
    "findings":{"type": "array", "reducer": "append", "default": []},
    "draft":   {"type": "string", "default": ""},
    "quality": {"type": "number", "default": 0},
    "approved":{"type": "boolean", "default": false}
  },
  "entry": "plan",
  "budget": {"max_tokens": 200000, "max_wall_s": 1800},
  "nodes": [
    {"id": "plan", "type": "llm",
     "config": {"model": {"name": "gpt-5.6-sol"},
                "prompt": {"user": "为主题 {{state.topic}} 制定检索计划"},
                "output_schema": {"type": "object", "properties": {"steps": {"type": "array"}}}},
     "outputs": {"result": "plan"}},
    {"id": "search", "type": "agent",
     "config": {"preset": "research", "task": {"$template": "{{state.plan}}"}},
     "budget": {"max_tokens": 80000},
     "outputs": {"result": "findings"}},
    {"id": "check", "type": "gate",
     "config": {"checks": [{"kind": "expr", "expr": "state.quality >= 0.8"},
                            {"kind": "fn", "fn": "app.citations_ok"}],
                "on_fail": "retry", "max_retries": 2}}
  ],
  "edges": [
    {"source": "plan", "target": "search"},
    {"source": "check", "target": "approve", "when": "state.quality >= 0.8"},
    {"source": "check", "target": "write", "kind": "retry", "when": "state.quality < 0.8"}
  ]
}
```

### 14.3 自用验证场景映射：极光个性化出题

已有任务书的七 Agent 闭环（诊断/规划/检索/命题/验证/辅导/反馈）天然映射：诊断=rule（读画像统计）、规划=llm（蓝图）、检索=skill（真题检索）、命题=agent（生成补缺，子预算）、验证=gate（题目校验，失败回跳命题）、组卷=rule（落题库）、反馈=rule（掌握度回写）。这是 P0 的验收工作流候选——真实业务、确定性段与 agent 段混合、gate 回跳真实存在。

## 15. 安全模型

1. **spec 无代码**：所有可执行能力按名引用注册表；导入外部 spec 时，未注册的名字 = 校验失败，不存在「导入即执行」。
2. **扩展锁定**：spec.extensions 声明扩展名+版本+hash；external 节点类型/工具的描述 hash 变化 → 重新审批（防 MCP rug pull 在编排层的对应物）。
3. **权限只能收紧**：节点 policy、skill approval、工具白名单在每一层只能比上层更严；校验器做包含性检查（延续现有内核「DB 配置不得遮蔽代码声明」纪律）。
4. **敏感数据**：state sensitive 字段在 journal/Studio/审批展示中打码；deps 中的凭据永不进 spec/state/journal。
5. **人工审批真实性**：审批人看到的是 validated_args 快照与 show 字段的真实值，所见即所批；批准生成可沉淀的建议规则，治审批疲劳但不自动放行。
6. **资源上限**：spec 大小、节点数、表达式长度、模板长度均有硬上限（防恶意 spec 资源耗尽）；Runner 步数预算兜底。

## 16. 与 LangGraph / Dify 的对照

| 维度 | LangGraph | Dify | LOOM IR |
|---|---|---|---|
| 图定义 | Python 代码 + channel 机器 | 私有 DSL（语义/坐标耦合） | 纯 JSON IR，语义/表现分离 |
| 状态 | channel + reducer + 版本向量 | 全局变量池 | typed state + 声明式读写 + reducer |
| 调度 | super-step BSP 屏障 | 就绪队列（graphon） | 就绪队列 + 定序 |
| 汇聚语义 | 默认 AND 等待 | 容器语义 | 默认 OR，AND 显式 parallel join |
| 循环 | 回边（靠 recursion_limit 兜底） | 迭代节点 | loop 容器硬闸 + retry 回边计数 |
| 中断恢复 | interrupt 后节点从头重跑，幂等自理 | 快照+token 跨进程 | 节点级 checkpoint + 工具 intent/outcome，写工具不自动重跑 |
| 代码⇄画布 | 无画布 | 画布单向 | 双向往返无损 |
| 预算 | 无内建 | 无内建 | 全局→节点预留划拨，超限结构化终止 |
| 审批 | interrupt 原语自组 | 人工节点 | Deferred 冒泡 + validated_args 快照 |
| 静态校验 | 运行期为主 | 保存期部分 | build 期全量，CI 可独立跑 |

## 17. 测试与验收

### 17.1 IR 层测试

- **往返测试**：Builder→IR→canonical JSON→IR→代码导出→Builder，spec_hash 全程一致（属性测试，随机生成合法图）。
- **校验器测试**：§8 每条规则至少一正一反用例；错误信息含节点/边定位。
- **表达式测试**：文法覆盖 + 注入攻击用例（dunder、任意调用、超长表达式）全部拒绝。

### 17.2 Runner 语义测试（ScriptedModel，零 key）

- 选择路由/扇出汇聚（all/any/quorum）/skip 传播/loop carry/gate 回跳计数。
- 预算预留与超限续跑；审批冒泡暂停→批准→续跑不重跑上游。
- 崩溃注入：每个 journal 写入点模拟崩溃，恢复后结果与无崩溃一致（写工具转人工的用例单独断言）。
- Replay 一致性：同一 journal 重放 100 次，事件序列逐字节一致。

### 17.3 P0 验收门

1. 零 API key（ScriptedModel）跑通 §14 示例全图，含并行、gate 回跳、human 暂停恢复。
2. 运行中杀进程，重启凭 checkpoint 恢复，已完成节点与写工具零重跑（journal 证据）。
3. 代码编排与手工 JSON spec 两种入口产出相同 spec_hash。
4. 校验器拦截：裸环、无预算 agent 节点、external 工具免审批、越界 state 写——四类错误 build 期全部拒绝。

## 18. 实现计划（P0 内）

| 阶段 | 内容 | 产出 |
|---|---|---|
| IR-1 | spec schema（Pydantic 模型）+ canonical JSON + hash + 表达式解析器 | `loom.workflow.spec` |
| IR-2 | 静态校验器 + 注册表接口 | `loom.workflow.validate`，`loom validate` CLI |
| IR-3 | Runner：就绪队列、激活、边语义、skip、parallel join、loop frame | `loom.workflow.runner` |
| IR-4 | journal/checkpoint 接口 + 文件实现 + 暂停恢复 token | `loom.workflow.journal` |
| IR-5 | Builder API + 代码导出 | `loom.workflow.builder` |
| IR-6 | agent/llm/skill/gate/human 节点执行器（接 Core） | 节点执行器注册表 |
| IR-7 | ScriptedModel 语义测试套件 + 崩溃注入 | 验收门 §17.3 全绿 |

依赖顺序：IR-1→IR-2→IR-3→IR-4 与 Core 七件套并行；IR-6 等 Core 的 Tool/Policy/Budget 接口冻结。

## 19. 待定决策（附建议）

1. **表达式存字符串还是 AST JSON**：建议字符串（人读、画布友好、diff 干净），AST 仅编译期存在。
2. **parallel 标记节点 vs 容器**：建议标记+拓扑（§5.2），loop 保持容器。
3. **多入边默认 OR vs AND**：建议 OR（画布直觉），AND 显式 join。
4. **state schema 用 JSON Schema 还是 Pydantic 模型引用**：建议 JSON Schema 为真相源（跨语言、画布表单、LLM 输出共用），Builder 侧提供 Pydantic→JSON Schema 转换糖。
5. **spec 存储**：P0 文件+git；Studio 阶段再上 DB（spec 表按 hash 寻址、name+version 指针）。
6. **触发器（定时/webhook/API）进不进 IR**：建议不进——触发是部署层的事，spec 只描述图本身；发布配置单独文档引用 spec_hash。

## 20. Studio 三大能力：代码可视化 / 可视化编排 / 导出 Python 脚本（2026-12-12 用户定版）

Studio 不是只从零拖拽，它要打通用户已有代码与可视化之间的双向通道：

### 20.1 已有 Agent 代码 → 可视化展示（导入）

用户把已写过的 Python Agent 代码导入 Studio，自动生成节点图展示。实现路线：**静态 AST 分析，绝不执行用户代码**。

- **一等识别（LOOM Builder API）**：`Workflow(...)` 链式调用、`.node/.edge/.state/.budget` 声明直接还原为 IR——这是往返无损的主通道，导入即编辑。
- **模式识别（通用 Agent 代码）**：AST 识别常见结构并映射为节点：
  - `@tool` 装饰的函数 → skill 节点（签名生成参数 schema）
  - Agent/harness 实例化（`simple_agent/deep_agent/Agent(...)`）→ agent 节点
  - LLM 调用（`model.complete/chat.completions.create` 等已知形态）→ llm 节点
  - 函数调用链与条件分支（if/else 路由）→ rule 节点 + 条件边
  - 循环结构 → loop 节点（提取最大轮次，缺失则提示用户补硬闸）
- **不透明降级**：无法识别的代码块整体封装为 rule 节点（引用原函数名），图上如实标注「不透明节点」，不假装理解。用户可在画布上手动拆分或标注。
- **导入报告**：识别了什么、降级了什么、哪些需要人工确认（如循环无上限、工具无副作用声明），逐项列出；确认后才生成正式 spec。
- 布局自动生成（拓扑分层），layout 与 spec 分离存储（§13）。

### 20.2 可视化编排

- 画布拖拽增删节点、连线、改条件与映射；节点面板由注册表元数据生成（工具/预设/扩展自动出现，参数表单由 schema 生成）。
- 编辑即校验：每次修改跑静态校验器（§8），错误定位到节点/边在画布上标红；不合法的图不能保存为正式 spec（可存草稿）。
- 画布产出 spec JSON + layout JSON，与代码入口完全等价（spec_hash 判定）。

### 20.3 导出 Python 脚本

- 一键导出**单文件可运行 Python 脚本**：Builder API 声明式代码（节点逐个、边逐条），含 `if __name__ == "__main__"` 入口、输入示例与 deps 占位说明；`pip install loomai` 后可直接运行，不依赖 Studio。
- 导出代码重新 build 的 spec 与原 spec canonical 等价（往返无损验收，§12.1）。
- 含不透明 rule 节点时，导出脚本以函数桩 + TODO 注释标明需用户填回原实现的位置，不静默丢弃逻辑。
- 可选导出形态：单文件脚本（默认）/ 项目包（spec.json + runner 入口）/ 仅 spec JSON。

### 20.4 闭环

```
已有代码 ──AST 导入──▶ 画布可视化 ──拖拽编排──▶ 导出 Python 脚本 ──▶ 独立运行
    ▲                                                              │
    └──────────────── 再次导入（往返无损）◀─────────────────────────┘
```

验收：拿极光 practice_problems 现有 agent 代码导入，能生成可读节点图（工具/loop/分支识别正确，不透明部分如实标注）；在画布上改一处路由后导出脚本，独立运行结果与画布运行一致；导出脚本再导入，spec_hash 不变。

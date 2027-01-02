# Governance marker 扫描：surface 分类与证据（2027-01-02）

起点 commit：`c370bea0e4d6669195006bc8d472d462e26a9416`。

## 判定规则（与 loom-evolve 侧一致）

**只有静态文本能到达模型 prompt 的 surface 才纳入静态门禁扫描（fail-closed）。**
证明到不了 prompt 的 surface 不扫描——扫描它们会对 sha256、模型名这类不透明标识
产生假阳性；改为把"为什么到不了"的证据写成回归测试钉住（流向一旦改变，测试变红，
必须重新分类）。无法用零 key 手段判定的 surface 如实列为"未判定"，不猜着改。

"到达 prompt" 的边界：runner 交给 llm capability 的 `ModelRequest.messages`，
或交给 agent capability `.run(task_text)` 的文本——`AgentLoop.run` 把后者原样
append 为 user message（`src/loom/core/loop.py:237,346`），即模型可见。

## 实测方法

零 key、零网络：注册 recording capability（agent 记录 `.run` 收到的文本；
llm 记录 `ModelRequest.messages`），用真实 `Runner` 执行候选 spec，记录到达
边界的精确文本。端到端另用真实 `react_agent(model=ScriptedModel([...]))` 验证
task 文本确实进入模型 messages。探针脚本结论已固化为
`tests/workflow/test_marker_surface_flow.py`（12 个回归钉）。

## Surface 分类

### A. 能到达 prompt → 纳入扫描（本次新增）

| Surface | 流向证据（真实输出） |
|---|---|
| agent `config.task` 的 `$artifact` 引用（id / media_type / sha256 / bytes 全字段） | `resolve_ref` 对 `$artifact` **原样返回引用 dict**（`values.py:82`），runner `str(task)` 后交给 `agent.run`。实测收到：`"{'$artifact': 'sealed_report', 'media_type': 'text/sealed', 'sha256': 'sealedhash', 'bytes': 12}"`；真实 Agent + ScriptedModel 的 `calls[0].messages[0].content` 含同样内容。 |
| agent `inputs["task"]` 的 `$artifact` 引用 | runner 先把 resolved inputs 覆盖进 config（`runner.py:301-303`），再走同一 task 路径。实测收到：`"{'$artifact': 'sealed_report', 'media_type': None, 'bytes': None, 'sha256': None}"`。 |
| llm `inputs["prompt"]` 的字面载体（`$const` / `$template` / 字符串；`$const` 为 dict 时取 `user`） | resolved inputs 覆盖 `config["prompt"]` 后直接进 `ModelRequest`。实测 messages：`[{'role': 'user', 'content': 'sealed literal'}]`（原 config prompt 为 "original"，被覆盖）。 |
| agent `inputs["task"]` 的字面载体（`$const` / `$template` / 字符串） | 同上覆盖路径，进入 `agent.run` 文本。 |

扫描方式：`governance._task_texts` 对 `$artifact` 引用追加 `str(引用 dict)`
——与 runner 实际发送的文本一致，不做字段豁免（到达 prompt 的 sha256 _hex_
若含 host marker 同样命中，这是 fail-closed 的真阳性，不是假阳性）；
`_llm_input_prompt_texts` 按 runner 的取值规则提取静态文本。
子 workflow `spec_ref` 递归沿用既有逻辑，同样覆盖上述 surface。

### B. 证明到不了 prompt → 不扫描，证据 + 测试钉住

| Surface | 为什么到不了（真实输出） | 钉住测试 |
|---|---|---|
| `$state` 引用名（config.task / inputs） | `resolve_ref` 返回 `state.get(name)`，标识符本身从不回显。实测：name=`sealed_topic`、运行时值 `RUNTIME_VALUE` → agent 收到 `'RUNTIME_VALUE'`；无值时收到 `'None'`。标识符不在其中。运行时**值**属运行态数据，静态扫描不可见，不在本门禁范围。 | `test_state_identifier_*`、`test_inputs_state_identifier_*`、既有 `test_agent_task_state_identifier_not_scanned` |
| `$node` 引用名 + path | `resolve_ref` 返回 `outputs.get(name)` 再按 path 取值，从不回显。实测：node id=`sealed_node`、path=`text` → agent 收到上游输出 `'model-done'`；path=`sealed_field`（无值）→ `'None'`。 | `test_node_identifier_*`、`test_node_path_identifier_*`、`test_agent_task_node_identifier_not_scanned` |
| `config["model"]["name"]` | 仅用于 capability 路由（`runner.py:_capability_name` → `registry.get`）。OpenAI 兼容适配器把 name 放进请求体 `model` 字段，**不进 messages**（`models/openai_compatible.py:70`）。实测：name=`sealed-model-name` → messages 仅 `[{'role': 'user', 'content': 'hello'}]`。未注册 name 的错误虽回显 name，但该错误 `terminal=True` 立即终止整条 run，下游节点（及其 prompt）不会执行（实测下游 agent 收到 `[]`）。 | `test_model_name_never_enters_model_messages`、`test_unregistered_model_name_error_is_terminal_before_downstream`、`test_llm_model_name_not_scanned` |
| `spec.metadata`（author / tags / origin / created_from） | runner / state / journal 从不读取 metadata；它只进入 `canonical_json` → sha256（不透明）。实测：带 marker 的 metadata，run 完成且全部 journal events 中不含任何 marker 字符串。 | `test_metadata_and_extensions_do_not_flow_into_run_events`、`test_spec_metadata_not_scanned` |
| `spec.extensions`（name / version / sha256） | 同上，runner 不读 extensions，只进 opaque spec hash。 | 同上、`test_extension_identifiers_not_scanned` |
| llm `inputs["prompt"]` 的 `$artifact` / 无 `user` 键的 `$const` dict | runner 对 dict prompt 只取 `prompt.get("user", "")`；`$artifact` dump 与无 `user` 的 dict 都渲染为 `""`，无模型可见文本。扫描它们会造成假阳性。 | `test_llm_inputs_prompt_artifact_not_scanned`、`test_llm_inputs_prompt_const_non_user_dict_not_scanned` |
| agent `inputs` 非 `task` 键的 `$artifact` | agent 路径只消费 `task`；其它 mapped 键不进 prompt。 | `test_agent_inputs_non_task_artifact_not_scanned` |

### C. 未判定

无。本缺口列出的 surface 均能用零 key 确定性实测判定。

## 假阳性控制

- 不扫描 B 类 surface（模型名、extension sha256、metadata、`$state`/`$node`
  标识符）——它们到不了 prompt，扫描即假阳性。
- A 类按 runner 实际发送的文本扫描：llm prompt slot 只取 `user`（无 `user`
  的 dict / `$artifact` 渲染为空，不扫描）；agent 非 `task` 输入键不扫描。
- 到达 prompt 的标识符（如 agent task 里的 `$artifact.sha256`）不做豁免：
  marker 命中即拒绝，这是规则要求的真阳性。`test_clean_artifact_reference_still_valid`
  钉住正常 artifact 引用（含 64 位 hex sha256）在常规 marker 下不误报。

## 测试前后对比

- 改动前：12 个新扫描契约测试红（候选携带 marker 仍 `valid=True`、
  `constitutional_violations=0`）；B 类钉住测试与既有测试绿。
- 改动后：`tests/workflow/test_governance.py` + `test_marker_surface_flow.py`
  共 65 个测试全绿。

## 备注

- 本改动只动 `governance.py` 的静态扫描与其测试/文档；不改 `values.py`
  解析语义、不改 runner 执行逻辑（与并行 template/loop worker 无文件冲突）。
- docs 仓（loom-community/docs）RSI 教程页为机制概述，未枚举扫描 surface
  清单，无需随本改动更新；如后续教程细化扫描范围，应引用本文分类。

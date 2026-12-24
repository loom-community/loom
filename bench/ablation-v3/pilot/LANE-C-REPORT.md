# Lane C 报告：SWE-bench Verified 准备（Stage 0）

状态：只做准备。未正式生成、未注册任何账号、未 commit/push（协调者串行提交）。
基线 worktree `/data/disk/loom-ablation-v3`（bench/ablation-v3 @ 597302a）。
服务器1 实测：3.6GB 内存、数据盘可用 4.6GB、系统 Python 3.10（LOOM 需 ≥3.11，
冒烟用 uv 的 Python 3.12 离线缓存跑通）；服务器1 出网到 huggingface.co 不通
（curl 000），数据集元数据在本机拉取。

## 1. 预注册题单（已冻结，禁止跑后换题）

- 文件：`bench/ablation-v3/prereg/swe-bench.json`；抽样脚本
  `bench/adapters/swe/sample_prereg.py`（同 seed 重跑逐题一致，已验证）。
- 数据源：HF datasets-server rows API，`princeton-nlp/SWE-bench_Verified`
  test split，免登录，分页 offset 0/100/200/300/400 × 100 = 500 题。
  字段共 13 个（repo/instance_id/base_commit/patch/test_patch/
  problem_statement/hints_text/created_at/version/FAIL_TO_PASS/
  PASS_TO_PASS/environment_setup_commit/difficulty）。
  脚本只保留 instance_id/repo/difficulty，gold patch/test_patch/题面在内存中
  直接丢弃、不落盘，避免抽样环节成为答案泄漏源。正式生成时题面
  （problem_statement）再按 instance_id 加载，不进预注册文件；hints_text 不用。
- 总体分布（实测 500 题）：repo 以 django/django 231、sympy 75、sphinx 44、
  matplotlib 34、scikit-learn 32、astropy 22、xarray 22、pytest 19、
  pylint 10、requests 8、seaborn 2、flask 1；difficulty 为
  `<15 min fix` 194、`15 min - 1 hour` 261、`1-4 hours` 42、`>4 hours` 3。
- 抽样设计（seed=20261222）：difficulty 配额预先固定并**有意超抽难题**
  （10/13/6/1）——纯比例抽 30 题只有约 1 题 `1-4 hours`、0 题 `>4 hours`，
  对 planning/filesystem 是否有用的问题几乎无灵敏度。每层内 repo 按比例
  最大余数分配，层内按 instance_id 排序后 `random.Random(20261222).sample`。
  主分析为同题配对差（不加权）+ 分难度报告；按总体难度分布重加权的估计为次要。
- 样本构成：难度 10/13/6/1；repo django 14、sympy 4、sphinx 3、
  matplotlib 2、scikit-learn 2、astropy 2、xarray 2、pytest 1（共 8 个 repo；
  pylint/requests/seaborn/flask 期望席位 <0.6，按比例规则得 0，已记录）。
- 统计提醒：n=30、1 trial、配对比较，分辨率差的置信区间约 ±15–18pp，
  只能检出大效应；resolve 率之外必须同报干净终止率、token、墙钟、成本。

题单（instance_id / difficulty）：

| difficulty | instance_ids |
|---|---|
| <15 min fix (10) | django__django-15127, django__django-12276, django__django-11299, django__django-15368, django__django-12419, matplotlib__matplotlib-24570, pytest-dev__pytest-5809, scikit-learn__scikit-learn-14983, sphinx-doc__sphinx-8621, sympy__sympy-13480 |
| 15 min - 1 hour (13) | astropy__astropy-8707, django__django-15375, django__django-11999, django__django-13343, django__django-16527, django__django-15037, django__django-16256, matplotlib__matplotlib-22871, pydata__xarray-6744, scikit-learn__scikit-learn-26194, sphinx-doc__sphinx-8035, sympy__sympy-13615, sympy__sympy-13031 |
| 1-4 hours (6) | astropy__astropy-13579, django__django-11885, django__django-13212, django__django-16263, sphinx-doc__sphinx-8548, sympy__sympy-12489 |
| >4 hours (1) | pydata__xarray-6992 |

## 2. 执行地选项（生成与判分分开决策）

前提：正式生成需要每题在 base_commit 的可运行环境。官方镜像
`docker.io/swebench/sweb.eval.x86_64.<instance_id>` 内含 /testbed 与装好的
依赖，是最省事的环境来源；裸 checkout 自己装旧版 Python/编译依赖
（sklearn/matplotlib/astropy）是主要坑，不推荐。官方 harness 建议
x86_64 + 120GB 磁盘 + 16GB 内存 + 8 核（全量口径；30 题子集镜像量小得多，
但量级仍是数十 GB，未知项见下）。服务器1 两项都不满足，排除。

### (a) 用户 Mac Docker（arm64）生成

- 证据：官方预构建镜像以 x86_64 为主，Apple Silicon 上靠 Rosetta/QEMU 仿真，
  测试运行约慢 2–5 倍（多源一致；原生 arm64 对照实测约 6.3 倍差）。
  DockerHub 上有部分 arm64 镜像，但 inspect_evals 明确警告其覆盖不全且
  **未剥离 base_commit 之后的 git 历史、会暴露参考修复**——禁用 arm64 镜像，
  只用 x86_64 + Rosetta。生成阶段主要是模型延迟 + cat/grep，仿真代价主要
  落在 agent 自跑测试与本地判分上。
- 优点：零新账号、模型 key 不出本机、镜像跨 3 配置复用（30 个镜像）。
- 未知（待用户确认）：Mac 芯片/内存/可用磁盘、是否已装 Docker Desktop 或
  Colima、Rosetta 是否开启。粗估需 ≥60GB 可用磁盘、Docker 分配 ≥8GB 内存
  （串行单容器生成）；30 镜像实际占用未实测（共享层后可能 20–60GB）。

### (b) 云 sandbox 生成（Harbor + Daytona/Modal/E2B）

- 共同点：x86_64 原生、无仿真；按秒计费，2 vCPU/4GiB 量级约 $0.17–0.24/小时，
  90 run × 约 15 分钟 ≈ 22.5 sandbox-小时，计算费仅约 $4–6（即使 1 小时/run
  也约 $15–21），大概率被免费额度覆盖。真正的摩擦是账号、镜像导入、
  出网与 key 放置，不是算力价。
- Modal：Starter $0/月 + $30/月免费额度（完整额度需绑支付方式，无卡约 $1，
  二手源）；sandbox CPU $0.1419/物理核·时、内存 $0.0240/GiB·时。
  SWE-bench 官方 harness 本身支持 Modal 后端，mini-swe-agent 也有
  swerex_modal 路径，生态最贴。需注册账号 + API token。
- Daytona：无月费按秒计费，$0.0504/vCPU·时 + $0.0162/GiB·时，新账号
  $100–200 免费额度（无卡 $100、二手源称绑卡再 +$100）。风险：低 tier
  出网 allowlist 可能挡模型 API 端点（有评测称开放 egress 需 $500 Tier 3
  充值，未经官方页核实）；Tier 1 上限 10 vCPU/10GiB/30GiB 磁盘。
- E2B：Hobby $0 + 一次性 $100 额度，单会话 ≤1 小时、10 并发、磁盘约
  10GiB——SWE-bench 镜像数 GB 级，template 构建与磁盘上限是硬约束；
  Pro $150/月不划算。排序最后。
- Harbor：开源框架免费，数据集列表含 SWE-Bench，支持约 30 个远程
  sandbox 后端（Daytona/E2B/Modal 等）；Harbor Hub 托管版 Developer
  $0 + $50/月额度（alpha，二手源）。但 LOOM 是自定义 agent，接入 Harbor
  的 agent 接口有额外适配工作量；本轮 90 run 直接用 sandbox SDK 更薄。
  若 Terminal-Bench lane 已决定上 Harbor，可共享账号再评估。
- key 放置（重要）：`coding_agent` 的 write_file 写**本地**文件系统、
  不经 sandbox。agent 在云 sandbox 外、工具在内执行时 write_file 会写错
  地方。可选：① agent 进程进 sandbox（模型 key 随之进入第三方环境，
  需用户明确接受或用限额/短时 key）；② 用 `tools=` 覆盖同名
  run_command/write_file 为远程版（ToolRegistry 静默保留后者，冒烟已钉住
  该行为），key 留在本地；③ 正式跑前给 LOOM 上游加 sandbox-aware
  write_file（最干净，但改被测 harness，须记录版本并重跑冒烟）。

### (c) sb-cli 云端判分

- 证据：`pip install sb-cli`；`sb-cli gen-api-key <邮箱>` 生成 key、
  邮件验证码 `verify-api-key`，key 放 `SWEBENCH_API_KEY` 环境变量。
  提交：`sb-cli submit swe-bench_verified test --predictions_path preds.json
  --run_id <id> [--instance_ids ...]`，支持只交子集；predictions 为
  JSON/JSONL 三字段（instance_id/model_name_or_path/model_patch）。
  mini-swe-agent 文档称其免费、约 20 分钟出结果。
- **关键未知**：官方文档 get-quotas 示例里 `swe-bench_verified test`
  剩余 quota = 1（dev split 约 997，但 Verified 只有 test）。示例是否
  代表新账号默认额度、刷新周期多长、部分提交是否消耗 quota，均未核实。
  三配置需要 3 次提交，若 quota=1 则 sb-cli 只能判 1 个配置。
  决策顺序：用户建 key 后**先跑 `sb-cli get-quotas` 再生成**；quota 不够
  时用 sb-cli 判 1 个配置作官方口径校准、其余走本地/云 harness，或全部
  本地 harness 判分。切勿拿冒烟提交烧 quota。

### 推荐

1. **首选：Mac Docker 生成 + sb-cli 判分（quota 够时）**。零新付费账号、
   key 不出本机；前提是 Mac 规格过线（见决策项）。
2. 次选：Modal sandbox 生成（x86 原生、额度覆盖）+ sb-cli/Modal 内
   harness 判分；需用户注册并绑支付方式，key 放置按上文 ② 或 ③。
3. Daytona/E2B/Harbor 本轮不推荐（egress/磁盘/适配摩擦 > 收益）。

## 3. LOOM coding 适配形态（已设计 + 离线冒烟通过）

代码：`bench/adapters/swe/adapter.py`、`smoke.py`、`README.md`；
冒烟结果 `bench/ablation-v3/pilot/swe-smoke.json`（ScriptedModel，零花费，
服务器1 uv Python 3.12 离线跑，EXIT 0）。

三配置（同模型/同 prompt/同预算/同 shell 工具，只变中间件）：

| 配置 | 装配 | 工具集（实测） |
|---|---|---|
| coding | `coding_agent` = Planning + shell | run_command, write_file, write_plan, update_step, read_artifact |
| coding_minus_planning（=simple+shell） | 手工栈 `simple_agent` + 与 coding_agent 逐字相同的两 shell 工具 | run_command, write_file, read_artifact |
| coding_plus_filesystem | `coding_agent` + FilesystemMiddleware（root 在 repo 外的 scratch） | coding 全部 + read_memory, write_memory |

设计要点（均已在代码注释与冒烟中钉住）：

- coding 预设只有 run_command/write_file 两个审批门禁工具，读文件靠
  `cat`；write_file 是整文件重写（大文件输出 token 贵，是被测工具集的
  固有属性）。read_artifact 由 AgentLoop 自动加到所有配置，公平。
- 审批：每个不同的门禁调用都会暂停 loop 等审批；benchmark 无人工审批，
  适配器自动 resume approve=True 并计数（冒烟：coding/minus 各 2 次、
  plus 3 次）。PolicyMode.DONT_ASK 不可用——Policy 对非 read 工具直接 deny。
- filesystem 的 root 必须在 repo 外：放 repo 内会注入 repo 的 AGENTS.md
  且把 .loom/memory.md 写进工作区污染 patch。冒烟验证 memory 写在
  scratch、patch 不含 .loom 路径。注意 filesystem 只提供
  read_memory/write_memory，不是通用文件读写。
- sandbox 限额统一收紧：LocalSandbox 默认 30 秒/1M 字符输出对 SWE-bench
  都不对（测试超时、一次 cat 大文件注入约 25 万 token）；适配器统一
  timeout=120s、max_output=50k 字符，三配置一致。
- prompt 模板：题面 + 工具说明 + 规则（最小修改、不改测试、不用网络、
  不看 base 之后的历史、完成时停工具给总结）。不含 hints/gold/test 信息。
- patch 提取：`git add -A`（排除 .loom/__pycache__/*.pyc）+
  `git diff --cached`，再 reset；裸 `git diff HEAD` 会漏新建文件。
  改动测试文件只在 manifest 标记、不剥离（官方 harness 判分前会重置
  测试文件；剥离会掩盖 agent 行为）。
- predictions.jsonl 三字段与官方 harness/sb-cli 一致；校验器比官方更严
  （null patch、多余/gold 键、重复/未知 id、非 diff、截断 hunk、缺题
  全部判 fail），冒烟 8 种 mutation 全部被拒，好格式通过；提取的 patch
  在 pristine 副本上 `git apply --check` 通过且真修复了合成 bug。
- 预算提案（待 pilot 校准）：steps=100、wall=1800s、单工具 120s。
  对照 mini-swe-agent 的 250 步/$3 每题上限。
- 真实模型 smoke 本轮未跑：零新增花费无法保证（sub2api 单价未知、
  任何真实调用都可能计费），按任务默认不跑；执行地定版后先 1 题 pilot
  校准 token/墙钟再定正式预算上限。

## 4. 成本估算（90 run = 30 题 × 3 配置）

- 业界量级（来源与不确定性）：SWE-bench bash-only 榜 44 个 run 的
  每题成本中位 $0.344、范围 $0.028–1.53（mini-swe-agent scaffold，
  2025-07 至 2026-02 数据的二手汇总）；mini-swe-agent 配置上限
  $3/题、250 步；Ramp 子集上 GPT-5.6 Sol 约 $0.99/题、Opus 级约
  $1.1–1.8/题。任务书的 $1–3/题/配置属保守上沿。
- LOOM 修正因素：工具集弱于 mini-swe-agent（整文件重写、cat 读文件、
  无专用编辑工具），planning/filesystem 还多出工具轮次，单题 token
  大概率高于同模型 mini-swe-agent。单题量级估：15–60 次模型调用、
  input 累计约 15–30 万 token（对照 GPT-5-mini 实测约 19.3 万 input /
  0.8 万 output / 15 次调用）、墙钟约 5–20 分钟。
- **sub2api 实际单价未知**（gpt-5.6-sol 经中转的计价方式未核实），
  美元数只能按业界量级估：90 run × $1–3 = **$90–270**，建议模型预算
  上限批 **$300**，1 题 × 3 配置 pilot 实测后收紧；pilot 本身约 $3–9。
- 执行算力：Mac 本地约 $0；云 sandbox 约 $4–21（见 §2b），免费额度
  大概率覆盖。判分：sb-cli 免费（quota 未知）；本地 harness 判分
  90 题次测试运行，Mac 仿真下约数小时量级，未实测。
- 墙钟总量：生成串行约 7.5–30 小时；3–5 并发约 2–8 小时（Mac 单机
  并发受内存/仿真限制，云 sandbox 并发容易但 key/额度另算）。

## 5. 需要用户决策项

1. **Mac 规格**：芯片、内存、可用磁盘、Docker Desktop/Colima 是否已装、
   Rosetta 是否开启——决定首选路线是否成立。
2. **sb-cli 账号**：是否用本人邮箱建 API key（建后先 get-quotas 查
   verified test quota，再决定判分路线）；key 只进环境变量/安全存储。
3. **云账号（仅当 Mac 不过线）**：是否注册 Modal 并绑支付方式；
   key 放置选 ②工具覆盖 ③上游改 write_file（①key 进 sandbox 需明示）。
4. **预算上限**：模型费建议批 $300 上限（估 $90–270 + pilot），
   pilot 后回报实测再确认正式跑；sub2api 单价若可查请提供以便精算。
5. 预算/步数口径确认：steps=100、wall=30 分钟/题是否可接受
   （影响与业界 250 步口径的可比性说明）。

## 来源（2026-12-22 查）

- 数据集：HF datasets-server API 实拉（500 题字段与分布为实测值）。
- sb-cli：swebench.com/sb-cli 官方文档（submit/get-quotas/quick-start）、
  mini-swe-agent 文档（免费、约 20 分钟）。
- arm64：inspect_evals SWE-bench README（arm64 镜像泄漏警告）、
  SWE-bench arm64 原生容器实测文（6.3 倍）、多家 harness 文档（2–5 倍）。
- 云计费：Modal/E2B 官方 pricing 页；Daytona/Harbor Hub 数字为二手
  汇总（已标注），正式注册前须以官方页复核。
- 成本：SWE-bench bash-only 榜成本汇总、mini-swe-agent $3/题上限、
  Ramp SWE-Bench 子集成本表。均为量级参考，非本项目实测。

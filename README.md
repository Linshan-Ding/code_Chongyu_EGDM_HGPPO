# 基于成对复验的大模型调度程序进化

本仓库研究动态人机协作生产系统中的资源迁移、布局选择和派工。论文主方法 `fixed-pooled` 在离线阶段使用 DeepSeek V4.1-Flash High 生成完整的在线调度程序，按成对仿真结果决定哪些改动进入种群。在线部署执行一份冻结程序。

**方法身份**　正式实验在训练前登记 `always`（GPT 外层始终改写）为主方法。11 种方法的部署程序均在揭盲前冻结。查看正式结果后，论文选定 `fixed-pooled` 为主方法。本文针对该选择的统计属于事后分析。原始主表、统计参照、报告和证据包按原协议保存。[正式成绩](outputs/formal-v4/formal/blind/methods.csv) · [论文主表](outputs/paper/main.csv) · [冻结程序来源](outputs/formal-v4/formal/deployment/provenance.json)

## 从 GitHub 复现论文结果

GitHub 版本包含 11 种方法的全部盲测和迁移成绩、设计种子结果、训练曲线、冻结规则、统计检验和正式报告。完整逐动作证据 ZIP 与 Graph-Residual 网络权重保存在作者本地。克隆后，在仓库根目录打开 PowerShell，指定 Python 3.13 解释器并运行以下命令。

```powershell
$py = 'E:\anaconda3\envs\python3.13\python.exe'
& $py -m pip install -r requirements.txt
& $py scripts/reproduce.py
```

在 GitHub 克隆中，默认命令从已发布的逐例成绩、分种子成绩和冻结清单重建五张论文表，写入 `outputs/paper/`，可离线执行。机制分析明细、训练曲线和三份 PDF 已随库发布，可直接引用。[论文表和机制分析](outputs/paper/) · [原始表格、曲线和报告](outputs/formal-v4/formal/)

持有完整证据 ZIP 时，可用 `--evidence` 指定路径，也可将它放在 `outputs/formal-v4/formal/正式实验证据.zip` 后运行默认命令。此时程序按原 55 文件清单校验数据，从 ZIP 读取排程、图模型权重及源码快照，重建正式表图、报告与条件筛选明细。默认恢复目录为 `result/reproduction/formal-v4/`，其中 `published/` 保存重建的正式报告。重复执行可复用已恢复文件。

原正式运行使用 Python 3.13.7、NumPy 2.4.4、SciPy 1.16.2 和 PyTorch 2.11.0+cu128，在 CPU 上执行仿真与图模型训练。本次离线重构使用 Windows 上的 NumPy 2.3.3、SciPy 1.16.2、PyTorch 2.11.0+cu128、Matplotlib 3.10.6 和 PyMuPDF 1.28.2。运行 `--tables-only` 只需表格与冻结清单。完整出图还需要 Matplotlib 能识别的中文字体。

| 目的 | PowerShell 命令 | 输入与产物 |
|---|---|---|
| 快速复现排名与推断 | `& $py scripts/reproduce.py --tables-only` | 读取已发布的逐例、分种子及冻结记录，生成主表、迁移表、分规模表、设计种子表和 55 项比较 |
| 全量物理回放 | `& $py scripts/reproduce.py --verify-schedules --evidence 'D:\archives\正式实验证据.zip'` | 从证据包重放 9,072 份排程，核对工序、资源可行性、逐单完工与拖期，并检查重构代码的选择和部署行为。输出 `outputs/paper/schedule-replay-audit.json` |
| 自定义证据位置 | `& $py scripts/reproduce.py --evidence 'D:\archives\正式实验证据.zip' --work-dir result/my-reproduction --output outputs/my-paper` | 指向同一 SHA-256 的证据包，在独立目录生成原报告及论文结果 |
| 工程回归测试 | `& $py -m pytest -q` | 对临时夹具运行调度、统计与复现测试 |

完整恢复涉及 94,759 个有校验值的文件。原证据 ZIP 大小为 449,828,471 字节，SHA-256 为 `1589b603a78f253ce61a7fe738dd3217ec11b9e433e25fd36248f35032c0fd7f`。GitHub 保存原清单中的 53 份文件和全部 10 份论文分析与核验文件。原交付核验逐字节检查 49 个表格、报告文本及部署文件，另外检查三份 PDF 的页数与提取文本，并记录渲染结果。[55 文件清单](reproducibility/formal-v4-sha256.json) · [原始交付核验](outputs/formal-v4/formal/交付复现核验.json)

## 实验结果和统计口径

| 冻结程序与面板 | 平均拖期（分钟/单） | 11 种方法中的排名 | 逐例最优数（含并列） |
|---|---:|---:|---:|
| 论文主方法 `fixed-pooled`，288 道盲测题 | 225.8224 | 1 | 61 |
| 原登记主方法 `always`，288 道盲测题 | 227.2142 | 3 | 47 |
| 论文主方法 `fixed-pooled`，48 道迁移题 | 196.5303 | 3 | 8 |
| 条件启用 GPT 改写 `adaptive`，48 道迁移题 | 195.0685 | 1 | 10 |

每个订单的拖期为 `max(0, 完工时刻 − 交期)`。先在每道题内对订单取算术平均，再对算例等权平均。RH-ALNS 在每道题内先平均三个预登记求解种子 457、631、829。逐例最优的绝对容差为 `1e-8` 分钟。表中的 `mean_case_p95_ms` 是各算例单步决策耗时 P95 的均值，`mean_decision_ms_per_case` 是各算例累计在线决策耗时的均值，均取自原始测量。

| 要查阅的结果 | 文件 |
|---|---|
| 11 种方法的盲测、迁移和分规模排名 | [盲测主表](outputs/paper/main.csv) · [迁移表](outputs/paper/transfer.csv) · [五个规模分组](outputs/paper/by-size.csv) |
| 设计种子的独立结果与组内离散程度 | [两个面板的种子成绩](outputs/paper/design-seeds.csv) |
| 事后推断、条件子代的成对比较与来源 | [55 项比较](outputs/paper/blind-pairwise.csv) · [逐候选](outputs/paper/mechanism-candidates.csv) · [逐轮](outputs/paper/mechanism-by-round.csv) · [机制汇总](outputs/paper/mechanism-summary.json) |
| 原登记的十项比较、逐例成绩与正式报告 | [原盲测逐例数据](outputs/formal-v4/formal/blind/per-case.csv) · [原迁移逐例数据](outputs/formal-v4/formal/transfer/per-case.csv) · [原实验报告 PDF](outputs/formal-v4/formal/正式实验报告.pdf) · [原框架与伪代码 PDF](outputs/formal-v4/formal/框架与伪代码.pdf) |
| 本次离线验收 | [原报告重建核验](outputs/paper/report-rebuild-audit.json) · [排程回放和重构代码核验](outputs/paper/schedule-replay-audit.json) |
| 搜索、学习、调参与计算成本 | [原训练曲线](outputs/formal-v4/formal/training-curves.pdf) · [固定诊断集逐轮成绩](outputs/formal-v4/formal/search-curves.csv) · [实际在位轨迹](outputs/formal-v4/formal/incumbent-trajectories.csv) · [图模型记录](outputs/formal-v4/formal/graph-training.json) · [规则调参](outputs/formal-v4/formal/rule-tuning.json) · [离线成本](outputs/formal-v4/formal/design-costs-by-method.csv) |

原正式表的 `primary_minus_method` 表示 `always` 减去行方法，Holm 校正在该面板预登记的十项比较内进行。论文的 `blind-pairwise.csv` 将 11 种方法全部 55 对纳入同一个 Holm 校正族。`mean_a_minus_b_minutes` 小于零表示 A 的拖期更低。每个 95% 区间为逐对区间，按规模分层，先抽物理配置再抽同配置算例，共 10,000 次重采样。双侧检验使用 40,000 次配置级配对符号置换，随机种子为 20261126。论文主方法比 `always` 的均值低 1.3918 分钟，逐对 95% 区间为 [−3.3808, 0.4094] 分钟。[统计实现](agent/formal/statistics.py)

## 论文主方法的框架与算法

离线个体是一套可执行调度程序，能决定何时迁移资源、生成哪些候选布局、选择何种布局以及如何派工。`fixed-pooled` 固定父代和供体选择、变异组合与评估预算。模型在此流程内诊断开发表现，给出规则改动和可观察的启用条件，并可修复未通过检查的改动。每一项改动编译为两个完整子代。`U` 直接使用该改动，`H` 在条件成立时使用该改动，其余状态沿用父代。

```mermaid
flowchart TD
    A[公开可行程序与开发记录] --> B[DeepSeek 诊断、生成改动和启用条件]
    B --> C[编译 U 与 H，检查可行性，按预算修复]
    C --> D[在相同的 4 道发现题上评估，选 1 项改动]
    D --> E[两批独立复验题 A 和 B，每批 4 道]
    E --> F[U 与在位程序比较，H 同时与在位程序及 U 比较]
    F --> G[合格程序可进入种群与历史候选集合]
    F --> H[在 2 道独立原规模题上复验，决定是否替换在位程序]
    G --> I[下一轮]
    H --> I
    I --> B
    G --> J[全部设计种子完成后，用 144 道选模题冻结 1 个程序]
    J --> K[在线执行迁移、布局和派工决策]
```

| 步骤 | `fixed-pooled` 算法伪代码 |
|---:|---|
| 1 | 对每个设计种子，以公开可行程序初始化种群和在位程序 `I`。 |
| 2 | 每轮根据已见开发记录进行诊断。以在位程序为首选父代，按固定混合算子提出至多 4 项改动，编译 `U,H`，校验、去重并按剩余调用预算修复。 |
| 3 | 在共同初态分别运行候选至订单全部完工。用 4 道发现题筛选一项改动，在 A、B 两批新题上分别比较 `U−I`、`H−I` 和 `H−U`。 |
| 4 | 按题数合并两批差值。`U−I < −ε` 时 `U` 合格。`H−I < −ε` 且 `H−U < −ε` 时 `H` 合格。按已登记名额送交晋升，`H` 参评时同时带上其 `U` 对照。 |
| 5 | 在两道独立晋升题上复查相应差值，符合条件时更新在位程序。依次按新在位、合格候选和已有成员保留至多 6 个个体，记录种群历史。 |
| 6 | 三个种子各完成 30 轮后，从历代获准进入种群的不同程序及冷起点中，用 144 道独立选模题选出单个部署程序。平局时优先较短表示，再按程序散列决胜。 |

其中 `ε = 1e-8` 分钟。90 轮共记录 64 次条件子代成对评估。29 次 `H` 优于当时的在位程序，其中 7 次也优于对应的 `U`。其余 22 次能够通过仅对在位程序的比较。这个计数描述复验如何筛选候选。现有实验没有单独估计这道检查对最终拖期的因果效应。

最终部署程序来自设计种子 307、第 25 轮的交叉改动，采用 `U` 版本并保留父代已有逻辑。恢复证据后可查 `variants/fixed-pooled/seed-307/r25/round.json` 中的子代、成对成绩与生成回执。相同程序在第 30 轮通过晋升，最终由独立选模题选中。[冻结程序](outputs/formal-v4/formal/deployment/fixed-pooled.json) · [来源与生成回执索引](outputs/formal-v4/formal/deployment/provenance.json)

## 代码和正式实验设置

| 职责 | 实现 |
|---|---|
| 算例、可见状态、动作、仿真与逐订单核验 | [数据](data/) · [环境](environment/) · [整场执行与回放](agent/formal/simulation.py) |
| 诊断与生成、父代选择、种群更新 | [进化流程](agent/formal/evolution.py) · [模型请求与回执](agent/formal/design_client.py) |
| 子代编译、两批比较、晋升、部署选模 | [子代生成](agent/formal/variation.py) · [程序语法](agent/design/framework_edits.py) · [成对复验与晋升](agent/formal/confirmation.py) · [冻结选模](agent/formal/selection.py) |
| GPT 流程变体、学习与运筹对照 | [外层流程](agent/formal/outer.py) · [Graph-Residual](agent/formal/graph_learning.py) · [规则与滚动优化](agent/baselines/) |
| 原协议、论文口径与证据读取 | [预登记配置](agent/formal/protocol.py) · [论文分析](reproducibility/paper.py) · [证据复现](reproducibility/release.py) |
| 原登记报告、科研绘图与逐单审计 | [原报告生成](agent/formal/publication.py) · [绘图与 PDF](agent/formal/figures.py) · [审计函数](agent/formal/audit.py) |

11 种方法包括 `fixed-pooled`、`always`、`adaptive`、`random-workflow`、EoH、EvoDR、Graph-Residual、Periodic-ATC、Urgent-ATC、RH-MILP 和 RH-ALNS。六种生成式方法均由 DeepSeek 生成程序，种子为 101、211、307。`always` 和 `adaptive` 另使用 GPT 改写外层流程。EoH 和 EvoDR 是针对本调度环境的适配。每方法每种子每轮最多 3 次内层调用、17,800 个输出 token、64 个候选仿真名额及 6 个晋升名额。图模型从三个随机初始化训练。规则和滚动搜索在开发题上标定。[方法预算](outputs/formal-v4/formal/design-budgets.csv) · [外层启用审计](outputs/formal-v4/formal/outer-activation-audit.json)

盲测覆盖 4 阶段 35 单、6 阶段 80 单、8 阶段 160 单三种规模，每种各 96 题，包含三个场景、两档负荷和两档迁移时间。144 道选模题与盲测题独立。迁移面板将同一冻结程序用于 50 单和 100 单各 24 题。正式运行环境、模型尝试与实际耗时可在恢复目录的 `runtime.json` 及发布的 [用量记录](outputs/formal-v4/formal/usage.json) 中核对。

## 从空目录独立运行原协议

以下命令用于读者从头设计、训练、选模并运行原协议下的所有正式实验。内层需要 DeepSeek 官方 API，模型别名为 `deepseek-flash`，配置为 `thinking.type=enabled`、`reasoning_effort=high`。通过 `DEEPSEEK_KEY_FILE` 指定本地密钥文件。两个 GPT 外层组需要已登录 ChatGPT 套餐的 Codex，使用 `gpt-6.2-sol`、推理强度 `max`。重新请求在线模型可能产生不同程序。

```powershell
# 在上一节设置的 $py 环境中执行。将路径改为自己的密钥文件。
$env:DEEPSEEK_KEY_FILE = 'D:\keys\deepseek.txt'
& $py scripts/run_all.py --profile formal --phase all --root result/independent/formal
```

中断后重复同一条命令续跑。独立实验的原始记录位于 `result/independent/formal/`，生成的表图、部署程序和证据包位于其 `published/` 子目录。默认 12 个仿真进程、8 个设计或基线任务线程，可用 `--workers` 和 `--design-workers` 调整。原正式实验在小、中、大规模上均完成了评测，本文重构使用原记录。下列命令分别查看状态、运行分阶段入口及回放单例。

```powershell
& $py scripts/run_all.py --phase status --root result/independent/formal
& $py scripts/run_all.py --help

# 已做完离线恢复后，用论文冻结程序求解一例并核验
$case = Get-ChildItem -LiteralPath 'result/reproduction/formal-v4/instances' -Filter 'ft-blind-*.csv' |
    Sort-Object Name | Select-Object -First 1
& $py scripts/run_all.py --phase solve --program 'outputs/formal-v4/formal/deployment/fixed-pooled.json' --instance $case.FullName --root result/single-formal
```

独立实验可按 `register → graph/tune/design → freeze → curves → evaluate → verify → report → pack` 分阶段运行。每一步沿用 `scripts/run_all.py --phase 阶段名 --root result/independent/formal`。在本次已发布研究的默认正式路径上，原入口转到独立恢复目录进行复现，原报告始终可供逐项对照。

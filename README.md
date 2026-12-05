# 基于成对复验的大模型调度程序进化

本仓库研究动态人机协作生产系统中的资源迁移、布局选择和派工。论文主方法 `fixed-pooled` 在离线阶段使用 DeepSeek V4.1-Flash High 生成完整的在线调度程序，按成对仿真结果决定哪些改动进入种群。在线部署执行一份冻结程序。

**方法身份**　正式实验在训练前登记 `always`（GPT 外层始终改写）为主方法。11 种方法的部署程序均在揭盲前冻结。查看正式结果后，论文选定 `fixed-pooled` 为主方法。本文针对该选择的统计属于事后分析。原始主表、统计参照、报告和证据包按原协议保存。[正式成绩](outputs/formal-v4/formal/blind/methods.csv) · [论文主表](outputs/paper/main.csv) · [冻结程序来源](outputs/formal-v4/formal/deployment/provenance.json)

学校服务器已完成 PCE 两个变体的补充消融。[实测结果与离线复现命令](#已完成的-pce-补充消融实验) · [学校服务器运行命令](#在学校-linux-服务器运行-pce-补充消融实验)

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

## 已完成的 PCE 补充消融实验

三组各完成 3 个设计种子 × 30 轮，共 270 轮。此次追加消融复用已揭盲的 288 道原盲测题和 48 道迁移题。下表为三个设计种子等权的无权平均拖期，单位为分钟/单，越低越好。[补充实验报告](outputs/pce-ablation-v1/报告.md) · [原盲测题逐种子成绩](outputs/pce-ablation-v1/blind/by-seed.csv) · [迁移题逐种子成绩](outputs/pce-ablation-v1/transfer/by-seed.csv)

| 方法 | 原盲测题 | 迁移题 |
|---|---:|---:|
| 完整 PCE（`fixed-pooled`） | 228.5710 | 197.5156 |
| 变体 1（`pce-incumbent-only`） | **227.0377** | 196.8050 |
| 变体 2（`pce-u-only`） | 228.3644 | **196.7331** |

每组另用独立选模题冻结一个实际部署程序，与八个历史对照共同排名。11 种部署方法中，变体 1 在原盲测题排第一（225.7514），完整 PCE 在迁移题排第一（194.4924）。[原盲测题部署排名](outputs/pce-ablation-v1/blind/deployment-ranking.csv) · [迁移题部署排名](outputs/pce-ablation-v1/transfer/deployment-ranking.csv) · [两项预指定配对检验](outputs/pce-ablation-v1/blind/paired-contrasts.csv) · [诊断曲线](outputs/pce-ablation-v1/search-curves.pdf)

**预算核对。** 服务端汇总了 742 次逻辑请求的成功回执。`pce-incumbent-only` 的种子 211 第 15 轮有一次修复请求超时，原尝试被移至单独目录后，同一请求被重新发送。该轮成功回执合计 16,641 个输出 token，超时尝试的实际消耗未知，按请求上限最多另计 7,800 个。该轮物理输出总量因此在 16,641 至 24,441 之间，无法确认是否低于或等于登记上限 17,800。服务器逐轮表中的 742 次物理尝试未计入这一次超时，结合单独记录共 743 次。论文中比较设计成本时应披露这项偏差。[服务端原始逐轮表](outputs/pce-ablation-v1/round-costs.csv) · [超时记录](reproducibility/pce-ablation-v1/transport-failures/03-repair-attempt-0001-timeout.json) · [恢复记录](reproducibility/pce-ablation-v1/transport-failures/recovery.json)

逐例成绩、冻结程序、训练曲线、统计检验和报告均可直接下载。随附的 4.22 MiB 运行记录包可离线重建表格，包含逐轮候选、模型回执、两套面板的排程核验摘要和执行环境。GitHub 归档清除了 tar 文件头中的学校账户与组标识，包内 17,464 个文件与学校原包逐份字节一致。完整逐动作回放需要原运行目录中的排程。发布清单列有学校原包及 GitHub 归档的 SHA-256、学校结果包内 20 个文件的逐文件 SHA-256 和本地生成的曲线 PNG 的 SHA-256。[结果目录](outputs/pce-ablation-v1/) · [运行记录包](reproducibility/pce-ablation-v1/pce-run-records.tar.gz) · [发布清单](reproducibility/pce-ablation-v1/published-sha256.json)

在仓库根目录打开 PowerShell，可以从已归档记录重建报告，无需模型密钥。首次恢复使用新的空目录，后续可单独执行最后一条命令。重建产物在 `result/reproduction/pce-ablation-v1/published/`。

```powershell
$py = 'E:\anaconda3\envs\python3.13\python.exe'
$archive = 'reproducibility/pce-ablation-v1/pce-run-records.tar.gz'
$expected = ((Get-Content -Raw "$archive.sha256") -split '\s+')[0]
if ((Get-FileHash -Algorithm SHA256 $archive).Hash -ne $expected) { throw '运行记录包校验失败' }
$work = 'result/reproduction/pce-ablation-v1'
New-Item -ItemType Directory -Force $work | Out-Null
tar -xzf $archive -C $work
if ($LASTEXITCODE -ne 0) { throw '解压失败' }
& $py scripts/run_all.py --profile pce-ablation --phase report --offline --root $work
```

## 在学校 Linux 服务器运行 PCE 补充消融实验

本节使用独立配置 `pce-ablation`。实验复用已揭盲的正式固定题，属于追加消融分析。三个组在学校服务器同期冷启动，均以 DeepSeek V4.1-Flash High 提出相同格式的改动。每组运行种子 101、211、307，每种子 30 轮。学校服务器只需 CPU 和 DeepSeek 服务。

| 实验组 | H 在两批合并复验与独立晋升中的规则 | 进入后续反馈与选模的程序 |
|---|---|---|
| 完整 PCE `fixed-pooled` | H 同时胜过在位程序 I 和匹配的 U | 按原流程入选的 U、H 及公共冷起点 |
| 变体 1 `pce-incumbent-only` | H 胜过 I 即通过。匹配的 U 随 H 晋升复验，记录 H−U | 同完整 PCE，放宽两处胜出判定 |
| 变体 2 `pce-u-only` | 仅对 U 去重、仿真、复验和晋升。原提案的条件保存在审计记录 | U 及公共冷起点 |

通过两批复验的候选可以进入种群，独立晋升决定是否更换在位程序。最终冻结时，每条链已入选的程序与公共冷起点在同一套 144 道选模题上比较。

三组共用原题 ID、种子、参数及排列顺序。开发题 1,260 道，固定诊断题 36 道，独立选模题 144 道，原盲测题 288 道，迁移题 48 道。每轮分配相同的四个提案名额，最多 3 次逻辑调用、17,800 个输出 token、64 个候选仿真名额、6 个晋升仿真名额。九条链最多合计 810 次逻辑调用。以实际用量记账。九条链全部完成后才开启独立选模冻结和测评。[进化实现](agent/formal/evolution.py) · [复验及晋升](agent/formal/confirmation.py) · [算例来源](reproducibility/pce_inputs.py)

### 1. Windows 本地打包、校验与上传

在本项目根目录打开 PowerShell。输入为当前源码、原冻结清单、算例登记表和两份逐例成绩。输出为 `result/handoff/` 下的压缩包与校验文件。打包和校验可离线进行。将下面的 SSH 登录地址改为学校提供的地址。

```powershell
$py = 'E:\anaconda3\envs\python3.13\python.exe'
& $py scripts/run_all.py --profile pce-ablation --phase bundle --offline
if ($LASTEXITCODE -ne 0) { throw '打包失败' }
$pkg = Get-Item 'result/handoff/pce-ablation-server.tar.gz'
$sum = Get-Item "$($pkg.FullName).sha256"
$expected = ((Get-Content -Raw -LiteralPath $sum.FullName) -split '\s+')[0]
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $pkg.FullName).Hash -ne $expected) { throw 'SHA-256 不一致' }
$server = '你的用户名@学校登录节点'
ssh $server 'mkdir -p ~/pce-study'
scp $pkg.FullName $sum.FullName "${server}:pce-study/"
```

八个历史对照为 PCE+LLM（`always`）、EoH、EvoDR、Graph-Residual、Periodic-ATC、Urgent-ATC、RH-MILP 和 RH-ALNS，均采用 `formal-v4` 的已发布逐例成绩。移交包带有冻结清单和逐文件校验表。原始大证据 ZIP、图网络权重和密钥保存在作者本地。

### 2. Linux 首次准备与离线预检

登录学校服务器，在持久化个人目录执行首次解压。续跑时直接进入已有项目目录。以 Python 3.13 创建虚拟环境；若学校用环境模块提供 Python，先加载校方对应模块。以下安装命令需要软件源网络，仅负责安装依赖。[PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)

```bash
cd "$HOME/pce-study"
sha256sum -c pce-ablation-server.tar.gz.sha256 && tar -xzf pce-ablation-server.tar.gz
cd pce-ablation-server
python3.13 -m venv .venv
# 仅在校方用 Conda 提供 Python 时，上一行改用下行
# conda create -y --prefix "$PWD/.venv" -c conda-forge python=3.13 pip
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0'
.venv/bin/python -m pip install 'numpy==2.4.4' 'scipy==1.16.2' -r requirements.txt
.venv/bin/python -m pip check
mkdir -p logs
```

曲线使用中文字体。已有 Noto Sans CJK SC 或思源黑体的服务器可直接运行预检。下面的用户目录安装方式适用于提供 Fontconfig 的 Linux 节点。[Noto CJK 官方字体](https://github.com/notofonts/noto-cjk)

```bash
mkdir -p "$HOME/.local/share/fonts" "$HOME/.cache/pce-mpl"
curl -fL --retry 3 -o "$HOME/.local/share/fonts/NotoSansCJKsc-Regular.otf" \
  https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf
fc-cache -f "$HOME/.local/share/fonts"
export MPLCONFIGDIR="$HOME/.cache/pce-mpl"
.venv/bin/python -c 'from matplotlib import font_manager; font_manager._load_fontmanager(try_read_cache=False)'
bash scripts/run_pce_ablation.sh preflight --offline
```

预检核对移交文件、原始算例登记表和历史成绩的 SHA-256，加载调度配置并检查中文字体。返回 `network=offline`、270 个预定轮次及五类算例数量。本步骤不读密钥、不启动设计或调度仿真。

### 3. 单独配置 DeepSeek 密钥

在 Windows 本地指定已有的密钥文本文件，上传至服务器的私人目录。目录权限为 700，文件权限为 600。密钥文件需含一个有效的 DeepSeek 密钥。

```powershell
$server = '你的用户名@学校登录节点'
$keyFile = 'D:\GPT通用\API文件\deepseek.txt'
ssh $server 'umask 077 && mkdir -p ~/.config/deepseek && chmod 700 ~/.config/deepseek'
scp $keyFile "${server}:.config/deepseek/pce-key.txt"
ssh $server 'chmod 600 ~/.config/deepseek/pce-key.txt'
```

在服务器的项目根目录配置环境。换终端后重新执行下面的 `cd` 和 `export`。真实设计需要计算节点通过 HTTPS 访问 DeepSeek 官方服务；如校方要求使用指定的联网分区，在该分区进行目录检查并提交作业。

```bash
cd "$HOME/pce-study/pce-ablation-server"
export DEEPSEEK_KEY_FILE="$HOME/.config/deepseek/pce-key.txt"
export MPLCONFIGDIR="$HOME/.cache/pce-mpl"
# 可选，仅 GET 官方模型目录并验证 deepseek-flash 的服务型号
bash scripts/run_pce_ablation.sh preflight
```

设计与修复使用 `deepseek-flash`、`thinking.type=enabled`、`reasoning_effort=high`。每项请求、模型回执和实际用量按组、种子和轮次保存。选模、评测、核验及制表均可离线。

### 4. 启动长任务，SSH 与 Slurm 二选一

以下命令均在服务器项目根目录执行。默认从 `.venv/bin/python` 启动，原始记录写入 `result/pce-ablation-v1/`，论文结果写入 `outputs/pce-ablation-v1/`。可用 `PCE_PYTHON` 指定解释器的绝对路径，或在首次启动前将 `PCE_RUN_ROOT` 设为持久化磁盘上的专用目录。自定义运行目录的论文结果位于其 `published/` 子目录。续跑须使用同一目录与同一版代码。脚本默认最多 12 个仿真进程、3 个并行设计任务，按实际 CPU 亲和性与 Slurm 配额取低值，可通过 `PCE_WORKERS` 和 `PCE_DESIGN_WORKERS` 调低。

**普通 SSH 服务器。** 前台和后台命令选择一条执行。后台命令同时保存 PID 和日志。断开终端后可重新登录查看进度。

```bash
# 前台
bash scripts/run_pce_ablation.sh all

# 或在后台启动，输出追加到同一日志
mkdir -p logs
nohup bash scripts/run_pce_ablation.sh all >> logs/pce-ablation.log 2>&1 < /dev/null &
echo "$!" > logs/pce-ablation.pid
ps -p "$(cat logs/pce-ablation.pid)" -o pid,etime,stat,cmd
tail -n 40 logs/pce-ablation.log
bash scripts/run_pce_ablation.sh status
```

进程仍在运行时可用 `tail -f logs/pce-ablation.log` 跟踪。若进程已经退出，恢复上节的工作目录和环境变量，再执行同一条 `nohup` 命令并更新 PID。已落盘的模型回执、轮次和算例按检查点复用。若服务报错，日志和 `status` 给出具体设计链；远端回执缺失且重发会超出轮预算时，运行器会记录并停止该链，保留已取得的证据。

**Slurm 集群。** 从解压后的项目根目录提交，脚本在计算节点从 `SLURM_SUBMIT_DIR` 定位代码。将分区、计费账户、时限改为校方实际参数；校方不要求计费账户时，删除 `--account` 参数。日志目录必须在提交前建立。[Slurm sbatch 参数](https://slurm.schedmd.com/sbatch.html)

```bash
mkdir -p logs
PARTITION='校方分区名'
ACCOUNT='校方计费账户'
WALLTIME='1-00:00:00'  # 按校方时限填写，格式为 天-时:分:秒
submit_pce() {
  sbatch --parsable --partition="$PARTITION" --account="$ACCOUNT" --time="$WALLTIME" \
    --ntasks=1 --cpus-per-task=12 --export=ALL --output=logs/pce-%j.log \
    scripts/run_pce_ablation.sh all
}
job=$(submit_pce)
job=${job%%;*}
printf '%s\n' "$job" > logs/pce-slurm.jobid
squeue -j "$job"
sacct -j "$job" --format=JobID,State,Elapsed,ExitCode
tail -n 40 "logs/pce-$job.log"
bash scripts/run_pce_ablation.sh status
```

作业因时限结束后，在项目根目录恢复环境、变量和上述 `submit_pce` 函数，执行以下命令。新作业号对应一份新日志，原检查点继续生效。

```bash
job=$(submit_pce)
job=${job%%;*}
printf '%s\n' "$job" > logs/pce-slurm.jobid
squeue -j "$job"
```

### 5. 独立阶段、指定设计链及离线重建

`all` 依次执行下列阶段。按阶段运行时在同一项目目录依序执行。只有 `design` 会发送生成请求。九份种子冠军和三份部署选择一同写入 `freeze.json`，从中可查到实际程序与选模成绩。

```bash
bash scripts/run_pce_ablation.sh register --offline
bash scripts/run_pce_ablation.sh design
bash scripts/run_pce_ablation.sh freeze --offline
bash scripts/run_pce_ablation.sh curves --offline
bash scripts/run_pce_ablation.sh evaluate --offline
bash scripts/run_pce_ablation.sh verify --offline
bash scripts/run_pce_ablation.sh report --offline

# 独立恢复指定链，到第 30 轮为止；待其他链也完成后再进行 freeze
bash scripts/run_pce_ablation.sh design --method pce-u-only --seed 211 --through 30
bash scripts/run_pce_ablation.sh status
```

`curves` 在 36 道固定诊断题上得到第 0 至 30 轮的成绩，`evaluate` 保存新程序的逐动作与逐单证据。再次运行这两个阶段可从已缓存排程恢复相应结果表。`verify` 从已存的模型回执和开发评分重放九条设计链，再重放新程序的已有动作、检查资源和工序约束，从逐单完工与交期重算拖期并逐行核对。八个历史对照通过已发布文件的散列验证。最后两步在已经评测的目录中可反复离线执行。

```bash
bash scripts/run_pce_ablation.sh verify --offline
bash scripts/run_pce_ablation.sh report --offline
```

### 6. 论文产物与取回

默认输出目录中的 `blind/` 与 `transfer/` 各含九条设计链的 `seed-cases.csv`、逐种子 `by-seed.csv`、三种子等权的 `seed-means.csv` 和每题三种子均值。主分析以原盲测题三种子等权平均拖期为准。预指定的两项比较为完整 PCE 减变体 1、变体 1 减变体 2，负差有利于前者。先在同种子同题配对，再按题平均三个差值。95% 区间在规模内按物理配置及配置内算例分层重采样 10,000 次，置换检验按物理配置做 40,000 次随机符号翻转。两项原盲测检验统一作 Holm 校正，区间以这三个设计种子为条件。结果见 `blind/paired-contrasts.csv`，逐种子差值另存。

部署表 `deployment-ranking.csv` 汇总 3 个本次冻结的部署程序与 8 个原正式对照，逐例值在 `deployment-cases.csv`。各行注明来源，排名与含并列的逐例最优数均在各自的 11 个方法内重算。历史与本次的在线耗时来自各自机器。验收数量如下。

| 结果单元 | 原盲测题 | 迁移题 |
|---|---:|---:|
| 3 组 × 3 个设计种子的逐例成绩 | 2,592 | 432 |
| 11 种部署方法的逐例成绩 | 3,168 | 528 |

`summary.json` 和 `报告.md` 提供论文摘要与核验数量，`round-costs.csv` 记录逐轮调用、token、候选及晋升仿真、已记录墙钟时间及缺失的中断耗时。`search-curves.csv/pdf` 给出各组各设计种子的固定诊断轨迹。原始回执、排程与恢复检查点保存在运行目录中。

在学校服务器打包表图、冻结程序和核验摘要。使用自定义运行目录时，脚本依据同一环境变量选择其 `published/` 子目录。

```bash
pub="$PWD/outputs/pce-ablation-v1"
if [[ -n ${PCE_RUN_ROOT:-} && "$(realpath "$PCE_RUN_ROOT")" != "$PWD/result/pce-ablation-v1" ]]; then
  pub="$PCE_RUN_ROOT/published"
fi
test -f "$pub/summary.json" && tar -czf "$HOME/pce-study/pce-ablation-results.tar.gz" -C "$pub" .
(cd "$HOME/pce-study" && sha256sum pce-ablation-results.tar.gz > pce-ablation-results.tar.gz.sha256)
```

回到 Windows PowerShell 下载并校验。

```powershell
$server = '你的用户名@学校登录节点'
$dest = 'result/school-results'
New-Item -ItemType Directory -Force $dest | Out-Null
scp "${server}:pce-study/pce-ablation-results.tar.gz" "${server}:pce-study/pce-ablation-results.tar.gz.sha256" "$dest/"
$archive = Join-Path $dest 'pce-ablation-results.tar.gz'
$expected = ((Get-Content -Raw -LiteralPath "$archive.sha256") -split '\s+')[0]
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash -ne $expected) { throw '结果包校验失败' }
tar -xzf $archive -C $dest
```

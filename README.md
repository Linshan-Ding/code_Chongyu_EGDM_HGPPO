# 成对条件进化（PCE）：可重构人机协作装配车间在线调度程序的自动设计

本仓库是该研究的代码与实验记录。大模型在离线阶段提出调度程序，仿真器评估，进化流程决定保留哪一个；在线阶段只执行最终程序，不调用大模型。

## 1. 现状

**第二版（v2）的代码与协议已经完成，研究不设试跑阶段，下一步直接在学校计算平台上运行确证阶段。仓库里还没有第二版的方法比较结果。**

| 项目 | 状态 |
|---|---|
| 仿真器、算例生成器、规则基线 | 从第一版原样迁移，由金标准测试锁定 |
| 算例校准、面板登记、规则调参、微型算例下界 | 已完成（只用 CPU），结果在 `configs/` |
| PCE 及其消融、EoH、ReEvo、EvoDR、独立采样、GPHH、随机编辑 | 已实现；只用离线桩和不用大模型的方法运行过 |
| 评测、统计、报告、核验、Slurm 分片作业 | 已实现；用离线桩跑通了全流程 |
| 部件、确证测试集大小、请求上限、预算 | 未经试跑而固定，依据见 [`docs/protocol.md`](docs/protocol.md) 第 9 节 |
| 协议锁定 | 已锁定，见 `protocol.lock.json` |
| 在线探针 `preflight`、确证阶段 `confirmatory` | **未运行**，需要密钥，在学校计算平台上进行（第 5 节） |

第一版（v1）的结果和复现记录在 [`archive/v1/`](archive/v1/README.md)。v2 重新定义了负载并重新校准了算例，两版的数值不能直接比较（[`docs/benchmark.md`](docs/benchmark.md) 第 9 节）。

## 2. 目录

```
rhca/
  problem/    算例结构、生成器、读写
  sim/        事件驱动的仿真器与可行性检查
  dsl/        调度程序语言：表达式、程序、积压推演、编辑与孪生子代、规范化、精确等价
  llm/        大模型客户端：流式传输、密封的请求与回复、离线桩与重放
  search/     评估服务与各设计方法（pce、eoh、reevo、evodr、sampling、gphh）
  baselines/  规则基线、ALNS、离线 MILP
  study/      校准、面板、调参、下界、协议锁、运行器、评测、统计、报告、核验
  episode.py  一个求解器在一个算例上的回合：缓存、见证、重放、因果性检查
  cli.py      唯一入口：python -m rhca.cli <命令>
configs/      算例设计、校准记录、面板登记、研究设定、提示词
docs/         协议、算例、程序语言、复现说明、校准报告
scripts/      两个测速脚本
tests/        单元、集成与金标准测试
archive/v1/   第一版的结果与复现记录（只读）
paper_assets/ 论文工作区（目前对应第一版）
runs/         实验输出，不进 git
```

## 3. 安装与自检

需要 Python 3.13。不需要 GPU。

```bash
python -m pip install -r requirements.txt
```

```bash
python -m pytest -q
```

```bash
python -m rhca.cli preflight --offline
```

```bash
python -m rhca.cli smoke
```

- `pytest`：约 190 项测试，4 核机器上约 2 分钟。其中金标准测试核对第一版登记的算例和成绩。`python -m pytest -m "slow or not slow"` 连同慢测试一起运行，约 5 分钟。
- `preflight --offline`：核对 Python 与依赖版本、阶段目录所在文件系统的文件锁、一批登记算例的数据散列、校准与调参结果，以及当前源码与协议锁一致。
- `smoke`：用离线桩代替大模型，在小规模算例上把“设计、评测、统计、报告、核验”整条流程跑一遍，4 核机器上约 3 分钟，最后一行应为 `smoke run verified`。桩的回复是从设计空间里随机抽取的，这一步的数值不说明任何方法的好坏。

三项中任何一项不通过，都不要开始实验。在学校计算平台上，这三项要在计算节点上运行（第 5.2 节）。

Windows 上按 `AGENTS.md` 使用 `E:\anaconda3\envs\python3.13\python.exe`，命令相同。

## 4. 研究流程

规则写在 [`docs/protocol.md`](docs/protocol.md)。

```
开发阶段（已完成）          锁定（已完成）          确证阶段（待运行）
校准、登记、调参、下界  ──►  protocol.lock.json  ──►  preflight → design → evaluate → analyze → verify
```

确证测试集的算例和各设计运行的种子由锁定散列导出。打开确证阶段的每条命令都先核对当前源码与锁定的源码一致，不一致则拒绝执行；所以**不要修改 `rhca/`、`configs/`、`requirements.txt` 和 `docs/protocol.md`**。确需改动时，要用 `lock --amend --reason "…"` 登记修订，修订会列在报告里。

| 命令 | 作用 | 需要大模型 |
|---|---|---|
| `preflight` | 核对环境；做一次最小请求和主方法的一整轮真实请求，报告延迟与 token | 是（`--offline` 时否） |
| `design --stage confirmatory` | 执行设计运行，可中断后原样重复；`--shard i/n` 只执行第 i 个分片 | 是 |
| `evaluate --stage confirmatory` | 最终程序、调参后的规则和起始程序在测试面板上仿真；`--trajectories` 另外评测每次运行途中的输出 | 否 |
| `analyze --stage confirmatory` | 统计、表格和报告，写 `runs/confirmatory/analysis/` | 否 |
| `verify --stage confirmatory` | 从密封记录重放整个阶段并逐条核对 | 否 |
| `status --stage confirmatory` | 各方法已完成的运行数；`--require-complete` 时未全部完成就以状态 1 退出 | 否 |
| `slurm --stage confirmatory` | 写出两个 Slurm 作业脚本：分片的设计作业数组和收尾作业 | 否 |
| `lock --amend --reason "…"` | 登记锁定后的修订 | 否 |
| `smoke` | 离线跑通全流程 | 否 |
| `calibrate`、`panels`、`tune`、`bounds` | 开发阶段的校准、面板登记、规则调参和下界，结果已在 `configs/`，不需要重跑 | 否 |

确证阶段有 140 次设计运行：主方法、4 条主消融和 6 个对比方法各 10 次，6 项补充分析各 5 次；其中 115 次调用大模型。

## 5. 在学校计算平台上运行

学校的共享计算平台用 Slurm 调度。按平台的使用须知：

- 登录节点只用来编辑、提交和查看作业，**不要在登录节点上运行计算**。下面凡是计算都用 `srun` 或 `sbatch` 放到计算节点上。
- 每个 `srun`、`sbatch` 都要用 `-c`（`--cpus-per-task`）写明 CPU 核数，不写默认只有 1 核；`sbatch` 脚本要写明标准输出和标准错误文件。本仓库生成的脚本都已写好。
- 按分配的资源和时长计费（科研币），分配了不用也计费。
- 账号的配额：同时 60 个 CPU 核、512 GB 内存、10 个作业，1 TB 存储。下面的默认设置正好用满 60 核和 10 个作业，内存共 240 GB。

尖括号里的内容请换成实际值。平台的登录地址、端口和账号见平台的使用手册，**不要写进本仓库**（仓库是公开的）。

### 5.1 登录、取代码

```bash
ssh -p <端口> <账号>@<登录节点地址>
```

```bash
git clone https://github.com/Linshan-Ding/code_Chongyu_EGDM_HGPPO.git
```

```bash
cd code_Chongyu_EGDM_HGPPO
```

```bash
git checkout claude/elegant-pasteur-4zaifs
```

（该分支合并进主分支之后，不需要最后一条命令。）登录节点访问 GitHub 不通时，在自己的电脑上下载该分支的压缩包（GitHub 页面上的 Code → Download ZIP），用 `scp -P <端口>` 传到家目录后解压，内容与克隆的相同。

### 5.2 Python 环境与自检

平台的共享软件里有 anaconda（`module avail` 可以查到，路径也列在科研云门户的“资源环境—软件资源”里）。建一个 Python 3.13 的环境（下载安装包不算计算，可以在登录节点上做）：

```bash
module load <anaconda 模块名>
```

```bash
conda create -n rhca python=3.13 -y
```

```bash
conda activate rhca
```

```bash
python -m pip install -r requirements.txt
```

访问 PyPI 慢或不通时，在这条命令后面加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`，用国内镜像安装同样的版本。

```bash
which python
```

记下最后一条打印的解释器路径，下面写作 `<解释器>`。`conda activate` 不可用时，先运行 `conda init bash` 并重新登录，或用 `source activate rhca`。

查看分区和各分区的时长上限，选一个 CPU 分区，下面写作 `<分区>`：

```bash
sinfo -s
```

`TIMELIMIT` 一列是分区的时长上限（`infinite` 为不限），第 5.5 节要用到。

在计算节点上运行第 3 节的三项自检（作业会继承当前 shell 的环境）：

```bash
srun -p <分区> -c 4 --mem=8G -t 00:30:00 python -m pytest -q
```

```bash
srun -p <分区> -c 4 --mem=8G -t 00:30:00 python -m rhca.cli preflight --offline
```

```bash
srun -p <分区> -c 4 --mem=8G -t 00:30:00 python -m rhca.cli smoke --jobs 3
```

### 5.3 密钥

密钥只从环境变量 `DEEPSEEK_KEY_FILE` 指向的文件读取。文件放在仓库之外，里面只有密钥本身（一行，没有别的文字）。密钥不要写进仓库、作业脚本或聊天记录。

```bash
mkdir -p ~/.secrets && chmod 700 ~/.secrets
```

用编辑器把密钥写入 `~/.secrets/deepseek.key`，然后：

```bash
chmod 600 ~/.secrets/deepseek.key
```

```bash
echo 'export DEEPSEEK_KEY_FILE=$HOME/.secrets/deepseek.key' >> ~/.bashrc
```

```bash
source ~/.bashrc
```

请先确认 DeepSeek 账户的余额足够（费用估计见第 6 节）。余额不足时请求返回 HTTP 402，相应的运行停止；充值后重新提交即可续算，已经收到的回复不会重新请求。

### 5.4 在线探针（在计算节点上）

```bash
srun -p <分区> -c 4 --mem=16G -t 02:00:00 python -m rhca.cli preflight --workers 4
```

它在计算节点上检查：能否访问 `api.deepseek.com`、密钥是否有效、模型目录是否把 `deepseek-flash` 对应到 DeepSeek-V4.1-Flash、max 推理强度下 JSON 输出是否可用；然后用真实请求执行主方法的一整轮（最多 3 次请求、约 40 万输出 token，费用不到 1 美元），打印每次请求的耗时、输出 token 和结束原因，写入 `runs/preflight/preflight.json`。每次运行探针都重新请求，不沿用上一次的回复。各项都是 `ok` 才继续。常见的失败：

| 现象 | 原因与处理 |
|---|---|
| `minimal request: ... connection failed` | 计算节点不能访问外网。请向平台管理员确认计算节点能否访问外网或是否有代理；有代理时在 `~/.bashrc` 里设置 `HTTPS_PROXY`，程序会使用它 |
| `HTTP 401` | 密钥无效，或不是 DeepSeek 官方平台的密钥 |
| `HTTP 402` | 余额不足 |
| `key file: Expected exactly one API key` | 密钥文件里除了密钥还有别的文字 |
| `file locks` 失败 | 阶段目录所在的文件系统不支持文件锁，用 `--root` 换到别的存储（第 5.7 节） |

云端不可用时命令会报告实际错误。按 `AGENTS.md`，此时不改用其它模型。探针发现需要改代码时，不要直接修改锁定的文件，先把 `preflight.json` 和报错发回。

### 5.5 提交确证阶段

在登录节点上生成作业脚本（这一步不做计算）：

```bash
python -m rhca.cli slurm --stage confirmatory --partition <分区> --python <解释器>
```

它写出 `runs/confirmatory/slurm/design.sbatch` 和 `finish.sbatch`，并建好日志目录。默认设置：

| 作业 | 资源 | 内容 |
|---|---|---|
| `design.sbatch` | 数组 10 个任务，每个 6 核、24 GB、时长上限 72 小时 | 140 次设计运行按仿真量均衡、方法交错地分成 10 个分片（每片 10–18 次运行）。每个任务同时执行自己分片的全部运行（运行大部分时间在等大模型的回复），每次运行最多 6 个仿真进程。有运行没完成时，暂停 20 分钟后自动再执行，最多 8 次 |
| `finish.sbatch` | 40 核、64 GB、48 小时 | 确认 140 次运行全部完成；评测（含收敛轨迹）、统计、报告、核验；把结果打包为 `runs/confirmatory-results.tar.gz` |

分区的时长上限低于 72 小时时，加 `--hours <小时数>`；其它可调项见 `python -m rhca.cli slurm --help`。生成后提交设计作业：

```bash
sbatch runs/confirmatory/slurm/design.sbatch
```

记下打印的作业号，下面写作 `<设计作业号>`。设计作业结束后自动开始收尾作业：

```bash
sbatch --dependency=afterany:<设计作业号> runs/confirmatory/slurm/finish.sbatch
```

收尾作业先检查全部运行是否完成，没完成就直接退出（第 5.6 节）。

### 5.6 查看进度与续算

```bash
squeue -u $USER
```

```bash
python -m rhca.cli status --stage confirmatory
```

```bash
tail -n 20 runs/confirmatory/slurm/design-<设计作业号>_0.out
```

`status` 只读文件，可以在登录节点上运行，列出各方法完成和已开始的运行数。每个分片的标准输出（`design-<作业号>_<分片>.out`）逐行报告该分片每次运行的结局；因为网络、限流或余额而停止的运行报告为 `stopped (原因)`，作业暂停 20 分钟后自动再执行。8 次都没完成（例如提供方长时间不可用），或作业到了时长上限，问题解决后原样重新提交即可，已完成的运行会被跳过，没完成的从密封记录续算：

```bash
sbatch runs/confirmatory/slurm/design.sbatch
```

只重跑某个分片（例如 3 号）时加 `--array=3`。全部完成后，如果收尾作业因为依赖关系没有执行，再单独提交：

```bash
sbatch runs/confirmatory/slurm/finish.sbatch
```

报告在 `runs/confirmatory/analysis/report.md`。请把 `runs/confirmatory-results.tar.gz`（分析、评测和设计记录，不含体积大的回合见证）传回。

### 5.7 存储

阶段目录默认是 `runs/confirmatory/`。回合见证的文件很多（按预算上限估计不超过约 200 万个文件、约 17 GB），在 1 TB 的配额之内。存储若限制文件数，用 `--root` 把阶段目录放到别处，例如 `--root /<其它存储>/rhca/confirmatory`；这时 `slurm`、`status` 等所有命令都要带同一个 `--root`。确证阶段的种子由锁定散列导出，与目录名无关。

## 6. 资源与费用估计

CPU 侧的数值来自一台 4 核云端容器上的实测和由此的外推，换机器会变（细节见 [`docs/benchmark.md`](docs/benchmark.md) 第 8 节）。

| 项目 | 数值 |
|---|---|
| 全部测试 `pytest` | 约 2 分钟；连同慢测试约 5 分钟 |
| 离线全流程 `smoke --jobs 3` | 墙钟约 3 分钟 |
| 一个回合（起始程序） | S 0.08 秒，M 0.71 秒，L 4.31 秒 |
| 一次设计运行的仿真，用满 400,000 个订单的预算 | 约 1.8–2.2 CPU 小时 |
| 确证阶段的设计期仿真上限（140 次运行，其中 5 次 `gphh-10x` 为 10 倍预算） | 约 340–410 CPU 小时 |
| 确证阶段的一次评测（不含收敛轨迹） | 约 19 CPU 小时 |
| 内存 | 每个仿真进程约 55 MB，一次设计运行的主进程约 65–80 MB，另有至多约 60 MB 的事件记录缓存。3 次全规模运行同时执行、各 2 个仿真进程，15 分钟内合计 0.57 GB。按此估计，设计作业的一个任务（至多 18 次运行、每次 6 个仿真进程）不超过约 10 GB，默认申请 24 GB |
| 回合见证 | 每个仿真订单约 0.23 KB；确证阶段不超过约 17 GB、约 200 万个文件 |

**墙钟时间。** 设计作业的 60 核要完成约 340–410 CPU 小时的仿真，至少需要 6–7 小时；实际时长多半取决于大模型的延迟。PCE 一次运行约 80 次请求，大部分前后相继，墙钟时间约为“请求次数 × 每次请求的平均耗时”再加上仿真时间：每次请求平均 5 分钟时约 7 小时，10 分钟时约 14 小时。在线探针打印的每次请求耗时可以用来估计。

**平台计费。** 设计作业的每个任务按 6 核 × 各自的时长计费，合计不超过 60 核 × 最长任务的时长（例如 15 小时为 900 核时）；自动重试前的等待（每次 20 分钟）也计费。收尾作业为 40 核 × 约 5–10 小时。

**大模型费用。** 按 DeepSeek 公布的 deepseek-flash 价格（每百万 token：输出 0.6 美元，高峰时段 1.2 美元；未命中缓存的输入 0.15/0.3 美元，命中缓存的输入 0.003/0.006 美元）估计。确证阶段 115 次大模型运行，每次至多 80 次请求、320 万输出 token：输出 token 的费用上限约 220 美元（全部非高峰）到 440 美元（全部高峰）；输入每次请求数万 token，大部分是相同的前缀，可以命中缓存。以平均每次请求 3 万输出 token 计，总费用约在 200–400 美元。请以 DeepSeek 当时的价目和账单为准。

## 7. 文档

| 文件 | 内容 |
|---|---|
| [`docs/protocol.md`](docs/protocol.md) | 研究协议：主张、锁定、方法、预算、指标、统计、未经试跑而固定的设定、核验 |
| [`docs/benchmark.md`](docs/benchmark.md) | 问题、仿真器、算例生成、面板、校准结果、规则基线、下界、计算开销 |
| [`docs/calibration.md`](docs/calibration.md) | 校准报告（由 `calibrate` 生成） |
| [`docs/dsl.md`](docs/dsl.md) | 调度程序语言、编辑与孪生子代、规范化、精确等价 |
| [`docs/reproduction.md`](docs/reproduction.md) | 记录的结构、什么可以逐位复现、中断与续算、核验、发布 |
| [`AGENTS.md`](AGENTS.md) | 解释器、大模型和密钥的约定 |
| [`archive/v1/README.md`](archive/v1/README.md) | 第一版的结果与复现方法 |

## 8. 已知的局限

- 全部设计方法只使用一家提供方的一个模型（DeepSeek-V4.1-Flash，推理强度 max）。补充分析 `pce-high-effort` 给出推理强度 high 下的结果。
- 只研究一个问题族，算例是合成的。
- EoH、ReEvo、EvoDR 是按原论文在共同的程序语言和预算下重新实现的，不是原作者的代码；与原文的出入列在 `docs/protocol.md` 第 4.2 节。
- 没有深度强化学习的对比方法。
- 微型算例上的离线模型给出的是下界，不是所仿真问题的最优值；24 个界中有 18 个为 0（`docs/benchmark.md` 第 7 节）。
- 在开发阶段的检查面板上，调参后的参照规则 Urgent-ATC 的平均延期（17.24 分钟）低于各设计方法共用的起始程序（18.41 分钟）。逐例延期的分布很偏，平均延期对少数算例敏感（`docs/benchmark.md` 第 6 节）。
- 不设试跑：部件、确证测试集大小、请求上限和预算没有用大模型的试跑数据核对过，而是按 `docs/protocol.md` 第 9 节的依据事先固定。大模型在 max 推理强度下的实际 token 用量和延迟要到确证阶段才知道。

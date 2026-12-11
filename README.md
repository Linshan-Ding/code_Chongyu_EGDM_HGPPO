# 成对条件进化（PCE）：可重构人机协作装配车间在线调度程序的自动设计

本仓库是该研究的代码与实验记录。大模型在离线阶段提出调度程序，仿真器评估，进化流程决定保留哪一个；在线阶段只执行最终程序，不调用大模型。

## 1. 现状

**第二版（v2）的代码已经完成，研究处于开发阶段。仓库里还没有第二版的方法比较结果。** 这些结果要在学校服务器上用真实的大模型运行之后才有。

| 项目 | 状态 |
|---|---|
| 仿真器、算例生成器、规则基线 | 从第一版原样迁移，由金标准测试锁定 |
| 算例校准、面板登记、规则调参、微型算例下界 | 已完成（只用 CPU），结果在 `configs/` |
| PCE 及其消融、EoH、ReEvo、EvoDR、独立采样、GPHH、随机编辑 | 已实现；只用离线桩和不用大模型的方法运行过 |
| 协议锁、评测、统计、报告、核验 | 已实现；用离线桩跑通了全流程 |
| 在线探针 `preflight`、试跑阶段 `pilot` | **未运行**，需要密钥，在学校服务器上进行 |
| 协议锁定、确证阶段 `confirmatory` | **未进行**，在试跑之后 |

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
- `preflight --offline`：核对 Python 与依赖版本，重新生成一批登记算例并与登记的数据散列比较。
- `smoke`：用离线桩代替大模型，在小规模算例上把“设计、评测、统计、报告、核验”整条流程跑一遍，4 核机器上约 3 分钟，最后一行应为 `smoke run verified`。同时执行的设计运行数默认是可用 CPU 数减 1，可用 `--jobs` 指定。桩的回复是从设计空间里随机抽取的，这一步的数值不说明任何方法的好坏。

三项中任何一项不通过，都不要开始实验。

Windows 上按 `AGENTS.md` 使用 `E:\anaconda3\envs\python3.13\python.exe`，命令相同。

## 4. 研究流程

研究分三个阶段，规则写在 [`docs/protocol.md`](docs/protocol.md)。

```
开发阶段 ──────────────────────────────► 锁定 ────► 确证阶段
校准、登记、调参（已完成）                  lock       design / evaluate / analyze / verify
preflight（在线探针）                                 （--stage confirmatory）
pilot：design / evaluate / analyze / verify
按试跑结果确定预算、确证测试集大小、部件去留
```

| 命令 | 作用 | 需要大模型 |
|---|---|---|
| `calibrate` | 用规则基线校准负载、交期和短算例长度，写 `configs/calibration.json` 与 `docs/calibration.md` | 否 |
| `panels`、`panels --check` | 登记各面板的算例，或逐例核对登记表 | 否 |
| `tune` | 在调参集上给规则基线调参，写 `configs/tuned_rules.json` | 否 |
| `bounds` | 用离线 MILP 计算微型算例的下界，写 `configs/tiny_bounds.json` | 否 |
| `preflight` | 核对环境；做一次最小请求和主方法的一整轮真实请求，报告延迟与 token | 是（`--offline` 时否） |
| `design --stage <阶段>` | 执行设计运行，可中断后原样重复 | 是 |
| `evaluate --stage <阶段>` | 最终程序、调参后的规则和起始程序在测试面板上仿真 | 否 |
| `analyze --stage <阶段>` | 统计、表格和报告，写 `runs/<阶段>/analysis/` | 否 |
| `verify --stage <阶段>` | 从密封记录重放整个阶段并逐条核对 | 否 |
| `status --stage <阶段>` | 各方法已完成的运行数 | 否 |
| `slurm --stage <阶段>` | 生成 Slurm 数组作业脚本，一个任务一次设计运行 | 否 |
| `lock`、`lock --amend --reason "…"` | 锁定协议，或登记锁定后的修订 | 否 |
| `smoke` | 离线跑通全流程 | 否 |

前四条命令的结果已经在仓库里，不需要重跑。重跑会得到相同的文件。

## 5. 在学校服务器上运行

下面的步骤假设服务器是 Linux。尖括号里的内容请换成实际值。

### 5.1 取代码、装环境

```bash
ssh <用户名>@<服务器地址>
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

（该分支合并进主分支之后，不需要最后一条命令。）

准备一个 Python 3.13 的环境，例如用 conda：

```bash
conda create -n rhca python=3.13 -y
```

```bash
conda activate rhca
```

```bash
python -m pip install -r requirements.txt
```

然后运行第 3 节的三项自检。

### 5.2 密钥

密钥只从环境变量 `DEEPSEEK_KEY_FILE` 指向的文件读取。文件放在仓库之外，里面恰好有一个 `sk-` 开头的密钥；密钥不要写进仓库、环境文件、作业脚本或聊天记录。

```bash
mkdir -p ~/.secrets && chmod 700 ~/.secrets
```

用编辑器把密钥写入 `~/.secrets/deepseek.key`，然后：

```bash
chmod 600 ~/.secrets/deepseek.key
```

```bash
export DEEPSEEK_KEY_FILE=$HOME/.secrets/deepseek.key
```

最后一条写进 `~/.bashrc` 后，登录节点和作业里都能读到。

### 5.3 在线探针

```bash
python -m rhca.cli preflight --workers 4
```

它做一次最小请求，再用真实请求执行主方法的一整轮（最多 3 次请求），打印每次请求的耗时、输出 token 数（其中推理占多少）和结束原因，并写入 `runs/preflight/preflight.json`。这个文件用来确定各角色的输出上限和预算，请把它传回。

云端不可用时命令会报告实际错误。按 `AGENTS.md`，此时不改用其它模型。

### 5.4 试跑阶段

试跑阶段有 33 次设计运行（11 种方法各 3 次），其中 27 次调用大模型。

**用 Slurm：**

```bash
python -m rhca.cli slurm --stage pilot --parallel 12 --cpus 2 --hours 24 --output pilot.sbatch
```

```bash
sbatch pilot.sbatch
```

脚本里一个数组任务就是一次设计运行。任务被重新提交时会从已密封的回复和已有的回合续算。计算节点必须能通过 HTTPS 访问 `api.deepseek.com`；需要代理时，在作业环境里设置 `HTTPS_PROXY`。计算节点不能访问外网时，改在能访问外网的节点上用下面的方式运行。

**不用 Slurm：**

```bash
python -m rhca.cli design --stage pilot --jobs 8 --workers 2
```

`--jobs` 是同时执行的设计运行数，`--workers` 是每次运行的仿真进程数。命令可以放在 `tmux` 或 `nohup` 里；中断后原样重复即可。

**查看进度：**

```bash
python -m rhca.cli status --stage pilot
```

某次运行因为网络、限流或密钥问题停止时，状态为 `stopped`，其它运行继续。修好后重新执行同一条命令。

**全部完成后：**

```bash
python -m rhca.cli evaluate --stage pilot --workers 16 --trajectories
```

```bash
python -m rhca.cli analyze --stage pilot
```

```bash
python -m rhca.cli verify --stage pilot --workers 16
```

`--trajectories` 另外评测运行过程中的每个输出程序，用来画收敛曲线，计算量较大，可以先不加。报告在 `runs/pilot/analysis/report.md`。请把分析、评测和设计记录打包传回（`episodes/` 体积大，不需要传）：

```bash
tar czf pilot-results.tar.gz -C runs/pilot analysis evaluation design
```

### 5.5 锁定与确证阶段

试跑结果出来后，按 `docs/protocol.md` 第 9 节的规则确定预算、各角色的输出上限、确证测试集的大小和各部件的去留，改好配置并提交。然后：

```bash
python -m rhca.cli lock --workers 16
```

把生成的 `protocol.lock.json` 提交进仓库。确证测试集的算例由锁定散列导出，此后源码与锁定值不一致时，确证阶段的命令会拒绝执行。确证阶段的命令与试跑相同，把 `--stage pilot` 换成 `--stage confirmatory`。

### 5.6 存储

阶段目录默认是 `runs/<阶段>/`。回合见证的文件很多（按预算上限估计，确证阶段不超过约 200 万个文件、约 17 GB）。集群的家目录若限制文件数或容量，用 `--root` 把阶段目录放到别处，例如 `--root /scratch/<用户名>/rhca/pilot`。试跑阶段各次设计运行的种子由阶段目录的最后一段导出（确证阶段由锁定散列导出），所以同一批运行的所有命令要用同一个 `--root`；换一个目录名得到的是另一批设计运行。

## 6. 资源估计

在一台 4 核云端容器上的实测与由此推算的数值，换机器会变（细节见 [`docs/benchmark.md`](docs/benchmark.md) 第 8 节）。

| 项目 | 数值 |
|---|---|
| 全部测试 `pytest` | 约 2 分钟；连同慢测试约 5 分钟 |
| 离线全流程 `smoke --jobs 3` | 墙钟约 3 分钟，约 7.5 CPU 分钟 |
| 一个回合（起始程序） | S 0.08 秒，M 0.71 秒，L 4.31 秒 |
| 一次设计运行的仿真，用满 400,000 个订单的预算 | 约 1.8–2.2 CPU 小时（由两次四分之一预算的实测外推） |
| 试跑阶段的仿真上限（33 次设计运行） | 约 60–75 CPU 小时 |
| 确证阶段的仿真上限（140 次设计运行） | 约 340–410 CPU 小时 |
| 一次评测：72 个试跑算例 × 9 个求解器（实测） | 约 25 CPU 分钟；核验另需约 5.5 CPU 分钟 |
| 试跑阶段、确证阶段各一次完整评测（外推） | 约 2 CPU 小时、约 16 CPU 小时 |
| 回合见证 | 每个仿真订单约 0.23 KB；一次用满预算的设计运行约 90 MB、约 1.1 万个文件 |

设计期仿真的数值是上限：使用大模型的对比方法每次运行至多评估 80 个程序，用不满仿真预算。评测的外推假设最终程序的运行时间与实测的两个程序相近。

大模型一侧的延迟、token 用量和费用在在线探针之前无法给出。

## 7. 文档

| 文件 | 内容 |
|---|---|
| [`docs/protocol.md`](docs/protocol.md) | 研究协议：主张、三个阶段、方法、预算、指标、统计、试跑规则、核验 |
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
- 调参后的参照规则 Urgent-ATC 在试跑测试集上的平均延期（17.24 分钟）低于各设计方法共用的起始程序（18.41 分钟）。逐例延期的分布很偏，平均延期对少数算例敏感（`docs/benchmark.md` 第 6 节）。
- 预算、各角色的输出上限和确证测试集的大小目前是暂定值，要在试跑之后确定。

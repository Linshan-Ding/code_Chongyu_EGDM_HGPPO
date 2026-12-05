# 基于成对复验的大模型在线调度程序进化（PCE）

论文主方法采用 **PCE（`pce-incumbent-only`，补充实验变体 1）**。DeepSeek V4.1-Flash High 离线为同一项改动生成两个可执行子代。无条件子代 `U` 直接应用改动，条件子代 `H` 仅在可观察的生产状态满足条件时启用改动。两者都与在位程序 `I` 比较。`H` 在合并复验和独立晋升阶段均以 **优于 `I`** 为通过条件，匹配 `U` 的成绩用于度量启用条件的影响。现场每个事件执行一份已经冻结的程序。[论文算法、框架图与伪代码](paper_assets/README.md) · [冻结程序](outputs/manuscript/deployment.json)

**选择时间与证据。** 原正式协议 `formal-v4` 登记的主方法是 `always`。分析原盲测结果后，第一版论文采用 `fixed-pooled`。学校服务器随后完成三组同期补充消融，复用已经揭盲的固定题。查看这次补充分析后，论文选定 `pce-incumbent-only`。两次运行各自冻结的程序、方法标识、预指定比较及方向均可追溯。[论文方法身份](outputs/manuscript/paper-method.json) · [原正式表](outputs/formal-v4/formal/blind/methods.csv) · [补充报告](outputs/pce-ablation-v1/报告.md)

## 论文结果

平均拖期单位为分钟/单，越小越好。先在每道题内对订单的 `max(0, 完工时刻 − 交期)` 取均值，再对算例等权平均。下表区分三种子平均表现和独立选模冻结的单个实际部署程序。

| 评价口径 | 固定题 | PCE 平均拖期 | 排名 | 逐例最优数（含并列） |
|---|---|---:|---:|---:|
| 3 个同期方法，各取 3 个设计种子等权均值 | 原盲测 288 题 | **227.0377** | **1 / 3** | — |
| 同上 | 迁移 48 题 | 196.8050 | 2 / 3 | — |
| 11 个实际部署方法，各用选模集冻结的配置 | 原盲测 288 题 | **225.7514** | **1 / 11** | 79 |
| 同上 | 迁移 48 题 | 195.9653 | 3 / 11 | 13 |

盲测题涵盖 35、80、160 单，各 96 题。迁移题涵盖 50、100 单，各 24 题。三种子分析覆盖同期运行的 PCE、严格双参照组 `fixed-pooled` 和仅无条件子代组 `pce-u-only`。11 行部署表另纳入八个同题历史对照，即 GPT 外层始终改写 `always`、EoH、EvoDR、Graph-Residual、Periodic-ATC、Urgent-ATC、RH-MILP、RH-ALNS。逐例最优使用 `1e-8` 分钟容差。每行的 `source` 给出实验批次。[种子均值及标准差](outputs/manuscript/seed-summary.csv) · [每个种子](outputs/manuscript/by-seed.csv) · [部署排名和耗时](outputs/manuscript/deployment-ranking.csv) · [分规模结果](outputs/manuscript/deployment-by-size.csv)

补充实验预指定两项原盲测题比较。差值为左侧方法减右侧方法，先在同种子、同算例上配对，95% 区间以这三个设计种子为条件，两项双侧检验共同作 Holm 校正。[统计实现](agent/formal/statistics.py) · [完整推断数据](outputs/manuscript/paired-contrasts.csv)

| 预指定方向 | 平均差（分钟/单） | 逐对 95% 区间 | Holm 校正 p |
|---|---:|---:|---:|
| `fixed-pooled` 减 PCE | +1.5333 | [0.4750, 2.7150] | 0.000200 |
| PCE 减 `pce-u-only` | −1.3267 | [−2.5903, −0.2207] | 0.003325 |

## 从 GitHub 离线复现

在完整 GitHub 克隆的根目录执行。默认入口校验学校服务器的发布文件和小型运行记录包，从逐例数据重算排名与配对统计，在 144 道独立选模题的归档成绩上重新选择冻结程序，并追溯主方法的 90 轮。所有命令均使用已有结果，本节无需模型服务。CPU 版环境的安装命令见下文 Linux 章节。

```powershell
$py = 'E:\anaconda3\envs\python3.13\python.exe'
& $py -m pip install -r requirements.txt
& $py -m reproducibility
& $py -m reproducibility --tables-only --output result/reproduction/paper-tables
& $py -m reproducibility --replay-case ft-blind-000-S-D1-65-50
& $py -m pytest -q
```

Linux 激活 Python 3.13 环境后可执行 `python -m reproducibility`。默认论文产物位于 `outputs/manuscript/`。`--tables-only` 仅跳过逐轮机制追踪。`--replay-case` 依据公开登记表生成指定算例，运行冻结程序，逐动作回放并比对已发布的拖期。默认排程与算例写入 `result/reproduction/manuscript-case/`。复用该目录中的算例，或传入自己的同格式 CSV，可单独运行导出的程序。[离线入口](reproducibility/paper.py) · [机制追踪](reproducibility/manuscript_mechanism.py)

```powershell
& $py scripts/run_all.py --phase solve --program outputs/manuscript/deployment.json --instance result/reproduction/manuscript-case/instances/ft-blind-000-S-D1-65-50.csv --root result/reproduction/single-pce
```

| 要复现的版本 | 命令或证据 |
|---|---|
| 本文 PCE 主表、机制、部署程序 | `python -m reproducibility`。所有产物在 [当前论文目录](outputs/manuscript/) |
| 学校服务器原始表格、曲线和中文报告 | 从公开归档恢复后执行 `python scripts/run_all.py --profile pce-ablation --phase report --offline --root result/reproduction/pce-ablation-v1`。[完整恢复命令](#已完成的-pce-补充消融实验) · [逐轮曲线](outputs/pce-ablation-v1/search-curves.pdf) · [发布清单](reproducibility/pce-ablation-v1/published-sha256.json) |
| 首次正式研究的排名、五个规模分组与 55 项事后比较 | `python scripts/reproduce.py --tables-only`。该历史入口写入 [旧版论文结果](outputs/paper/)，其中 `fixed-pooled` 为当时的论文参照。原预登记的十项比较以 `always` 为参照。[原报告](outputs/formal-v4/formal/正式实验报告.pdf) · [原训练曲线](outputs/formal-v4/formal/training-curves.pdf) |
| 持有本地正式证据 ZIP，重建原表图及回放 9,072 份排程 | `python scripts/reproduce.py --verify-schedules --evidence 'D:\archives\正式实验证据.zip'`。可用 `--work-dir` 和 `--output` 指定独立目录。原发布 55 个文件均有清单，GitHub 提供其中 53 个。大型原始证据 ZIP 与 Graph-Residual 检查点由作者离线保管。[原清单](reproducibility/formal-v4-sha256.json) · [排程核验](outputs/paper/schedule-replay-audit.json) |

实验实现按职责分布于[仿真与逐订单核验](agent/formal/simulation.py)、[模型诊断与进化](agent/formal/evolution.py)、[子代编译](agent/formal/variation.py)、[成对复验与晋升](agent/formal/confirmation.py)、[冻结选模](agent/formal/selection.py)和[方法登记](agent/formal/protocol.py)。补充消融全量运行与续跑命令见[学校服务器章节](#在学校-linux-服务器运行-pce-补充消融实验)。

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

# 已做完离线恢复后，用首次正式研究的 fixed-pooled 冻结程序求解一例并核验
$case = Get-ChildItem -LiteralPath 'result/reproduction/formal-v4/instances' -Filter 'ft-blind-*.csv' |
    Sort-Object Name | Select-Object -First 1
& $py scripts/run_all.py --phase solve --program 'outputs/formal-v4/formal/deployment/fixed-pooled.json' --instance $case.FullName --root result/single-formal
```

独立实验可按 `register → graph/tune/design → freeze → curves → evaluate → verify → report → pack` 分阶段运行。每一步沿用 `scripts/run_all.py --phase 阶段名 --root result/independent/formal`。在本次已发布研究的默认正式路径上，原入口转到独立恢复目录进行复现，原报告始终可供逐项对照。

## 已完成的 PCE 补充消融实验

三组各完成 3 个设计种子 × 30 轮，共 270 轮。此次追加消融复用已揭盲的 288 道原盲测题和 48 道迁移题。下表为三个设计种子等权的无权平均拖期，单位为分钟/单，越低越好。[补充实验报告](outputs/pce-ablation-v1/报告.md) · [原盲测题逐种子成绩](outputs/pce-ablation-v1/blind/by-seed.csv) · [迁移题逐种子成绩](outputs/pce-ablation-v1/transfer/by-seed.csv)

| 方法 | 原盲测题 | 迁移题 |
|---|---:|---:|
| 严格双参照组（`fixed-pooled`） | 228.5710 | 197.5156 |
| 论文主方法 PCE（原变体 1，`pce-incumbent-only`） | **227.0377** | 196.8050 |
| 仅无条件子代组（`pce-u-only`） | 228.3644 | **196.7331** |

每组另用独立选模题冻结一个实际部署程序，与八个历史对照共同排名。11 种部署方法中，论文主方法 PCE 在原盲测题排第一（225.7514），严格双参照组在迁移题排第一（194.4924）。[原盲测题部署排名](outputs/pce-ablation-v1/blind/deployment-ranking.csv) · [迁移题部署排名](outputs/pce-ablation-v1/transfer/deployment-ranking.csv) · [两项预指定配对检验](outputs/pce-ablation-v1/blind/paired-contrasts.csv) · [诊断曲线](outputs/pce-ablation-v1/search-curves.pdf)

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
| 严格双参照组 `fixed-pooled` | H 同时胜过在位程序 I 和匹配的 U | 按原流程入选的 U、H 及公共冷起点 |
| 论文主方法 PCE（原变体 1）`pce-incumbent-only` | H 胜过 I 即通过。匹配的 U 随 H 晋升复验，记录 H−U | 按种群规则保留的 U、H 及公共冷起点 |
| 仅无条件子代组（原变体 2）`pce-u-only` | 仅对 U 去重、仿真、复验和晋升。原提案的条件保存在审计记录 | U 及公共冷起点 |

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

默认输出目录中的 `blind/` 与 `transfer/` 各含九条设计链的 `seed-cases.csv`、逐种子 `by-seed.csv`、三种子等权的 `seed-means.csv` 和每题三种子均值。主分析以原盲测题三种子等权平均拖期为准。预指定的两项比较为严格双参照组减论文主方法 PCE、PCE 减仅无条件子代组，负差有利于前者。先在同种子同题配对，再按题平均三个差值。95% 区间在规模内按物理配置及配置内算例分层重采样 10,000 次，置换检验按物理配置做 40,000 次随机符号翻转。两项原盲测检验统一作 Holm 校正，区间以这三个设计种子为条件。结果见 `blind/paired-contrasts.csv`，逐种子差值另存。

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

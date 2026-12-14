# 成对条件进化（PCE）：可重构人机协作装配车间在线调度程序的自动设计

本仓库是该研究的代码与实验记录。大模型在离线阶段提出调度程序，仿真器评估，进化流程决定保留哪一个。在线阶段只执行最终程序，不调用大模型。

## 当前主方法

**唯一主方法同时关闭资源接替和主动等待。** [`pce_current.MainPolicy`](pce_current/policy.py) 和[默认部署参数](pce_current/deployment.json) 固定 `replace=False`、`wait=0.0`。允许普通的工人和机器人搬迁，禁止同一事件内先腾空既有配置再调入其他同类资源，也不为等待更快的工位主动推迟可开工的工序。详见[方法说明](docs/current-method.md)。

[当前结果报告](results/RESULTS.md) · [排名](results/formal-ranking.csv) · [动作核验](results/formal-actions.csv) · [十次设计](results/formal-designs.csv)

在与六组既有对照的 312 例比较中，主方法在主集、D4 和泛化集的平均拖期分别为 13.066、20.806 和 19.436 分钟，三项均排第一。与每项最佳对照相比，仅主集在 18 项比较校正后达到显著。全部 6,180 条主方法轨迹均无接替或主动等待。主方法在查看结果后选定，原预实验的 D4 条件未通过，各方法原搜索和筛选条件仍有差异。这些结果属于回顾性比较。

## 定稿主方法的消融

[四个变体与实验设计](docs/current-ablation.md) · [实验报告](results/ablation/RESULTS.md) · [逐项均值](results/ablation/summary.csv) · [配对检验](results/ablation/contrasts.csv) · [新增逐例数据](results/ablation/measurements.json.gz)

以定稿主方法 A0 的 10 个冻结程序为参照，A1–A4 分别移除短期预测订单、压力权重调节、产能终评项和前瞻仿真。每个变体评估相同的 540 个算例，共 21,600 条变体记录。现用与历史面板分别报告。关闭短期预测或前瞻仿真后，主集、D4 与泛化集的平均拖期均上升。

[原 PCE 的八组消融](docs/current-ablation.md#历史研究与补充分析)保留为历史研究与补充分析，其原始代码、程序和逐例数据保持不变。

## 离线复核结果

在仓库根目录使用 Python 3.13 安装依赖。下列复核、仿真和导出命令均可离线运行，不需要模型密钥或学校账号。

```bash
python -m pip install -r requirements.txt
python -m pce_current
python -m pce_current --replay formal pce-no-replacement-no-wait 1 0
python -m pce_current --replay formal eoh 0 0
python -m pce_current --export runs/measurements.csv
python -m pce_ablation verify
python -m pce_ablation replay A4 0 formal 32
python -m pce_ablation export runs/ablation.csv
```

[公开数据与字段说明](docs/public-data.md) · [数据清单](results/manifest.json) · [逐例数据与程序](results/study.json.gz)

数据集保留全部 140 次原始设计、10 次 R1 正式设计、10 次当前主方法正式设计及相应面板数据。可导出 74,016 条方法运行与算例的配对记录，其中 65,436 条来自正式及历史测试面板，8,580 条来自预实验。面板的对照范围不同。程序和成绩按指纹去重，设计重复次数保持不变。

## 代码与实验范围

| 内容 | 实现和数据 |
| --- | --- |
| 当前主方法与离线重放 | [主方法](pce_current/policy.py) · [计算与核验](pce_current/dataset.py) · [设计参数](results/formal-designs.csv) |
| 在线调度与原设计流程 | [调度器](pce2/policy.py) · [设计流程](pce2/search.py) · [历史动作审计](docs/pce-r2-fairness.md) |
| R1 及同次设计的单策略 | [算法](pce_rework/method.py) · [评测](pce_rework/results.py) · [实验说明](docs/pce-rework.md) |
| PCE、消融、EoH、ReEvo、EvoDR、GPHH、独立采样及随机编辑 | [方法登记](configs/study.yaml) · [算法入口](rhca/search/) · [程序语言](docs/dsl.md) |
| 规则调度、RH-ALNS、离线下界 | [参考算法](rhca/baselines/) · [微型算例](rhca/study/exact.py) |
| 实例生成与仿真 | [问题定义](docs/benchmark.md) · [生成器](rhca/problem/) · [仿真器](rhca/sim/) · [校准记录](docs/calibration.md) |
| 研究设计与核验 | [协议](docs/protocol.md) · [复现说明](docs/reproduction.md) · [协议锁](protocol.lock.json) · [测试](tests/) |

原确证批次使用 DeepSeek-V4.1-Flash High 完成了 115 次需要模型的设计，另有 25 次纯仿真设计。已停止的 GPT 批次单独保留。当前主方法在原有设计基础上限制两项动作，原放行结果不直接适用于当前版本。[历史方法记录](docs/pce-r2.md)用于追溯，评测与部署使用 `pce_current`。

## 自检和原始研究流程

```bash
python -m pytest -q tests/test_public_results.py tests/test_pce_current.py tests/test_pce_ablation.py
python -m pytest -q
python -m rhca.cli preflight --offline
```

默认测试跳过慢速测试。运行全部测试可使用 `python -m pytest -m "slow or not slow"`。原研究的设计、评测、分析与复核入口见 `python -m rhca.cli --help`。运行在线设计会请求外部模型并产生费用。重新计算已发表格或重放冻结程序无需在线设计。

## 版本与数据边界

- [原始实验的冻结程序与公开测量](docs/public-data.md)足以核验当前排名及逐例结果。模型通信、登录资料、原始作业缓存和重复压缩包不随仓库发布。
- 当前主方法仅保留一种部署配置。主表中有 6 组对照，历史面板另有 18 组自动设计对照。原规则和起始程序数据单独保留。
- [第一版归档](archive/v1/README.md)与[原论文材料](paper_assets/README.md)按历史版本保存。第二版重新定义了负载并校准了算例，不能跨版本直接比较数值。

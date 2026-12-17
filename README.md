# FARS · 可重构人机协作装配的预测增强型前瞻调度

[在线调度器](pce_current/policy.py)根据近期订单预测需求，利用前瞻仿真评估工人、机器人搬迁与工序开工选择。[离线进化](pce2/search.py)让大语言模型根据亲本选择目标和仿真反馈提出参数修改。在线执行无需调用语言模型。

## 实验结果

| 测试集 | 算例 | FARS 平均拖期（分钟） | 六组对照中的最佳方法 | 最佳对照（分钟） | 降幅 |
| --- | ---: | ---: | --- | ---: | ---: |
| 主集 | 96 | 9.106 | 随机编辑 | 9.818 | 7.25% |
| 泛化集 | 96 | 19.370 | R1 | 20.104 | 3.65% |

[完整比较与检验](results/RESULTS.md) · [主方法](docs/current-method.md) · [逐例均值](results/formal-cases.csv) · [默认参数](pce_current/deployment.json)

这些结果来自对既有设计的回顾性比较。两个测试集互不重叠。保留每一组已完成的设计和实际预算，按保留算例重新汇总。各项检验均为探索性分析。

## 消融实验

[五组消融](results/ablation/RESULTS.md)包含四项在线机制干预和一项离线搜索对照。A5 进行等预算随机搜索，按设计编号与 FARS 匹配仿真订单数。其主集和泛化集的平均拖期为 9.292 和 19.628 分钟。

[消融实现](pce_ablation/) · [随机搜索记录](results/ablation/random-search.json) · [消融设计与八组历史研究](docs/current-ablation.md)

## 离线复核结果

在仓库根目录使用 Python 3.13 安装依赖。下列复核、仿真和导出命令均可离线运行，不需要模型密钥或学校账号。

```bash
python -m pip install -r requirements.txt
python -m pce_current
python -m pce_current --replay formal fars 1 0
python -m pce_current --replay formal eoh 0 0
python -m pce_current --export runs/measurements.csv
python -m pce_ablation verify
python -m pce_ablation replay A4 0 formal 32
python -m pce_ablation replay A5 0 formal 0
python -m pce_ablation export runs/ablation.csv
```

[公开数据与字段说明](docs/public-data.md) · [数据清单](results/manifest.json) · [逐例数据与程序](results/study.json.gz)

可导出 50,616 条方法、设计与算例记录。消融数据单独导出，A0 复用 FARS 的测量。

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
- [早期研究归档](archive/v1/README.md)与 [FARS 论文工作区](paper_assets/README.md)分开维护。

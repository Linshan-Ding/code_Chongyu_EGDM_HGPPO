# 正式实验数据与离线复核

[结果报告](../results/RESULTS.md) · [数据清单](../results/manifest.json) · [冻结程序与逐例测量](../results/study.json.gz) · [主方法](current-method.md)

## 复算

使用 Python 3.13 和 [requirements.txt](../requirements.txt) 中的依赖，在仓库根目录运行。数据已包含在仓库中，复算不调用大模型。

```bash
python -m pce_current
python -m pce_current --replay formal pce-no-replacement-no-wait 1 0
python -m pce_current --replay formal pce-random-cases 0 0
python -m pce_current --replay holdout matched-single 0 0
python -m pce_current --replay tiny RH-ALNS 0 0
python -m pce_current --export runs/measurements.csv
python -m pytest -q tests/test_public_results.py tests/test_pce_current.py
```

第一条命令核对协议锁、压缩包、算例、程序、设计次数和测量向量，重算均值、排名、预实验判定与 18 项比较。检验使用设计级双侧秩和检验和 Holm 校正。统计摘要的核验指纹保留小数点后十位，以容纳浮点运算的微小平台差异。数据本身按原有精度保存。

`--replay` 后依次填写面板、方法标识、设计序号和算例序号，两个序号均从 0 开始。程序会重新仿真并核对平均拖期、拖期订单比例和事件数。主方法还检查动作序列指纹、接替和主动等待。程序的实际运行时间随硬件变化，不作为复算相等的判据。

`--export` 将六个面板展开成 UTF-8 CSV，每行对应一个运行在一个算例上的结果。为防止覆盖，输出路径须为新文件。使用 `panel`、`method`、`index`、`case_index` 联合定位记录。不同面板可能复用同名的 `instance_id`，它们的算例种子不同。

## 数据覆盖

| 面板 | 算例 | 运行 | 逐例记录 | 比较范围 |
| --- | ---: | ---: | ---: | --- |
| `formal` | 312 | 60 | 18,720 | 当前主方法 10 次，六组对照共 50 次 |
| `confirmatory` | 144 | 167 | 24,048 | 原主测试，含全部原设计、规则、起始程序、R1 和当前主方法 |
| `generalisation` | 60 | 167 | 10,020 | 原泛化集，范围同上 |
| `tiny` | 24 | 167 | 4,008 | 原微型集，范围同上 |
| `holdout` | 144 | 60 | 8,640 | R1、同次设计的单策略和四组对照 |
| `pilot` | 156 | 55 | 8,580 | 当前主方法的五次预实验和六组对照 |

正式及历史测试共 65,436 条，另有预实验 8,580 条。样本量以独立设计次数计算。当前主集和 D4 共享的 48 例在数据文件中只存一次。当前主方法采用统一关闭接替和主动等待后的既有程序，属于事后比较。当前程序不在 R1 的独立留出集参赛。历史面板的 19 组排名限于 17 个原自动设计方法、R1 和当前主方法。规则和起始程序的测量也已保留，单独标识。

## 数据组织

`study.json.gz` 是标准 gzip 压缩的 JSON 文件。`manifest.json` 提供 SHA-256、每组运行数量、原始档案指纹和已核验的动作计数。可直接使用 Python 读取。

```python
from pce_current.dataset import load, specs

study = load()
panel = study["panels"]["formal"]
entry = panel["runs"][0]
solver = entry["solver"]
program = study["programs"][solver]
case = specs()["formal"][0]
tardiness = panel["solvers"][solver]["z"][0]
```

| 路径或字段 | 含义 |
| --- | --- |
| `programs` | 按内容指纹去重的程序、规则参数和主方法参数，含设计过程中的保留程序 |
| `panels.*.cases` | 顺序固定的算例标识和因素。完整算例参数由锁定生成器重建，并核对 `panel_sha256` |
| `panels.*.runs` | 方法、序号、种子、程序指纹。多次设计即使得到相同程序，也分别计入均值 |
| `panels.*.solvers` | 按程序指纹索引的测量向量，各向量按算例顺序排列 |
| `z`、`tardy`、`events` | 订单平均拖期（分钟）、拖期订单比例和决策事件数 |
| `decision_ms`、`p95_ms` | 单算例总决策耗时和单次决策耗时第 95 百分位，单位为毫秒 |
| `moves`、`pressure_events`、`replacements`、`deferred`、`trace` | 主方法的移动、压力事件、接替、主动等待和轨迹指纹。对照未记录的字段导出为空 |
| `designs`、`r1_designs` | 140 次原始设计和 10 次 R1 正式设计的程序、预算、用量和收敛记录 |
| `design_usage`、`original_analysis` | 当前主方法来源设计的资源用量、原始批次汇总用量和机制统计 |

原始 17 组自动设计方法见[方法登记](../configs/study.yaml)和[实现入口](../rhca/search/__init__.py)。[规则基线](../rhca/baselines/)、[R1](../pce_rework/)、[历史设计内核](../pce2/)以及[当前执行与核验代码](../pce_current/)独立存放。当前唯一部署程序见[部署参数](../pce_current/deployment.json)。

公开数据足以重放冻结程序并重算排名。原模型收发原文、学校作业记录、连接配置、全量事件缓存和旧打包副本保留在本机。仅持有完整原始档案的维护者使用 `python -m pce_current --publish` 重建公开数据。发布程序会校验既有轨迹，并逐项比较原统计结果与压缩数据的独立复算结果。

## 定稿主方法的四组消融数据

[消融数据包](../results/ablation/measurements.json.gz)只存 A1–A4 的 21,600 条逐例结果，按设计编号 0–9 排列。A0 的 5,400 条配对记录通过 `a0` 引用原数据，合并导出共 27,000 条。计算总记录数时避免重复计入 A0。[清单](../results/ablation/manifest.json)记录原始数据、复算代码及测试面板的指纹。

- `index` 为冻结程序的设计编号，`a0` 为相应程序的内容指纹。`plan` 关联清单中的复算设置，`scores` 按变体和面板保存同序的测量向量，字段含义同上。
- 现用泛化子集在 `formal` 内。独立面板 `generalisation` 对应历史泛化集。合并逐例数据时同时使用面板、位置和种子，不能只靠算例名。
- `python -m pce_ablation verify` 核对四组逐例记录并复算统计表。逐例导出、完整重算与历史八组消融的索引见[消融实验说明](current-ablation.md)。

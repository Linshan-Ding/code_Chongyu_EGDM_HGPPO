# 正式实验数据与离线复核

[结果报告](../results/RESULTS.md) · [数据清单](../results/manifest.json) · [冻结程序与逐例测量](../results/study.json.gz) · [主方法](current-method.md)

## 复算

使用 Python 3.13 和 [requirements.txt](../requirements.txt) 中的依赖，在仓库根目录运行。数据已包含在仓库中，复算不调用大模型。

```bash
python -m pce_current
python -m pce_current --replay formal fars 1 0
python -m pce_current --replay formal pce-random-cases 0 0
python -m pce_current --replay holdout matched-single 0 0
python -m pce_current --replay tiny RH-ALNS 0 0
python -m pce_current --export runs/measurements.csv
python -m pytest -q tests/test_public_results.py tests/test_pce_current.py
```

第一条命令核对协议锁、压缩包、算例、程序、设计次数和测量向量，重算均值、排名、预实验判定与 12 项比较。检验使用设计级双侧秩和检验和 Holm 校正。统计摘要的核验指纹保留小数点后十位，以容纳浮点运算的微小平台差异。数据本身按原有精度保存。

`--replay` 后依次填写面板、方法标识、设计序号和算例序号，两个序号均从 0 开始。程序会重新仿真并核对平均拖期、拖期订单比例和事件数。主方法还检查动作序列指纹、接替和主动等待。程序的实际运行时间随硬件变化，不作为复算相等的判据。

`--export` 将六个面板展开成 UTF-8 CSV，每行对应一个运行在一个算例上的结果。为防止覆盖，输出路径须为新文件。使用 `panel`、`method`、`index`、`case_index` 联合定位记录。不同面板可能复用同名的 `instance_id`，它们的算例种子不同。

## 数据覆盖

| 面板 | 算例 | 设计或规则运行 | 逐例记录 |
| --- | ---: | ---: | ---: |
| `pilot` | 96 | 55 | 5,280 |
| `formal` | 192 | 60 | 11,520 |
| `holdout` | 96 | 60 | 5,760 |
| `confirmatory` | 96 | 167 | 16,032 |
| `generalisation` | 48 | 167 | 8,016 |
| `tiny` | 24 | 167 | 4,008 |

共 50,616 条记录。`formal` 中的主集和泛化集各有 96 例。`pilot` 属于独立的预实验。`holdout` 是 R1 的历史留出集。其他三个面板用于历史分析。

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
| `checkpoint_scores` | 505 个不同历史候选在 96 个保留测试算例上的逐例拖期。对应 647 个历史进化轨迹节点 |

原始设计的调用、仿真预算与验证记录保持不变。`protocol` 标识当前复核环境。`manifest.json` 的 `original_protocol` 保留来源指纹。回顾性结果不用于声称完成了新一轮独立确证。

## 消融数据

[消融数据包](../results/ablation/measurements.json.gz)保存 A1–A5 的 18,000 条逐例记录。A0 的 3,600 条记录由 `a0` 指纹关联主数据包。`random-search.json` 提供 A5 的随机种子、实际预算、入围序号、入选序号和参数。

- `index` 为冻结程序的设计编号，`a0` 为相应程序的内容指纹。`plan` 关联清单中的复算设置，`scores` 按变体和面板保存同序的测量向量，字段含义同上。
- 现用泛化子集在 `formal` 内。独立面板 `generalisation` 对应历史泛化集。合并逐例数据时同时使用面板、位置和种子，不能只靠算例名。

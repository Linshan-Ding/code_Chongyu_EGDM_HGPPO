# 修订记录（第二版，目标期刊 IEEE TEVC）

稿件仓库：`latex_ieee_chongyu_egdm_hgppo`（根文档 `main.tex`，补充材料 `supplement/supplement.tex`）。
本次修订只改稿件仓库和本目录下的生成链，没有改动 `outputs/` 下的任何结果文件。
正文与补充材料中的数字一律来自 `macros/results.tex` 和 `tables/*.tex`，由 `scripts/make_tables.py` 从归档结果生成。
第一版的写作资料已归档在 `paper_assets/formal-v4/`。

机检命令（在代码仓库根目录执行）：

```
PAPER_ROOT=<paper> python paper_assets/scripts/make_tables.py
python paper_assets/figures/build_all.py
PAPER_ROOT=<paper> python paper_assets/scripts/make_crossrefs.py     # 两份文档各编译一次之后
PAPER_ROOT=<paper> python paper_assets/scripts/check.py
python paper_assets/scripts/stylecheck.py <paper>/sections/*.tex <paper>/main.tex --method-name PCE --display-style cited --outline-dir paper_assets/revision
```

## 1 修订依据

1. 通讯作者 2026-12-05 提出的六条修改建议，以及补充要求：论文以方法和求解框架创新为主，构造的研究问题不作为重点主张。
2. 代码仓库提交 `13b7419`：论文主方法改为第二项研究中的 `pce-incumbent-only` 臂，稿中称 PCE。
   第一版称为 PCE 的 `fixed-pooled` 在本稿中称 PCE-T（孪生检验变体），`pce-u-only` 称 PCE-U。
   第一项研究（`formal-v4`）的 `always`、`adaptive`、`random-workflow` 分别称 PCE-T+LLM、PCE-T+gated、PCE-T+random。

## 2 六条建议的处理

| # | 建议 | 处理 | 理由与做法 |
|---|---|---|---|
| 1 | 换用 SCI 常用学术词汇 | 采纳 | 全文去掉口语化表达和代码侧名称，例如把 ", so" 从句改为 "therefore" 或拆句，把 always-on/never-on 改为 "on at every visited state"/"off at every visited state"。没有为求"高级"而换用生僻词，与第 6 条一致。check.py 的术语表检查保证正文不出现代码侧名称。 |
| 2 | 参考 Nature 类摘要重构，结果用"优于……"概括 | 采纳并调整 | 摘要改为"背景 → 缺口 → Here we propose → 机制 → 结果 → 意义"的单段结构，共 247 词（上限 250）。结果句以"outperformed seven baselines"概括，同时保留两个关键数字（比最强基线低 2.3%，决策时间 95 分位低于 1 s）。TEVC 审稿人需要能核对的量化证据，只写"优于"无法核对。摘要不使用只在正文定义的术语。 |
| 3 | 合并两个算法并细化伪代码，名称为 "Training procedure of PPR-AC" | 合并采纳，名称改为 "Design procedure of PCE" | 本文方法名是 PCE，文中没有 PPR-AC。离线阶段也不训练任何模型，而是进化程序，所以用 "Design procedure"。合并后的算法 1 包含外层设计循环（变异、编译双子代、发现、复验、晋升、档案、冻结）和内层单事件决策，共 48 行。轮次下标由 $r$ 改为 $\nu$，避免与机器人 $r$ 冲突。关键字首字母大写，并给出输入与输出。 |
| 4 | 增加方法示意图并加入图标 | 采纳 | 图 1 重绘为带图标的框架图（双栏）。新增图 2（双栏），用于说明成对条件变异与以在位程序为基准的复验。图 7(c) 用图标逐步说明叶节点决策。 |
| 5 | 增加数据图，加入类似参考 PDF 风格的训练曲线并优化美观 | 采纳 | 新增图 3 搜索曲线。每个变体画三条单次运行细线和三次均值粗线，分选模集和诊断集两行，并画出六种 LLM 方法的三次均值。横轴为设计轮次，不称"训练曲线"，因为没有训练模型。新增图 5（变体的三次测试均值和两项预指定对比）。图 4（逐例相对差）、图 6（条件子代分析，由第一版图 5 扩充）和图 7（部署程序，由第一版图 2 改出）随新结果重画。删除旧收敛图。7 张图都通过 `build_all.py` 的检查（封闭坐标框、字号、无重叠）。 |
| 6 | 其它问题：删冗余、移附录、精炼长难句 | 采纳 | 正文表格由 7 张减为 5 张。测试表和迁移表合并为表 IV。因子表移到表 S8。工作流控制器对比与第一项研究的登记分析合并为表 S9，设计代价移到表 S11。删除两张逐对比较表。约束模型移到 S1，第三节缩为应用问题与决策过程。全文不用分号、句中冒号和破折号插入语，句长变异系数和三项并列由 stylecheck 控制。 |

## 3 方法与框架为主的重构

- 题目改为 "Paired Conditional Evolution of Online Scheduling Programs With Large Language Models"，方法名在前，问题只作应用场景。
- 贡献改为三条（61、63、48 词）：成对条件进化；以在位程序为基准的复验及命题 1；人机协作重构装配的案例研究。第三条只陈述实证结果，不把问题本身列为创新。
- 引言按"昂贵且有噪声的评估下的自动设计 → 两个局限 → PCE"展开，问题只在最后一段作为应用出现。
- 相关工作按方法线组织：调度启发式的自动设计、昂贵与噪声评估下的选择、基于 LLM 的启发式设计。人机协作与可重构系统的文献并入 II-A。定位表 I 只列方法属性。
- 第三节更名为 "Application Problem and Decision Process"，只保留问题描述、目标和决策过程，约束模型和实例生成器移到 S1。

## 4 结果口径与如实披露（均写入正文或补充材料）

1. PCE 是在第二项研究完成之后才被指定为本文方法的，当时第一项研究的测试结果已经公开。因此测试集不作盲测，文中不使用 "unseen" 或 "blind"。
2. 部署程序的十项比较是事后比较，每个面板在十项内做 Holm 校正。两项预指定对比（PCE-T 对 PCE、PCE 对 PCE-U）在两项内做 Holm 校正。
3. PCE 比 PCE-T 低 1.53 min，与 PCE-T 两次重复之间的差 1.49 min 相当。区间只覆盖算例间变异，不覆盖设计运行间变异。
4. 三种复验规则在选模集和诊断集上没有区分。在迁移集上，PCE 排第三，位于 PCE-T 和 PCE-U 之后。
5. 8 个晋升为在位程序的条件子代中，有 6 个由程序哈希的平局规则决定。部署程序有 4 个不可达叶节点。
6. 运行 B 第 15 轮的令牌预算偏差：已知 16,641 个令牌，上界 24,441，登记上限为 17,800。逻辑调用 742 次（上限 810），物理尝试 743 次。
7. 两项研究的决策时间在不同机器上测得。
8. 信息审计只覆盖第一项研究。第二项研究的排程做的是再评估，结果一致，而不是物理回放。第二项研究的程序运行在同一个只暴露已释放订单的仿真器中。

## 5 生成链改动

- `scripts/make_tables.py`：方法映射改为 PCE/PCE-T/PCE-U 三臂加第一项研究的方法。新表 `deployed`、`variants`、`supp-first`、`supp-factors`、`supp-costs`。新增断言 [A39]（30 轮后诊断集与选模集对六种 LLM 方法的排序相同）和 [A40]（30 轮后 EvoDR 的诊断集均值不低于冷起点）。共 346 个宏，39 条定性论断都有断言。
- `scripts/check.py` 与 `facts/glossary.csv`：术语表新增 `allow` 列，先删除合法语境再检查代码侧名称，例如 adaptive large neighborhood search、单位 h、方法名 PCE-U。
- `facts/notation.csv`：重写为 101 个符号，无一符多义。轮次记为 $\nu$。
- `scripts/make_positioning.py`：表格两侧加 `@{}`，消除 18 pt 的溢出。
- `figures/`：新增 `plot_training.py`、`plot_ablation.py`、`fig-variation.tex`。重绘 `fig-framework.tex`、`fig-program.tex`。`plot_mechanism.py` 的图内说明加白底，避免压线。
- `facts/experiments.md`、`facts/problem.md`：核对基准改为提交 `13b7419`。`facts/results.md` 新增 [A39]、[A40]。
- `templates/*.tpl.tex`：注释中的生成脚本路径改为 `paper_assets/scripts/make_submission.py`。
- 稿件仓库 `submission.yaml` 的投稿信字段按新方法改写，删去第一版的 blind 测试和孪生检验口径，然后用 `make_submission.py` 重新生成标题页和投稿信。
- 作者补充信息：`submission.yaml` 写入 Chongyu Zou 的简介。AI 使用声明按作者指定写明写作助手的产品名，这是 IEEE 的要求。投稿信正文 418 词，上限 420。Chongyu Zou 的邮箱和 ORCID 仍待作者提供。

## 6 机检结果（2026-12-05）

| 项目 | 结果 |
|---|---|
| make_tables.py | [ALL OK]，346 个宏 |
| build_all.py | 7 张图，0 FAIL |
| check.py | all checks passed：39 条论断有断言，摘要 247/250 词，关键词 6 个，符号 101 个 |
| stylecheck.py | 各节全部通过 |
| 页数 | 正文 11 页（上限 14 页），补充材料 6 页 |
| 未解析引用 | 正文和补充材料均为 0 |
| check.py --submission | all checks passed：标题页和投稿信与正文一致 |

保留的提示项：

- 节标题的首字母大写是 IEEE 格式要求。
- 第五节的连字符复合词密度为每千词 30 个，主要来自方法名 PCE-T（29 次）和 PCE-U（15 次）。去掉方法名后约为每千词 11 个。
- 补充材料中有 18 处三项并列，都是技术枚举，check.py 不检查补充材料。

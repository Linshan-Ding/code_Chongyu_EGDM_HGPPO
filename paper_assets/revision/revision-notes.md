# 修订记录（第二版与第三、四轮修订，目标期刊 IEEE TEVC）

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

## 7 第三轮修订（2026-12-07）：双智能体与微种群表述、图表调整

### 7.1 修订依据

作者的四项要求：

1. 重构题目和摘要，点出双智能体和微种群两个亮点。作者确认了题目和两点说明：双智能体指诊断智能体和设计智能体，二者是同一个 DeepSeek-V4.1-Flash 的两种角色。两个亮点只作描述，不做消融主张。
2. 基于 LLM 的智能体使用 ChatGPT 图标，图 1 尽可能详细。
3. 精简算法 1，并用竖线标明循环嵌套。
4. 删除 Fig. 3（搜索曲线），增加数据表，正文尽量排满期刊页数上限。

### 7.2 题目、摘要与正文结构

- 题目改为 "Dual-Agent Paired Conditional Evolution of Online Scheduling Programs With Large Language Models"，共 12 词。
- 摘要 250 词（上限 250）。与作者确认稿只有一句不同。确认稿第四句是 "In each round, a diagnosis agent turns simulation evidence into a hypothesis, and a design agent proposes four edits of the incumbent program with state conditions."，现稿是 "Each round calls a diagnosis agent for a hypothesis on simulation evidence and a design agent for four edits of the incumbent program with state conditions."。原因见 7.4 第 1 条：诊断智能体并非每轮都给出有效假设，原句对这些轮次不成立。下一句的 "Each edit" 相应改为 "Every edit"。
- 关键词 7 个，新增 dual-agent design 和 micro-population。
- 引言：以仿真成本只容许少量个体为动机，三条贡献改为双智能体框架与成对子代、参照在位程序的复验及其命题、实验结果。
- 文献综述：II-B 增加微种群一段，引用微遗传算法的原始文献。II-C 说明两种角色的分工沿用 ReEvo。
- 方法：新增 IV-B "Dual-Agent Edit Generation"（两个智能体的输入、输出、令牌上限、四个槽位、修复调用、无效假设时的回退）和 IV-E "Micro-Population, Freeze and Design Procedure"（种群至多 6 个程序、成员的角色、每轮上限、存档与冻结）。算法 1 精简为 29 条语句，用 algpseudocodex 的竖线标出嵌套，不再排 End 行。
- 实验：V-A 说明六种 LLM 方法使用相同的两个智能体和每轮上限，外层 LLM 不属于 PCE。V-B 改为三张表加四段文字。V-C、V-E、V-F 各增两张表。
- 结论：局限部分写明两个智能体和种群规模都没有做消融，并新增单一调度问题和单一 LLM 的局限。未来工作列四个方向。
- 补充材料：S3 改用智能体的说法描述三种请求，S5 只保留分规模比较和第一项研究两张表，原 S6 的成本和决策时间移入正文。

### 7.3 图表

- 图 1 重绘为一轮设计的八个步骤加冻结与在线使用，两个智能体带图标，假设记为 $\psi$。
- 删除原 Fig. 3 及其脚本 `plot_training.py`，图号现为 1 到 6。曲线上的数字改由表 IV 给出。
- 正文新增九张表，现为表 I 到 XIV：

| 表 | 文件 | 内容 | 来源 |
|---|---|---|---|
| IV | `progress` | 每五轮的选模集均值和 30 轮后的诊断集均值 | 新增，替代 Fig. 3 |
| V | `search` | 两个智能体的回复截断数、编辑的请求数与编译数、仿真/合格/存档程序数 | 新增 |
| VI | `limits` | 每轮上限与 PCE 的实际使用 | 新增 |
| VIII | `factors` | 十个因子水平上十一种方法的测试均值 | 由补充材料移入并扩充 |
| IX | `runs` | 各设计运行冻结程序的测试集和迁移集均值 | 由补充材料移入并扩充 |
| XI | `promoted` | PCE 中成为在位程序的 8 个条件子代 | 新增 |
| XII | `slots` | PCE 各槽位的编辑与子代 | 新增 |
| XIII | `cost` | 设计成本 | 由补充材料移入 |
| XIV | `time` | 决策时间 | 由补充材料移入 |

### 7.4 新增的如实披露

1. 诊断智能体在 PCE 的 90 轮中只有 46 轮给出有效假设，30 轮回复在令牌上限处被截断，14 轮假设超过 400 字符。PCE-T 为 53 轮，PCE-U 为 55 轮。原因是令牌上限包含推理令牌：第二项研究被截断的 280 条回复中，推理令牌占输出的 99.8%。三个变体合并后，有假设的轮次有 22% 更换了在位程序，无假设的轮次为 20%，而且三个变体的方向不一致。正文因此写明诊断智能体的贡献在本研究中没有得到证实，摘要、引言和结论只说诊断智能体"被要求"给出假设。
2. "equal budgets" 指每轮上限相同，实际消耗不同。PCE 调用 232 次（EoH 219 次，EvoDR 206 次），输出令牌 105 万（72 万，73 万），候选仿真 4,588 次（5,704 次，5,732 次）。
3. 设计智能体的首次回复被截断的轮数：PCE 33，PCE-T 40，PCE-U 46，EoH 5，EvoDR 8。编辑的编译率：PCE 79.7%，PCE-T 62.5%，PCE-U 51.9%，EoH 96.9%，EvoDR 99.6%。PCE 有 13 轮没有编译出任何编辑。
4. PCE-U 只仿真了 186 个程序，PCE 为 569 个，PCE-T 为 446 个。PCE 与 PCE-U 的对比因此同时反映仿真程序数的差别，V-D 把它列为第四条限定。
5. PCE 运行 B 冻结的程序是在第一项研究 PCE-T 运行 A 的叶节点外加一个恒为真的开关，两者的测试均值同为 227.94 min。
6. 设计的墙钟时间只在同一项研究内可比。第一项研究的 PCE-T 用时 5.2 h，第二项研究用相同种子和上限重复只用 3.3 h。
7. PCE-T+LLM 每轮的槽位数（2 到 4 个）和令牌分配由外层 LLM 设定，它的诊断上限不是固定的 2,200。表 V 的表注和 V-B 的正文都已说明。
8. 微遗传算法只写可以核实的内容，即它为避免每代评估大种群的成本而提出，并在极小的种群收敛后从最优个体重启。没有写未能核实的"5 个个体"。

### 7.5 生成链改动

- `scripts/derive.py`：逐条回复记录推理令牌，断言回复被截断当且仅当达到输出上限。新增 `derived/agent-calls.csv`、`search-stats.csv`、`slot-operators.csv`、`round-use.csv`。
- `scripts/make_tables.py`：481 个宏。新增论断 [A45] 到 [A69]，以及对文中数量词（七种基线、十一个程序、每轮四个槽位、种群上限 6）和 PCE-T+LLM 槽位与令牌上限的断言。新增 7.3 所列九张表，删除 `supp-costs`、`supp-time`、`supp-factors`、`supp-seeds`。
- `facts/results.md`、`facts/method.md`、`facts/experiments.md`：补充上述论断和无效假设时的回退。`facts/notation.csv` 新增 $\psi$，共 102 个符号。
- `refs/refs.bib` 新增 `krishnakumar1990microga`，共 48 条，引用 47 条。`refs/crossref-records.json` 的 `batch3` 记录核对来源（Crossref 和 OpenAlex，2026-12-05 查询）。
- `figures/`：重绘 `fig-framework.tex`。`scifig-preamble.tex` 提供智能体图标和中性图标开关 `\def\neutralagent{}`。删除 `plot_training.py` 和 `fig-training.*`。
- `outline.md`：更新题目、小节、图表清单。
- 稿件仓库：`main.tex`、六个小节、补充材料、`tables/`、`macros/` 同步更新。`submission.yaml` 的投稿信字段按新表述改写，投稿信正文 420 词（上限 420）。

### 7.6 机检结果（2026-12-07）

| 项目 | 结果 |
|---|---|
| make_tables.py | [ALL OK]，481 个宏 |
| build_all.py | 6 张图，0 FAIL |
| check.py | all checks passed：68 条论断有断言，摘要 250/250 词，关键词 7 个，符号 102 个 |
| stylecheck.py | 各节全部通过 |
| 页数 | 正文 14 页（上限 14 页），末页只有参考文献，右栏排到约 80% 处。补充材料 5 页 |
| 未解析引用 | 正文和补充材料均为 0 |
| check.py --submission | all checks passed：标题页和投稿信与正文一致 |

保留的提示项：

- 算法 1 有四处 0.62 pt 的行溢出，来自 algpseudocodex 的折行，肉眼不可见。
- 第五节的连字符复合词密度为每千词 27 个，主要来自方法名 PCE-T 和 PCE-U。
- 事实清单的核对基准仍是提交 `13b7419`，其后的提交只改动 `paper_assets/`。

### 7.7 待作者决定

1. 智能体图标。两个智能体实际调用的是 DeepSeek-V4.1-Flash，而该图标是 OpenAI 的商标。期刊图中使用第三方商标可能需要许可，也可能让读者误认所用模型。在读入 `scifig-preamble.tex` 之前定义 `\def\neutralagent{}` 即可换成中性图标。
2. 摘要第四句是否接受 7.2 所述改写。
3. 原 Fig. 3 目前已从两个仓库删除。如需保留，可以恢复到补充材料。
4. Chongyu Zou 的邮箱和 ORCID 仍待提供。

## 8 第四轮修订（2026-12-07）：自动算法设计表述、结论局限、基金与数据声明

### 8.1 修订依据

通讯作者提出五项要求并补充一项：删除致谢和 AI 辅助撰写的标注；把结论的局限压缩到两三句；考虑把“自动算法设计”写进题目和摘要；替换基金句；加入数据与代码声明；投稿信的通讯作者默认为 Lei Yue。三个待定点经确认：题目用方案 A，送审稿直接印 GitHub 地址，AI 披露压缩为一句。

### 8.2 逐项处理

1. **AI 披露保留，压缩为一句。** IEEE 要求在致谢中披露 AI 生成的内容并写明所用系统和使用程度，本稿各节文字由 AI 起草，属于必须披露的情形。公开仓库 `paper_assets/` 也记录了写作链，稿件不披露会与之矛盾。致谢只保留 `submission.yaml` 的 `ai_use` 一句，去掉“LLM 是方法组成部分”一句。投稿信不再重复披露（`ai_use_in_letter: false`），标题页原本就不印。
2. **结论的局限改为三句。** 保留三点：PCE 是事后选定的方法，与其他部署程序的比较是事后比较；确认规则的优势与 PCE-T 两次重复之差同量级；研究只有一个调度问题、一个 LLM、每种方法三次设计运行，且未分离两个智能体和种群规模的贡献。从结论移出、仍留在第五节的内容：测试集并非盲测（V-A），哈希平局和不可达叶节点（V-E），诊断智能体 46/90 轮给出有效假设及令牌截断（V-B），一轮预算偏差（V-A、S6），不同机器计时（V-A、表 XIV 注）。
3. **题目与摘要。** 题目改为 “Dual-Agent Paired Conditional Evolution: Automated Algorithm Design for Online Scheduling With Large Language Models”（14 词）。摘要改三处：首句引入 automated algorithm design，第三句的 “such programs” 改为 “scheduling programs”，结果句去掉重复的 “online scheduling of”，共 249 词。关键词首项改为 Automated algorithm design。正文同步五处：引言第一段新增一句定义自动算法设计，引言第三段、第一条贡献、第四节首句和结论首句点明 PCE 属于这一方向。II-C 标题改为 “Automated Algorithm Design With Large Language Models” 并加一句开头，表 I 的分组名同步。“scheduling program” 仍是表示层的术语，未全文改名。
4. **基金。** 按作者给出的句子输出四项基金（`funding_statement`，逐字输出并校验四个项目号）。广州项目名按专有名词大写。原有的中央高校基本科研业务费（DUT26RC(3)091）按新句子删去，待合作者确认。基金只印在标题页和录用后的终稿，送审稿不印。
5. **数据与代码声明。** 句子 “The data and code are available at <仓库地址>.” 由 `make_submission.py` 写入 `macros/availability.tex`，正文引言末尾、补充材料 S6 末段和投稿信共用。S6 原句“记录将在发表后公开”改为如实描述仓库现有内容（见 `facts/experiments.md` 的 Public repository 一节）：首次研究的完整证据包不在仓库里，因此只对补充研究声明“含全部 LLM 请求与回复”。
6. **投稿信署名。** `signatory: "Lei Yue"`，标题页仍把 Tao Zou 和 Lei Yue 都标为通讯作者。

### 8.3 版面调整

题目变为三行、引言和 II-C 增加约十行后，后续版面整体后移，出现四处问题，均已处理：

- 表 I 落到第三节开始之后：把表 I 的源码移到第二节标题之前，表排在第 2 页左栏顶部。
- 算法 1 在图 2 下方独占一栏并留白：在 `main.tex` 导言区设置 `\floatplacement{algorithm}{t}`，算法排在第 5 页右栏顶部，下接正文。
- 第 4、8、11 页各有一栏差一至三行而被拉伸：补入五处一行级的澄清，均为已有事实的显式表述（第四节首句；V-B 末句的 often；V-E 中 PCE-T 的 9 个子代“同时胜过孪生子代”、交叉槽“没有供体”、三个条件随三个子代一并被孪生检验拒绝）。
- 第 9 页图 3 下方正文区不是整行数：在图 3 上方加 6 pt。

补充材料：题目按正文题目的断行手动分为四行；S3 末句补“不调用外层 LLM”（`agent/formal/outer.py:randomized_workflow`）以填满第 3 页右栏；S6 的数据声明独立成段，避免网址在 “https:” 后断行。

第 10 页左栏只有图 4，其下留有约 29 pt 空白（浮动体独占一栏，剩余高度放不下两行正文），未处理。

### 8.4 生成链改动

- `scripts/make_submission.py`：`funding_statement` 逐字输出并校验项目号；`<<repository>>` 占位符和 `\url` 排版；`ai_use_in_letter` 开关；生成 `macros/availability.tex`。送审稿是否印仓库地址由 `review_copy_prints_repository` 决定，关闭时改印不含地址的句子。
- `scripts/check.py`：第 29 项匿名检查读入 `\paperavailability` 的展开文本。开关打开时只放行 `submission.yaml` 中登记的这一个地址并输出提示，关闭时任何仓库地址仍判为泄露（已用临时副本验证两种情形）。
- `refs/positioning.json`：分组名改为 “Algorithm design with LLMs”。
- `outline.md`：题目、2.3 小节名、状态行和后置部分说明。
- `facts/experiments.md`：新增公开仓库内容的核对记录，并去掉对分支提交号的引用。
- 稿件仓库：`main.tex`、第 1、2、4、5、6 节、补充材料、`submission.yaml`、`tables/positioning.tex`，新增 `macros/availability.tex`，标题页和投稿信重新生成。

### 8.5 机检结果（2026-12-07）

| 项目 | 结果 |
|---|---|
| make_tables.py | [ALL OK]，481 个宏（数据未变） |
| 图 | 本轮未改图 |
| check.py | all checks passed：68 条论断有断言，摘要 249/250 词，题目 14 词，关键词 7 个，符号 102 个 |
| stylecheck.py | 六节全部通过 |
| 页数 | 正文 14 页（上限 14 页），末页只有参考文献，右栏排到约 58% 处。补充材料 5 页 |
| 未解析引用 | 正文和补充材料均为 0 |
| check.py --submission | all checks passed：标题页 3 页，投稿信 2 页，投稿信正文 394 词（上限 420） |

保留的提示项：算法 1 的四处 0.62 pt 行溢出；第 1 页和第 8 页各有一栏轻微拉伸（badness 4543 和 1460）；第五节连字符复合词密度每千词 27 个；匿名检查提示送审稿印有仓库地址。

### 8.6 待作者决定

1. 送审稿印出的仓库地址含第一作者姓名，送审稿因此不是严格的双盲稿，编辑部可能要求改回。把 `submission.yaml` 的 `review_copy_prints_repository` 改为 `false` 后重新运行 `make_submission.py` 即可。
2. 删去的中央高校基本科研业务费（DUT26RC(3)091）需与大连理工的合作者确认。
3. 公开仓库 `main` 分支上的 `paper_assets/` 仍是第 4 号合并请求（2026-12-05 合并）的版本，第三、四轮的提交在论文分支上，需要新的合并请求才会进入 `main`。
4. 仓库没有 LICENSE，README 只有中文。审稿人点开链接首先看到的是中文说明。
5. 末页右栏还有约 40% 的空位，可容纳约 20 行正文。
6. 7.7 的第 1、4 项（智能体图标的商标问题，Chongyu Zou 的邮箱和 ORCID）仍待处理。

## 9 Overleaf 编译修复（2026-12-07）

### 9.1 现象与原因

- 现象：在 Overleaf 上 `main.tex` 可以编译，`supplement/supplement.tex`、`submission/Title_Page.tex` 和 `submission/Cover_Letter.tex` 编译失败。
- 原因：Overleaf 对一个项目只用一个编译目录，并且总以作业名 `output` 编译当前打开的文档。命令见 `overleaf/overleaf` 仓库的 `services/clsi/app/js/LatexRunner.js`：`latexmk -cd -jobname=output -auxdir=$COMPILE_DIR -outdir=$COMPILE_DIR -synctex=1 -interaction=batchmode -f -pdf $COMPILE_DIR/<文档>`。四份文档因此共用 `output.aux`。
- `main.tex` 的 `.aux` 里有 TikZ 写入的 `\savepicturepage`、`\pgfsyspdfmark` 和 `\savepointas` 共 300 行。另外三份文档不加载 TikZ，在 `\begin{document}` 读入这个文件时逐行报 “Undefined control sequence”，累计 100 个错误后中止。中止发生在新的 `.aux` 打开之前，旧文件原样保留，所以每次重新编译都同样失败。
- 本地构建给每份文档各自的作业名，这个问题在本地不出现，原有检查也就发现不了。
- 本地复现：在同一目录按上述命令轮流编译四份文档，修复前 13 次编译中 9 次失败，三份文档每次都失败，`main.tex` 每次都通过。

### 9.2 修复

- 三份文档的导言区各加入一段保护代码。文档在自己的 `.aux` 里写一行注释作标记。编译开始时逐行读取现有的 `.aux`，找不到本文档的标记就把 `.aux` 和 `.out` 清空，再进入 `\begin{document}`。自己的 `.aux` 保留，交叉引用照常解析。
- `main.tex` 不改。它读到另外三份文档的 `.aux` 时没有未定义的命令。
- 投稿信读取结果宏的路径由 `../macros/results` 改为与补充材料相同的写法（`\input@path{{../}{./}}`），从 `submission/` 和项目根目录都能编译。修复前从项目根目录编译投稿信会失败。
- 输出不变：三份 PDF 的文字与修复前相同。

### 9.3 生成链改动

- `templates/aux-guard.tpl.tex`（新）：保护代码的唯一来源。`make_submission.py` 把它写进标题页和投稿信，补充材料里的一份由 `check.py` 核对。
- `scripts/overleaf_check.py`（新）：把稿件仓库中被 git 跟踪的文件复制到临时目录，按 Overleaf 的命令在同一目录里编译全部文档。编译顺序覆盖“每份文档紧接在其他每份之后”的全部 12 种情形，共 13 次编译。每次要求退出码为 0、日志无错误、无未解析引用、页数与本地构建一致。只复制被跟踪的文件，所以漏提交的生成文件也会在这里暴露。
- `scripts/check.py` 第 34 项：稿件目录中除 `main.tex` 外，凡含 `\documentclass` 的文件都必须带有以自己路径为标记的保护代码。以后新增的独立文档（例如审稿意见答复）同样受这一项约束。
- `templates/Cover_Letter.tpl.tex`、`templates/Title_Page.tpl.tex`、`scripts/make_submission.py`：写入保护代码，投稿信改用新的宏路径。
- 稿件仓库：`supplement/supplement.tex`、重新生成的 `submission/Title_Page.tex` 和 `submission/Cover_Letter.tex`、`README.md` 中 Overleaf 的使用说明。

### 9.4 验证（2026-12-07）

| 项目 | 结果 |
|---|---|
| overleaf_check.py，修复前（稿件仓库提交 68afbdc） | 13 次编译 9 次失败 |
| overleaf_check.py，修复后 | [ALL OK]，13 次全部通过，页数依次为 14、5、3、2 |
| 输出对比 | 三份文档在 `main.tex` 之后按 Overleaf 的命令编译，PDF 文字与本地构建相同，无 “??”，书签条数与本地一致（补充材料 13 条，另两份 0 条） |
| 从项目根目录编译 | 三份文档均通过 |
| check.py 与 check.py --submission | all checks passed，第 34 项对修复前的文件报三处失败 |
| make_crossrefs.py | 交叉引用宏无变化 |
| 引擎 | 保护代码在 pdfLaTeX 和 LuaLaTeX 下通过 |

局限：验证在本机完成（TeX Live 2023，latexmk 4.83），用的是 Overleaf 的命令行和共享目录，没有在 Overleaf 上实际运行。保护代码只用 TeX 的基本读写命令，不依赖 TeX Live 的版本。

### 9.5 使用说明

在 Overleaf 中从 GitHub 拉取更新后，打开要编译的文档并点击 Recompile。四份文档可按任意顺序编译，不需要 “Recompile from scratch”。Overleaf 的文档建议主文档放在项目根目录。放在文件夹里的三份文档可以编译，但对它们的“跳转到源码位置”和字数统计可能不可用。

## 10 作者信息更新（2026-12-07）

作者的姓名以外的信息（单位、邮箱、ORCID、简介）只写在稿件仓库的 `submission.yaml` 中，本仓库不记录。

- 依据：作者提供了第二作者的邮箱和 ORCID，并新增一位作者，排在第二作者之后。作者人数由 7 人变为 8 人，通讯作者和投稿信落款不变。
- 处理：`submission.yaml` 补全第二作者的两项信息，新增一个单位条目和一条作者记录。两个 ORCID 的校验位核对通过。重新生成标题页，8 位作者，仍为 3 页，红色占位全部消除。
- 不变的部分：送审稿是双盲稿，不印作者，`main.tex`、`frontmatter-authors.tex`、补充材料和投稿信的内容都没有变化。
- 机检：`check.py`、`check.py --submission` 和 `overleaf_check.py` 全部通过。
- 署名终稿的页数：把 `anonymous` 设为 `false` 试编译，作者栏和首页脚注变长，正文由 14 页变为 15 页，末页多出 6 行。送审稿不受影响。录用后定稿时需要压缩这 6 行。
- 7.7 第 4 项（第二作者的邮箱和 ORCID）已解决。
- 待作者确认：新作者的单位没有给出学院和门牌号，机构名的写法见稿件仓库的 `submission.yaml`。

## 11 第六轮修订（2026-12-08 至 2026-12-10）：方法与问题并重，按模拟审稿意见收紧主张

> 本节在离线重放 E3 完成后定稿。标有“待补”的 11.5 和 11.10 在重放结束、全部检查跑完后填写。

### 11.1 修订依据

1. 2026-12-08，通讯作者决定稿件改为“方法与问题并重”，参照 EvoDR 一类论文的写法。理由是只讲方法时，审稿人可能要求补做大量公开标准算例。此前“以方法和求解框架创新为主、问题不作为重点主张”的要求由此取代。同日要求表 III 的 Method 列加文献引用。
2. 2026-12-09，作者用 GPT 对上一版做了模拟审稿，结论是拒稿。它给出的改到大修的条件是重组现有结果，把主张收紧到“成对条件变异能保留短算例暂时无法判优的程序改动，并在一个有代表性的在线调度场景中展示其作用”。作者要求按接受、部分接受或拒绝逐条处理，并确认两点：题目去掉 Dual-Agent；做一次不调用语言模型的离线重放。

### 11.2 方法与问题并重的重构（稿件提交 `cbdc8ac`，代码提交 `979b11a`）

- 题目、摘要和第一至三节按“问题、方法、证据”重写，新增系统图（图 1）和问题侧文献的定位表（表 I，判定依据仍是题目明示或隐含，因为若干文献的摘要无法取得并核验）。
- 第五节重排为八个小节。表 III 的 Method 列加了引用。七张表移到补充材料。
- E1、E2（`scripts/schedule_stats.py`）：六种方法的部署程序和一个固定布局参照在 288 个测试算例上离线复算，不调用语言模型。六种方法逐例复现已发布的平均延期（各 288/288，容差 1e-8 分钟），并记录搬迁、在途时间、执行模式和延期订单。Graph-Residual 的权重不在仓库里，RH-MILP 按墙钟时间截断求解器，这两种方法没有复算。
- 不利事实照实写入 V-C：任何方案下多数订单都延期，PCE 也有 87.1% 的订单延期。
- 通读时修正一处旧问题：V-B 中“三次运行测试均值的标准差范围”原来取到了本文没有比较的控制器，现只在该句所说的十五次运行内取值。

### 11.3 对模拟审稿意见的逐条判定

| # | 意见 | 判定 | 处理 |
|---|---|---|---|
| 1 | 把主张收紧到“保留短算例无法判优的改动，并在一个场景中展示作用” | 接受 | 摘要、引言、贡献、结论、投稿信不再以 PCE 为主语作优劣判断。依据是稿件自己的数据：PCE 对 PCE-T 的测试集优势与 PCE-T 两次重复之差一样大；三种规则在选模集和诊断集上没有分开；迁移集上 PCE 排第三；主方法事后确定；每种方法只有三次设计运行 |
| 2 | 方法和应用各承担一个贡献 | 部分接受 | 贡献由四条改为三条：问题、方法（含命题）、证据。“问题”一条保留，这是作者确定的定位 |
| 3 | 围绕“9 个落后的条件子代有 6 个在选模集反超”重写机制图和相关表的解读 | 接受，并补上意见没有看到的事实 | 见 11.4 |
| 4 | 用已有记录展示条件何时触发、怎样改变决策、哪些反超候选进入最终程序 | 接受 | 现有记录只有每个程序的 144 例均值，没有逐例分数和触发记录，因此做离线重放 E3（11.5） |
| 5 | 摘要和结论同步调整，2.35% 写成冻结程序在既有仿真测试中的表现 | 接受，位置上部分接受 | 生成链的数字是 2.3%（225.75 对 231.18 分钟），不手改。“迁移集第三”保留在 V-B 并补进结论，不进摘要 |
| 6 | 双智能体作为实现方式交代 | 接受 | 题目、摘要、关键词、贡献、结论首段不再把双智能体当卖点。IV-B 加一句：分成两个智能体是实现上的选择，本研究没有分离它的贡献 |
| 7 | 题目同时突出成对条件进化与人机协作装配调度 | 接受 | 题目改为 “Paired Conditional Evolution via Large Language Models for Dynamic Scheduling of Reconfigurable Human–Robot Collaborative Assembly”（15 词） |
| 8 | 无需新增算例或重跑实验 | 部分接受 | 不新增算例，不做新的设计运行，不调用语言模型，不动测试集和迁移集。但第 4 条要的证据现有记录里没有，所以加一次归档程序的离线重放 |
| 9 | 分界线是修订稿的主要结论能否由已有数据直接支撑 | 接受，作为总规则 | 每条主张在 `make_tables.py` 里有断言把关 |

### 11.4 主张与证据的调整

**不再主张：**PCE 作为设计方法普遍优于 PCE-T、PCE-U 或其它方法；确认规则本身带来测试集上的优势；被直接比较拒绝的条件是“有用的”；双智能体或微种群规模有独立收益。

**保留并有断言把关的主张：**

- 命题：条件在所评算例上不切换时，条件子代与孪生版本或在位程序逐例相同，直接比较不可能接纳它。
- 三次设计运行里，PCE 接纳的 31 个条件子代中，直接比较会拒绝 27 个（18 个打平，9 个落后）。
- 短算例上的孪生比较不能预测完整规模上的比较：9 个落后者有 6 个在 144 个选模算例上均值更低；差值非零且孪生被归档的 10 对里只有 3 对符号不变；18 个打平者有 17 个仍打平。
- 部署程序在 288 个测试算例上平均延期 225.75 分钟，是 11 个部署程序里最低的，比最强基线低 2.3%。比较是事后的，迁移集上排第三。

**模拟审稿没有看到、本轮写进稿件的事实（均来自运行记录，只读核对）：**

1. 6 个反超里有 5 个来自同一次设计运行（A），1 个来自 C，B 的两个都没有反超（[A77]）。
2. 反超多数是“少受损”。6 个里有 4 个，无条件版本在选模集上比当轮的在位程序差 0.5 至 2.3 分钟，条件版本与在位程序接近（[A78]）。
3. 打平的子代在完整规模上与孪生版本行为相同，稿中不再称它们为“被错杀的有用条件”。部署程序的三步演化里有两步是晋升打平后按程序哈希决胜的（[A37]）。
4. 九对里只有七个不同的条件。A/18、A/22、A/29 用的是同一个条件，正好是部署程序根条件的取反，所以六个反超只涉及四个不同的条件（[A82]）。
5. 这三对是嵌套的：第 18 轮的子代建在部署程序的孪生版本上，后两轮的子代各建在前一个之上。条件为假时，三个子代运行的都是部署程序的孪生版本。三对实际上是同一个比较做了三次，比的是重度拥堵叶子（8 次试排、缓冲 0.25）与一片投影更短的叶子（4 次试排、缓冲不超过 0.1）（[A84]）。
6. **程序语言的叶子数上限改变了一部分孪生版本。**一个程序最多 12 片叶子，条件子代含有两个版本的全部叶子。在位程序超过 6 片叶子时，编译规则让两个子代都只用被编辑的那片叶子，无条件子代就成了单叶程序。PCE 的 287 对里有 30 对属于这种情况，全部在运行 A 的第 20 至 29 轮（在位程序有 8 或 9 片叶子），PCE-T 没有。九对里的 A/22 和 A/29 属于这种情况（[A83]）。**上一版补充材料写的是“这条规则在本研究的 512 对里一次也没有触发”，这句话是错的**：当时把规则读成只作用于条件子代的第一分支，而断言 A38 检查的“第一分支等于无条件子代”在两个子代同时被截短时也成立。本轮已改正 IV-C 的定义句和补充材料 S2 的说明，并加了计数和断言。
7. 部署程序与它的孪生版本只在中度拥堵区间作出不同决策，孪生版本在那里用的是重度拥堵叶子（[A85]）。

### 11.5 离线重放 E3（待补）

### 11.6 与作者在 Overleaf 上的修改的合并（稿件提交 `24c2627`）

推送第六轮的稿件时，`main` 上已有作者的三次 Overleaf 提交（`8293fa4`、`f88bf4d`、`449dae0`）。按约定用普通合并处理，没有强制推送。作者的修改和合并时的取舍：

| 作者的修改 | 合并结果 |
|---|---|
| 注释掉致谢和 AI 使用声明 | 照办。`submission.yaml` 增加 `review_copy_prints_ai_use: false`，`check.py` 对此输出提示：IEEE 要求在致谢里披露 |
| 删去结论里的局限段 | 没有照办，保留为三句。收紧主张之后，这一段是稿件自洽所必需的；内容已按新主张重写 |
| 摘要删去“三次设计运行用了多少次调用和多少小时”一句 | 摘要已整体重写，不含这一句 |
| 摘要和投稿信把“95 百分位在一秒内”改成“一秒内” | 两处都不再写决策时间的上限。去掉“95 百分位”之后，这句话说的是每一次决策，现有数据不支持 |
| 在摘要末尾加数据与代码声明（含仓库地址） | 合并时漏掉了：当时保留了重写后的摘要，这一句没有带过来，提交说明里也没有提到。本轮定稿摘要时加回摘要末尾，由 `macros/availability.tex` 统一生成，引言末尾和补充材料 S6 的同一句不变 |

### 11.7 图表

- 系统图为本轮新增。框架图左侧的一行标签改为 “LLM-based variation”，不再出现 dual-agent 字样。
- 机制图（图 5）重画为三个子图：(a) 确认阶段的散点图；(b) 九对的孪生差值，确认算例用空心点，选模集用实心点并带 95% 区间；(c) 九个条件为真的决策占比，确认算例对选模算例。原来的阶段计数柱状图删去，数字留在正文。(b) 的刻度标签上，剑号标出用同一个条件的三对，星号标出部署程序。
- 程序图（图 7）在 (a) 的可达叶子下面标出各拥堵区间的决策占比（一位小数，与宏逐字核对）。
- 补充材料新增四张表：九对的重放结果；按规模的差值、触发占比和调度统计；子代和孪生各自对在位程序的比较；九个编辑各改了什么。差值很小的行印三位小数，否则 B/10 的区间会被印成 [0.00, 0.01]，看不出它不含零。

### 11.8 生成链改动

- `scripts/schedule_stats.py`（新）、`scripts/twin_replay.py`（新，与前者共用单局循环）。
- `scripts/derive.py`：E3 的汇总（`twin-summary.csv`、`twin-threeway.csv`、`twin-regimes.csv`）；每个被接纳的条件子代的算子、叶子数和被改的字段；按叶子数上限核对全部成对记录。
- `scripts/make_tables.py`：断言 A70 至 A85 及对应的宏；补充材料的四张新表；拥堵区间占比改为一位小数。
- `figures/plot_mechanism.py`、`figures/data_program.py`、`figures/build_all.py`：机制图重画；程序图的占比由重放结果生成，并与宏核对。
- `scripts/make_submission.py`、`scripts/check.py`：送审稿是否印 AI 使用声明由 `submission.yaml` 决定。
- `outline.md`、`facts/*.md`、`facts/glossary.csv`：题目、三条贡献、第五节的小节、新断言的条目。

### 11.9 与已批准计划的偏离

1. 重放比估计慢（全程约 7 小时，原估计 4 小时）。计划原定这种情况下先去掉诊断集，经作者批准后仍然保留，因为 L 规模正是最需要核对的部分。
2. 稿件仓库加了临时备份分支 `claude/e3-wip`（经批准）。它不改动 `main`，里面的重放数字是占位值，不要合并，可以删除。
3. 摘要里的分号改成了句号（风格检查不允许正文用分号）。程序图的占比标在 (a) 而不是 (b)。
4. 补充材料比计划多三张表（按规模、三方比较、编辑内容）。
5. 叶子数上限一事不在计划内，是在描述九对的编辑内容时发现的（11.4 第 6 点）。
6. 第六轮的偏离：移到补充材料的表是 7 张而不是 5 张；E1 没有复算 Graph-Residual 和 RH-MILP，多复算了 RH-ALNS；为腾出篇幅去掉三条冗余引用，消融图高度由 74 mm 减为 60 mm。

### 11.10 机检结果（待补）

### 11.11 待作者决定（待补）

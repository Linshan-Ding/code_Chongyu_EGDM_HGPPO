# 修订记录（IEEEtran 稿，目标期刊 IEEE TEVC）

稿件仓库：`latex_IEEE_Chongyu_EGDM_HGPPO`（根文档 `main.tex`，补充材料 `supplement/supplement.tex`）。
三轮修订都改在稿件仓库，这份记录与反向大纲留在代码仓库。数字只来自 `macros/results.tex` 与 `tables/*.tex`，
三轮都没有改动任何结果文件。

机检命令（在代码仓库根目录执行）：

```
python paper_assets/formal-v4/scripts/stylecheck.py <paper>/sections/*.tex <paper>/main.tex --method-name PCE --display-style cited --outline-dir paper_assets/formal-v4/revision
PAPER_ROOT=<paper> python paper_assets/formal-v4/scripts/check.py
```

## 第 1 轮 逻辑审读

### 反向大纲连读

`reverse-outline.md` 的段首句连读成立：动机（I-1）→ 缺口（I-2）→ 思路（I-3）→ 三条文献线各以缺口收尾（II-A 至 II-C）
→ 定位（II-C 末段与表 I）→ 系统、路线、重构、信息、模型（III）→ 决策过程、程序语言、叶节点、单事件算法、一轮设计、
双子代编译、成对理由、成对比较、三阶段评估、命题 1、准入说明、晋升、设计流程（IV）→ 设置、方法、统计、收敛、
盲测、分解、迁移、机制、被接受的开关、工作流、计算代价、管理启示（V）→ 总结、结果、边界、展望（VI）。

连读发现三处断点，均在第 2 轮的同一次编辑中修复（见第 2 轮改动清单第 18、21、29、31、33、35、37 条）：

1. 实验节五段以指向句开头（"Table IV reports the blind panel."、"Fig. 4 breaks the differences down …"、
   "Table VII compares the design workflows."、"Fig. 3 tracks the incumbent …"，以及 V-E 第 1 段以计数开头），
   主题句不是论断。改为论断，并挂上对应断言 [A15]、[A1]、[A5]/[A21]、[A12]。
2. IV-D 命题 1 之后的一段同时讲准入说明与晋升阶段，一段两个论点。拆成两段，三个评估阶段的叙述顺序随之清楚。
3. "The pair separates two questions that a single child mixes." 没有说出是哪两个问题。改为
   "The pair separates the effect of an edit from that of its condition."

### 论证链问题清单与修复（逐条对照代码与结果文件）

| # | 位置 | 问题 | 修复 | 依据 |
|---|---|---|---|---|
| 1 | I 第 2 段，II-C | EvoDR 的问题域写错 | 改为 dynamic flexible assembly flow shops | 文献原文（refs.bib 已核实） |
| 2 | II-B | 规则的决策速度无限定 | 限定为 ATC 一类规则 "decide within milliseconds" | 引文 |
| 3 | IV-C | $P^{\mathrm{u}}_e$ 的定义漏掉 rewrite 与 12 叶上限两种情形 | 写明 "or the edited leaf alone for a rewrite and when the conditional child would otherwise exceed 12 leaves" | `framework_edits.py` |
| 4 | 算法 2 第 6 行 | 与第 3 条不一致 | "P* with the edited active leaf, or that leaf alone" | 同上 |
| 5 | 补充 S4 | EoH 与 EvoDR 的槽位数与算子 | 各 5 个槽位，逐个列出 | 适配代码 |
| 6 | V-C | 因子水平的表述超出断言 | "below that of every baseline at every level of all four factors" | [A5]、[A17] |
| 7 | V-H | P95 的说法 | "keeps the 95th percentile of its decision time below one second" | [A8] |
| 8 | IV-B | 实例特征的信息来源不清 | "describe the instance as seen at its first released batch" | `visible_projection.py`，信息审计 |
| 9 | IV-D | 惰性开关的论证不严格 | 新增命题 1 与证明（仿真确定性），V-E 的计数挂到命题 1 | 环境与策略代码无随机数 |
| 10 | V-E | 过度声称 "13 children tied … did not change the schedule"（相同迟延不等于相同排程） | 改为 "had exactly the confirmation tardiness of the incumbent, the outcome for a switch that is never on" | 结果文件只有迟延 |
| 11 | 补充 S4 | "confirm one candidate per round" 与代码不符 | "confirm as many candidates as the remaining budget allows" | 适配代码 |
| 12 | 补充 S7 | 回放审计的描述 | 回放重新执行记录的动作，不是重新仿真策略 | 审计脚本 |
| 13 | 补充 S2 | calendar 族参数范围、派工变量含义、锚定方案规则 | 补全（buffer、flow、wait 在 [0,1]，ensemble 1–3，swaps 0–4；表 S2；锚定方案规则） | 程序语言代码 |
| 14 | IV-C | "开关只经条件子代进入程序" 需要代码证据 | 写成 "every switch of an archived program was introduced by a conditional child that passed the twin test" | 只有条件子代生成 switch |
| 15 | IV-D | 晋升规则与算法 2 第 13–15 行不一致 | 对齐 | `evolution.py` |
| 16 | 全文 | 浮动体远离首次引用 | 调整源码位置，浮动体落在首次引用的同页或下一页 | `check.py` 第 9 项 |
| 17 | II-C 末段 | 优先权声明范围 | 限定为表 I 的 closest studies | 表 I |
| 18 | VI | 局限散落 | 收进结论第 3 段，四条可判定边界 | — |

## 第 2 轮 文体审读（润色模式 final sweep 与删减配额）

### 机检前后对比

| 范围 | 改前 | 改后 |
|---|---|---|
| 正文六节与 `main.tex` | FAIL 1（`main.tex:20` 句中冒号，实为 `\bstctlcite{IEEEexample:BSTcontrol}` 的键名，误报） | FAIL 0 |
| `check.py` | FAIL 1（第 9 项：算法 2 落到第 V 节开始之后） | FAIL 0 |
| 补充材料（不在 `check.py` 的门禁内，另跑） | FAIL 3（引文提示词里的分号与冒号，三项列举 18 处） | FAIL 1（三项列举 15 处，见"未改之处"） |

句长变异系数：引言 0.52、文献 0.41、问题 0.44、方法 0.53、实验 0.47、结论 0.41、摘要 0.48，全部 ≥0.35。
自造缩写只有 PCE（54 次），ATC 为通用缩写。

### 改动清单（按原文顺序）

| # | 位置 | 原文 | 改后 | 规则 | 理由 |
|---|---|---|---|---|---|
| 1 | `main.tex:20` | `\bstctlcite{IEEEexample:BSTcontrol}` | 行尾加 `% style-exempt` | 19（误报） | 参考文献控制键里的冒号 |
| 2 | 摘要 第 8 句 | beat seven baselines, including LLM-based design methods, a learned graph scheduler, relocation rules and rolling-horizon optimization | beat each of seven baselines, including two LLM-based design methods and rolling-horizon optimization | 22（词数）、精确 | 为第 3 轮新增的机制证据句腾出词数（摘要 243 词）；each 与显著性检验对应 |
| 3 | 摘要 末句 | a rule that a supervisor can read and audit before deployment | a rule that a supervisor can audit | 删减 | read and 与 before deployment 不加信息 |
| 4 | I 第 1 段 末句 | delays the very orders | delays the orders | 24 | 强化词 |
| 5 | I 第 3 段 第 3–4 句 | … Paired confirmation on common cases admits the conditional child only if it beats both the incumbent and its twin, and the frozen program … | An LLM proposes edits of the incumbent program offline, … The frozen program makes every online decision without calling the LLM. | 删减 | 准入规则与贡献 2 重复，留在贡献 2 |
| 6 | 贡献 2 | 两句，"so every switch of an admitted program was introduced by a child that passed this test" | 一句，"so that every switch of an evolved program entered through a child that passed this test" | 删减、23 | 与第 3 段去重 |
| 7 | 贡献 3 | attains … beats …, cutting the mean tardiness of the strongest baseline by | attained … beat each …, with a mean tardiness … below that of the strongest baseline | 时态、精确 | 实验观察用过去时；"cutting the baseline's tardiness" 把动作安错了主语 |
| 8 | II-A 第 1 句 | Human–robot collaboration combines the dexterity of workers with the endurance and precision of robots, and surveys cover … | Surveys of human–robot collaboration cover … | 读者模型 | 审稿人已知的背景 |
| 9 | II-B 第 7–8 句 | Two features of this literature matter here. The evolved rules …, and noisy fitness is handled … | The evolved rules … . Noisy fitness is handled … | 33（预告句）、23 | 删预告句，长句拆开 |
| 10 | II-C 第 4 句 | A recent survey summarizes this line of work | A recent survey reviews how LLMs and evolutionary algorithms enhance each other | 26 | 引用要有具体评价（综述标题与摘要的内容） |
| 11 | III-B 末句 | Because arrivals are unknown in advance, the problem is solved online, and the next section searches for … | 删 | 23（段尾小结） | 段落以最后一个事实结束 |
| 12 | IV 引言 | 四句（含 Fig. 1 已画出的一轮流程） | 一句，指向 Fig. 1 | 删减 | 与图 1 图注、IV-C、IV-D 重复 |
| 13 | IV-B 第 1 段 末句 | …, which keeps every program safe to evaluate | 删尾句 | 23 | 小结尾巴，"never executed as code" 已说明 |
| 14 | IV-B 第 2 段 | three blends of them | three linear combinations of them | 精确 | short/long forecast 是 visible 与 forecast 的线性外推，weighted forecast 加入 urgent（`evolution_policy.py:213-221`） |
| 15 | IV-B 第 2 段 | returns the projected tardiness … the projected flow time … the slack and related terms … keeps the one with the lowest projected tardiness | returns the projected tardiness $z$ and flow time $f$ … the slack and four other terms (Supplementary Table S2) … keeps the one with the least $z+0.05f$ | 25、与代码一致 | 试启动按 $z+0.05f$ 选（`evolution_policy.py:153`，与算法 1 一致）；"related terms" 不具体 |
| 16 | IV-B 第 2 段 | anchor 定义夹在长句里 | 独立成句 "The anchor plan is … or the keep plan if the leaf has none, and the leaf leaves it only when …" | 23 | 长句拆分 |
| 17 | IV-C 第 1 段 | …, split 2,200, 7,800 and 7,800 over the three calls | 删 | 删减 | 补充 S3 已给出 |
| 18 | IV-C 第 3 段 | The pair separates two questions that a single child mixes. … A condition can also be inert. When … Comparing … exposes both situations. | The pair separates the effect of an edit from that of its condition. … A condition that is positive in every visited state, or in none, is inert, and … | 主题句论断化、删减 | 第 1 轮断点 3；末句由式 (7) 与命题 1 承担 |
| 19 | IV-D 第 1 段 末句 | Every case is a distinct registered instance, so no case is reused across rounds. | 删 | 删减 | V-A 已写 "Each design round draws fresh cases" |
| 20 | IV-D 命题后 | admits a child of the first kind | admits a switch that is always on | 清晰 | 不让读者回指"第一种" |
| 21 | IV-D 命题后 | 一段 | 在 "Promotion runs" 前分段 | 单段单论点 | 第 1 轮断点 2 |
| 22 | 算法 2 第 3 行 | $e_1,\dots,e_{4}$ | $e_1,\dots,e_{\NSlots}$ | 数字走宏 | — |
| 23 | IV 末 | — | `\FloatBarrier`（导言区加 `placeins`） | `check.py` 第 9 项 | 算法 2 漂进第 V 节 |
| 24 | V-A 方法段 | Three controllers change that workflow, defined by seven fields such as …, during the design | Three controllers change the seven fields of that workflow, such as …, during the design | 可读性 | 修饰语错位 |
| 25 | V-A 方法段 | … run inside the same design procedure, with the same evaluation stages and budgets. … both without conditional children. | … run inside the same design procedure but form no conditional children. | 删减 | 预算两句前已写 |
| 26 | V-A 方法段 | the visible jobs | the visible orders | 术语表 | 全文用 orders（补充 S4 同改） |
| 27 | V-A 统计段 | attains / beats / confirms / reads；at a lower design cost | attained / beat / confirmed / read；with 5.2 h of design time against 9.9 h for PCE+LLM | 时态、定量声明带数字 | 比较对象与数字写明 |
| 28 | V-A 统计段 | 只说区间怎么算 | 加 (Supplementary Tables S7 and S9) | 指向 | 区间实际报告在补充材料 |
| 29 | V-B 首句 | Fig. 3 tracks the incumbent of each design run on the diagnostic panel, … | After 30 rounds, the incumbent of PCE had a lower tardiness than those of EoH and EvoDR on the diagnostic panel, … (Fig. 3) | 主题句论断化 | [A15] |
| 30 | V-B 末句 | improves in steps, and long plateaus separate the steps, which reflects the strict acceptance rule (7) | improved in steps separated by long plateaus, since only 20 of its 90 rounds changed the incumbent under the strict acceptance rule (7) | 因果句带数字 | 宏 `\IncChanges`、`\MechRounds` |
| 31 | V-C 第 1 段 | Table IV reports the blind panel. PCE attains …；PCE lowers their mean tardiness by | On the blind panel, PCE attained … (Table IV)；the mean tardiness of PCE was … below theirs | 主题句论断化、时态、精确 | [A1] |
| 32 | V-C 第 2 段 | Fig. 4 breaks the differences down …；Table V reports …；Among the PCE variants, the ranking depends on the size. PCE ranks 4th on S … | The advantage of PCE held across sizes and factor levels. The per-case differences in Fig. 4 had …；In Table V, PCE had …；By size, PCE ranked 4th of the eleven methods on S … | 主题句论断化、删预告句、时态 | [A5]、[A21]、[A11] |
| 33 | V-D | Table VI shows that PCE keeps … | On this panel, PCE kept … (Table VI) | 时态、指向后置 | [A7]、[A14] |
| 34 | V-E 第 1 段 | Over the 90 rounds of PCE, … Fig. 5 places …；…, and the twin test rejected them | 加主题句 "The twin test rejected most of the conditional children that beat the incumbent."；"rounds of the three PCE runs"；删 "and the twin test rejected them" | 主题句论断化、精确、删减 | [A12]；被拒是定义所含 |
| 35 | V-E 第 2 段 | is the largest；Fig. 2 shows the result.；末句 The switch therefore spends computation … worth it. | was the largest；并入括号 (Fig. 2)；删末句 | 时态、23（段尾小结） | 末句的意思在 V-H 第二条 |
| 36 | V-F 首两句与末前句 | Table VII compares the design workflows. Rewriting the workflow with an outer LLM did not lower the blind mean.；The fixed default workflow is therefore the efficient choice. | Changing the workflow during the design did not lower the blind mean (Table VII).；删 | 主题句论断化、23 | 主题句覆盖三个控制器；"efficient choice" 是小结，证据在设计时间那句 |
| 37 | V-G 第 1 句 | took 5.2 h … and 3,716 candidate episodes, the fewest of the six LLM-based methods, while it used the most inner output tokens | 拆成两句，"Of the six LLM-based methods, it charged the fewest candidate episodes, 3,716, and used the most inner output tokens" | 消歧 | 原句的 fewest 可读成小时数（PCE+random、EoH、EvoDR 用时更少）；[A16] |
| 38 | V-G | because the backlog projection scales with the number of open orders | since larger cases have more events and longer backlogs to project | 收窄因果 | 总时间 = 事件数 × 每事件时间 |
| 39 | V-H | the way relocation is decided matters more than its frequency；PCE lowers the mean tardiness of …；a few hours；keeps the 95th percentile；nor a solver license | how relocation is decided matters more than how often it happens；the mean tardiness of PCE … was 4.0% below … and 17.4% to 25.1% below …；5.2 h over three runs；kept … on every blind case；nor an optimization solver | 精确、模糊量换数字、时态 | HiGHS 开源，不涉及许可证；[A8] |
| 40 | VI 第 1 段 | 三句（含 "The frozen program prices relocation plans by projecting the visible backlog"） | 两句 | 删减 | 与摘要、第 IV 节重复 |
| 41 | VI 第 4 段 | human factors that the present model treats as fixed efficiencies | effects that the present model treats as fixed efficiencies and travel times | 准确 | 行走时间不是人因 |
| 42 | 补充 开篇 | Section, table, figure, algorithm and equation numbers without the prefix S refer to the manuscript. | Any number without the prefix S refers to the manuscript. | 23（三项列举） | — |
| 43 | 补充 S1 | dominant products one, two and three | product $i$ dominates the $i$th third | 23 | — |
| 44 | 补充 S2 | optionally with anticipated arrivals | optionally with up to three anticipated arrivals that continue the product mix and release spacing of the last twelve released orders at their median due-date allowance | 精确 | `visible_projection.py:26-60`；部署程序的 arrivals 为 0（表 S3） |
| 45 | 补充 S2、S3 | may read；may return at most | can read；can return at most | 17（表示允许的 may） | — |
| 46 | 补充 S3 提示词两段 | — | 行尾 `% style-exempt: verbatim LLM instructions` | 豁免 | 引用原文，原样保留 |

### 删减记录

基线（第 2 轮开始前）正文与摘要的散文词数为 5,406（`prose_of` 口径，含图表标题，不含公式与表格内容）。
第 2 轮结束时为 5,268，净减 138 词（2.6%）；词级 diff 删除 469 词、新增 331 词，新增部分来自时态改写（一删一增）、
补充指向与改正的事实。第 3 轮又按审稿意见增加 43 词，终稿 5,311 词。

删掉的句子与理由（回指不到事实清单，或与另一处逐字重复）：

1. II-B "Two features of this literature matter here."：预告句。
2. III-B 末句 "Because arrivals are unknown in advance, …"：小结与过渡，上一句已给出信息约束。
3. IV 引言第 2–4 句：与图 1 图注、IV-C、IV-D 重复。
4. IV-B "which keeps every program safe to evaluate"：小结尾巴。
5. IV-C 令牌拆分：补充 S3 已有。
6. IV-C "Comparing … exposes both situations."：由式 (7) 与命题 1 承担。
7. IV-D "Every case is a distinct registered instance, …"：与 V-A 重复。
8. V-A "with the same evaluation stages and budgets"：与前两句重复。
9. V-E "and the twin test rejected them"：定义所含；"The switch therefore spends computation …"：小结，V-H 已有。
10. V-F "The fixed default workflow is therefore the efficient choice."：小结。
11. I 第 3 段的准入规则句、贡献 2 的第二句：两处互相重复。
12. VI 第 1 段第 3 句前半、摘要末句的 "read and … before deployment"、II-A 首句的背景从句。

**配额未达 10% 的原因**：稿件按"事实清单先行"起草，删掉上面这些句子后，其余每句都回指事实清单里的一条：模型约束、
程序语言字段、预算与面板规模、统计方法、结果数字，或带引用的文献评价。再删就会丢失复现所需的细节（预算、面板规模、
资格规则、叶节点字段），或删掉技能规定的小节（Managerial insights 的三条启示）。正文 11 页，低于 TEVC 的 14 页上限，
篇幅不构成删减理由。

### 未改之处与理由

- 机检对标题大小写的 note（如 "Comparison With Baselines"）：IEEE 标题与表题用 headline style，不改。
- 引言路线图句：TEVC 惯例保留。
- 引言第 1 段 "Matrix production and line-less mobile assembly bring this flexibility to the shop floor"：与 II-A 有重叠，
  但引言需要带引用的实际背景，保留。
- V-E 与结论里的 would：反事实与展望里的条件句，不是对冲。
- 补充材料剩余 15 处三项列举：设计种子（101, 211 and 307）、运行标签（A, B and C）、在线种子，以及生成器、字段、
  槽位算子的名字，都是事实列举，不是修辞排比。机检按文件计数，预算 2 是按单节文件设的，补充材料有 7 节。

### 待补事实

1. `[FACT NEEDED: 运行设计与在线决策的机器：CPU 型号、核数、内存、操作系统]`：决策时间（P95 < 1 s）与设计小时数都依赖
   硬件，结果文件没有记录。补在补充材料 S7 第 1 段末；来源是作者的实验机记录（运行环境为 Windows 与 Python 3.13）。

### 迁移记录

无（正文没有局限节以外的免责或范围声明）。

### 交作者清单

| # | 位置 | 原句 | 需要作者决定什么 | 现有证据 |
|---|---|---|---|---|
| 1 | 补充 S7 | — | 补硬件事实（见待补事实 1） | 无 |
| 2 | Acknowledgment（`submission.yaml` 的 `ai_use`） | "A generative AI writing assistant was used …" | 按 IEEE 政策写明所用 AI 系统的名称 | — |
| 3 | V-H 第一条 | "First, how relocation is decided matters more than how often it happens." | 这是对比较结果的解读：每事件重定位（Urgent-ATC）与定周期重定位（Periodic-ATC）都输给 PCE。作者可保留，或收窄为只陈述这两组比较 | 表 IV，`\RelUrgent`、`\RelRHMin`–`\RelRHMax` |
| 4 | 结论局限段 | — | 是否加一条方法边界："the twin test compares means over 8 short cases without a significance threshold, so it removes inert switches exactly but can admit an active switch whose gain is noise" | 式 (7)，$\varepsilon=10^{-8}$，面板规模 4+4 |

## 第 3 轮 模拟审稿（TEVC 最严苛审稿人视角）

| # | 类别 | 审稿意见 | 处理 | 改后 |
|---|---|---|---|---|
| R1 | 统计与选择偏差 | 主方法是在盲测之后从四个工作流里挑出来的 | 收窄并写明多重比较的覆盖范围；"registered" 改为协议内登记，不暗示外部预注册 | "The study protocol registered PCE+LLM …"；新增 "The Holm family of 55 pairs contains the comparison of every PCE workflow with every baseline, so the designation adds no untested comparison."（登记分析的结果原已报告） |
| R2 | 证据不足 | 双子检验对最终迟延的作用没有消融 | 不改结论措辞，核对全文没有任何一句把最终迟延的改进归因于双子检验；局限段已写 "the effect of the twin test on the final tardiness was not measured"，展望段给出补做方案 | 摘要、引言、V-E、结论只陈述计数 |
| R3 | 基线公平 | EoH 与 EvoDR 是否原版实现 | 写明是适配版，并指向补充 S4 | "Adaptations of EoH and EvoDR run inside the same design procedure but form no conditional children (Supplementary Section S4)." |
| R4 | 过度声称 | 结论把迁移面板上不显著的差异写成 "stayed below that of every baseline" | 收窄到证据并给数字 | "…, significantly so for four of the seven."（[A14]） |
| R5 | 运行次数 | 每个方法只跑三次 | 局限段已写；把逐次运行的证据指向具体的表 | "(Supplementary Table S6)" |
| R6 | 表述含糊 | "case-equal mean tardiness" 不清楚 | 改为明确定义 | "We report the mean tardiness in minutes, averaged over the cases of a panel with equal weights." |
| R7 | 复现 | 计时结果没有硬件说明 | 结果文件无记录，不编造；列入待补事实与交作者清单 | — |
| R8 | 过度声称 | 管理启示第二条把部署程序的开关推广为一般规律（"is a usable signal of congestion"） | 收窄到部署程序 | "Second, the number of open orders relative to the number of stages served as the congestion signal of the deployed program, and a supervisor can audit it." |
| R9 | 过度声称 | 展望段 "Paired confirmation carries over unchanged to other program evolution" 没有证据 | 改为方法本身的前提 | "Paired confirmation requires only that a parent and its two children be simulated on common cases, so it can be added to …" |
| R10 | 摘要证据 | 摘要只报性能，看不到核心机制的证据 | 加一句计数（不用正文才定义的术语 "twin test"） | "In the design runs, this rule rejected 22 of the 29 conditional children that beat the incumbent." |
| R11 | 防御性写作 | 扫描 may/might/possibly/potentially/could/would/likely/seems/suggests | 表示允许的 may 改为 can（IV-C 一处，补充两处）；would 均为反事实或展望；补充 S3 的提示词是原文引用 | — |
| R12 | 方法边界 | 双子检验只用 8 个短算例的均值符号，可能放行噪声收益 | 正文没有任何一句声称它过滤噪声（只声称精确剔除惰性开关，命题 1）。是否写进局限段交作者决定（交作者清单第 4 条） | — |
| R13 | 局限诚实 | 局限段是否完整 | 四条边界都是可判定条件：一个生成器、无工厂数据；三次运行、一个内层 LLM；迁移面板三项不显著、S 规模排第 4；双子检验无消融 | 不改 |

修复方式全部是收窄到证据边界或补数字与出处，没有用加 may 的方式软化。

## 投稿包（title page 与 cover letter）

`check.py --submission` 第 28 项报 cover letter 正文 473 词（上限 420，一页）。改 `submission.yaml` 的 `cover_letter`
字段后为 413 词，正文在第 1 页，签名与参考文献在第 2 页：

- problem：workers and robots move "between stages" 改为 "between cells"（与模型一致）。
- components：三条压缩；第 2 条去掉分号，加入机制证据（"this twin test rejected 22 of the 29 conditional children that
  beat the incumbent"，宏 `\MechIncOnly`、`\MechBeatInc`）；删去 "so a switch survives only when its condition pays off"
  （口语，且把均值比较说成了收益保证）。
- result：attains/beats 改为过去时。
- significance："decisions take well under a second per event" 是过度声称（最大单例 P95 为 996 ms），改为 "whose 95th
  percentile decision time stayed below one second on every blind case"（[A8]）。
- 声明：新增可选字段 `declarations.ai_use_letter`，信里只写指向稿件 Acknowledgment 的一句，完整披露仍在稿件里
  （`make_submission.py` 优先用该字段，缺省时回落到 `ai_use`）。
- 参考文献格式：早期访问的文章没有卷号与页码，原来印成 "IEEE Trans. Evol. Comput.."，`harvard_ref` 改为打印
  note 与 DOI，并去掉重复的句点。

## 复核

- `make_tables.py`：240 个宏，ALL OK（每条定性论断的断言通过）。
- `latexmk`：正文 11 页、补充 6 页，零 error、零 overfull，无 `??`。`make_crossrefs.py` 后两份文档重编译。
- `check.py`：零 FAIL。`stylecheck.py`（正文六节与 `main.tex`）：零 FAIL。
- 逐页缩略图（`pdftoppm -r 50`）：浮动体都在首次引用的同页或下一页，算法 2 留在第 IV 节，无大块留白。
- 摘要 243 词（上限 250），一段，不含正文才定义的术语。

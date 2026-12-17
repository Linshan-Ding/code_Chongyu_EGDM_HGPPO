# 论文工作区（第三版稿件：FARS）

本目录是当前 IEEE TEVC 稿件的写作工作区。稿件介绍预测增强的推演调度器 FARS（代码 `pce_current.MainPolicy`），以及离线进化其参数的大模型引导进化算法（`pce2/search.py`）。大纲见 [outline.md](outline.md)，事实清单在 `facts/`，衍生数据在 `derived/`，图在 `figures/`，已核实的文献在 `refs/`，修订记录在 `revision/`。

在代码仓库根目录运行以下命令，从 `results/` 中的公开数据重建衍生数据、表格和数字宏，然后检查稿件。不调用大模型，也不需要未公开的运行目录。

```bash
python paper_assets/scripts/derive.py
PAPER_ROOT=../latex_IEEE_Chongyu_FRAS_LLM python paper_assets/scripts/make_tables.py
python paper_assets/figures/build_all.py
PAPER_ROOT=../latex_IEEE_Chongyu_FRAS_LLM python paper_assets/scripts/make_marked.py
PAPER_ROOT=../latex_IEEE_Chongyu_FRAS_LLM python paper_assets/scripts/check.py
```

稿件仓库已更名为 `latex_IEEE_Chongyu_FRAS_LLM`。本地副本仍用旧目录名 `latex_ieee_chongyu_egdm_hgppo` 时，脚本也能找到它，或者把 `PAPER_ROOT` 指向该目录。

本版只报告主集和泛化集，各 96 例。主方法与 6 个对照组成 12 项检验，A1–A5 与 A0 组成另一个 10 项配对检验族。各族独立进行 Holm 校正。历史搜索预算和已选参数按原始记录保留。

只在本代码仓库检查数据和表格时，第二条命令也可以写成 `python paper_assets/scripts/make_tables.py --paper runs/paper-check`。完整论文的源文件另行维护。代码仓库提供派生数据、制表程序和插图。

稿件源文件用 `\marked{...}` 包住正文中对 FARS 不利的表述和结果，供作者检查。`main.tex` 照常排印这些内容；`make_marked.py` 由 `main.tex` 生成检查用副本 `main-marked.tex`，其中这些内容排成蓝色。表 V 和表 VI 中的标识由 `make_tables.py` 按规则写入，各检查脚本读取源文件时会先去掉这层包装。

历史稿件的工作区：

- [pce-v2/](pce-v2/) 保留第二版稿件的写作材料。
- [formal-v4/](formal-v4/) 保留第一版稿件的写作材料。

历史写作材料中的逐例文件已按保留场景筛选。历史稿件和修订记录仅用于追溯，当前结论以 [FARS 结果](facts/results.md)为准。

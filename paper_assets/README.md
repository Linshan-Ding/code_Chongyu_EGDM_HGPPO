# 论文工作区（第三版稿件：FARS）

本目录是当前 IEEE TEVC 稿件的写作工作区。稿件介绍预测增强的推演调度器 FARS（代码 `pce_current.MainPolicy`），以及离线进化其参数的大模型引导进化算法（`pce2/search.py`）。大纲见 [outline.md](outline.md)，事实清单在 `facts/`，衍生数据在 `derived/`，图在 `figures/`，已核实的文献在 `refs/`，修订记录在 `revision/`。

在代码仓库根目录运行以下命令，从 `results/` 中的公开数据重建衍生数据、表格和数字宏，然后检查稿件。不调用大模型，也不需要未公开的运行目录。

```bash
python paper_assets/scripts/derive.py
PAPER_ROOT=../latex_ieee_chongyu_egdm_hgppo python paper_assets/scripts/make_tables.py
python paper_assets/figures/build_all.py
PAPER_ROOT=../latex_ieee_chongyu_egdm_hgppo python paper_assets/scripts/make_marked.py
PAPER_ROOT=../latex_ieee_chongyu_egdm_hgppo python paper_assets/scripts/check.py
```

正文报告主测试集和泛化集，D4 测试集按作者 2026-12-17 的决定只在补充材料第 S5 节报告。`make_tables.py` 的 `REPORTED` 和 `figures/common.py` 的 `REPORTED` 指定正文报告的测试集，补充表 `supp-dfour.tex` 和补充图 `fig-dfour.pdf` 给出 D4 测试集的结果。Holm 校正族仍是公开数据中的 18 项和 12 项检验。

稿件源文件用 `\marked{...}` 包住正文中对 FARS 不利的表述和结果，供作者检查。`main.tex` 照常排印这些内容；`make_marked.py` 由 `main.tex` 生成检查用副本 `main-marked.tex`，其中这些内容排成蓝色。表 V 和表 VI 中的标识由 `make_tables.py` 按规则写入，各检查脚本读取源文件时会先去掉这层包装。

历史稿件的工作区：

- [pce-v2/](pce-v2/) 是第二版稿件（以成对条件进化 PCE 为主方法）的工作区，在提交 `7523a1c` 上原样保留。其中脚本引用的 `outputs/`、`agent/` 等路径以提交 `1dde96e` 为准。
- [formal-v4/](formal-v4/) 是第一版稿件的工作区。

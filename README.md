# 成对条件进化的在线调度程序自动设计（v2 重构中）

本分支正在把研究代码重构为第二版（v2）。重构完成后，这里会换成完整的运行指南。

- **v1 的结果和复现记录**在 [`archive/v1/`](archive/v1/README.md)，逐文件散列与提交 `1dde96e` 一致。v1 的代码和说明请检出该提交查看。
- **v2 的代码**在 `rhca/`。仿真器、可行性检查、算例生成器和规则基线原样迁移，由 `tests/golden/` 中的 v1 金标准成绩锁定语义。
- **论文工作区**在 [`paper_assets/`](paper_assets/README.md)，其中与 v1 数据绑定的脚本需在提交 `1dde96e` 上运行。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

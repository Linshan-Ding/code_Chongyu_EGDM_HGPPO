# v1 归档（只读）

本目录保存第一版研究（v1）已发布的结果和复现记录。v2 重构不修改这里的任何文件。

| 内容 | 位置 | 说明 |
|---|---|---|
| 首次正式研究 `formal-v4` 的表格、报告和曲线 | `outputs/formal-v4/` | 11 种方法在 288 个测试算例和 48 个迁移算例上的逐例成绩 |
| 补充消融研究 `pce-ablation-v1` | `outputs/pce-ablation-v1/` | 三种方法、三个设计种子的逐例成绩、逐轮开销和冻结程序 |
| v1 稿件使用的汇总 | `outputs/manuscript/`、`outputs/paper/` | 排名、配对比较、部署程序 |
| 算例登记表、发布清单、运行记录包 | `reproducibility/` | `formal-v4-registry.json.gz` 登记了 v1 的全部算例 |
| 金标准生成脚本 | `tools/make_golden.py` | 用 v1 代码生成 `tests/golden/v1_golden.json` |
| 逐文件散列 | `MANIFEST.sha256` | 移动前后逐文件一致，`tests/test_archive.py` 核对 |

## 如何复现 v1

v1 的代码不在当前主线。检出对应提交后按当时的 README 操作：

```bash
git checkout 1dde96e
python -m pip install -r requirements.txt
python -m reproducibility
python -m pytest -q
```

- 代码仓库提交：`1dde96e`。
- 稿件仓库提交：`6ad094e`。
- 在该提交上，结果文件位于仓库根目录的 `outputs/` 和 `reproducibility/`，与本目录中的文件逐字节相同。

## v1 与 v2 的关系

- v1 的全部数据在 v2 中只作为试跑数据使用，不进入 v2 的确证结果。
- v2 保留了 v1 的仿真器、可行性检查、算例生成器和规则基线。`tests/golden/` 中的金标准测试证明：在 v1 登记的算例上，v2 代码得到的规则成绩和 v1 九个冠军程序的成绩与 v1 公布值一致。
- v2 的算例按新的负载定义重新生成，数值与 v1 不可直接比较。原因和校准结果见 `docs/benchmark.md`。

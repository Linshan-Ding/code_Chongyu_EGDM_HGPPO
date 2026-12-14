"""Render a local Chinese report without selecting or editing any design."""
import argparse
import csv
from pathlib import Path
from statistics import fmean

from pce_rework.panels import METHOD, OPPONENTS, REPEATS, SOURCE
from pce_rework.results import CONTROL, LABELS, NAMES
from pce_rework.study import gate, require
from rhca.config import ROOT
from rhca.dsl.program import conditions
from rhca.util import read_json


def number(value):
    return f"{value:+.3f}"


def endpoint(value):
    return f"{value:.6f}" if 0 < abs(value) < 0.0005 else f"{value:.3f}"


def conclusions(home):
    held = read_json(home / "holdout-comparison.json")
    pilot = read_json(home / "pilot-comparison.json")
    current = held["summary"][METHOD]
    best = min(OPPONENTS, key=lambda m: held["summary"][m]["mean"])
    old = held["summary"][best]
    compared = {r["method"]:r for r in held["contrasts"]}
    gap = compared[best]
    runs = [read_json(file) for file in sorted((home / "formal").glob("run-*/result.json"))]
    require(len(runs) == REPEATS["formal"], "Missing formal design")
    labels = [expr for r in runs for _,expr in conditions(r["program"])]
    singles = sum(r["complexity"]["leaves"] == 1 for r in runs)
    usage = read_json(ROOT / "runs" / SOURCE / "collected/runs/confirmatory/analysis/analysis.json")["usage"]
    before = next(r for r in usage if r["method"] == "pce")
    tokens = fmean(r["tokens"]["output_tokens_charged"] for r in runs)
    orders = fmean(r["ledger"]["simulated_orders"] for r in runs)
    delta = {s: current["scenarios"][s] - old["scenarios"][s] for s in ("D1","D3","D4")}
    part = [f"D{n} {number(delta['D'+str(n)])}" for n in (1,3,4)]
    uncertainty = ("与最强对照的差值区间跨零，尚不能断言稳定胜出。"
                   if gap["ci95_low"] <= 0 <= gap["ci95_high"] else "")
    directions = [r["matched_single"]["difference"] for r in [pilot,held]]
    routing = "采纳的分支均按工段数切换。" if labels and all("stages" in v for v in labels) else ""
    return [
        "## 结论",
        "",
        (f"在 {held['cases']} 个新算例上，新版平均拖期为 {current['mean']:.3f} 分钟，"
         f"排名 {held['ranking'].index(METHOD)+1}/{len(held['ranking'])}。"
         f"相对原版变化 {compared['pce']['relative_difference']:+.2%}，"
         f"相对最强对照（{LABELS[best]}）变化 {gap['relative_difference']:+.2%}。{uncertainty}"),
        "",
        "新版减去最强对照后，各场景的平均拖期变化（分钟）依次为 " + "、".join(part) + "。",
        "",
        (f"建议先用一个通用策略覆盖全部算例，另允许最多两个专用分支。"
         f"分支的配对平均变化在预实验为 {number(directions[0])} 分钟，在正式评测为 {number(directions[1])} 分钟。"
         f"正式设计中有 {singles} 次回退为单策略。{routing}"
         "现有数据不足以认定集合普遍优于单策略。"),
        "",
        (f"新版每次正式设计平均使用 {fmean(r['calls'] for r in runs):g} 次模型请求和 {tokens:,.0f} 个输出 token，"
         f"原版分别为 {before['calls']:g} 次和 {before['output_tokens_charged']:,.0f} 个。"
         f"模型输出量变化 {tokens/before['output_tokens_charged']-1:+.1%}，"
         f"平均仿真订单数从 {before['simulated_orders']:,.0f} 变为 {orders:,.0f}。"),
        "",
    ]


def report(home):
    approval = gate(home)
    formal = (home / "formal-acceptance.json").is_file()
    require(not formal or approval["passed"], "Formal results without a passed pilot")
    title = "重构 PCE 的预实验和独立评测" if formal else "重构 PCE 的预实验"
    best = approval["best"]
    means = approval["means"]
    status = "通过" if approval["passed"] else "未通过"
    lines = [f"# {title}", "", "所有拖期单位均为分钟，越低越好。算例等权，设计等权。", "",
             (f"**预实验{status}。** 重构版平均 {means[METHOD]:.4f}，"
             f"最强对照（{LABELS[best]}）为 {means[best]:.4f}。"
             f"5 次设计中有 {approval['below_best']} 次低于该对照组均值。"
             "全部预实验程序已通过预算、身份、调度重放和未来信息检查。"), ""]
    if not approval["passed"]:
        lines += ["未启动正式设计。保留本次结果及尚未打开的独立留出集。", ""]
    lines += [("[原版差距、诊断证据与重构细节](../../docs/pce-rework.md) · "
              "[预先登记的方案](plan.json) · [代码散列](registration.json) · [放行判定](pilot-gate.json)"), ""]
    if formal:
        lines += conclusions(home)
    phases = ["formal", "pilot"] if formal else ["pilot"]
    for phase in phases:
        primary = "pilot" if phase == "pilot" else "holdout"
        result = read_json(home / (primary + "-comparison.json"))
        summary = result["summary"]
        label = NAMES[primary]
        paired = result["matched_single"]
        rows = list(csv.DictReader((home / (phase + "-designs.csv")).open(encoding="utf-8-sig")))
        n = REPEATS[phase]
        multiple = sum(int(r["leaves"]) > 1 for r in rows)
        require(len(rows) == n, "Missing design")
        contrasts = {r["method"]:r for r in result["contrasts"]}
        picked = min(OPPONENTS, key=lambda m:summary[m]["mean"])
        b = contrasts[picked]
        rank = result["ranking"].index(METHOD) + 1
        lines += [f"## {label}，{result['cases']} 个算例", "",
                  (f"新版独立设计 {n} 次，四组对照各复评 10 个此前固定的程序。新版在五组中排第 {rank}。"
                  f"相对平均拖期最低的对照（{LABELS[picked]}），新版差值为 {number(b['difference'])} 分钟"
                  f"（{b['relative_difference']:+.2%}），设计与算例两层重采样的 95% 区间为 "
                  f"[{b['ci95_low']:.3f}, {b['ci95_high']:.3f}]。"
                  f"按逐例组均值比较，新版在 {b['cases_better']} 例更优，"
                  f"{b['cases_equal']} 例持平，{b['cases_worse']} 例更差。"), "",
                  "| 方法 | 均值 ± 设计间标准差 | 小 | 中 | 大 | D1 | D3 | D4 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for m in [*result["ranking"], CONTROL]:
            s = summary[m]
            nums = [s["sizes"][k] for k in ("S","M","L")] + [s["scenarios"][k] for k in ("D1","D3","D4")]
            lines.append(f"| {LABELS[m]} | {s['mean']:.3f} ± {s['sd']:.3f} | " +
                         " | ".join(f"{v:.3f}" for v in nums) + " |")
        lines += ["", ("差值均按新版减对照计算。以下针对 4 个固定对照的秩和检验按 Holm 法校正。"
                  "区间同时重采样设计和同一配置内的算例，未作多重校正。"), "",
                  "| 固定对照 | 差值 | 相对变化 | 95% 区间 | 校正后 p |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for m, r in contrasts.items():
            lines.append(f"| {LABELS[m]} | {number(r['difference'])} | {r['relative_difference']:+.2%} | "
                         f"[{endpoint(r['ci95_low'])}, {endpoint(r['ci95_high'])}] | {r['holm_p']:.4f} |")
        if phase == "formal":
            ci = read_json(home / "holdout-sensitivity.json")["contrasts"]["pce"]
            lines += ["", ("**区间敏感性。** 新版相对原版的 1 万次重采样区间上限非常接近零。"
                      f"用独立种子和 10 万次重采样复算，区间为 [{ci['low']:.3f}, {ci['high']:.3f}]。"
                      "运行级秩和检验支持两组在当前面板上存在差异，但跨算例的均值差仍有不确定性。"
                      "详见[全部复算](holdout-sensitivity.json)。")]
        lines += ["", "### 专用分支的实际增益", "",
                  f"{n} 次设计中有 {multiple} 次保留专用分支。相对同次设计的单策略，"
                  f"最终方案的平均变化为 {number(paired['difference'])}，配对 95% 区间 "
                  f"[{paired['low']:.3f}, {paired['high']:.3f}]。"
                  f"按设计计为 {paired['wins']} 胜、{paired['ties']} 平、{paired['losses']} 负。"
                  "小、中、大规模对应的变化依次为 " +
                  "、".join(number(paired["by_size"][s]) for s in ("S","M","L")) + "。", ""]
        if not multiple:
            lines += ["本组均回退到单策略，无法据此断言分支有效。", ""]
        elif paired["high"] < 0:
            lines += ["在这组算例中，允许按可观测状态选择少量分支有收益。仍需保留通用策略作为兜底。", ""]
        else:
            lines += ["目前不宜强制启用多策略。可继续保留通用策略，只有在新数据上验证收益后才加入专用分支。", ""]
        lines += [(f"本阶段完成 {sum(int(r['calls']) for r in rows)} 次 DeepSeek-V4.1-Flash High 请求，"
                  f"计费口径输出共 {sum(int(r['output_tokens']) for r in rows):,} token。"
                  f"平均每次设计模拟 {fmean(int(r['simulated_orders']) for r in rows):,.0f} 个订单。"
                  f"新版平均每个决策事件耗时 {summary[METHOD]['ms_per_event']:.2f} 毫秒，"
                  f"对照（{LABELS[picked]}）为 {summary[picked]['ms_per_event']:.2f} 毫秒。节点负荷不同，耗时仅作参考。"), "",
                  (f"[设计明细]({phase}-designs.csv) · [排名]({primary}-ranking.csv) · "
                  f"[逐例数据]({primary}-cases.csv) · [统计明细]({primary}-comparison.json) · "
                  f"[回执验收]({phase}-acceptance.json) · [本地归档]({phase}-results.tar.gz)"), ""]
    if formal:
        lines += ["## 原面板补充复测", "",
                  "原版结果已用于诊断，下表为描述性对照。主要证据取自上方独立留出集。", "",
                  "| 面板 | 新版均值 | 原 PCE | 原版最优方法 | 该方法均值 | 加入新版后名次 |",
                  "| --- | ---: | ---: | --- | ---: | ---: |"]
        for key in ("confirmatory","generalisation","tiny"):
            r = read_json(home / (key + "-comparison.json"))
            top = next(m for m in r["ranking"] if m != METHOD)
            values = r["summary"]
            lines.append(f"| [{NAMES[key]}]({key}-ranking.csv) | {values[METHOD]['mean']:.3f} | "
                         f"{values['pce']['mean']:.3f} | {LABELS.get(top,top)} | {values[top]['mean']:.3f} | "
                         f"{r['ranking'].index(METHOD)+1}/{len(r['ranking'])} |")
        lines += ["", ("[备选部署程序](deployment-program.json)按旧协议用正式设计中的验证均值选出。"
                  "表中所有新版指标都使用全部 10 次独立设计。"), ""]
    lines += [("旧程序只补测新算例，未重新调用模型设计。配对单策略来自同一次搜索，"
              "因此该对照只衡量附加条件分支的净变化。完整仿真轨迹保留在学校批次目录。"
              "本地归档包括逐次设计、模型回执、逐例指标和核验记录。"), ""]
    if (home / "local-witness-audit.json").is_file():
        archive = read_json(home / "local-witness-audit.json")
        lines += [(f"[仿真轨迹原件](episode-witnesses.tar)已在本机验收，共 {sum(archive['counts'].values()):,} 份缓存。"
                   "包含搜索阶段和测试阶段。详见[数量与 SHA-256 校验](local-witness-audit.json)。"), ""]
    if (home / "COMPLETE.json").is_file():
        audit = read_json(home / "COMPLETE.json")
        lines += [(f"[逐订单复核](COMPLETE.json)覆盖 {audit['unique_assessments']:,} 份不同评测调度，"
                   f"共 {audit['orders_checked']:,} 个订单。重新计算的拖期与所有面板记录一致。"
                   f"学校端完成 {audit['causality']} 次未来信息检查。"
                   f"两阶段共核对 {audit['unique_requests']} 个互不重复的模型请求编号。"), ""]
    (home / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    report(parser.parse_args().home)

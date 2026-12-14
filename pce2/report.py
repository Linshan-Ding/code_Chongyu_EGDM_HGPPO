"""Produce an auditable, Chinese-language summary of the accepted two-stage study."""

import argparse
import csv
from pathlib import Path

from pce2.analysis import LABELS, TITLES, analysis, write_csv
from pce2.diagnostics import describe, usage
from pce2.panels import ENDPOINTS, METHOD, REPS
from pce2.shocks import breakdown
from pce2.study import OFF, STATIC, require
from rhca.util import read_json


def label(name):
    return LABELS.get(name, name)


def reduction(new, old):
    return f"{1 - new / old:.1%}" if old else "—"


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join(
        [line(headers), line(["---"] + ["---:"] * (len(headers) - 1)), *map(line, rows)]
    )


def summary(pilot, formal, gate, detail):
    passed = sum(
        t["strong_win"] for k in ENDPOINTS for t in formal[k]["comparisons"].values()
    )
    count = sum(
        formal[k]["comparisons"][formal[k]["best"]]["strong_win"] for k in ENDPOINTS
    )
    lines = [
        "# R2 在线调度实验结果",
        f"正式验证中，R2 在 {count}/3 个主要指标上达到相对该项最强对照的预设显著领先条件。全部 18 项组间比较中有 {passed} 项达到条件。表中时间单位为分钟，每个算例的订单平均拖期越低越好。先对算例等权平均，再对独立设计等权平均。",
        "## 正式留出集",
    ]
    rows = []
    for key in ENDPOINTS:
        item = formal[key]
        best = item["best"]
        c = item["comparisons"][best]
        rows.append(
            [
                TITLES[key],
                item["cases"],
                f"{c['mean_a']:.3f}",
                label(best),
                f"{c['mean_b']:.3f}",
                reduction(c["mean_a"], c["mean_b"]),
                f"{c['difference']:.3f}",
                f"[{c['ci95_low']:.3f}, {c['ci95_high']:.3f}]",
                f"{c['holm_p']:.4g}",
                f"{c['cases_better']}/{c['cases_equal']}/{c['cases_worse']}",
            ]
        )
    lines.extend(
        [
            table(
                [
                    "指标",
                    "算例",
                    "R2",
                    "最强对照",
                    "对照均值",
                    "降幅",
                    "差值",
                    "差值 95% 区间",
                    "校正 p",
                    "逐例胜/平/负",
                ],
                rows,
            ),
            "正式留出集共 312 个不同算例。D4 的 96 例中有 48 例同时位于 144 例的常规主集。120 例泛化集独立。逐例胜平负比较两种方法在同一算例上的设计均值。对照按每个指标的组均值选定。",
            "每次设计为一个独立样本。对六组对照和三个指标作双侧精确秩和检验，统一校正 18 个 p 值。按设计和配置内配对算例两层重采样 20,000 次。显著领先要求 Holm 校正后 p < 0.05，且 R2 减对照的均值差的逐项 95% 区间上界小于零。",
            "## 正式七组排名",
            "按常规主集平均拖期排序。括号内为各指标的独立名次。分组内重复数遵循原方案。",
        ]
    )
    names = (*ENDPOINTS, "unseen", "tight")
    rows = []
    for m in formal["main"]["ranking"]:
        results = [
            f"{formal[k]['scores'][m]['mean']:.3f} ({formal[k]['ranking'].index(m) + 1})"
            for k in names
        ]
        rows.append([label(m), formal["main"]["scores"][m]["runs"], *results])
    lines.append(table(["方法", "次数", *[TITLES[k] for k in names]], rows))
    lines.extend(
        [
            "## 预实验放行记录",
            "预实验独立设计五次。每项均要求 R2 均值严格低于最强对照，且至少三次单独优于该对照均值。预实验不并入正式结果。",
        ]
    )
    rows = []
    for key in ENDPOINTS:
        d = gate["decisions"][key]
        z = d["means"]
        rows.append(
            [
                TITLES[key],
                pilot[key]["cases"],
                f"{z[METHOD]:.3f}",
                label(d["best"]),
                f"{z[d['best']]:.3f}",
                reduction(z[METHOD], z[d["best"]]),
                f"{d['wins']}/5",
                "通过" if d["passed"] else "未通过",
            ]
        )
    lines.append(
        table(
            ["指标", "算例", "R2", "最强对照", "对照均值", "降幅", "单次胜出", "判定"],
            rows,
        )
    )
    lines.extend(
        [
            "## D4 与泛化诊断",
            "以下为描述性分组，按各组均值重新选出最佳对照。降幅为负表示 R2 拖期较高。",
        ]
    )
    slices = {
        "d4/part/main": "主集内 D4",
        "d4/part/stress": "另取 D4",
        "d4/load/0.9": "D4 负载 0.9",
        "d4/load/1.2": "D4 负载 1.2",
        "d4/size/S": "D4 小规模",
        "d4/size/M": "D4 中规模",
        "d4/size/L": "D4 大规模",
        "unseen/scenario/D2": "D2 到达高峰",
        "unseen/scenario/D5": "D5 集中插单",
        "tight/scenario/D1": "紧交期 D1",
        "tight/scenario/D3": "紧交期 D3",
        "tight/scenario/D4": "紧交期 D4",
        "generalisation/load/1.2": "泛化高负载",
    }
    rows = []
    for key, title in slices.items():
        t = detail[key]
        rows.append(
            [
                title,
                t["cases"],
                f"{t[METHOD]:.3f}",
                label(t["best_control"]),
                f"{t['control_mean']:.3f}",
                reduction(t[METHOD], t["control_mean"]),
                f"{t['better']}/{t['equal']}/{t['worse']}",
            ]
        )
    lines.append(
        table(
            ["分组", "算例", "R2", "最强对照", "对照均值", "降幅", "逐例胜/平/负"], rows
        )
    )
    return lines


def mechanism(formal, cohorts, meta):
    best = formal["d4"]["best"]
    rows = []
    for s in cohorts:
        if s["load"] == "all":
            rows.append(
                [
                    s["arrival_segment"],
                    s["rate_multiplier"],
                    f"{s[METHOD]:.3f}",
                    f"{s[best]:.3f}",
                    reduction(s[METHOD], s[best]),
                    f"{s[OFF]:.3f}",
                    f"{s[STATIC]:.3f}",
                ]
            )
    lines = [
        "### D4 两次冲击前后",
        "根据订单到达编号在序列中的位置，以 33% 和 67% 划分三个到达阶段。每例先算本阶段到达订单的平均拖期，再对各例与设计等权平均。表中对照固定为完整 D4 组均值最佳的方法。分段依据订单到达时刻，拖期可能在后续阶段产生。",
        table(
            ["阶段", "到达率倍率", "R2", label(best), "降幅", "关闭接替", "固定预测"],
            rows,
        ),
        "## 同一设计的配对消融",
        "分别关闭资源接替或将预测改为固定 12 单窗口并取消压力调节，其余参数不变。正差值表示完整 R2 较差。区间为逐例配对后按设计和算例重采样的结果。两项干预的作用可能重叠，不能把差值相加。",
    ]
    rows = []
    for k in ENDPOINTS:
        s = formal[k]
        for ablation, c in s["ablations"].items():
            interval = f"[{c['low']:.3f}, {c['high']:.3f}]"
            rows.append(
                [
                    TITLES[k],
                    label(ablation),
                    f"{s['scores'][METHOD]['mean']:.3f}",
                    f"{s['scores'][ablation]['mean']:.3f}",
                    f"{c['difference']:.3f}",
                    interval,
                    f"{c['wins']}/{c['ties']}/{c['losses']}",
                ]
            )
    lines.append(
        table(
            ["指标", "干预", "R2", "干预后", "R2 减干预", "95% 区间", "设计胜/平/负"],
            rows,
        )
    )
    rows = []
    for k in ENDPOINTS:
        c = {r["method"]: r for r in meta if r["endpoint"] == k}
        x = c[METHOD]
        y = c[formal[k]["best"]]
        rows.append(
            [
                TITLES[k],
                label(y["method"]),
                f"{x['fraction_tardy']:.1%}",
                f"{y['fraction_tardy']:.1%}",
                f"{x['ms_per_event']:.2f}",
                f"{y['ms_per_event']:.2f}",
                f"{x['replacements']:.2f}",
            ]
        )
    lines.extend(
        [
            "## 拖期订单与在线开销",
            table(
                [
                    "指标",
                    "最强对照",
                    "R2 拖期率",
                    "对照拖期率",
                    "R2 毫秒/事件",
                    "对照毫秒/事件",
                    "R2 接替/例",
                ],
                rows,
            ),
            "计算时间为共享节点上每个算例的平均决策时间再等权平均。不同作业的节点与并行负载可能不同，时间仅供参考。",
        ]
    )
    return lines


def exceptions(home):
    with (home / "formal-regressions.csv").open(
        encoding="utf-8-sig", newline=""
    ) as src:
        rows = list(csv.DictReader(src))
    lines = ["## 仍落后的算例"]
    lines.append(
        f"[逐例清单](formal-regressions.csv)记录了 {len(rows)} 次落后，涉及 {len({r['instance_id'] for r in rows})} 个不同算例。主集与 D4 的对照不同，同一个算例可能列两次。每项均固定使用该项总体最优对照。"
    )
    table_rows = []
    for key in ENDPOINTS:
        failures = [r for r in rows if r["endpoint"] == key]
        if not failures:
            continue
        worst = max(failures, key=lambda r: float(r["excess_minutes"]))
        table_rows.append(
            [
                TITLES[key],
                len(failures),
                sum(float(r["load"]) == 1.2 for r in failures),
                worst["instance_id"],
                f"{float(worst['excess_minutes']):.3f}",
                f"{float(worst['r2_tardiness']):.3f}",
                f"{float(worst['without_replacement']):.3f}",
            ]
        )
    lines.append(
        table(
            [
                "指标",
                "落后例数",
                "其中高负载",
                "最大差距算例",
                "多拖期",
                "该例 R2",
                "该例关闭接替",
            ],
            table_rows,
        )
    )
    return lines


def report(home):
    verified = read_json(home / "COMPLETE-AUDIT.json")
    require(verified["verified"], "Missing local audit")
    results = {phase: analysis(home, phase)["scores"] for phase in REPS}
    pilot, formal = results["pilot"], results["formal"]
    describe(home, "pilot")
    detail, meta = describe(home, "formal")
    cohorts = breakdown(home)
    costs = [usage(home, phase) for phase in REPS]
    write_csv(home / "model-usage.csv", costs)
    gate = read_json(home / "gate.json")
    lines = summary(pilot, formal, gate, detail) + mechanism(formal, cohorts, meta)
    if (home / "formal-regressions.csv").is_file():
        lines.extend(exceptions(home))
    rows = []
    for key in ("confirmatory", "generalisation", "tiny"):
        item = formal["old-" + key]
        best = item["best"]
        rank = item["ranking"].index(METHOD) + 1
        x, y = item["scores"][METHOD]["mean"], item["scores"][best]["mean"]
        rows.append(
            [
                TITLES[key],
                item["cases"],
                f"{rank}/{len(item['ranking'])}",
                f"{x:.3f}",
                label(best),
                f"{y:.3f}",
                reduction(x, y),
            ]
        )
    lines.extend(
        [
            "## 旧算例补充复测",
            table(["面板", "算例", "名次", "R2", "最佳对照", "对照均值", "降幅"], rows),
            "这里包含原有 17 个自动设计方法、R1 和 R2。此前研究已使用过这些算例。因此此表仅用于与历史数值对齐。",
        ]
    )
    rows = []
    for title, t in zip(("预实验", "正式"), costs, strict=True):
        rows.append(
            [
                title,
                t["designs"],
                t["calls"],
                t["attempts"],
                f"{t['prompt_tokens']:,}",
                f"{t['output_tokens_charged']:,}",
                t["model_candidates"],
                f"{t['simulated_orders']:,}",
                t["unique_solvers"],
            ]
        )
    lines.extend(
        [
            "## 设计来源与验收",
            table(
                [
                    "阶段",
                    "设计",
                    "回执",
                    "物理尝试",
                    "输入 token",
                    "有效输出 token",
                    "候选合计",
                    "计费仿真订单",
                    "不同获胜策略",
                ],
                rows,
            ),
            f"DeepSeek-V4.1-Flash High 两阶段共有 {verified['unique_requests']} 份不同的已核验回执。额外未确认输出的预算估计为 {sum(t['unknown_output_tokens'] for t in costs):,} token。模型只负责离线候选提议。原有 50 个对照程序原样冻结并在新算例上复评。",
            f"学校完成 {verified['replayed']:,} 次评测轨迹重放和 {verified['prefixes']:,} 次未来信息抽查。下载后按订单重新计算了 {verified['unique_assessment_episodes']:,} 份评测与 {verified['unique_design_episodes']:,} 份设计期记录，涉及 {verified['assessment_orders_checked'] + verified['design_orders_checked']:,} 条订单。重复的程序和算例组合按实际文件仅计一次。",
            "## 证据边界",
            "R2 扩展了旧调度程序能表达的动作和决策规则。各方法共用仿真器、可见信息、工位与资源约束，以及平均拖期目标。结果比较完整系统。模型、参数搜索与控制器各自的独立贡献仍需在相同动作空间下另做实验。消融没有重新设计参数。",
            "正式均值包含全部十次设计。部署文件按开发与验证的综合分数选择，未按测试表现挑选。不同子组之间有重叠，不能将子组名次解释为独立显著性检验。",
            "## 复核文件",
            "[方法与复现](../../docs/pce-r2.md) · [登记方案](plan.json) · [预实验放行](gate.json) · [正式验收](COMPLETE-AUDIT.json) · [归档校验](episode-witnesses.json)",
            "[逐次设计](formal-designs.csv) · [各方法排名](formal-ranking.csv) · [全部检验](formal-contrasts.csv) · [逐例数据](formal-cases.csv) · [分组数据](formal-subgroups.csv) · [D4 到达阶段](formal-d4-cohorts.csv) · [运行指标](formal-metrics.csv) · [预算用量](model-usage.csv) · [部署参数](deployment.json)",
        ]
    )
    (home / "RESULTS.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("home", type=Path)
    report(cli.parse_args().home)

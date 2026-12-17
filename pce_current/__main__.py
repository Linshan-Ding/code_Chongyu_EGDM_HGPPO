"""Check, export or replay the published study offline."""

import argparse
import json

from pce2.panels import ENDPOINTS
from pce_current.dataset import PUBLIC, export_csv, load, replay, verified_statistics
from pce_current.policy import METHOD
from pce_current.results import OUTPUT, summarize

LABELS = {
    METHOD: "FARS",
    "random-edits": "随机编辑",
    "pce-revised": "R1",
    "eoh": "EoH",
    "pce-random-cases": "PCE 随机选例",
    "pce-single-agent": "PCE 单智能体",
    "gphh-10x": "GPHH-10×",
    "evodr": "EvoDR",
    "reevo": "ReEvo",
    "gphh": "GPHH",
}
NAMES = {
    "main": "常规主集",
    "generalisation": "泛化集",
    "unseen": "未见场景 D2、D5",
    "tight": "紧交期",
    "old-confirmatory": "原主测试",
    "old-generalisation": "原泛化集",
    "old-tiny": "原微型集",
}


def fmt_method(method):
    return LABELS.get(method, method)


def grid(header, rows):
    def row(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join(
        [row(header), row(["---"] + ["---:"] * (len(header) - 1)), *map(row, rows)]
    )


def overview(scores, keys):
    rows = []
    for key in keys:
        res = scores[key]
        b = res["best"]
        meas = res["scores"]
        rows.append(
            [
                NAMES[key],
                res["cases"],
                f"{res['rank']}/{len(meas)}",
                f"{meas[METHOD]['mean']:.3f}",
                fmt_method(b),
                f"{meas[b]['mean']:.3f}",
                f"{res['reduction']:.2%}" if res["reduction"] is not None else "—",
            ]
        )
    return grid(
        ["指标", "算例", "名次", "主方法", "最佳对照", "对照均值", "降幅"], rows
    )


def render(data):
    scores = data["formal"]
    counts = data["evidence"]["selected_trajectories"]
    pilot = data["pilot"]
    verdict = data["gate"]
    lines = [
        "# FARS 调度实验结果",
        "主表汇总 FARS 的 10 次独立设计和六组对照。平均拖期以分钟计，依次对订单、算例和设计等权平均。",
        "**证据范围**　这是对已选程序在保留算例上的回顾性比较。策略和报告范围均在查看结果后确定，统计检验仅用于探索性分析。",
        "## 主集和泛化集",
        overview(scores, (*ENDPOINTS, "unseen", "tight")),
        "主集包含 96 例，泛化集包含未见场景和紧交期各 48 例。每项降幅以该项均值最低的对照为基准。",
        "### 七组名次",
    ]
    ranks = []
    for m in scores["main"]["ranking"]:
        entries = [scores[e]["scores"][m] for e in ENDPOINTS]
        ranks.append(
            [
                fmt_method(m),
                entries[0]["runs"],
                *[
                    f"{s['mean']:.3f} ± {s['sd']:.3f}（{scores[k]['ranking'].index(m) + 1}）"
                    for k, s in zip(ENDPOINTS, entries, strict=True)
                ],
            ]
        )
    lines.extend(
        [
            grid(["方法", "设计数", "主集", "泛化集"], ranks),
            "按主集均值排序。表中为独立设计均值 ± 设计间标准差，括号内为该指标的排名。",
            "各组的设计次数和仿真轨迹数见[动作核验](formal-actions.csv)。",
            "### 与各项最佳对照的探索性检验",
        ]
    )
    tests = []
    for key in ENDPOINTS:
        b = scores[key]["best"]
        c = next(
            c for c in data["comparisons"] if c["endpoint"] == key and c["control"] == b
        )
        tests.append(
            [
                NAMES[key],
                fmt_method(b),
                f"{c['difference']:.3f}",
                f"[{c['ci95_low']:.3f}, {c['ci95_high']:.3f}]",
                f"{c['holm_p']:.4f}",
                f"{c['cases_better']}/{c['cases_equal']}/{c['cases_worse']}",
            ]
        )
    lines.extend(
        [
            grid(
                [
                    "指标",
                    "最佳对照",
                    "主方法减对照",
                    "逐项 95% 区间",
                    "校正 p",
                    "逐例胜/平/负",
                ],
                tests,
            ),
            "检验单位为独立设计。双侧精确 Mann–Whitney 检验在两项指标与六个对照共 12 项内作 Holm 校正。区间按设计和配对算例两层重采样 20,000 次获得，未作同时区间校正。校正不包含看过结果再选择主方法的过程。",
            "## 预实验在保留算例上的回查",
            overview(pilot, ENDPOINTS),
            "每项都要求组均值低于所有对照、且至少 3/5 次独立设计优于最佳对照均值。"
            + "、".join(f"{NAMES[k]} {pilot[k]['wins']}/5" for k in ENDPOINTS)
            + "。在保留面板上，"
            + (
                "全部通过。"
                if verdict["passed"]
                else "未通过的指标为 "
                + "、".join(NAMES[k] for k, v in verdict["criteria"].items() if not v)
                + "。没有为该版本重新启动正式设计。"
            ),
            "## 轨迹与比较边界",
            "每次设计在不同面板使用同一组参数。预实验使用独立的 5 个程序。",
            grid(
                [
                    "面板",
                    "来源于原批次",
                    "来源于已有补算",
                    "合计",
                    "同事件接替",
                    "主动等待",
                ],
                [
                    [
                        label,
                        row["study"],
                        row["supplement"],
                        row["episodes"],
                        row["worker"] + row["robot"],
                        row["deferred"],
                    ]
                    for name, label in (
                        ("pilot", "预实验"),
                        ("formal", "正式面板"),
                        ("confirmatory", "原主测试"),
                        ("generalisation", "原泛化集"),
                        ("tiny", "原微型集"),
                    )
                    for row in [counts[name]]
                ],
            ),
            "各方法沿用已有设计和评估记录。设计空间与预算的差异限制了因果解释。",
            "## 三套历史面板",
            overview(scores, ("old-confirmatory", "old-generalisation", "old-tiny")),
            "主方法在历史面板上的结果来自既有补算。对照沿用原有 17 个自动设计方法和 R1，固定规则不参与这张表。不同面板使用的对照范围不同。可查阅[历史面板逐例结果](historical-cases.csv)和[主方法分次结果](historical-designs.csv)。",
            "## 复核与部署",
            "默认部署使用开发与验证综合评分选中的第 5 个程序（索引 04）。",
            f"逐条核验了主方法 {sum(c['episodes'] for c in counts.values()):,} 条轨迹和 {sum(c['orders'] for c in counts.values()):,} 条订单。检查内容包括程序指纹、算例、动作、主动等待计数和订单拖期。原始记录单独保存。",
            "[方法说明](../../docs/current-method.md) · [十次设计](formal-designs.csv) · [逐例结果](formal-cases.csv) · [各面板排名](formal-ranking.csv) · [12 项检验](formal-contrasts.csv) · [预实验排名](pilot-ranking.csv) · [默认部署](deployment.json) · [核验记录](evidence.json)",
        ]
    )
    return "\n\n".join(lines) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--replay", nargs=4, metavar=("PANEL", "METHOD", "RUN", "CASE"))
    mode.add_argument("--export", metavar="NEW_CSV")
    mode.add_argument(
        "--publish",
        action="store_true",
        help="Rebuild from the complete private archives",
    )
    if (args := cli.parse_args()).publish:
        from pce_current.publish import publish

        data = summarize(publish=publish)
        report = render(data)
        (OUTPUT / "RESULTS.md").write_text(report, encoding="utf-8")
        for name in (
            "formal-ranking",
            "formal-cases",
            "formal-designs",
            "formal-contrasts",
            "formal-actions",
            "historical-cases",
            "historical-designs",
            "pilot-ranking",
        ):
            source = OUTPUT / (name + ".csv")
            (PUBLIC / source.name).write_bytes(source.read_bytes())
        report = (
            report.replace("../../docs/", "../docs/")
            .replace("](deployment.json)", "](../pce_current/deployment.json)")
            .replace("](evidence.json)", "](manifest.json)")
        )
        (PUBLIC / "RESULTS.md").write_text(report, encoding="utf-8", newline="\n")
    else:
        study = load()
        if args.replay:
            panel, method, index, case = args.replay
            print(json.dumps(replay(study, panel, method, int(index), int(case))))
            return
        data = verified_statistics(study)
        if args.export:
            export_csv(study, args.export)
    print(overview(data["formal"], NAMES))


if __name__ == "__main__":
    main()

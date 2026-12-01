"""Render the preregistered framework, tables and training trajectories."""

import csv
import os
import uuid
from pathlib import Path

from agent.paper.storage import read_json

from .evidence import output
from .protocol import GENERATIVE, LABELS, PRIMARY, RULES


def chinese_fonts():
    from matplotlib import font_manager as fm

    folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for normal, bold in (
        (folder / "Deng.ttf", folder / "Dengb.ttf"),
        (folder / "msyh.ttc", folder / "msyhbd.ttc"),
    ):
        if normal.is_file():
            return fm.FontProperties(fname=str(normal)), fm.FontProperties(
                fname=str(bold if bold.exists() else normal)
            )
    font = fm.findfont(
        fm.FontProperties(
            family=["Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei"]
        ),
        fallback_to_default=False,
    )
    return fm.FontProperties(fname=font), fm.FontProperties(fname=font, weight="bold")


def protocol_pdf(root, reg, summary=None):
    import matplotlib as mpl
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch

    mpl.rcParams["pdf.fonttype"] = 42
    normal, bold = chinese_fonts()
    report_name = (
        "正式实验报告.pdf" if reg["profile"] == "formal" else "工程验收报告.pdf"
    )
    dest = output(root) / (report_name if summary else "框架与伪代码.pdf")
    title = "多规模在线调度的双层算法设计"

    def page(head, sub, n):
        f = Figure(figsize=(11.69, 8.27), facecolor="white")
        a = f.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(0, 100))
        a.axis("off")

        def text(x, y, s, size=12, heavy=False, color="#193441"):
            a.text(
                x,
                y,
                s,
                fontsize=size,
                fontproperties=bold if heavy else normal,
                va="center",
                ha="left",
                color=color,
                linespacing=1.48,
            )

        text(6, 93, head, 24, True)
        text(6, 86.3, sub, 12, color="#405762")
        a.plot([6, 94], [81, 81], color="#1c756c", lw=1.1)
        text(6, 4.5, title, 8, color="#597079")
        text(91, 4.5, str(n), 9, color="#597079")
        return f, a, text

    def box(a, text, x, y, head, body):
        a.add_patch(
            FancyBboxPatch(
                (x, y),
                25.9,
                17,
                boxstyle="round,pad=.18,rounding_size=1",
                fc="#eff7f5",
                ec="#30766e",
                lw=0.9,
            )
        )
        text(x + 1.2, y + 12.6, head, 12, True)
        text(x + 1.2, y + 5.7, body, 9.6)

    with PdfPages(dest) as pdf:
        f, a, t = page(
            title, "离线设计进化流程和完整程序。在线调度每次只执行已冻结的程序。", 1
        )
        for x, y, h, b in [
            (
                6,
                59,
                "本组、本种子的开发记录",
                "同题父子代拖期、行为差异、\\n可行解数与历轮预算。",
            ),
            (
                37,
                59,
                "GPT 改写离线流程",
                "套餐内 Sol Max 选择父代、变异、\\n筛选规则与本轮预算分配。",
            ),
            (
                68,
                59,
                "执行本轮改写",
                "主方法依次应用全部合法改写。\\n消融组按其登记机制执行。",
            ),
            (
                68,
                32,
                "DeepSeek 生成完整程序",
                "诊断亲本，生成可执行规则，\\n必要时使用本轮剩余修复名额。",
            ),
            (
                37,
                32,
                "相同初态下整场复验",
                "发现批、独立 A/B 批与晋升题，\\n比较每单平均拖期的分钟数。",
            ),
            (
                6,
                32,
                "下一代与冻结",
                "可行程序进入种群。完成第 30 轮\\n后，在独立选模集冻结一个程序。",
            ),
        ]:
            box(a, t, x, y, h, b.replace("\\n", "\n"))
        for start, end in [
            ((32, 67.5), (36.8, 67.5)),
            ((63, 67.5), (67.8, 67.5)),
            ((81, 59), (81, 49.3)),
            ((68, 40.5), (63.2, 40.5)),
            ((37, 40.5), (32.2, 40.5)),
            ((19, 49.3), (19, 58.7)),
        ]:
            a.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#516870"},
            )
        t(6, 20, "冻结后的独立检验", 14, True)
        t(
            6,
            13.7,
            "288 道盲测题覆盖 35、80、160 单三个规模。另用 48 道 50、100 单新题检验规模迁移。",
            12,
        )
        pdf.savefig(f)
        f, a, t = page(
            "一次修改怎样进入下一代",
            "外层改写规定本轮如何选择父本和筛选候选。内层为每项修改生成两个完整程序。",
            2,
        )
        for x, title_, body in [
            (
                6,
                "P  本轮在位程序",
                "保留完整调度规则。\n在共同初态运行到订单全部完工。",
            ),
            (
                37,
                "U  始终采用修改",
                "从所选父本构造子代。\n每次决策都启用修改后的规则。",
            ),
            (
                68,
                "H  按条件采用修改",
                "可见状态满足条件时启用修改。\n其他状态执行所选父本的规则。",
            ),
        ]:
            box(a, t, x, 59, title_, body)
        a.plot([19, 81], [54, 54], color="#516870", lw=1.2)
        for x in (19, 50, 81):
            a.plot([x, x], [54, 58.7], color="#516870", lw=1.2)
        a.annotate(
            "",
            xy=(19, 45.4),
            xytext=(19, 54),
            arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#516870"},
        )
        for x, title_, body in [
            (
                6,
                "发现批 · 4 道短题",
                "逐例计算拖期差。按本轮规则\n选出值得独立复验的修改。",
            ),
            (
                37,
                "A、B 复验 · 各 4 道短题",
                "比较各子代与 P。对 H 另与 U\n配对，衡量启用条件的贡献。",
            ),
            (
                68,
                "晋升 · 2 道原规模题",
                "U 须优于 P。H 须同时优于 P\n和 U，才可替换在位程序。",
            ),
        ]:
            box(a, t, x, 28, title_, body)
        for start, end in [((32, 36.5), (36.8, 36.5)), ((63, 36.5), (67.8, 36.5))]:
            a.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#516870"},
            )
        t(6, 19, "每个方法、种子和轮次的预算", 13, True)
        t(
            6,
            13.5,
            "内层最多 3 次逻辑调用，含修复。发现与独立复验合计最多 64 场，晋升最多 6 场。",
            11,
        )
        t(
            6,
            9,
            "每道题用逐单完工时刻计算平均拖期。下一轮可读取本次的配对差值、分歧和动作轨迹摘要。",
            10,
        )
        pdf.savefig(f)
        f, a, t = page(
            "算法伪代码", "主算法与各对照共享在线信息、算例和逐单计分口径。", 3
        )
        a.plot([6, 94], [77, 77], color="#203642", lw=1.7)
        t(7, 73, "步骤", 11, True)
        t(18, 73, "始终启用 GPT 外层改写的完整程序进化", 13, True)
        a.plot([6, 94], [69.3, 69.3], color="#203642", lw=0.8)
        lines = [
            "为三个独立种子初始化同一公开可行程序，登记独立开发、选模与测试算例。",
            "对每个种子循环 30 轮，仅读取本组已完成轮次的开发结果。",
            "调用 GPT 生成父代选择、变异与预算改写，校验并按声明顺序应用。",
            "调用 DeepSeek 诊断，提出修改与可观察的启用条件，编译、核验并限额修复。",
            "在共同算例上完整求解，对候选和父代计算无权平均拖期。",
            "在两批独立开发题上复验，使用预留晋升名额，更新种群及谱系。",
            "在独立选模题上选择平均拖期最低的部署程序，并冻结全部参评方法。",
            "开启盲测和迁移面板，按算例等权汇总，回放排程并重算逐单完工拖期。",
        ]
        for i, line in enumerate(lines):
            t(8, 65 - 6.2 * i, str(i + 1), 11)
            t(18, 65 - 6.2 * i, line, 11)
        a.plot([6, 94], [17.8, 17.8], color="#203642", lw=1.7)
        t(
            7,
            12.5,
            "输入为可见订单和设备信息。输出为一个冻结的在线程序、可复算排程和完整比较表。",
            10,
        )
        pdf.savefig(f)
        if summary:
            f, a, t = page(
                "正式盲测结果" if reg["profile"] == "formal" else "工程验收结果",
                f"共 {summary['case_count']} 道题。平均拖期以分钟计，列出的最优次数含并列。",
                4,
            )
            t(7, 75, "方法", 12, True)
            t(55, 75, "平均拖期", 12, True)
            t(72, 75, "最优题数", 12, True)
            t(84, 75, "P95 / ms", 12, True)
            a.plot([6, 94], [72, 72], color="#203642", lw=0.8)
            for i, r in enumerate(summary["methods"]):
                y = 68 - i * 4.9
                t(
                    7,
                    y,
                    LABELS.get(r["method"], r["method"]),
                    10,
                    r["method"] == PRIMARY,
                )
                t(55, y, f"{r['mean_tardiness']:.4f}", 10)
                t(73, y, str(r["case_best"]), 10)
                t(84, y, f"{r['mean_case_p95_ms']:.2f}", 10)
            a.plot([6, 94], [15.4, 15.4], color="#203642", lw=1.4)
            t(7, 11, "P95 为各例在线决策耗时的第 95 百分位数，再对算例平均。", 10)
            pdf.savefig(f)
            transfer = read_json(root / "results" / "transfer" / "summary.json")

            def table_page(
                number, heading, subtitle, positions, headings, entries, foot, note=None
            ):
                figure, axes, draw = page(heading, subtitle, number)
                for x, label in zip(positions, headings, strict=True):
                    draw(x, 75, label, 11, True)
                axes.plot([6, 94], [72, 72], color="#203642", lw=0.8)
                for idx, (method, *fields) in enumerate(entries):
                    for x, field in zip(
                        positions, [LABELS.get(method, method), *fields], strict=True
                    ):
                        draw(x, 68 - idx * 4.9, field, 10, method == PRIMARY)
                axes.plot([6, 94], [15.4, 15.4], color="#203642", lw=1.4)
                draw(7, 11, foot, 10)
                if note:
                    draw(7, 7.6, note, 9)
                pdf.savefig(figure)

            for number, split, title_, data in (
                (5, "blind", "三种设备规模的盲测成绩", summary),
                (6, "transfer", "冻结程序的规模迁移成绩", transfer),
            ):
                groups = [size for size in ("S", "M", "L") if size in data["by_size"]]
                means = {
                    size: {r["method"]: r for r in data["by_size"][size]}
                    for size in groups
                }
                columns = ["方法", "全表均值"]
                for size in groups:
                    count = {
                        c["parameters"]["instance_parameters"]["J"]
                        for c in reg["panels"][split]
                        if c["size"] == size
                    }
                    columns.append(f"{size} · {'、'.join(map(str, sorted(count)))} 单")
                rows = []
                for r in data["methods"]:
                    method = r["method"]
                    rows.append(
                        [method, f"{r['mean_tardiness']:.4f}"]
                        + [
                            f"{means[s][method]['mean_tardiness']:.4f}（{means[s][method]['case_best']}）"
                            for s in groups
                        ]
                    )
                case_counts = "，".join(
                    f"{s} 拓扑 {data['by_size'][s][0]['cases']} 道" for s in groups
                )
                table_page(
                    number,
                    title_,
                    f"{case_counts}。各列单位为分钟，括号内为该规模逐例最优数。",
                    [7, 39, 52, 67, 82][: len(columns)],
                    columns,
                    rows,
                    "每种方法使用同一份冻结程序或配置。表中按本面板的全表均值排序。",
                )
            others = [r for r in summary["methods"] if r["method"] != PRIMARY]
            switches = read_json(root / "outer-activation-audit.json")[
                "methods"
            ].values()
            changed = sum(s["same_plan_switch_changes_workflow"] for s in switches)
            total = sum(s["rounds"] for s in switches)
            note = f"在 {total} 份 GPT 方案上固定方案与开发记录，仅切换启用方式，有 {changed} 份改变了当轮流程。"
            if changed == 0:
                note += " 两组成绩还涉及各自生成的方案。"
            table_page(
                7,
                "主方法相对十个对照的配对比较",
                "差值为主方法减去对照的平均拖期，负值表示主方法平均每单的拖期较短。",
                [7, 36, 49, 72, 84],
                ["对照方法", "差值 / 分钟", "配对 95% 区间", "Holm p", "胜 / 平 / 负"],
                [
                    [
                        r["method"],
                        f"{r['primary_minus_method']:+.4f}",
                        f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]",
                        f"{r['holm_p']:.4g}",
                        f"{r['wins']} / {r['ties']} / {r['losses']}",
                    ]
                    for r in others
                ],
                "区间按规模分层，并对物理配置与配置内算例作两级自助重采样。p 值按十项配置级配对检验校正。",
                note,
            )
    return dest


def diagnostic_figure(root, reg):
    from matplotlib.figure import Figure

    with (root / "results" / "search-curves.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))
    fig = Figure(figsize=(11, 7.5), layout="constrained")
    for ax, method in zip(fig.subplots(2, 3).flat, GENERATIVE, strict=True):
        for seed in reg["seeds"]:
            rs = [r for r in rows if r["method"] == method and int(r["seed"]) == seed]
            ax.plot(
                [int(r["generation"]) for r in rs],
                [float(r["diagnostic_tardiness"]) for r in rs],
                marker=".",
                label=f"seed {seed}",
            )
        ax.set(
            title=method,
            xlabel="Design generation",
            ylabel="Fixed diagnostic mean tardiness (min)",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    return fig


def figures(root, reg, dest, *, include_selection=True):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    tmp = dest / (uuid.uuid4().hex + ".tmp")
    with PdfPages(tmp) as pdf:
        if include_selection:
            pdf.savefig(diagnostic_figure(root, reg))
        with (dest / "incumbent-trajectories.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            changes = list(csv.DictReader(stream))
        fig = Figure(figsize=(11, 7.5), layout="constrained")
        for ax, method in zip(fig.subplots(2, 3).flat, GENERATIVE, strict=True):
            for seed in reg["seeds"]:
                series = [
                    v
                    for v in changes
                    if v["method"] == method and int(v["design_seed"]) == seed
                ]
                ax.plot(
                    [int(v["generation"]) for v in series],
                    [float(v["paired_promotion_delta_minutes"]) for v in series],
                    marker=".",
                    label=str(seed),
                )
            ax.axhline(0, color="#808080", lw=0.75)
            ax.set(
                title=method,
                xlabel="Design generation",
                ylabel="Paired incumbent change (min)",
            )
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
        pdf.savefig(fig)
        fig = Figure(figsize=(10, 5), layout="constrained")
        left, right = fig.subplots(1, 2)
        for seed in reg["seeds"]:
            g = read_json(root / "graph" / str(seed) / "selected.json")
            left.plot(
                [v["epoch"] for v in g["history"]],
                [v["training_loss"] for v in g["history"]],
                label=str(seed),
            )
            right.plot(
                [v["epoch"] for v in g["validation"]],
                [v["z"] for v in g["validation"]],
                marker="o",
                label=str(seed),
            )
        left.set(xlabel="Epoch", ylabel="Huber loss", title="Graph-Residual training")
        right.set(
            xlabel="Epoch",
            ylabel="Mean tardiness (min)",
            title="Full-episode validation",
        )
        for ax in (left, right):
            ax.legend()
            ax.grid(alpha=0.25)
        pdf.savefig(fig)
        fig = Figure(figsize=(11.5, 7.7), layout="constrained")
        selected = read_json(root / "tuning" / "selected.json")
        frozen = read_json(root / "freeze.json") if include_selection else None
        for ax, method in zip(fig.subplots(2, 2).flat, RULES, strict=True):
            grid = selected[method]
            keys = list(grid["grid"])
            ax.scatter(
                range(1, len(keys) + 1),
                [grid["scores"][k] for k in keys],
                label="Development grid",
            )
            if frozen is not None:
                chosen = frozen["methods"][method]
                ax.scatter(
                    keys.index(chosen) + 1,
                    grid["scores"][chosen],
                    s=82,
                    marker="*",
                    color="#ba5117",
                    label="Frozen configuration",
                )
                ax.axhline(
                    frozen["scores"][chosen],
                    color="#477969",
                    ls="--",
                    label="Selection panel, frozen policy",
                )
            ax.set(
                xticks=range(1, len(keys) + 1),
                xlabel="Registered parameter configuration",
                ylabel="Mean tardiness (min)",
                title=method,
            )
            ax.legend(fontsize=8)
        pdf.savefig(fig)
    os.replace(tmp, dest / "training-curves.pdf")

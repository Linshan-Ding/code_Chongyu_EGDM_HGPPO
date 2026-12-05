"""Paper tables for the predeclared supplemental contrasts and archived deployments."""

import math
import shutil
from collections import defaultdict
from statistics import mean, stdev

from agent.paper.storage import json_digest, read_json, write_json
from reproducibility.pce_inputs import SPLITS, historical_scores

from .audit import verify_design_records
from .figures import chinese_fonts
from .pce_assessment import check_freeze, read_csv
from .protocol import EPS, LIMIT, PCE_ARMS, PCE_CONTRASTS, PCE_HISTORICAL, PCE_STUDY
from .simulation import file_hash
from .statistics import paired_seed_contrasts
from .tables import csv_file


def deployment_ranking(rows, cases):
    methods = (*PCE_ARMS, *PCE_HISTORICAL)
    pairs = {(r["method"], r["case"]): r for r in rows}
    ids = [c["instance_id"] for c in cases]
    if len(pairs) != len(rows) or set(pairs) != {(m, c) for m in methods for c in ids}:
        raise ValueError("Incomplete or duplicated 11-method deployment panel")
    minima = {
        c: min(float(pairs[m, c]["mean_tardiness"]) for m in methods) for c in ids
    }
    result = []
    for m in methods:
        subset = [pairs[m, c] for c in ids]
        values = [float(r["mean_tardiness"]) for r in subset]
        result.append(
            dict(
                method=m,
                source=PCE_STUDY if m in PCE_ARMS else "formal-v4",
                mean_tardiness=mean(values),
                cases=len(ids),
                case_best=sum(
                    v <= minima[c] + EPS for c, v in zip(ids, values, strict=True)
                ),
                mean_case_p95_ms=mean(float(r["p95_ms"]) for r in subset),
                mean_decision_ms_per_case=mean(float(r["decision_ms"]) for r in subset),
            )
        )
    result.sort(key=lambda r: (r["mean_tardiness"], r["method"]))
    for row in result:
        row["rank"] = 1 + sum(
            r["mean_tardiness"] < row["mean_tardiness"] for r in result
        )
    return result


def seed_tables(rows, reg, split):
    seeds = reg["seeds"]
    cases = {c["instance_id"]: c for c in reg["panels"][split]}
    by_seed, within_case = defaultdict(list), defaultdict(list)
    seen = set()
    for row in rows:
        m, s, c = row["method"], int(row["design_seed"]), row["case"]
        spec = cases[c]
        value = float(row["mean_tardiness"])
        if (
            (m, s, c) in seen
            or m not in PCE_ARMS
            or s not in seeds
            or row["size"] != spec["size"]
            or row["cell"] != spec["cell"]
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("Invalid paired seed score")
        seen.add((m, s, c))
        by_seed[m, s].append(value)
        within_case[m, c].append(value)
    if len(seen) != len(PCE_ARMS) * len(seeds) * len(cases):
        raise ValueError("Missing paired seed score")
    per_seed, primary, case_means = [], [], []
    for m in PCE_ARMS:
        values = [mean(by_seed[m, s]) for s in seeds]
        per_seed.extend(
            dict(method=m, design_seed=s, cases=len(cases), mean_tardiness=v)
            for s, v in zip(seeds, values, strict=True)
        )
        primary.append(
            dict(
                method=m,
                seeds=len(seeds),
                cases=len(cases),
                mean_tardiness=mean(values),
                seed_sample_sd=stdev(values),
            )
        )
        case_means.extend(
            dict(
                method=m,
                case=c,
                size=spec["size"],
                cell=spec["cell"],
                mean_tardiness=mean(within_case[m, c]),
            )
            for c, spec in cases.items()
        )
    primary.sort(key=lambda r: (r["mean_tardiness"], r["method"]))
    return primary, per_seed, case_means


def design_costs(root, reg):
    records = []
    for m in PCE_ARMS:
        for s in reg["seeds"]:
            for n in range(1, reg["rounds"] + 1):
                path = root / "variants" / m / f"seed-{s}" / f"r{n:02}"
                record = read_json(path / "round.json")
                budget = record["budget"]
                timing = [
                    read_json(p)
                    for p in sorted((path / "timing").glob("attempt-*.json"))
                ]
                usage = [a["receipt"]["usage"] for a in record["inner"]]
                physical = [
                    read_json(p)["status"]
                    for p in (path / "physical-simulations").glob("*/*.json")
                ]
                records.append(
                    dict(
                        method=m,
                        design_seed=s,
                        generation=n,
                        design_slots=len(record["slots"]),
                        **{k: budget[k] for k in LIMIT},
                        known_input_tokens=sum(
                            x.get("prompt_tokens", 0) for x in usage
                        ),
                        receipts_missing_input_tokens=sum(
                            "prompt_tokens" not in x for x in usage
                        ),
                        **budget["transport"],
                        physical_simulations_started=len(physical),
                        physical_simulations_complete=physical.count("complete"),
                        physical_simulations_invalid=physical.count("invalid"),
                        physical_simulations_unfinished=physical.count("started"),
                        wall_seconds_recorded=sum(
                            t.get("elapsed_seconds", 0) for t in timing
                        ),
                        attempts_missing_duration=sum(
                            "elapsed_seconds" not in t for t in timing
                        ),
                    )
                )
    return records


def plot_curves(rows, dest, reg):
    from matplotlib.figure import Figure

    lookup = {
        (r["method"], int(r["seed"]), int(r["generation"])): float(
            r["diagnostic_tardiness"]
        )
        for r in rows
    }
    rounds = range(reg["rounds"] + 1)
    keys = {(m, s, n) for m in PCE_ARMS for s in reg["seeds"] for n in rounds}
    if (
        set(lookup) != keys
        or len(rows) != len(keys)
        or not all(map(math.isfinite, lookup.values()))
    ):
        raise ValueError("Missing, duplicate or invalid diagnostic trajectory")
    font, _ = chinese_fonts()
    fig = Figure(figsize=(10.8, 4.1), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    for ax, method in zip(axes, PCE_ARMS, strict=True):
        lines = [[lookup[method, s, n] for n in rounds] for s in reg["seeds"]]
        for s, line in zip(reg["seeds"], lines, strict=True):
            ax.plot(rounds, line, linewidth=1, alpha=0.75, label=str(s))
        ax.plot(
            rounds,
            [mean(col) for col in zip(*lines, strict=True)],
            color="black",
            linewidth=2,
            label="三种子均值",
        )
        ax.set_title(method)
        ax.set_xlabel("完成的设计轮次", fontproperties=font)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("固定诊断集无权平均拖期（分钟）", fontproperties=font)
    axes[-1].legend(prop=font, fontsize=8)
    fig.savefig(
        dest / "search-curves.pdf", metadata={"CreationDate": None, "ModDate": None}
    )


def publish(root, reg, dest):
    frozen = check_freeze(root, reg)
    audit = verify_design_records(root, reg)
    design_replay = read_json(root / "design-replay.json")
    if (
        design_replay["registry"] != frozen["registry"]
        or design_replay["replayed_rounds"] != audit["completed_rounds"]
    ):
        raise ValueError("Supplemental design replay is incomplete")
    dest.mkdir(parents=True, exist_ok=True)
    summary = dict(
        study=reg["study"],
        analysis=reg["analysis"],
        freeze=json_digest(frozen),
        source_registry=reg["source_registry"],
        historical_inputs=reg["release_inputs"],
        design=audit,
        design_replay=design_replay,
        panels={},
    )
    for split in SPLITS:
        folder, output = root / "results" / split, dest / split
        receipt = read_json(folder / "verified.json")
        if (
            receipt != read_json(folder / "summary.json")
            or receipt["freeze"] != summary["freeze"]
        ):
            raise ValueError(
                "Run independent verification for this freeze before reporting"
            )
        for name in ("seed-cases.csv", "deployment-cases.csv"):
            if file_hash(folder / name) != receipt["files"][name]:
                raise ValueError(f"Verified table changed: {split}/{name}")
        rows = read_csv(folder / "seed-cases.csv")
        primary, per_seed, case_means = seed_tables(rows, reg, split)
        deployments = read_csv(folder / "deployment-cases.csv") + historical_scores(
            reg, split
        )
        ranking = deployment_ranking(deployments, reg["panels"][split])
        for name, data in (
            ("seed-cases", rows),
            ("by-seed", per_seed),
            ("seed-means", primary),
            ("three-seed-case-means", case_means),
            ("deployment-cases", deployments),
            ("deployment-ranking", ranking),
        ):
            csv_file(output / f"{name}.csv", data)
        summary["panels"][split] = dict(
            seed_rows=len(rows),
            deployment_rows=len(deployments),
            verified_new_schedules=receipt["witnesses"],
            seed_means=primary,
            deployment_ranking=ranking,
        )
        if split == "blind":
            contrasts, by_seed = paired_seed_contrasts(
                rows, PCE_ARMS, reg["seeds"], PCE_CONTRASTS
            )
            csv_file(output / "paired-contrasts.csv", contrasts)
            csv_file(output / "paired-contrasts-by-seed.csv", by_seed)
            summary["contrasts"] = contrasts
    curves = read_csv(root / "results/search-curves.csv")
    plot_curves(curves, dest, reg)
    csv_file(dest / "search-curves.csv", curves)
    costs = design_costs(root, reg)
    csv_file(dest / "round-costs.csv", costs)
    summary["logical_calls"] = sum(r["calls"] for r in costs)
    shutil.copyfile(root / "freeze.json", dest / "freeze.json")
    lines = [
        "# PCE 补充消融分析",
        "",
        "三组同期从冷起点设计。盲测与迁移沿用此前已揭盲的固定题。"
        "主指标先在每个设计种子内对算例等权平均，再对三个种子等权平均。单位为分钟，越小越好。",
        "",
        "| 实验组 | 原盲测题三种子均值 | 迁移题三种子均值 |",
        "|---|---:|---:|",
    ]
    values = {
        s: {
            r["method"]: r["mean_tardiness"] for r in summary["panels"][s]["seed_means"]
        }
        for s in SPLITS
    }
    lines += [
        f"| {m} | {values['blind'][m]:.4f} | {values['transfer'][m]:.4f} |"
        for m in PCE_ARMS
    ]
    lines += [
        "",
        "差值为左列方法减右列方法，负值有利于左列。区间以这三个设计种子为条件，"
        "在各规模内重采样物理配置及配置内算例。置换以物理配置为单位交换符号。"
        "Holm 校正的检验族只含下表两项原盲测题比较。",
        "",
        "| 左列方法 | 右列方法 | 差值（分钟） | 95% 配对区间 | Holm p |",
        "|---|---|---:|---:|---:|",
    ]
    lines += [
        f"| {r['method_a']} | {r['method_b']} | {r['a_minus_b_minutes']:.4f} | "
        f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] | {r['holm_p']:.5f} |"
        for r in summary["contrasts"]
    ]
    lines += [
        "",
        "两套部署排名分别列于 blind/deployment-ranking.csv 和 transfer/deployment-ranking.csv。"
        "三组采用本次冻结的单个部署程序，八个历史对照复用同题既有成绩。"
        "耗时沿用各行的运行机器，逐例最优数含绝对差不超过 1e-8 分钟的并列。",
    ]
    (dest / "报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(dest / "summary.json", summary)
    return summary

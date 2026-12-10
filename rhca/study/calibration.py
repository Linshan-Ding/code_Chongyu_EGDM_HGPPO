"""Calibration of the benchmark with rule baselines only.

The calibration chooses, from the candidates in configs/benchmark.yaml,

  1. two load levels and a due-date factor range such that, under the best
     rule baseline (the reference rule), the share of tardy orders is inside
     the target band at each level and in every configuration;
  2. after a check that steady cases with several times the orders show no
     growing waiting times (no persistent overload);
  3. the length of the short development cases, as the smallest share of the
     orders whose state distribution stays close to that of full cases.

No scheduling program and no language model takes part. The result is
configs/calibration.json and the report docs/calibration.md.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from rhca.config import CONFIGS, ROOT
from rhca.dsl.features import DYNAMIC, first_observation, observation
from rhca.dsl.shop import ShopModel
from rhca.episode import OBJECTIVE, instance, simulate
from rhca.study.benchmark import case_spec, design, structures
from rhca.util import file_hash, json_digest, read_json, write_json


def _stats(job):
    """Statistics of one rule episode, cached under ``root``."""
    root, spec, desc, with_features = job
    path = Path(root) / "stats" / (json_digest([spec, desc, OBJECTIVE, with_features])[:32] + ".json")
    if path.exists():
        return read_json(path)
    case, _ = instance(spec)
    box = {}

    def observer(env, policy, action):
        if "shop" not in box:
            box["env"] = env
            box["shop"] = ShopModel(env.sim.instance)
            box["first"] = first_observation(env._last_state, env.sim.instance, box["shop"])
            box["features"] = []
        if with_features:
            values = observation(box["first"], env._last_state, box["shop"].horizon)
            box["features"].append([round(v, 4) for v in values[-len(DYNAMIC):]])

    start = perf_counter()
    row, orders, _, _ = simulate(spec, desc, observer=observer)
    seconds = perf_counter() - start
    sim = box["env"].sim
    minimum = [
        sum(case.minimum_processing_time(p, s) for s in route)
        for p, route in enumerate(case.product_routes)
    ]
    ratios = [
        (done - case.orders[oid].release_time) / minimum[case.orders[oid].product_type]
        for oid, _, done, _ in orders
    ]
    horizon = case.orders[-1].release_time
    cells = np.bincount(case.cell_stage, minlength=case.num_stages)
    busy = np.zeros(case.num_stages)
    for op in sim.operations:
        busy[op.stage] += max(0.0, min(op.completion_time, horizon) - min(op.start_time, horizon))
    utilisation = busy / (cells * horizon)
    stats = dict(
        case=spec["instance_id"],
        z=row["z"],
        tardy=row["tardy"],
        events=row["events"],
        seconds=seconds,
        busiest_stage_utilisation=float(utilisation.max()),
        mean_stage_utilisation=float(utilisation.mean()),
        flow_quarters=[float(np.mean(part)) for part in np.array_split(ratios, 4)],
        flow_median=float(np.median(ratios)),
        moves=int(sim.reconfiguration_count),
        features=box["features"] if with_features else None,
    )
    write_json(path, stats)
    return stats


def run(root, jobs, workers):
    """Statistics of many (spec, descriptor, with_features) jobs, in order."""
    jobs = [(str(root), spec, desc, bool(flag)) for spec, desc, flag in jobs]
    if workers <= 1:
        return [_stats(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_stats, jobs, chunksize=1))


def descriptor(rule):
    return {"rule": rule["rule"], "parameters": dict(rule["parameters"]), "seed": 0}


def rule_name(rule):
    parameters = ", ".join(f"{k}={v:g}" for k, v in sorted(rule["parameters"].items()))
    return f"{rule['rule']} ({parameters})"


def tag(due):
    return f"-due{round(100 * due[0]):03d}{round(100 * due[1]):03d}"


def grid(root, workers, *, loads=None, dues=None, cases=None):
    """Run every rule on the calibration cases of every (load, due factor) cell."""
    c = design()["calibration"]
    loads = loads or c["loads"]
    dues = dues or c["due_factors"]
    cases = cases or c["cases_per_cell"]
    keys, jobs = [], []
    for load, due, (size, scenario, relocation), index, rule in product(
        loads, dues, structures(), range(cases), range(len(c["rules"]))
    ):
        spec = case_spec("calibration", size, scenario, load, relocation, index,
                         due_factor=due, tag=tag(due))
        keys.append((load, tuple(due), size, scenario, relocation, index, rule))
        jobs.append((spec, descriptor(c["rules"][rule]), False))
    return dict(zip(keys, run(root, jobs, workers), strict=True))


def designs(results):
    """Assess every pair of load levels and due-date factor against the targets."""
    c = design()["calibration"]
    targets = c["targets"]
    loads = sorted({k[0] for k in results})
    dues = sorted({k[1] for k in results})
    rules = range(len(c["rules"]))
    out = []
    for due in dues:
        for low, high in product(loads, loads):
            if high - low < c["minimum_load_gap"] - 1e-9:
                continue
            cell = {k: v for k, v in results.items() if k[1] == due and k[0] in (low, high)}
            mean_z = {
                r: float(np.mean([v["z"] for k, v in cell.items() if k[6] == r])) for r in rules
            }
            reference = min(rules, key=lambda r: (mean_z[r], r))
            chosen = {k: v for k, v in cell.items() if k[6] == reference}
            level = {
                load: float(np.mean([v["tardy"] for k, v in chosen.items() if k[0] == load]))
                for load in (low, high)
            }
            configuration = {}
            for k, v in chosen.items():
                configuration.setdefault((k[2], k[3], k[0], k[4]), []).append(v["tardy"])
            shares = {key: float(np.mean(values)) for key, values in configuration.items()}
            lo, hi = targets["level_tardy_share"]
            c_lo, c_hi = targets["configuration_tardy_share"]
            violations = [f"level {load:g}: {share:.2f}" for load, share in level.items()
                          if not lo <= share <= hi]
            violations += [
                f"{'-'.join(map(str, key))}: {share:.2f}" for key, share in sorted(shares.items())
                if not c_lo <= share <= c_hi
            ]
            preferred = targets["preferred_tardy_share"]
            out.append(dict(
                loads=[low, high],
                due_factor=list(due),
                reference_rule=c["rules"][reference],
                rule_mean_tardiness={rule_name(c["rules"][r]): mean_z[r] for r in rules},
                level_tardy_share={f"{k:g}": v for k, v in level.items()},
                configuration_tardy_share_range=[min(shares.values()), max(shares.values())],
                busiest_stage_utilisation={
                    f"{load:g}": float(np.mean([v["busiest_stage_utilisation"]
                                                for k, v in chosen.items() if k[0] == load]))
                    for load in (low, high)
                },
                mean_tardiness={
                    f"{load:g}": float(np.mean([v["z"] for k, v in chosen.items() if k[0] == load]))
                    for load in (low, high)
                },
                violations=violations,
                distance=abs(level[low] - preferred[0]) + abs(level[high] - preferred[1]),
            ))
    out.sort(key=lambda d: (bool(d["violations"]), d["distance"], d["loads"], d["due_factor"]))
    return out


def stability(root, workers, candidate):
    """Waiting-time growth on long steady cases at the high load level."""
    d = design()
    s = d["calibration"]["stability"]
    keys, jobs = [], []
    for size, relocation, index in product(d["sizes"], d["relocation"], range(s["cases"])):
        orders = s["order_multiplier"] * d["sizes"][size]["orders"]
        spec = case_spec("stability", size, s["scenario"], candidate["loads"][1], relocation, index,
                         due_factor=candidate["due_factor"], orders=orders)
        keys.append((size, relocation, index))
        jobs.append((spec, descriptor(candidate["reference_rule"]), False))
    rows = dict(zip(keys, run(root, jobs, workers), strict=True))
    growth = {}
    for size in d["sizes"]:
        quarters = np.mean([v["flow_quarters"] for k, v in rows.items() if k[0] == size], axis=0)
        growth[size] = dict(
            flow_quarters=[float(q) for q in quarters],
            growth=float(quarters[3] / quarters[1]),
            busiest_stage_utilisation=float(np.mean(
                [v["busiest_stage_utilisation"] for k, v in rows.items() if k[0] == size])),
        )
    return dict(
        by_size=growth,
        maximum_growth=s["maximum_growth"],
        stable=all(v["growth"] <= s["maximum_growth"] for v in growth.values()),
    )


def weighted_distance(a, b):
    """Kolmogorov-Smirnov distance of two samples of (value, weight) pairs."""
    points = sorted({v for v, _ in a} | {v for v, _ in b})

    def cdf(sample):
        values = np.array([v for v, _ in sample])
        weights = np.array([w for _, w in sample])
        order = np.argsort(values)
        cumulative = np.cumsum(weights[order]) / weights.sum()
        index = np.searchsorted(values[order], points, side="right")
        return np.concatenate([[0.0], cumulative])[index]

    return float(np.max(np.abs(cdf(a) - cdf(b))))


def short_cases(root, workers, candidate):
    """Distance of the state distribution of shortened cases from that of full cases."""
    d = design()
    s = d["calibration"]["short_cases"]
    shares = [*s["order_shares"], 1.0]
    keys, jobs = [], []
    for (size, scenario, relocation), load, index, share in product(
        structures(), candidate["loads"], range(s["cases"]), shares
    ):
        orders = max(4, round(share * d["sizes"][size]["orders"]))
        spec = case_spec("length", size, scenario, load, relocation, index,
                         due_factor=candidate["due_factor"], orders=orders,
                         tag=f"-n{orders}")
        keys.append((size, share, orders))
        jobs.append((spec, descriptor(candidate["reference_rule"]), True))
    rows = run(root, jobs, workers)
    pooled, seconds = {}, {}
    for (size, share, orders), stats in zip(keys, rows, strict=True):
        weight = 1.0 / len(stats["features"])  # every case counts once
        for column in range(len(DYNAMIC)):
            pooled.setdefault((size, share, column), []).extend(
                (event[column], weight) for event in stats["features"])
        seconds.setdefault((size, share, orders), []).append(stats["seconds"])
    table, chosen = [], {}
    for size in d["sizes"]:
        for (s_size, share, orders), times in sorted(seconds.items()):
            if s_size != size or share == 1.0:
                continue
            distances = {
                name: weighted_distance(pooled[size, share, column], pooled[size, 1.0, column])
                for column, name in enumerate(DYNAMIC)
            }
            table.append(dict(size=size, share=share, orders=orders, distances=distances,
                              largest=max(distances.values()), seconds=float(np.mean(times))))
        accepted = [r for r in table if r["size"] == size and r["largest"] <= s["maximum_distance"]]
        best = min(accepted or [r for r in table if r["size"] == size],
                   key=lambda r: (r["orders"] if accepted else -r["orders"]))
        chosen[size] = dict(orders=best["orders"], share=best["share"], largest=best["largest"],
                            within_threshold=bool(accepted))
    return dict(table=table, chosen=chosen, maximum_distance=s["maximum_distance"])


def calibrate(root, workers=1):
    """Run the whole calibration and return the record written to configs/calibration.json."""
    results = grid(root, workers)
    ranked = designs(results)
    # Stability is required: the first design in rank order without growing
    # waiting times is chosen, whether or not it meets every tardiness target.
    tested = []
    chosen = None
    for candidate in ranked:
        check = stability(root, workers, candidate)
        tested.append(dict(loads=candidate["loads"], due_factor=candidate["due_factor"], **check))
        if check["stable"]:
            chosen = candidate
            break
    stable = chosen is not None
    if chosen is None:
        chosen = ranked[0]
    meets_targets = stable and not chosen["violations"]
    lengths = short_cases(root, workers, chosen)
    record = dict(
        benchmark_sha256=file_hash(CONFIGS / "benchmark.yaml"),
        objective=OBJECTIVE,
        meets_targets=meets_targets,
        stable=stable,
        chosen=dict(
            loads=chosen["loads"],
            due_factor=chosen["due_factor"],
            reference_rule=chosen["reference_rule"],
            short_orders={size: v["orders"] for size, v in lengths["chosen"].items()},
        ),
        chosen_design=chosen,
        designs=ranked,
        stability=tested,
        short_cases=lengths,
        grid=_grid_table(results),
        seconds=_seconds_table(results, chosen),
    )
    return record


def _grid_table(results):
    c = design()["calibration"]
    table = []
    for load in sorted({k[0] for k in results}):
        for due in sorted({k[1] for k in results}):
            for r, rule in enumerate(c["rules"]):
                rows = [v for k, v in results.items() if k[0] == load and k[1] == due and k[6] == r]
                by_size = {}
                for k, v in results.items():
                    if k[0] == load and k[1] == due and k[6] == r:
                        by_size.setdefault(k[2], []).append(v["tardy"])
                table.append(dict(
                    load=load, due_factor=list(due), rule=rule_name(rule),
                    mean_tardiness=float(np.mean([v["z"] for v in rows])),
                    tardy_share=float(np.mean([v["tardy"] for v in rows])),
                    tardy_share_by_size={s: float(np.mean(v)) for s, v in by_size.items()},
                    busiest_stage_utilisation=float(np.mean([v["busiest_stage_utilisation"] for v in rows])),
                    mean_stage_utilisation=float(np.mean([v["mean_stage_utilisation"] for v in rows])),
                    flow_median=float(np.mean([v["flow_median"] for v in rows])),
                ))
    return table


def _seconds_table(results, chosen):
    """Mean simulation time of one episode per size and rule at the chosen design."""
    c = design()["calibration"]
    due = tuple(chosen["due_factor"])
    out = {}
    for k, v in results.items():
        if k[1] == due and k[0] in chosen["loads"]:
            out.setdefault((k[2], rule_name(c["rules"][k[6]])), []).append(v["seconds"])
    return [dict(size=size, rule=rule, seconds=float(np.mean(values)), episodes=len(values))
            for (size, rule), values in sorted(out.items())]


def save(record):
    write_json(CONFIGS / "calibration.json", record)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "calibration.md").write_text(report(record), encoding="utf8")


def report(record):
    """The calibration report (Markdown, Chinese)."""
    d = design()
    c = d["calibration"]
    chosen = record["chosen"]
    best = record["chosen_design"]
    low, high = chosen["loads"]
    lines = [
        "# 算例校准报告",
        "",
        "本报告由 `python -m rhca.cli calibrate` 生成，请勿手工修改。校准只运行规则基线，"
        "不运行调度程序，也不调用大模型。候选值、目标和判据写在 `configs/benchmark.yaml`，"
        "选定值写在 `configs/calibration.json`。",
        "",
        "## 1. 结论",
        "",
        f"- 两档负载（瓶颈工段的名义利用率）：{low:g} 和 {high:g}。",
        f"- 交期系数：在 [{chosen['due_factor'][0]:g}, {chosen['due_factor'][1]:g}] 上均匀抽取，"
        "乘以订单工艺路线的最短加工时间之和。",
        f"- 参照规则：{rule_name(chosen['reference_rule'])}。",
        "- 短算例订单数：" + "，".join(f"{s} 为 {n}" for s, n in chosen["short_orders"].items()) + "。",
        "- 稳定性检查（无持续过载）：" + ("通过。" if record["stable"] else "未通过，见第 3 节。"),
        "- 是否满足全部预设目标：" + ("是。" if record["meets_targets"] else "否，见第 3 节。"),
        "",
        "选定设计在参照规则下的表现：",
        "",
        "| 负载 | 延期订单占比 | 平均延期（分钟） | 最忙工段的实测利用率 |",
        "|---|---|---|---|",
    ]
    for load in (low, high):
        key = f"{load:g}"
        lines.append(
            f"| {key} | {best['level_tardy_share'][key]:.1%} | {best['mean_tardiness'][key]:.2f} "
            f"| {best['busiest_stage_utilisation'][key]:.2f} |"
        )
    lo, hi = best["configuration_tardy_share_range"]
    lines += [
        "",
        f"36 个配置中，延期订单占比最低 {lo:.1%}，最高 {hi:.1%}。",
        "",
        "名义利用率按“每个单元配一个效率为 1 的资源”计算。实际加工更快（资源效率可高于 1，"
        "人机协作进一步缩短工时），所以实测利用率低于名义值，名义值高于 1 并不意味着过载。",
        "",
        "## 2. 方法",
        "",
        "1. 候选：负载 " + "、".join(f"{x:g}" for x in c["loads"]) + "；交期系数区间 "
        + "、".join(f"[{a:g}, {b:g}]" for a, b in c["due_factors"]) + "。"
        f"两档负载至少相差 {c['minimum_load_gap']:g}。",
        f"2. 校准算例：规模、场景、搬迁倍率共 18 种组合，每种组合在每个候选格点上生成 "
        f"{c['cases_per_cell']} 个算例。同一负载下不同交期系数使用同一批到达序列。",
        f"3. 规则：{len(c['rules'])} 个规则设定（见第 4 节）。一个设计的参照规则是在该设计的"
        "两档负载上平均延期最小的设定。",
        f"4. 目标：每档负载的延期订单占比在 {c['targets']['level_tardy_share'][0]:.0%} 到 "
        f"{c['targets']['level_tardy_share'][1]:.0%} 之间；每个配置的占比在 "
        f"{c['targets']['configuration_tardy_share'][0]:.0%} 到 "
        f"{c['targets']['configuration_tardy_share'][1]:.0%} 之间。",
        f"5. 选择：在满足目标的设计中，取两档占比与 "
        f"{c['targets']['preferred_tardy_share'][0]:.0%}、{c['targets']['preferred_tardy_share'][1]:.0%} "
        "的距离之和最小者，再做稳定性检查；不通过则取下一个。稳定性是硬性要求："
        "没有既满足目标又稳定的设计时，取排序中第一个稳定的设计，并如实标注未满足的目标。",
        f"6. 稳定性：在平稳场景 {c['stability']['scenario']} 上把订单数放大 "
        f"{c['stability']['order_multiplier']} 倍，要求最后四分之一订单的平均流程时间比不超过"
        f"第二个四分之一的 {c['stability']['maximum_growth']:g} 倍。",
        f"7. 短算例长度：候选为完整订单数的 "
        + "、".join(f"{x:.0%}" for x in c["short_cases"]["order_shares"])
        + f"。取状态特征分布与完整算例的最大加权 KS 距离不超过 "
        f"{c['short_cases']['maximum_distance']:g} 的最小者。",
        "",
        "流程时间比指订单的流程时间除以其工艺路线的最短加工时间之和。",
        "",
        "## 3. 全部候选设计",
        "",
        "按“是否满足目标、与偏好占比的距离”排序。",
        "",
        "| 负载 | 交期系数 | 参照规则 | 低档占比 | 高档占比 | 配置占比范围 | 距离 | 未满足的目标 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in record["designs"]:
        a, b = item["loads"]
        shares = item["level_tardy_share"]
        r_lo, r_hi = item["configuration_tardy_share_range"]
        lines.append(
            f"| {a:g}, {b:g} | [{item['due_factor'][0]:g}, {item['due_factor'][1]:g}] "
            f"| {rule_name(item['reference_rule'])} | {shares[f'{a:g}']:.1%} | {shares[f'{b:g}']:.1%} "
            f"| {r_lo:.1%}–{r_hi:.1%} | {item['distance']:.3f} "
            f"| {len(item['violations']) or '无'} |"
        )
    lines += ["", "稳定性检查：", "",
              "| 负载 | 交期系数 | 规模 | 四段流程时间比 | 增长倍数 | 最忙工段利用率 | 通过 |",
              "|---|---|---|---|---|---|---|"]
    for item in record["stability"]:
        for size, v in item["by_size"].items():
            quarters = "、".join(f"{q:.2f}" for q in v["flow_quarters"])
            lines.append(
                f"| {item['loads'][0]:g}, {item['loads'][1]:g} | [{item['due_factor'][0]:g}, "
                f"{item['due_factor'][1]:g}] | {size} | {quarters} | {v['growth']:.2f} "
                f"| {v['busiest_stage_utilisation']:.2f} "
                f"| {'是' if v['growth'] <= item['maximum_growth'] else '否'} |"
            )
    lines += [
        "",
        "## 4. 各规则在全部格点上的结果",
        "",
        "| 负载 | 交期系数 | 规则 | 平均延期（分钟） | 延期占比 | S | M | L | 最忙工段利用率 | 流程时间比中位数 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in record["grid"]:
        by = row["tardy_share_by_size"]
        lines.append(
            f"| {row['load']:g} | [{row['due_factor'][0]:g}, {row['due_factor'][1]:g}] | {row['rule']} "
            f"| {row['mean_tardiness']:.2f} | {row['tardy_share']:.1%} | {by['S']:.1%} | {by['M']:.1%} "
            f"| {by['L']:.1%} | {row['busiest_stage_utilisation']:.2f} | {row['flow_median']:.2f} |"
        )
    lines += [
        "",
        "## 5. 短算例长度",
        "",
        "| 规模 | 订单占比 | 订单数 | 最大 KS 距离 | " + " | ".join(DYNAMIC) + " | 单回合秒数 |",
        "|---|---|---|---|" + "---|" * (len(DYNAMIC) + 1),
    ]
    for row in record["short_cases"]["table"]:
        values = " | ".join(f"{row['distances'][name]:.3f}" for name in DYNAMIC)
        lines.append(
            f"| {row['size']} | {row['share']:.0%} | {row['orders']} | {row['largest']:.3f} "
            f"| {values} | {row['seconds']:.2f} |"
        )
    lines += ["", "选定："]
    for size, v in record["short_cases"]["chosen"].items():
        note = "" if v["within_threshold"] else "（没有候选达到阈值，取最长的候选）"
        lines.append(f"- {size}：{v['orders']} 单，最大距离 {v['largest']:.3f}{note}")
    lines += [
        "",
        "## 6. 单回合仿真时间",
        "",
        "选定设计上各规则一个回合的平均墙钟时间（校准所用机器，仅供估算）。",
        "",
        "| 规模 | 规则 | 秒 | 回合数 |",
        "|---|---|---|---|",
    ]
    for row in record["seconds"]:
        lines.append(f"| {row['size']} | {row['rule']} | {row['seconds']:.2f} | {row['episodes']} |")
    lines.append("")
    return "\n".join(lines)

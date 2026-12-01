"""Publish the frozen solvers, raw-minute tables, figures and recoverable evidence."""

import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from agent.paper.storage import json_digest, read_json, write_json

from .audit import (
    audit_outer_activation,
    verify_design_records,
    verify_order_scores,
    verify_release_prefixes,
)
from .evidence import output
from .evidence import pack as pack
from .evidence import restore as restore
from .figures import figures, protocol_pdf
from .protocol import (
    GENERATIVE,
    LABELS,
    METHODS,
    PRIMARY,
    RULES,
    immutable,
)
from .selection import deployed
from .simulation import packed_read
from .tables import csv_file


def training_exports(root, reg, dest):
    verify_design_records(root, reg)
    activation = audit_outer_activation(root, reg, dest)
    shutil.copyfile(root / "design-audit.json", dest / "design-audit.json")
    shutil.copyfile(root / "tuning" / "selected.json", dest / "rule-tuning.json")
    shutil.copyfile(root / "graph" / "complete.json", dest / "graph-training.json")
    trajectories = []
    for p in sorted((root / "variants").glob("*/seed-*/r*/round.json")):
        r = read_json(p)
        step = r["promotion"]
        trajectories.append(
            dict(
                method=r["method"],
                design_seed=r["seed"],
                generation=r["generation"],
                previous_program=step["previous_incumbent"],
                incumbent=step["winner"],
                changed=step["changed"],
                promotion_mean_minutes=step["mean_minutes"],
                paired_promotion_delta_minutes=step["delta_minutes"],
            )
        )
    csv_file(dest / "incumbent-trajectories.csv", trajectories)
    return activation


def host_sleep_accounting(root, timeline):
    study_start = datetime.fromisoformat(timeline["started_utc"])
    published = datetime.fromisoformat(timeline["first_verified_publication_utc"])
    cursor = study_start
    seconds = 0.0
    events = []
    history = root / "source-history" / "host-availability"
    for path in sorted(history.glob("sleep-*.json")):
        item = read_json(path)
        start = datetime.fromisoformat(item["sleep_utc"])
        end = datetime.fromisoformat(item["wake_utc"])
        if end <= start or not math.isclose(
            (end - start).total_seconds(), item["seconds"], abs_tol=0.1
        ):
            raise ValueError("Invalid documented system sleep duration")
        begin = max(study_start, cursor, start)
        finish = min(published, end)
        if finish > begin:
            seconds += (finish - begin).total_seconds()
            cursor = finish
        audit = (
            history / ("recheck-" + path.stem.removeprefix("sleep-")) / "complete.json"
        )
        events.append(
            dict(
                **item, selection_recheck=read_json(audit) if audit.is_file() else None
            )
        )
    restarts = []
    for path in sorted(history.glob("restart-*/incident.json")):
        regeneration = path.with_name("regeneration.json")
        storage = path.with_name("storage-audit.json")
        restarts.append(
            dict(
                **read_json(path),
                regeneration=read_json(regeneration)
                if regeneration.is_file()
                else None,
                storage_audit=read_json(storage) if storage.is_file() else None,
            )
        )
    return dict(
        documented_host_sleep_seconds=seconds,
        elapsed_excluding_documented_host_sleep_seconds=timeline[
            "elapsed_to_first_verified_publication_seconds"
        ]
        - seconds,
        documented_host_sleep=events,
        documented_host_restarts=restarts,
    )


def publish(root, reg):
    dest = output(root)
    results = {
        s: read_json(root / "results" / s / "summary.json")
        for s in ("blind", "transfer")
    }
    f = read_json(root / "freeze.json")
    activation = training_exports(root, reg, dest)
    for s, data in results.items():
        verified = read_json(root / "results" / s / "verified.json")
        if verified["summary"] != json_digest(data):
            raise ValueError("Cannot publish unverified scores")
        verify_order_scores(root, reg, f, s, data)
        shutil.copytree(root / "results" / s, dest / s, dirs_exist_ok=True)
    online_audit = verify_release_prefixes(root, reg, f)
    shutil.copyfile(
        root / "results/online-information.json", dest / "online-information.json"
    )
    export = dest / "deployment"
    export.mkdir(exist_ok=True)
    for m, k in f["methods"].items():
        desc = f["catalog"][k]
        executions = deployed(desc, reg["online_seeds"])
        for index, execution in enumerate(executions):
            name = m if index == 0 else f"{m}-seed-{execution['seed']}"
            write_json(
                export / (name + ".json"),
                dict(
                    format="formal-tardiness-deployment-1",
                    method=m,
                    solver=json_digest(execution),
                    frozen_configuration=k,
                    descriptor=execution,
                    freeze=json_digest(f),
                    online_seeds=[d["seed"] for d in executions],
                ),
            )
        if "checkpoint" in desc:
            dst = export / desc["checkpoint"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / desc["checkpoint"], dst)
    cost = []
    lineage = {m: {} for m in GENERATIVE}
    promotions = {m: 0 for m in GENERATIVE}
    for p in sorted((root / "variants").glob("*/seed-*/r*/round.json")):
        r = read_json(p)
        method, seed = r["method"], r["seed"]
        promotions[method] += int(r["promotion"]["changed"])
        frozen_key = f["methods"][method]
        member = r["population"].get(frozen_key)
        if frozen_key == r["founder"]:
            member = {"generation": 0, "operator": "cold", "parents": []}
        if member is not None and seed not in lineage[method]:
            gen = member["generation"]
            entry = dict(
                design_seed=seed,
                generation=gen,
                operator=member["operator"],
                parents=member["parents"],
                solver=frozen_key,
            )
            if gen:
                source = p.parents[1] / f"r{gen:02d}" / "round.json"
                origin = read_json(source)
                entry.update(
                    round_record=source.relative_to(root).as_posix(),
                    record_hash=origin["record_hash"],
                    generator_requests=[
                        dict(
                            role=a["role"],
                            request_hash=a["request_hash"],
                            source=a["source"],
                        )
                        for a in origin["inner"]
                        if a["role"] in ("design", "repair")
                    ],
                )
            lineage[method][seed] = entry
        b = r["budget"]
        attempts = [read_json(v) for v in (p.parent / "timing").glob("attempt-*.json")]
        cost.append(
            dict(
                method=p.parents[2].name,
                seed=int(p.parents[1].name.split("-")[1]),
                generation=int(p.parent.name[1:]),
                requested_edits=len(r["slots"]),
                compiled_edits=len(r["edits"]),
                valid_discovery_programs=r["feedback"]["discovery_valid"],
                confirmation_eligible=r["feedback"]["eligible"],
                changed_incumbent=int(r["promotion"]["changed"]),
                **{
                    k: b[k]
                    for k in (
                        "calls",
                        "output_tokens",
                        "candidate_episodes",
                        "promotion_episodes",
                    )
                },
                physical_attempts=b["transport"]["physical_attempts"],
                native_outer_timeouts=sum(
                    a["status"] == "TimeoutExpired" for a in attempts
                )
                if method in ("always", "adaptive")
                else 0,
                unknown_receipts=b["transport"]["unknown_receipts"],
                unknown_output_token_upper_bound=b["transport"][
                    "unknown_output_token_upper_bound"
                ],
                wall_seconds=sum(a.get("elapsed_seconds", 0.0) for a in attempts),
                interrupted_without_wall_time=sum(
                    "elapsed_seconds" not in a for a in attempts
                ),
            )
        )
    csv_file(dest / "design-budgets.csv", cost)
    for m in GENERATIVE:
        expected = {
            s for s in reg["seeds"] if f["methods"][m] in f["eligible"][f"{m}/{s}"]
        }
        if set(lineage[m]) != expected or not expected:
            raise ValueError(
                f"Cannot trace frozen {m} deployment to its eligible seed archive"
            )
    write_json(
        export / "provenance.json",
        {
            m: dict(
                solver=f["methods"][m],
                selection_minutes=f["scores"][f["methods"][m]],
                incumbent_changes=promotions[m],
                origins=list(rows.values()),
            )
            for m, rows in lineage.items()
        },
    )
    receipts = []
    for p in sorted((root / "variants").glob("*/seed-*/r*/inner/*/response.json")):
        record = read_json(p)
        rc = record.get("receipt") or {}
        u = rc.get("usage") or {}
        receipts.append(
            dict(
                path=p.relative_to(root).as_posix(),
                source=record.get("source"),
                request_id=rc.get("request_id"),
                finish_reason=rc.get("finish_reason"),
                input_tokens=u.get("prompt_tokens", 0),
                output_tokens=u.get("completion_tokens", 0),
                total_tokens=u.get("total_tokens", 0),
            )
        )
    if receipts:
        csv_file(dest / "inner-receipts.csv", receipts)
    native_receipts = []
    for p in sorted((root / "variants").glob("*/seed-*/r*/outer-native-receipt.json")):
        row = read_json(p)
        usage = row.get("usage") or {}
        native_receipts.append(
            dict(
                method=p.parents[2].name,
                seed=int(p.parents[1].name.split("-")[1]),
                generation=int(p.parent.name[1:]),
                thread_id=row["thread_id"],
                model=row["model"],
                request_hash=row["request_hash"],
                input_tokens=usage.get("input_tokens"),
                cache_read_tokens=usage.get("cached_input_tokens"),
                output_tokens=usage.get("output_tokens"),
            )
        )
    if native_receipts:
        csv_file(dest / "outer-receipts.csv", native_receipts)
    totals = []
    for m in GENERATIVE:
        rounds = [row for row in cost if row["method"] == m]
        inner = [row for row in receipts if Path(row["path"]).parts[1] == m]
        outer = [row for row in native_receipts if row["method"] == m]
        totals.append(
            dict(
                method=m,
                rounds=len(rounds),
                logical_deepseek_calls=sum(row["calls"] for row in rounds),
                physical_deepseek_attempts=sum(
                    row["physical_attempts"] for row in rounds
                ),
                deepseek_input_tokens=sum(row["input_tokens"] for row in inner),
                deepseek_output_tokens=sum(row["output_tokens"] for row in inner),
                deepseek_attempts_without_usage=sum(
                    row["unknown_receipts"] for row in rounds
                ),
                accepted_gpt_plans=len(outer),
                recorded_gpt_input_tokens=sum(
                    row["input_tokens"] or 0 for row in outer
                ),
                recorded_gpt_output_tokens=sum(
                    row["output_tokens"] or 0 for row in outer
                ),
                candidate_episodes=sum(row["candidate_episodes"] for row in rounds),
                promotion_episodes=sum(row["promotion_episodes"] for row in rounds),
                sum_run_wall_hours=sum(row["wall_seconds"] for row in rounds) / 3600,
            )
        )
    csv_file(dest / "design-costs-by-method.csv", totals)
    transport_history = (
        root / "source-history/codex-https/reacquired-before-resume.json"
    )
    recovery = read_json(transport_history) if transport_history.exists() else {}
    discarded_outer = recovery.get("discarded_transport_turns", 0)
    schema_retries = sum(
        1 for _ in (root / "variants").glob("*/seed-*/r*/outer-rejected-*.json")
    )
    corpus = [packed_read(p) for p in (root / "graph/corpus").glob("*.json.gz")]
    timeline_path = root / "verified-timeline.json"
    if timeline_path.exists():
        timeline = read_json(timeline_path)
    else:
        starts = [
            datetime.fromisoformat(read_json(p)["started_utc"])
            for p in root.glob("variants/*/seed-*/r*/timing/attempt-*.json")
        ]
        started = min(starts)
        ended = datetime.now(timezone.utc)
        timeline = immutable(
            timeline_path,
            dict(
                started_utc=started.isoformat(),
                first_verified_publication_utc=ended.isoformat(),
                elapsed_to_first_verified_publication_seconds=(
                    ended - started
                ).total_seconds(),
                verified_summaries={s: json_digest(v) for s, v in results.items()},
            ),
        )
    if timeline["verified_summaries"] != {
        s: json_digest(v) for s, v in results.items()
    }:
        raise ValueError("Timeline refers to different verified scores")
    sleep_cost = host_sleep_accounting(root, timeline)
    write_json(
        dest / "usage.json",
        dict(
            logical_calls=sum(v["calls"] for v in cost),
            physical_attempts=sum(v["physical_attempts"] for v in cost),
            unknown_receipts=sum(v["unknown_receipts"] for v in cost),
            unknown_output_token_upper_bound=sum(
                v["unknown_output_token_upper_bound"] for v in cost
            ),
            returned_tokens=sum(v["total_tokens"] for v in receipts),
            known_input_tokens=sum(v["input_tokens"] for v in receipts),
            known_output_tokens=sum(v["output_tokens"] for v in receipts),
            measured_solver_design_seconds=sum(v["wall_seconds"] for v in cost),
            elapsed_to_first_verified_publication_seconds=timeline[
                "elapsed_to_first_verified_publication_seconds"
            ],
            **sleep_cost,
            graph_seconds=sum(
                read_json(p).get("elapsed_seconds", 0)
                for p in (root / "graph/timing").glob("attempt-*.json")
            ),
            tuning_seconds=sum(
                read_json(p).get("elapsed_seconds", 0)
                for p in (root / "tuning/timing").glob("attempt-*.json")
            ),
            superseded_rolling_calibration_seconds=sum(
                read_json(p).get("elapsed_seconds", 0)
                for p in (
                    root / "source-history/visible-progress/tuning-timing-before"
                ).glob("attempt-*.json")
            ),
            native_outer_plans=len(native_receipts),
            native_outer_attempts_with_known_or_documented_outcome=len(native_receipts)
            + discarded_outer
            + schema_retries
            + sum(v["native_outer_timeouts"] for v in cost),
            native_outer_attempts_without_usage=discarded_outer
            + schema_retries
            + sum(v["native_outer_timeouts"] for v in cost)
            + sum(r["output_tokens"] is None for r in native_receipts),
            successful_native_calls_outside_design_timing=len(
                recovery.get("reacquired", [])
            ),
            distinct_completed_solver_case_episodes=sum(
                1 for _ in (root / "episodes").glob("*/*.json.gz")
            ),
            distinct_rejected_solver_case_episodes=sum(
                1 for _ in (root / "rejections").glob("*/*.json.gz")
            ),
            graph_training_behavior_episodes=len(corpus),
            graph_training_labeled_continuations=sum(
                len(s["z"]) for record in corpus for s in record["samples"]
            ),
            native_outer_input_tokens=sum(
                r["input_tokens"] or 0 for r in native_receipts
            ),
            native_outer_output_tokens=sum(
                r["output_tokens"] or 0 for r in native_receipts
            ),
        ),
    )
    shutil.copyfile(root / "results" / "search-curves.csv", dest / "search-curves.csv")
    shutil.copyfile(root / "freeze.json", dest / "freeze.json")
    figures(root, reg, dest)
    protocol_pdf(root, reg)
    protocol_pdf(root, reg, results["blind"])
    lines = [
        "# 多规模在线调度正式实验"
        if reg["profile"] == "formal"
        else "# 工程验收（合成设计夹具）",
        "",
        "每个订单的拖期取完工时刻减交期与零两者中的较大值。每题对全部订单取算术平均，再对算例等权平均。随机在线策略先在本题内平均三个求解种子。",
        "",
        "EoH 和 EvoDR 均适配本研究的在线调度接口。EoH 联合演化设计思想与可执行程序。EvoDR 在共同迁移策略下演化工序与设备之间的派工优先级，并用已验证规则间的强弱差异指导反思。"
        "[EoH 原文，ICML 2024](https://proceedings.mlr.press/v235/liu24bs.html) · "
        "[EvoDR 作者项目页，IEEE TEVC 2026](https://jhqiu1.github.io/evodr/)",
        "",
    ]
    for s, data in results.items():
        lines += [
            "## " + ("正式盲测" if s == "blind" else "规模迁移"),
            "",
            "| 方法 | 平均拖期（分钟） | 逐例最优数 | 主方法减该方法（分钟） | 配对 95% 区间 | Holm p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in data["methods"]:
            lines.append(
                f"| {LABELS.get(r['method'], r['method'])} | {r['mean_tardiness']:.4f} | {r['case_best']} | "
                f"{r['primary_minus_method']:+.4f} | [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] | {r['holm_p']:.4g} |"
            )
        primary_mean = next(
            row["mean_tardiness"] for row in data["methods"] if row["method"] == PRIMARY
        )
        rank = 1 + sum(row["mean_tardiness"] < primary_mean for row in data["methods"])
        tied = sum(row["mean_tardiness"] == primary_mean for row in data["methods"]) > 1
        lines += [
            "",
            f"主方法{'并列' if tied else '排'}第 {rank}/{len(METHODS)}。独立回放核验 {data['witness_count']} 份排程。",
            "",
        ]
        rows_by_size = []
        for size, table in sorted(data["by_size"].items()):
            orders = sorted(
                {
                    c["parameters"]["instance_parameters"]["J"]
                    for c in reg["panels"][s]
                    if c["size"] == size
                }
            )
            lines.extend(
                [
                    f"### {size} 拓扑，{'、'.join(map(str, orders))} 单，共 {table[0]['cases']} 题",
                    "",
                    "| 方法 | 平均拖期（分钟） | 逐例最优数 | 决策 P95（毫秒） | 整场决策耗时（毫秒） |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for row in table:
                rows_by_size.append(
                    dict(size=size, orders=",".join(map(str, orders)), **row)
                )
                lines.append(
                    f"| {LABELS.get(row['method'], row['method'])} | {row['mean_tardiness']:.4f} | {row['case_best']} | {row['mean_case_p95_ms']:.3f} | {row['mean_decision_ms_per_case']:.2f} |"
                )
            lines.append("")
        csv_file(dest / s / "by-size.csv", rows_by_size)
        seed_rows = []
        for method, spread in data["design_variation"].items():
            for seed in reg["seeds"]:
                seed_rows.append(
                    dict(
                        method=method,
                        design_seed=seed,
                        mean_tardiness=data["seed_scores"][f"{method}/{seed}"],
                        across_seeds_mean=spread["mean"],
                        across_seeds_population_sd=spread["standard_deviation"],
                    )
                )
        csv_file(dest / s / "design-seeds.csv", seed_rows)
    graph = read_json(root / "graph" / "complete.json")
    lines.extend(
        [
            "## 外层启用条件的事后核验",
            "",
            "对每份已保存的 GPT 方案和它当时看到的开发状态，分别按始终启用与条件启用重放，逐项核验实际执行轨迹。这项核验只计算本轮流程配置。",
            "",
            "| 外层方法 | 独立轮次 | 提出修改 | 条件成立 | 实际执行 | 被条件阻止 | 同一方案切换启用方式后流程发生变化的轮数 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method, a in activation["methods"].items():
        lines.append(
            f"| {LABELS[method]} | {a['rounds']} | {a['requested']} | {a['predicate_true']} | {a['applied']} | {a['suppressed']} | {a['same_plan_switch_changes_workflow']} |"
        )
    if all(
        a["requested"] == a["predicate_true"] for a in activation["methods"].values()
    ):
        lines.extend(
            [
                "",
                "两组提出的全部条件在当时均成立。两组各自生成的方案及其搜索历史可以不同。两组得分之差衡量整套设计流程在本批实验中的表现，条件未满足时拦截修改的独立贡献仍缺少实测依据。",
            ]
        )
    lines.extend(["", "逐轮结果见 [外层条件重放表](outer-activation.csv)。", ""])
    lines.extend(
        [
            "## 生成程序的部署来源",
            "",
            "| 方法 | 设计种子及首次生成轮次 | 独立选模平均拖期（分钟） | 已编译修改 / 请求的修改 | 各设计链累计更换在位程序次数 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for m in GENERATIVE:
        origins = "，".join(
            f"{s} / 第 {v['generation']} 轮" if v["generation"] else f"{s} / 共同起点"
            for s, v in lineage[m].items()
        )
        costs = [b for b in cost if b["method"] == m]
        compiled = sum(b["compiled_edits"] for b in costs)
        requested = sum(b["requested_edits"] for b in costs)
        lines.append(
            f"| {LABELS.get(m, m)} | {origins} | {f['scores'][f['methods'][m]]:.4f} | {compiled} / {requested} | {promotions[m]} |"
        )
    lines.append("")
    lines.extend(
        [
            "## 图模型训练终点",
            "",
            "| 设计种子 | 已训练 epoch | 最佳验证 epoch | 最佳开发拖期（分钟） | 停止原因 |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for seed, record in graph.items():
        reason = (
            "连续八次验证无改善"
            if record["stopping"] == "validation_plateau"
            else "达到 epoch 上限"
        )
        lines.append(
            f"| {seed} | {record['history'][-1]['epoch']} | {record['best_epoch']} | {min(v['z'] for v in record['validation']):.4f} | {reason} |"
        )
    lines.extend(
        [
            "",
            "## 规则及滚动优化的冻结参数",
            "",
            "| 方法 | 独立选模平均拖期（分钟） | 参数 |",
            "|---|---:|---|",
        ]
    )
    for method in RULES:
        key = f["methods"][method]
        parameters = ", ".join(
            f"{name}={value:g}"
            for name, value in f["catalog"][key]["parameters"].items()
        )
        lines.append(f"| {method} | {f['scores'][key]:.4f} | {parameters} |")
    lines.extend(
        [
            "",
            "## 离线设计成本",
            "",
            "| 方法 | 已完成轮数 | 内层逻辑调用 | 内层已知输入 / 输出 token | 已接收外层方案 | 候选 / 晋升仿真名额 | 各链累计墙钟小时 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for t in totals:
        lines.append(
            f"| {LABELS.get(t['method'], t['method'])} | {t['rounds']} | {t['logical_deepseek_calls']} | "
            f"{t['deepseek_input_tokens']:,} / {t['deepseek_output_tokens']:,} | {t['accepted_gpt_plans']} | "
            f"{t['candidate_episodes']:,} / {t['promotion_episodes']:,} | {t['sum_run_wall_hours']:.2f} |"
        )
    lines.extend(
        [
            "",
            "研究任务并行运行。名额按各轮登记的仿真次数累加，同一求解器在同一道题上的排程可复用。"
            "实际不同排程数、整项实验经过时间和缺失回执数见 [usage.json](usage.json)。"
            "两层模型的分方法 token 及调用明细见 [设计成本表](design-costs-by-method.csv)。",
        ]
    )
    if (root / "source-history/visible-progress/correction.json").exists():
        lines.extend(
            [
                "",
                "正式选模前，两种滚动求解器的等待判断改为只检查已释放订单、在制工序和迁移状态。原有 864 条调参排程单独归档，正式比较使用修正后完整重算的参数网格。",
            ]
        )
        check = root / "source-history/visible-progress/recheck.json"
        if check.is_file():
            comparison = read_json(check)
            lines.append(
                "逐场核对显示，"
                + "，".join(
                    f"{m} 的 {x['paired']} 场中有 {x['same_trace']} 场动作轨迹一致、{x['same_z']} 场拖期一致"
                    for m, x in sorted(comparison.items())
                )
                + "。"
            )
    if discarded_outer:
        lines.extend(
            [
                "",
                f"初次连接 GPT 套餐时，传输通知导致 {discarded_outer} 次会话答复未被接收，这些会话的 token 用量未知。重试后保存了正式方案的认证回执。另有 {len(recovery.get('reacquired', []))} 次成功补领发生在轮次计时区间外。实际预算和耗时中的这些缺项见 usage.json。",
            ]
        )
    if sleep_cost["documented_host_sleep"]:
        elapsed = timeline["elapsed_to_first_verified_publication_seconds"] / 3600
        adjusted = sleep_cost["elapsed_excluding_documented_host_sleep_seconds"] / 3600
        lines.extend(
            [
                "",
                "## 运行中断与排程核验",
                "",
                f"从首轮设计到首份核验报告共经过 {elapsed:.2f} 小时。Windows 电源日志记录休眠合计 {sleep_cost['documented_host_sleep_seconds'] / 3600:.2f} 小时，扣除此段的历时为 {adjusted:.2f} 小时。",
            ]
        )
        for event in sleep_cost["documented_host_sleep"]:
            if event["phase"] == "selection":
                lines.append(
                    f"选模期间从 {event['sleep_utc']} 至 {event['wake_utc']} 发生休眠。唤醒前已落盘 {event['selection_witnesses_before_wake']:,} 份选模排程。选择依据为仿真中逐单的完工时刻与交期。正式在线耗时取自随后运行的盲测和迁移面板。"
                )
                if (qa := event["selection_recheck"]) is not None:
                    lines.append(
                        f"独立筛查 {qa['selection_files_examined']:,} 份选模排程，对 {qa['checked']} 份重新求解和回放，其中 {qa['original_decision_timings_spanning_sleep']} 份原始决策计时跨越休眠。逐动作、逐单完工时刻和拖期完全一致的排程有 {qa['exact_action_order_and_score_matches']} 份。"
                    )
            elif event["phase"] == "selection_coordinator_stopped":
                lines.append(
                    f"从 {event['sleep_utc']} 至 {event['wake_utc']} 主机再次休眠。该段发生在选模进程停止期间，计入上述休眠总时长。"
                )
    for restart in sleep_cost["documented_host_restarts"]:
        lines.extend(
            [
                "",
                f"Windows 意外重启前最后一份排程写于 {restart['last_previous_checkpoint_utc']}，恢复后首份新排程写于 {restart['first_new_checkpoint_utc']}。恢复时已有 {restart['checkpoint_files_at_relaunch']:,} 份选模文件，盲测和迁移面板尚未开启。",
            ]
        )
        if (recovery := restart["regeneration"]) is not None:
            lines.append(
                f"其中 {recovery['original_unreadable_checkpoints']} 份原文件无法解压，原始字节和 SHA-256 已归档。对这些程序与算例各独立运行两次，有 {recovery['independent_matches']} 组动作、完工时刻和拖期完全一致，两次排程均通过物理回放。"
            )
        if (storage := restart["storage_audit"]) is not None:
            lines.append(
                f"恢复后核查了中断前已保存的 {storage['episodes']:,} 份排程，包括上述重新生成的文件。按完工时间与交期逐单重算 {storage['orders_recomputed']:,} 笔拖期，同时核对了 {storage['selection_csv_inputs_checked']} 个选模输入和 {storage['graph_weights_sha256_checked']} 组图模型权重。"
            )
    lines.extend(
        [
            "",
            "逐轮候选和晋升仿真、实际内层调用和墙钟时间见 [design-budgets.csv](design-budgets.csv)。三个设计种子的独立轨迹、图模型训练与规则调参见 [曲线图](training-curves.pdf)。每种规模内先计算逐题决策时间的 P95，再对算例求均值。整场决策耗时为该题各事件执行调度策略的耗时之和。",
            "",
        ]
    )
    lines += [
        "配对区间采用按规模分层、按物理配置和同配置算例两级重采样的 10,000 次自助法。"
        "十项比较使用配置级配对符号置换及 Holm 校正。三个设计种子的单独成绩和离散程度见每个面板的 summary.json。",
        "",
        f"对 {len(online_audit['scope']['solvers'])} 个实际求解器配置，在 {len(online_audit['scope']['instances'])} 道代表算例上推迟未来订单并增添新订单。两次仿真共有 {online_audit['total_paired_decisions']:,} 个可见状态相同的决策，逐次动作一致。[逐配置核验记录](online-information.json)",
        "",
    ]
    (dest / "实验结果.md").write_text("\n".join(lines), encoding="utf8")
    return dest


def progress(root):
    """Count persisted episodes using their identifiers, without opening scores."""
    from .evolution import archive_candidates

    reg = read_json(root / "registry.json")
    trajectories = {
        f"{m}/{s}": len(
            list((root / "variants" / m / f"seed-{s}").glob("r*/round.json"))
        )
        for m in GENERATIVE
        for s in reg["seeds"]
    }
    graph_path, rules_path = (
        root / "graph" / "complete.json",
        root / "tuning" / "selected.json",
    )
    graph, rules = graph_path.is_file(), rules_path.is_file()
    ready = graph and rules and all(n == reg["rounds"] for n in trajectories.values())
    frozen = (
        read_json(root / "freeze.json") if (root / "freeze.json").is_file() else None
    )
    selection, test = {}, {}
    if frozen:
        selection = frozen["catalog"]
        test = {
            k: selection[k]
            for k in set(frozen["methods"].values()) | set(frozen["runs"].values())
        }
    elif ready:
        for method in GENERATIVE:
            for seed in reg["seeds"]:
                selection.update(archive_candidates(root, method, seed, reg["rounds"]))
        other = [g["model"] for g in read_json(graph_path).values()]
        other.extend(
            d for grid in read_json(rules_path).values() for d in grid["shortlist"]
        )
        selection.update({json_digest(d): d for d in other})

    panels = {}
    for split, catalog in (
        ("selection", selection),
        ("blind", test),
        ("transfer", test),
    ):
        cases = reg["panels"][split]
        names = {json_digest(c["instance_id"])[:24] + ".json.gz" for c in cases}
        solvers = {
            json_digest(item)[:24]
            for desc in catalog.values()
            for item in deployed(desc, reg["online_seeds"])
        }
        done = 0
        for solver in solvers:
            folder = root / "episodes" / solver
            if folder.is_dir():
                done += sum(name in names for name in os.listdir(folder))
        panels[split] = {
            "cases": len(cases),
            "completed_solver_case_witnesses": done,
            "expected_solver_case_witnesses": len(solvers) * len(cases)
            if catalog
            else None,
        }
        if split != "selection":
            panels[split]["expected_method_cases"] = len(METHODS) * len(cases)
            panels[split]["replay_verified"] = (
                root / "results" / split / "verified.json"
            ).is_file()
    return dict(
        completed_training_rounds=sum(trajectories.values()),
        expected_training_rounds=len(trajectories) * reg["rounds"],
        by_design_seed=trajectories,
        graph_complete=graph,
        rule_calibration_complete=rules,
        frozen=bool(frozen),
        test_opened=(root / "test-opening.json").is_file(),
        panels=panels,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect study progress or publish completed training records."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--progress", type=Path, metavar="RUN_DIRECTORY")
    group.add_argument("--training", type=Path, metavar="RUN_DIRECTORY")
    group.add_argument("--audit-prefixes", type=Path, metavar="RUN_DIRECTORY")
    args = parser.parse_args()
    if args.progress is not None:
        print(json.dumps(progress(args.progress), indent=2))
    elif args.audit_prefixes is not None:
        root = args.audit_prefixes.resolve()
        audit = verify_release_prefixes(
            root,
            read_json(root / "registry.json"),
            read_json(root / "freeze.json"),
            workers=4,
        )
        print(
            f"Verified {len(audit['checks'])} paired histories and {audit['total_paired_decisions']} decisions."
        )
    else:
        run_directory = args.training.resolve()
        registration = read_json(run_directory / "registry.json")
        directory = output(run_directory)
        training_exports(run_directory, registration, directory)
        figures(
            run_directory,
            registration,
            directory,
            include_selection=(run_directory / "freeze.json").is_file()
            and (run_directory / "results" / "search-curves.csv").is_file(),
        )
        print(directory / "training-curves.pdf")

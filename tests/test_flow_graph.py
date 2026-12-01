from copy import deepcopy

import torch

from agent.formal.graph_learning import fork as branch_copy
from agent.paper.config import project_config, settings
from agent.paper.flow_clearance import joint_action
from agent.paper.flow_graph import FlowActionValue, FlowCandidates
from agent.paper.policies import BetaView, Policy, dispatch_atc_after
from data.generator import InstanceGenerator
from environment.env import AssemblyEnv


def fixtures():
    options = settings()
    cfg = project_config(options)
    generator = InstanceGenerator(cfg)
    problems = [
        generator.sample(
            scale="S",
            scenario="D3",
            load_ratio=0.85,
            relocation_multiplier=1.0,
            due_tightness="medium",
            worker_skill_density=0.75,
            robot_capability_density=0.65,
            instance_parameters=dict(S=3, M=6, H=4, R=3, J=8, V=3),
            seed=811 + i,
            instance_id=f"graph-unit-{i}",
        )
        for i in range(8)
    ]
    return options, cfg, problems


def anchor_path(case, cfg, options):
    env = AssemblyEnv(cfg)
    env.reset(case)
    builder = FlowCandidates(case)
    anchor = Policy("Flow-ATC", options)
    anchor.reset(env)
    while True:
        view = BetaView(env)
        plans, context = builder.proposals(view)
        action = dispatch_atc_after(view, options["atc_k"], joint_action(plans[0]))
        assert action == anchor.act(env)
        yield env, view, builder, plans, context
        if env.step(action)[2]:
            return


def test_projected_differences_match_a_fixed_layout_after_last_arrival():
    options, cfg, cases = fixtures()
    tested = 0
    for case in cases:
        for env, view, builder, plans, context in anchor_path(case, cfg, options):
            if context is None or len(view._last_state.orders) != len(case.orders):
                continue
            predicted = builder.visible_costs(
                view._last_state, context[1], options["atc_k"]
            )
            costs = []
            for moves in plans:
                branch = branch_copy(env)
                while True:
                    action = dispatch_atc_after(
                        BetaView(branch), options["atc_k"], joint_action(moves)
                    )
                    _, _, done, info = branch.step(action)
                    if done:
                        costs.append(info["twt"])
                        break
                    moves = ()
            observed = torch.tensor([(c - costs[0]) / builder.horizon for c in costs])
            torch.testing.assert_close(predicted, observed)
            tested += 1
    assert tested > 0


def test_batch_readout_learning_and_zero_residual():
    options, cfg, cases = fixtures()
    torch.set_num_threads(1)
    decisions = []
    for _, view, builder, plans, context in anchor_path(cases[0], cfg, options):
        if context is not None:
            decisions.append(
                builder.observe(view, plans, context, atc_k=options["atc_k"])
            )
    assert len(decisions) >= 2
    torch.manual_seed(0)
    net = FlowActionValue(options, decisions[0].graph)
    batched = net(decisions)
    for d, pred in zip(decisions, batched):
        torch.testing.assert_close(pred, net([d])[0], atol=2e-6, rtol=2e-5)
        assert pred[0].item() == 0
    sum(p[1:].sum() for p in batched).backward()
    assert any(
        p.grad is not None and p.grad.abs().max() > 0
        for p in net.encoder.messages.parameters()
    )
    ablation = FlowActionValue(options, decisions[0].graph, edges=False)
    ablation.load_state_dict(net.state_dict())
    sum(p[1:].sum() for p in ablation(decisions)).backward()
    assert all(p.grad is None for p in ablation.encoder.messages.parameters())
    residual = FlowActionValue(options, decisions[0].graph, visible_prior=True)
    for d, pred in zip(decisions, residual(decisions)):
        torch.testing.assert_close(pred, d.visible_delta)


def test_hidden_orders_do_not_affect_graph_forecast_or_action_values():
    options, cfg, cases = fixtures()
    case = cases[0]
    changed = deepcopy(case)
    cutoff = sorted(o.release_time for o in case.orders)[-2]
    for order in changed.orders:
        if order.release_time > cutoff:
            order.release_time += 200.0
            order.due_date += 240.0
            order.weight = 4 if order.weight == 1 else 1
    torch.set_num_threads(1)
    paths = [anchor_path(c, cfg, options) for c in (case, changed)]
    checked = 0
    for left, right in zip(*paths):
        if min(left[1]._last_state.time, right[1]._last_state.time) > cutoff:
            break
        assert left[1]._last_state == right[1]._last_state
        assert left[3] == right[3]
        if left[4] is None:
            continue
        ds = [
            b.observe(v, p, ctx, atc_k=options["atc_k"])
            for _, v, b, p, ctx in (left, right)
        ]
        a, b = ds
        for field in ("stages", "legs", "links", "visible_delta"):
            torch.testing.assert_close(getattr(a, field), getattr(b, field))
        for key in a.graph.nodes:
            for field in ("ids", "continuous", "binary", "categorical"):
                torch.testing.assert_close(
                    getattr(a.graph.nodes[key], field),
                    getattr(b.graph.nodes[key], field),
                )
        for key in a.graph.edges:
            for field in ("edge_index", "continuous", "binary"):
                torch.testing.assert_close(
                    getattr(a.graph.edges[key], field),
                    getattr(b.graph.edges[key], field),
                )
        net = FlowActionValue(options, a.graph)
        one, two = net(ds)
        torch.testing.assert_close(one, two)
        checked += 1
    assert checked > 0

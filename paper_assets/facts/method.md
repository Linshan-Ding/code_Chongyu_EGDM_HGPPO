# Facts: scheduling programs and paired-confirmation evolution (Section IV, S2, S3)

Verified against commit 7c16454 of the code repository.

## Program language (`agent/paper/evolution_policy.py`)

- A leaf program has fields generators, width, pairs, margin, gate, layout, dispatch and an optional projection block (`evolution_policy.py:21-22,75-101`). The public cold program is generators = [forecast, visible, urgent], width 0, no pairs, gate "1", layout "z", margin 0.05, dispatch "atc".
- Expressions use +, -, *, /, min, max, abs, log1p and constants with |c| <= 100; at most 300 characters, 85 syntax nodes and depth 12; they are compiled to closures and never executed as Python (`evolution_policy.py:29-72`).
- Gate variables: n (open released orders), q (ready operations per cell), late (share of open orders past due), transit (share of resources moving) (`evolution_policy.py:205-210`). A gate value <= 0 skips relocation at this event.
- Layout generators: forecast, short_forecast, long_forecast, weighted_forecast, visible, urgent each propose one greedy relocation plan of at most two moves that minimizes the sum of squared stage clearance times under that workload estimate (`flow_clearance.py:116-173`); neighbors proposes up to width single moves and, with pairs, up to min(3, width) two-move plans from the four best singles (`evolution_policy.py:163-198`).
- Every candidate layout and the keep layout are priced by projecting the visible backlog (plus anticipated arrivals when projection.arrivals > 0) with greedy list scheduling (`flow_graph.py:70-130`). Layout variables, all relative to the anchor plan except travel, moves, keep, n and late: z (projected tardiness), flow, clear (mean clearance time), bottle (maximum clearance time), travel, moves, keep (`evolution_policy.py:238-254`).
- The program leaves the anchor layout only when the price improvement exceeds margin (`evolution_policy.py:255-258`).
- Dispatch variables: atc, wspt, weight, p, tail, slack, relp; the ATC look-ahead constant of the evolved programs is atc_k = 2.0 from `configs/scheduling.yaml` (`evolution_policy.py:115-120`, `agent/formal/simulation.py:42-48`). The tuned k = 1 applies only to the rule baselines.
- Projection block: arrivals in {0,1,2,3}, starts in {0,2,4,8} (lookahead rollouts of the best-ranked starts), buffer in {0,0.1,0.25,0.5} times the horizon (`agent/paper/visible_projection.py:7-12`).
- A second planning family, calendar, inserts visible routes into feasible gaps of candidate layouts with order expression, wait, buffer, flow, ensemble 1-3 and swaps 0-4 (`agent/design/framework_edits.py:10-27,43-79`).
- A switch node {"switch": g, "then": child, "else": parent} evaluates g at every decision over OBS = allowance, initial_slowdown, route_spread, stages (first released batch) and backlog, queue, late, urgent, concentration, transit (current state); g > 0 selects the child (`agent/design/programs.py:199-236`, `agent/paper/committed_planner.py:18-41`, `agent/paper/guarded_program.py:146-156`).
- A program has at most 12 leaves (`agent/design/framework_edits.py:180-187`).

## Edits and paired children

- Each round asks the DeepSeek model (deepseek-flash, thinking enabled, reasoning effort high) for a diagnosis, then a design with one edit per slot, then at most one repair of slots that failed to compile; at most 3 calls and 17,800 output tokens, split 2,200/7,800/7,800 by the default workflow (`agent/formal/evolution.py:421-523`, `agent/formal/outer.py:20-25`, `agent/formal/protocol.py:35-40`).
- Default slots: local, crossover, rewrite, transfer on the incumbent; crossover copies the donor's dispatch, migration or prediction block (`evolution.py:51-56,318-365`, `framework_edits.py:141-165`).
- Each edit compiles into U (edited child without a new guard) and H = {switch: condition, then: U, else: parent} (`framework_edits.py:206-222`, `variation.py:41-58`). Edits apply to the active leaf, the first branch of the tree.
- Candidate programs that duplicate an existing program are rejected (`variation.py:92-96`).

## Paired confirmation (`agent/formal/confirmation.py`)

- Paired difference on identical ordered cases; eligibility threshold eps = 1e-8 (`confirmation.py:12-26`, `protocol.py:32`).
- Discovery: 4 short cases (8, 16 or 24 orders for S, M, L); edits ranked by the better of their two variants' mean delta against the incumbent (default rule mean) (`confirmation.py:29-51`, `protocol.py:155-160`).
- Confirmation: the top edit pair (default allocation breadth: 4 slots, 1 pair) on panels A and B with 4 cases each; pooled rule: the case-weighted A+B mean delta must be below -eps; H must also beat U (`confirmation.py:54-124`, `outer.py:15-19`).
- Promotion: incumbent plus nominated programs on 2 full-size cases, at most 6 episodes; the winner beats the incumbent (and H beats U) with the lowest mean (`confirmation.py:127-175`).
- Population: new incumbent, then eligible programs, then previous members, capped at 6 (`evolution.py:50,613-618`).
- Per-round budgets: <= 64 candidate episodes and <= 6 promotion episodes (`protocol.py:35-40`, `evolution.py:843-864`).
- Parent rule incumbent; donor rule recent-best: the first population member other than the parent (`evolution.py:269-315`).

## Workflow controllers (ablation of the outer layer)

- fixed-pooled: the default workflow every round (`evolution.py:224-237`).
- always: an outer GPT model (gpt-6.2-sol, reasoning effort max) returns an ordered list of workflow edits applied every round; adaptive: the same with predicates over nine development metrics; random-workflow: 1 to 8 seeded random edits per round (`outer.py:14-56,257-321`).
- The workflow space has 7 fields: parent rule (4 values), donor rule (4), variation (4), discovery rule (3), confirmation rule (3), allocation (3), token split (4) (`outer.py:26-34`).

## Comparators built on the same pipeline

- EoH adaptation: idea-program representation, slots explore, crossover, structure, parameters, explore; population 3; same language, same episode budgets, no conditional children (`evolution.py:50,326-344`, `variation.py:41-58`).
- EvoDR adaptation: edge-priority expression over p, wait, finish, gain, regret, tail, slack, relp, queue with the public cold migration program fixed; reflection on the stronger versus weaker program (`evolution.py:94-99,631-642`, `variation.py:33-39`).

## Selection and deployment

- Each generative method runs 3 design seeds (101, 211, 307) for 30 rounds (`protocol.py:103-104`).
- Freeze: the cold program and every program admitted to the population in any round of a run form the run's archive (`evolution.py:164-181`); all archived programs of a method's three runs are scored on 144 selection cases and the lowest mean is deployed, ties to the shorter representation, then the hash (`agent/formal/selection.py:52-120`, `outputs/formal-v4/formal/freeze.json`). Graph-Residual chooses among its three trained seeds the same way.
- The deployed fixed-pooled program: switch backlog - stages; then-branch generators weighted_forecast, visible, urgent, neighbors, width 4, pairs, margin 0.1, projection starts 8, buffer 0.5; else-branch generators forecast, visible, urgent, width 0, margin 0.05, projection starts 4, buffer 0.1; both dispatch atc and layout z (`outputs/formal-v4/formal/freeze.json`, catalog b572bd38...).
- [A13] The deployed fixed-pooled program contains one switch on backlog minus stages.
- It was first generated in seed 307, round 25, by a crossover edit, version U (`outputs/paper/mechanism-summary.json`).

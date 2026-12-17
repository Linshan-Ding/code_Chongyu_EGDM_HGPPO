# Facts: FARS and its LLM-guided evolution (Sections IV and S2)

Implementation references for the current publication. Files read: `pce2/policy.py`, `pce2/search.py`,
`pce_current/policy.py`, `pce_current/deployment.json`, `pce_ablation/policy.py`, `rhca/dsl/rollout.py`,
`rhca/dsl/shop.py`, `rhca/search/common.py`, `docs/current-method.md`, `docs/pce-r2.md`, `results/study.json.gz`.

## Names

- FARS uses `pce_current.MainPolicy`, derived from `pce2.policy.Responsive`. Its public identifier is `fars`.
- The design runs that produced the ten parameter vectors are the batch `rhca-adaptive-r2-ad7c8321`, code method
  `pce-r2` (`pce_current/deployment.json`, `pce2/panels.py:12`).

## Parameters (`pce2/policy.py:18-30`, `pce2/search.py:15-27`)

| Parameter | Role in the code | Bounds | Start | Deployed (index 4) |
|---|---|---|---|---|
| window | length of the two adjacent release windows (pressure, forecast) | 3..9 integer | 5 | 4 |
| forecast | number of forecast orders | 1..4 integer | 2 | 4 |
| capacity | weight of the clearance term in the layout cost | 0.05..3.0 | 0.4 | 0.62 |
| flow | weight of the projected flow time in the layout cost | 0.01..0.5 | 0.12 | 0.1 |
| buffer | due buffer as a fraction of the mean minimum route work | 0..0.35 | 0.1 | 0.2 |
| travel | weight of the relocation minutes in the layout cost | 0..0.4 | 0.08 | 0.1 |
| wait | voluntary waiting (deployment: 0) | 0..2.5 | 0.0 | 0.0 |
| width | number of shortlisted single-move plans | 6..14 integer | 10 | 13 |
| replace | same-event replacement (deployment: false) | true during search | true | false |
| urgency | ATC look-ahead parameter k | 0.8..4.0 | 2.0 | 1.9 |
| surge | gain of the pressure response | 0.1..1.5 | 0.6 | 0.95 |

## One decision of FARS (`pce2/policy.py:348-370`)

1. Jobs = released unfinished orders with their pending operations (operation id, stage, minimum work after it) and
   the ready time (finish of the operation in process, else now) (`rhca/dsl/rollout.py:32-56`). No jobs: empty action.
2. Intensity I = surge * pressure; capacity weight * (1 + I), travel weight / (1 + I), buffer / (1 + I)
   (`pce2/policy.py:355-361`).
3. Forecast orders from the recent releases (`pce2/policy.py:363`).
4. If a reconfiguration is feasible (minimum interval, coverage, an idle movable resource), choose a layout
   (`pce2/policy.py:364-367`), then dispatch on the chosen layout (`pce2/policy.py:370`). Moves and starts form one
   composite action, executed and checked by the simulator.

### Pressure (`pce2/policy.py:33-51`)

- 0 when fewer than window + 2 orders have been released.
- last = the latest `window` released orders, old = the `window` before them.
- distance = total-variation distance between the product mixes of last and old.
- prior = 2 H / |cells|, H = shop.horizon = mean over products of the minimum route work (`rhca/dsl/shop.py:126-128`).
- fast = (prior + now - first release of last) / (|last| + 1); slow = (prior + last release of old - first release of
  old) / (|old| + 1); rush = max(0, 1 - fast / slow).
- due = number of unfinished released orders with d_j - now < H.
- pressure = min(1, max(0, distance - 0.35) + rush + 0.4 min(1, due / K)), K = number of stages (`len(shop.cells)` is
  the number of stages, `rhca/dsl/shop.py:29-30`).

### Forecast (`pce2/policy.py:54-109`)

- No forecast when forecast = 0 (the ablation A1).
- rate = (n + 1) / (span of the recent window + 2 H / |cells|); when the previous window has at least two orders the
  rate is blended with the previous rate by inertia = 0.75 max(0, 1 - mix distance) min(rate ratio, inverse ratio),
  rate = (rate + inertia * previous rate) / (1 + inertia).
- gap = 1 / rate; forecast order i starts at max(now + 0.3 gap, last release + gap) + i gap.
- Product of each forecast order: greedy apportionment by weights (count in the recent window + inertia * count in the
  previous window + 0.45).
- Due date = start + allowance * minimum route work of the product, with allowance = median over the recent window of
  (d_j - a_j) / minimum route work; weight 1.
- Forecast orders enter the load estimates and the rollouts only; they are never dispatched and no future arrival is
  read (`docs/current-method.md` step 2; causality checks in `pce2/engine.py` replay with changed future orders).

### Loads (`pce2/policy.py:131-147`)

- Medium-term stage load: base work of every pending operation of the visible jobs divided by (1 + 0.35 i), i the
  position in the remaining route; plus 0.75 times the base work of the forecast orders; plus 1.5 times the mean
  route work of the last 12 released orders.
- Near-term stage load: base work divided by (1 + 2 i).

### Layout choice (`pce2/policy.py:149-283`)

- Candidates: single moves of an idle worker or robot to a legal target cell (from the simulator's masks). A move that
  would leave its source stage with almost no capacity (< 0.01) is skipped.
- speed of a cell = base time / duration of a reference product with the cell's staffing; stage capacity = sum of the
  speeds of its cells. gain = speed after - speed before (minus the source loss if source and target stage coincide).
- Medium-term score: load_s * gain / (cap_s (cap_s + gain)) * (0.35 + speed_cost_s / peak), minus the analogous
  loss at the source stage; near-term score uses the near-term load without the speed-cost factor; travel charge =
  trip * speed after / (cap_s + gain), subtracted with factors 0.6 and 0.35 (`pce2/policy.py:214-230`).
- Shortlist: alternate the best moves by the two scores until `width` plans plus the no-move plan; then up to three
  paired moves from the five best single moves of different resources (`pce2/policy.py:232-258`).
- Each plan is evaluated by a rollout of all visible and forecast jobs under the plan's layout with ATC look-ahead
  `urgency` and due buffer `buffer * H` (`pce2/policy.py:261-269`).
- cost = projected tardiness + flow * projected flow time + capacity * (0.6 max clearance + 0.4 mean clearance) +
  travel * relocation minutes; the plan of least cost is chosen (`pce2/policy.py:271-283`). Clearance time of a stage
  solves sum_i speed_i max(0, T - available_i) = load (`rhca/dsl/shop.py:160-184`).

### Dispatch (`pce2/policy.py:285-346`)

- Choices: (first pending operation of a ready job, idle compatible cell of its stage, duration d, slack = d_j - now -
  d - remaining minimum work).
- Sort by log d + max(0, slack) / (urgency * mean d), i.e. ATC with unit weights; take the first 8 as trials.
- Each trial is the committed prefix plus this start; a rollout continues greedily by ATC; choose the trial of least
  projected tardiness + 0.05 projected flow time. Commit it, drop the operation and the cell, repeat until no choice is
  left (`pce2/policy.py:302-346`). With wait = 0 the deferral branch never fires (`pce2/policy.py:329-342`).

### Rollout (`rhca/dsl/rollout.py:59-255`)

- Deterministic, event-driven greedy simulation of all visible and forecast jobs under a fixed layout. At each step the
  ATC index log(w / p) - slack+ / (k * mean p) is maximised over (waiting job, idle compatible cell); ties broken by
  due date, operation id and cell (`rhca/dsl/rollout.py:202-221`).
- Returns projected total tardiness with due buffer, sum w max(0, C - d + buffer), and flow time sum w (C - now)
  (`rhca/dsl/rollout.py:245-247`). The layout of a plan is fixed during its rollout; a plan's moves are first
  checked by the simulator's action validation and the target cell becomes available at now + relocation time
  (`rhca/dsl/shop.py:80-117`); the current layout counts busy cells and incoming resources
  (`rhca/dsl/shop.py:62-77`).

## Offline LLM-guided evolution (`pce2/search.py:163-287`)

The current implementation uses the retained generator settings. Search objectives below describe future runs.
The public results use the frozen choices and recorded budgets from the original design runs. The reduced panels
were not used to select those choices.

- Starting point: the start values (DEFAULT), evaluated on the development and validation cases
  (`pce2/search.py:166-172`).
- Fitness on the development cases (96 short cases): metrics overall, steady (D1), mix (D3), high load (rho 1.2), S,
  M, L means, excess = mean over cases of max(0, z - z of the start values) (`pce2/search.py:134-151`).
  score = 0.5 overall + 0.30 mix + 0.2 high_load + 0.15 excess (`pce2/search.py:154-160`).
- Generations: 3 (ROUNDS); in each, three selections with possible repeats from the archive: least score, least mix mean, least
  overall + 0.4 excess (`pce2/search.py:175-183`). Foci overall, mix, stability (`pce2/search.py:12`).
- Observation book: the unique members of the three best by score and the three parents, each with its parameter
  values and metric minutes (`pce2/search.py:184-187`).
- One LLM request per parent: system text = task description and design-case description + the instruction TASK;
  user packet = focus, generation, parent, observation book, bounds, slot count 3; output limit 16,384 tokens
  (`pce2/search.py:189-198`, `rhca/search/common.py:107, 136`).
- The instruction asks for exactly three distinct proposals in JSON, each changing some parameters of the parent within
  the bounds, at least one conservative and one exploratory, robust across sizes, demand changes and due dates, and not
  identifying instances (`pce2/search.py:28-58`).
- Validation of a proposal: slot in 0..2 and unique, known fields only, numeric within bounds, integer where required,
  different from the parent (`pce2/search.py:94-131`). Duplicates of earlier candidates are dropped
  (`pce2/search.py:215-219`).
- New candidates are evaluated on all development cases and added to the archive; survival = archive membership, the
  archive is never truncated (`pce2/search.py:220-222`).
- After the three generations: at least 6 distinct LLM candidates required (`pce2/search.py:240`); finalists = the nine
  best by score plus the best by overall, mix, S, M and L (at most 14) (`pce2/search.py:241-250`); finalists are
  evaluated on the 24 validation cases (excess relative to the start values on validation) and the output minimises
  0.4 development score + 0.6 validation score (`pce2/search.py:251-259`). The start values are not a finalist.
- LLM: DeepSeek-V4.1-Flash through the official `deepseek-flash` interface with thinking enabled and reasoning effort
  High (`docs/pce-r2.md` Offline design, AGENTS.md). Budget caps per run 80 calls, 3.2 million output tokens,
  400,000 simulated orders (`docs/pce-r2.md`, `docs/protocol.md` section 5).
- Actual use per formal run (`results/study.json.gz` design_usage.formal): 9 calls in each of the 10 runs; output
  tokens mean 38,255 (31,040 to 46,080); simulated orders mean 146,272 (140,328 to 151,884). Pilot: 9 calls, mean
  39,965 tokens, 149,573 orders.
- During the search `replace` must be true (`pce2/search.py:125-127`) and `wait` may be positive; the deployed
  scheduler and all reported evaluations set replace = false and wait = 0 (`pce_current/policy.py:13-15`,
  `docs/current-method.md`). Deployment index 4 was chosen by the original development and validation objective
  (`pce_current/deployment.json` criterion); rankings use all ten designs with equal weight.
- The evaluated designs in `results/formal-designs.csv` carry source `study` (8) or `supplement` (2): the trajectory of
  the replacement-off evaluation comes from the study or from a CPU supplement run of the same frozen parameters
  (`pce_current/supplement.py:1`). Both are the same ten design runs.

## Ablations (`pce_ablation/policy.py:11-43`, `docs/current-ablation.md`)

- A0 = FARS. A1 forecast = 0 (no forecast orders). A2 surge = 0 (no pressure adaptation). A3 capacity = 0 (no
  clearance term). A4 no rollouts: every rollout returns (0, 0), so layouts are compared by clearance and travel only
  and dispatch takes the first feasible start in ATC order.
- A1 to A4 each intervene on one online mechanism in each frozen program.
- A5 draws bounded integer and real parameters independently and uniformly. For each of the ten design pairs,
  the simulation budget matches the observed FARS charge. The archive contains the sampler seed, number of draws,
  shortlist, winner and parameters. A5 used zero LLM calls. See `pce_ablation/design.py` and `results/ablation/random-search.json`.

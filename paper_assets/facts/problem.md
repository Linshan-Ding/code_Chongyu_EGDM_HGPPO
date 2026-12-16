# Facts: problem and decision process (Sections III and S1)

Verified against commit 8785969 of the code repository. Files read: `docs/benchmark.md`, `configs/benchmark.yaml`,
`configs/instance.yaml`, `configs/simulator.yaml`, `configs/calibration.json`, `rhca/problem/generator.py`,
`rhca/sim/masks.py`, `rhca/sim/env.py`, `rhca/episode.py`, `rhca/dsl/shop.py`. Every item names the file it was read
from. The simulator, the feasibility checks and the generator were migrated unchanged from the first study and are
locked by golden tests to 1e-8 (`docs/benchmark.md` section 2, `tests/golden/`).

## System

- Stages are fixed and ordered. Each cell belongs to one stage and stages have 1 to 3 parallel cells; at least 30% of
  the stages have two or more cells (`docs/benchmark.md` 3.1, `configs/instance.yaml`).
- Product routes visit an increasing subset of stages covering 70% to 100% of the stages
  (`configs/instance.yaml:6` route_stage_coverage).
- A cell holds at most one worker and one robot. The executable mode of a cell is worker only (H), robot only (R) or
  both together (HR); HR requires a compatible pair (`rhca/sim/masks.py`, `docs/benchmark.md` section 2).
- Processing times: p_H = b / e_w, p_R = b / e_r, p_HR = gamma * min(p_H, p_R), with b ~ U[8, 25] min,
  e_w ~ U[0.80, 1.20], e_r ~ U[0.85, 1.30], gamma ~ U[0.65, 0.90] (`docs/benchmark.md` 3.1).
- Worker skill density 0.75 and robot capability density 0.65 (`configs/benchmark.yaml` skills); HR compatibility
  rate ~ U[0.70, 1.00] (`docs/benchmark.md` 3.1).
- Relocation times are resource-specific: U[1, 3] min between cells of the same stage, U[3, 8] min across stages,
  both multiplied by the relocation multiplier 0.5 or 2.0 (`docs/benchmark.md` 3.1, `configs/benchmark.yaml`
  relocation).
- Only an idle resource can relocate, and only into an idle target cell; a relocating resource is unavailable while
  moving and reserves its target cell; a cell with an incoming resource cannot start (`docs/benchmark.md` section 2).
- Minimum interval of 5 min between two reconfigurations (`rhca/sim/masks.py:117-119`,
  `configs/instance.yaml:63` minimum_dwell_time_minutes).
- Coverage rule: after a reconfiguration every stage keeps at least one cell with a legal configured staffing;
  resources in transit do not count; while an earlier relocation leaves a stage uncovered no new reconfiguration may
  start (`rhca/sim/masks.py:121-128, 239-246`, `configs/simulator.yaml:6`).
- Initial layout: load-balancing heuristic with random perturbation (`docs/benchmark.md` 3.1).
- No preemption; an episode ends when all orders are complete; an illegal action, a deadlock or more than 20,000
  events make the episode invalid (`docs/benchmark.md` section 2, `configs/simulator.yaml:9`).

## Orders, scenarios, load and due dates

- Orders arrive over time and are invisible before release (`rhca/sim/env.py:5`).
- Scenarios (`docs/benchmark.md` 3.2): D1 stationary Poisson arrivals with a uniform product mix; D3 dominant product
  (share 70%) switches at the middle of the order sequence; D4 arrival-rate multipliers 1.00, 1.75, 1.25 with change
  points at 33% and 67% of the sequence and the dominant product changing twice; D2 (unseen) arrival peak between 40%
  and 70% of the sequence at 1.5 to 2 times the rate; D5 (unseen) the middle 10% of the orders arrive at 3 times the
  rate with one dominant product.
- Load rho is the nominal utilisation of the bottleneck stage: mean arrival rate times the maximum over stages of the
  expected base work per order divided by the number of cells of the stage (`docs/benchmark.md` 3.3,
  `rhca/problem/generator.py:288, 712-714`). Levels 0.9 and 1.2 (`configs/calibration.json` chosen.loads). The
  nominal value assumes one resource of unit efficiency per cell, so rho above 1 is not an overload; under the
  reference rule the measured busiest-stage utilisation is lower (`docs/benchmark.md` 3.3).
- Due date d_j = a_j + kappa_j * W_v with W_v the minimum route work of the product (minimum over execution modes at
  each stage) and kappa_j ~ U[1.5, 1.9]; the tight part of the generalisation set uses U[1.1, 1.5]
  (`docs/benchmark.md` 3.4, `rhca/problem/generator.py:318-334`, `configs/calibration.json` chosen.due_factor,
  `configs/benchmark.yaml` tight_due_factor_shift -0.4).
- Every order weight is set to 1 when a case is read (`rhca/episode.py:54-55`); the objective is the case mean of
  max(0, C_j - d_j) in minutes (`rhca/episode.py:10, 35`).

## Decision process

- Decision events: order release, operation finish, relocation finish; simultaneous events are handled in one
  decision; the decision takes no simulated time (`docs/benchmark.md` section 1 and 2).
- An action is a composite of a reconfigure flag, resource assignments (resource, target cell) and operation starts on
  idle cells (`rhca/sim/masks.py:249-255`).
- Feasibility is a hard mask: qualification, cell capacity, idle relocation into an idle cell, minimum interval,
  coverage, start rules (`docs/benchmark.md` section 2 table, `rhca/sim/masks.py`).

## Instance sizes (`configs/benchmark.yaml:8-11`, `configs/calibration.json` chosen.short_orders)

| Size | Stages | Cells | Workers | Robots | Products | Orders (full) | Orders (short) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S | 4 | 7 | 5 | 4 | 3 | 35 | 14 |
| M | 6 | 12 | 8 | 7 | 5 | 80 | 32 |
| L | 8 | 18 | 12 | 10 | 8 | 160 | 40 |

Tiny shapes for the MILP bound: T1 2 stages, 3 cells, 2 workers, 2 robots, 2 products, 6 orders; T2 3 stages, 5 cells,
3 workers, 3 robots, 2 products, 6 orders; scenario D1; 3 cases per shape, load and relocation multiplier, 24 in all
(`configs/benchmark.yaml` tiny). The MILP knows all orders and omits some simulator constraints, so it is a lower bound
for any online policy, not the optimum of the simulated problem (`docs/protocol.md` 4.3).

## Positioning of the problem (kept from the earlier chain)

- Name in the paper: dynamic scheduling of reconfigurable human--robot collaborative assembly; after its first use, the
  RHCA scheduling problem.
- Defining attributes: (i) orders arrive dynamically and only released orders are observable; (ii) three execution
  modes H, R and HR with mode-dependent processing times; (iii) workers and robots are relocated between cells online,
  with resource-specific relocation times, a minimum interval and a coverage rule; (iv) relocation and operation starts
  are decided jointly in one composite action.
- The paper formulates the problem and releases the generator and all instances. It does not claim that the problem is
  new. The instances are synthetic; no plant data are used.
- Offline special case: with one stage, one cell, one worker and all orders released at time zero the model reduces to
  total tardiness on one machine, which is NP-hard (`du1990tardiness`).

### Verified neighbouring studies (records in `refs/crossref-records.json`)

| Key | What the title states |
|---|---|
| `casalino2021petri` | optimal scheduling of human--robot collaborative assembly operations with time Petri nets |
| `wang2024hrcflow` | flow shop scheduling with human--robot collaboration, joint chance-constrained programming |
| `li2027hrcfjsp` | multi-agent reinforcement learning for human--robot collaborative flexible job shop scheduling |
| `hu2025drcfjsp` | dynamic scheduling of a dual-resource constrained flexible job shop, deep reinforcement learning |
| `buckhorst2022lmas` | simultaneous scheduling and location problem of the line-less mobile assembly system |
| `yang2023reconfig` | real-time and concurrent optimization of scheduling and reconfiguration, dynamic reconfigurable flow shop, DRL |
| `li2025reconfig` | dynamic reconfigurable shop scheduling with batch processing and worker cooperation, multi-agent DRL |
| `zheng2025rmc` | dynamic scheduling of a flexible job shop with reconfigurable manufacturing cells and dynamic job arrivals, DRL |
| `li2027islands` | dynamic scheduling of human--robot collaborative assembly tasks in mobile assembly island systems |

No statement of the form "study X does not consider Y" is made about a single study.

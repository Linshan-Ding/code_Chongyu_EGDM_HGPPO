# Facts: problem and decision process (Sections III and S1)

Verified against commit 7c16454 of the code repository, with the cited files unchanged at 13b7419 and in the second study (`reproducibility/pce_inputs.py` recovers the original case registry). Every item names the file it was read from.

## System

- Stages are fixed and ordered. Each cell belongs to one stage and stages have 1 to 3 parallel cells; at least 30% of the stages have two or more cells (`configs/instance.yaml`, `data/generator.py:_sample_cells`).
- Product routes visit an increasing subset of stages covering 70% to 100% of the stages, and the product family covers every stage (`data/generator.py:_sample_product_routes`).
- A cell holds at most one worker and one robot (`configs/env.yaml` cell_capacity). The executable mode of a cell is worker only (H), robot only (R) or both together (HR); HR requires a compatible pair and a synchronous start (`configs/env.yaml` hr_requires_synchronous_start).
- Processing times: p_H = b / e_w, p_R = b / e_r, p_HR = gamma * min(p_H, p_R), with b ~ U[8, 25] min, e_w ~ U[0.80, 1.20], e_r ~ U[0.85, 1.30], gamma ~ U[0.65, 0.90] (`data/schema.py:98-122`, `configs/instance.yaml`).
- Worker skills and robot capabilities are Bernoulli with densities 0.75 and 0.65 in the formal study (`agent/formal/protocol.py:135-136`); HR compatibility rate ~ U[0.70, 1.00] (`configs/instance.yaml`).
- Relocation times are resource-specific: U[1, 3] min between cells of the same stage, U[3, 8] min across stages, both multiplied by the relocation multiplier (0.5 or 2.0 in the formal study) (`data/generator.py:_sample_relocation_matrix`).
- A relocating resource is unavailable while moving; relocation only when the resource is idle and only into an idle target cell; an incoming reservation blocks starts in the target cell (`configs/env.yaml` implementation_choices).
- Minimum dwell time 5 min between reconfigurations, measured from t = 0 for the initial layout (`configs/instance.yaml` minimum_dwell_time_minutes.training_default, `environment/masks.py:117-118`).
- After a reconfiguration every stage keeps at least one currently configured compatible worker or robot; resources in transit do not count (`configs/env.yaml` basic_coverage_rule).
- Initial layout: one anchor resource per stage plus load-balancing assignment with perturbation rate 0.15 (`data/generator.py:_initial_configuration`, `configs/instance.yaml`).
- No preemption (`configs/env.yaml` operation_preemption: false).

## Orders

- Arrivals are Poisson with base rate lambda = rho * min(|M|, |H| + |R|) / mean minimum route work (`data/generator.py:298-300`). rho is the load ratio (0.65 or 0.95).
- Scenario D1: stationary arrivals, uniform product mix. D3: dominant product switches from product 0 to product 1 at the middle of the order sequence, dominant share 0.70. D4: arrival-rate multipliers 1.00, 1.75, 1.25 and dominant products 0, 1, 2 over the three thirds of the order sequence (`data/generator.py:_sample_dynamic_orders`, `configs/instance.yaml`).
- Due date d_j = a_j + kappa_j * W_v, kappa_j ~ U[1.7, 2.1] (medium tightness), W_v the minimum route work content of the product (`data/generator.py:318-326`).
- The formal study sets every order weight to 1 (`agent/formal/simulation.py:63`), and the objective is the case mean of max(0, C_j - d_j) in minutes (`agent/formal/protocol.py:217-229`).
- Only released orders are observable (`configs/env.yaml` expose_unreleased_orders_to_policy: false).

## Decision process

- Decision events ORDER_ARRIVAL, OPERATION_FINISH, RELOCATION_FINISH; simultaneous events are batched before one decision; due dates are not decision events (`configs/env.yaml`).
- An action is a composite of a reconfigure flag, resource assignments (resource, target cell or -1 for unconfigured) and operation-cell starts (`environment/state.py`).
- Feasibility is a hard mask: stage-cell match, release, precedence, compatibility, cell capacity, unique use within one action, coverage after reconfiguration (`configs/env.yaml` action_constraints, `environment/masks.py`).
- An episode ends when every operation has completed; an event limit of 20,000 guards termination (`configs/scheduling.yaml`).

## Formal instance sizes (`agent/formal/protocol.py:27-31`)

| Size | Stages | Cells | Workers | Robots | Orders | Products |
|---|---:|---:|---:|---:|---:|---:|
| S | 4 | 7 | 5 | 4 | 35 | 3 |
| M | 6 | 12 | 8 | 7 | 80 | 5 |
| L | 8 | 18 | 12 | 10 | 160 | 8 |

Transfer panel: M with 50 orders and L with 100 orders (`agent/formal/protocol.py:178-182`).

## Positioning of the problem (added 2026-12-08, restructuring to equal weight of method and problem)

- Name in the paper: dynamic scheduling of reconfigurable human--robot collaborative assembly; after its first use, the RHCA scheduling problem.
- Defining attributes, all read from the items above: (i) orders arrive dynamically and only released orders are observable; (ii) three execution modes H, R and HR with mode-dependent processing times; (iii) workers and robots are relocated between cells online, with resource-specific relocation times, a dwell time and a coverage rule; (iv) relocation and operation starts are decided jointly in one composite action.
- Claim wording. The paper formulates the problem (constraint model, semi-Markov decision process) and releases the generator and all instances. It does not claim that the problem is new or studied for the first time: close studies exist (below). The gap is stated once with "to our knowledge" and concerns the method side, namely that the automated design of readable scheduling programs has not been applied to a system with these attributes.
- The instances are synthetic. They are drawn by the generator of `data/generator.py` with the parameters of Supplementary Table S1; no plant data are used. Sections III-A and VI say so.
- Offline special case. With one stage, one cell, one worker and all orders released at time zero, the model reduces to minimizing total tardiness on one machine, which is NP-hard (Du and Leung 1990, `du1990tardiness`). Mean tardiness and total tardiness differ by the factor 1/|J|. Processing times and due dates are data of the model, so every single-machine instance is an instance of the model.

### Verified neighbouring studies (records in `refs/crossref-records.json`, batch4)

What the paper says about each study is limited to what its verified title states, because the abstracts of several of them could not be retrieved.

| Key | What the title states |
|---|---|
| `casalino2021petri` | optimal scheduling of human--robot collaborative assembly operations with time Petri nets |
| `wang2024hrcflow` | flow shop scheduling with human--robot collaboration, joint chance-constrained programming |
| `li2027hrcfjsp` | multi-agent reinforcement learning for human--robot collaborative flexible job shop scheduling |
| `hu2025drcfjsp` | dynamic scheduling of a dual-resource constrained flexible job shop, deep reinforcement learning |
| `buckhorst2022lmas` | simultaneous scheduling and location problem of the line-less mobile assembly system |
| `yang2023reconfig` | real-time and concurrent optimization of scheduling and reconfiguration, dynamic reconfigurable flow shop, deep reinforcement learning |
| `li2025reconfig` | dynamic reconfigurable shop scheduling with batch processing and worker cooperation, multi-agent deep reinforcement learning |
| `zheng2025rmc` | dynamic scheduling of a flexible job shop with reconfigurable manufacturing cells and dynamic job arrivals, deep reinforcement learning |
| `li2027islands` | dynamic scheduling of human--robot collaborative assembly tasks in mobile assembly island systems, neurodynamic and reinforcement learning (closest study) |

- No statement of the form "study X does not consider Y" is made about a single study. Table I marks only what a title states or implies.

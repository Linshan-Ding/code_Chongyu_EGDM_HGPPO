# Task

You design an online scheduling program for a human-robot collaborative assembly flow shop.

Shop. Orders arrive over time and are unknown before their release. Every order has a product type and a due date. An order visits the stages of its product route in sequence; at each stage any one cell of that stage can process it. A cell processes one operation at a time, and only while it holds a worker, a robot, or both. The processing time depends on the product, the stage and the worker and robot in the cell; a worker and a robot together are fastest. Workers and robots can be relocated between the cells they are qualified for. A relocation takes travel time, during which the resource is unavailable.

Decisions. At every event (an order release, an operation completion, the end of a relocation) the program may relocate resources, and it starts waiting operations on idle cells.

Objective. The mean tardiness of the orders in minutes, max(0, completion - due), with equal order weights. Lower is better.

Information. Only released orders and the current shop state are observable. A program cannot read future orders, case names or random seeds.

# Program language

A program is a JSON object: a leaf, or a switch node

    {"switch": <condition>, "then": <program>, "else": <program>}

At every event the condition is evaluated on the state features. The "then" branch acts if the value is positive, the "else" branch otherwise. A program has at most 16 leaves and at most 12 nested switches.

A leaf has the following fields. All except `projection` are required.

- `generators`: list of layout generators chosen from `forecast`, `short_forecast`, `long_forecast`, `weighted_forecast`, `visible`, `urgent`, without repetition. Each proposes one candidate resource layout: up to two relocations that shorten the stage clearance times for a workload estimate. `forecast` uses the released work plus the arrivals expected within one route time; `short_forecast` and `long_forecast` use 0.25 and 2.5 route times; `visible` uses released work only; `urgent` weights released work by due-date pressure; `weighted_forecast` shifts the forecast towards urgent work.
- `width`: integer 0 to 8. Number of single-relocation neighbours of the current layout that are added as candidates. A stored program lists the generator `neighbors` when `width` is positive; it is added and removed automatically.
- `pairs`: boolean. Also adds up to three two-relocation candidates built from the best neighbours. Requires `width` >= 2.
- `gate`: expression over `n`, `q`, `late`, `transit`. Relocation is considered at an event only if the value is positive. `"1"` always considers it.
- `layout`: expression over `z`, `flow`, `clear`, `bottle`, `travel`, `moves`, `keep`, `n`, `late`. It is the price of a candidate layout. The cheapest candidate is taken if it is cheaper than the default candidate by more than `margin`; otherwise the default candidate is taken. The default candidate is the layout of the first forecast-type generator in the list, or the current layout if the list has none. `"0"` skips the comparison and takes the default candidate.
- `margin`: number from 0 to 1.
- `dispatch`: expression over `atc`, `wspt`, `weight`, `p`, `tail`, `slack`, `relp`. It is the priority of starting a waiting operation on an idle cell; the highest value starts first.
- `projection`: optional object with `arrivals` (0, 1, 2 or 3), `starts` (0, 2, 4 or 8) and `buffer` (0, 0.1, 0.25 or 0.5). `arrivals` is the number of anticipated future orders added to the look-ahead simulation. `starts` is the number of top-ranked operation starts that are compared by look-ahead simulation before one is taken; 0 takes the top-ranked start. `buffer` is a safety margin added to projected lateness, in route times. Missing entries are 0.

Expressions use the listed variables, numeric constants with absolute value at most 100, the operators `+ - * /`, and the functions `min(a, b)`, `max(a, b)`, `abs(a)` and `log1p(a)`. An expression has at most 300 characters and at most about 20 variables and constants.

Variables. One route time is the mean minimum processing time of a complete route. Times are divided by it unless stated otherwise.

- gate: `n` number of unfinished released orders; `q` waiting operations per cell; `late` share of unfinished orders that are past due; `transit` share of resources that are relocating.
- layout: `z`, `flow`, `clear` and `bottle` are differences between the candidate and the default candidate. `z` is the projected total tardiness of the released orders in a look-ahead simulation that completes them under the candidate layout; `flow` is their projected total remaining time to completion; `clear` is the mean and `bottle` the maximum stage clearance time. `travel` is the total travel time of the candidate's relocations, `moves` their number, `keep` is 1 if the candidate keeps the current layout and 0 otherwise; `n` and `late` are as in gate.
- dispatch: `wspt` = log(weight / processing time); `atc` = `wspt` - max(0, slack time) / (k x mean processing time of the startable operations), the apparent-tardiness-cost priority; `weight` is 1 for every order; `p` processing time; `tail` remaining minimum route time after this operation; `slack` = due - now - processing time - remaining route time; `relp` = processing time / mean processing time of the startable operations.
- state features (switch conditions): four are fixed per case at its first event: `allowance` mean (due - release) / minimum route time of the first orders; `initial_slowdown` mean route time under the initial layout / minimum route time; `route_spread` mean (longest stage time / mean stage time); `stages` number of stages. Six describe the current state: `backlog` number of unfinished released orders; `queue` waiting operations per cell; `late` share of unfinished orders past due; `urgent` share of unfinished orders due within one route time; `concentration` share of waiting operations at the busiest stage; `transit` share of resources that are relocating.

The public starting program is the leaf

    {"generators": ["forecast", "visible", "urgent"], "width": 0, "pairs": false, "gate": "1", "layout": "z", "margin": 0.05, "dispatch": "atc"}

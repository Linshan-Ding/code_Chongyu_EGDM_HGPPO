# Facts: scheduling programs and PCE (Section IV, S2, S3)

The program language, the edit generation and the evaluation stages are those of the first study (see
`paper_assets/formal-v4/facts/method.md`, verified against commit 7c16454). The paper method is the second-study arm
`pce-incumbent-only`; the items below record what differs and how the three arms are implemented.

## Arms of the second study (`agent/formal/protocol.py` PCE_ARMS, `agent/formal/evolution.py:488-530,740-800`)

- PCE = `pce-incumbent-only`: every compiled edit yields U and H = {switch: condition, then: U, else: incumbent};
  H is eligible iff its pooled A+B difference to the incumbent is below -eps (`confirmation.py:80-120`,
  `evolution.py:773`, require_matched = False). Delta(H,U) is computed and recorded but not used for eligibility.
- PCE-T = `fixed-pooled`: H must also beat U on the pooled A+B cases, and in promotion H must also beat U
  (`confirmation.py:114,156-158`, require_matched = True).
- PCE-U = `pce-u-only`: only U is compiled (`evolution.py:500,525`, u_only=True).
- Discovery (`confirmation.py:39-50`): every valid candidate is compared with the incumbent on 4 discovery cases;
  an edit is ranked by the minimum over its versions of the mean paired difference; the best `confirmation_count`
  = 1 edit is forwarded (default allocation breadth: 4 slots, 1 confirmed edit).
- Confirmation (`confirmation.py:53-120`): pooled rule = case-weighted mean of panels A and B (4 + 4 cases with 8, 16
  or 24 orders for S, M, L) below -eps = 1e-8.
- Nomination (`confirmation.py:128-138`): the lineup starts with the incumbent; each eligible program (ranked by
  pooled difference, then key) joins with its matched U when it is an H, as long as the lineup needs at most 6
  promotion episodes (3 programs x 2 full-size cases).
- Promotion (`confirmation.py:142-178`): a nominee passes iff its paired difference to the incumbent on the 2
  promotion cases is below -eps (PCE-T: and to U); the winner is min((mean, key)) over the passing nominees, so a
  tie in mean is broken by the program hash.
- Population (`evolution.py:629-634`): the first 6 distinct available programs of [new incumbent, eligible,
  previous members]. Archive: the cold program and every program that entered the population.
- Freeze (`agent/formal/selection.py:61-120`): lowest mean on the 144 selection cases, ties to the shorter program,
  then the hash; per run and per method over the union of its three runs.

## Switch semantics

- A switch evaluates its condition over the first-observation features (allowance, initial_slowdown, route_spread,
  stages; `agent/paper/committed_planner.py:18-41`) and the visible features (backlog, queue, late, urgent,
  concentration, transit; `agent/paper/guarded_program.py:146-156`) at every decision; a value > 0 runs the first
  child (`agent/design/programs.py:226-236`).
- route_spread is the mean over the first released orders of max/mean of the stage times, hence >= 1; late and
  urgent are shares in [0, 1]; queue is the number of READY operations per cell; transit is the share of resources
  that are relocating.

## Deployed program (`outputs/manuscript/deployment.json`, solver a604d4ed...)

- [A24] The deployed program switches on g - urgent, g and g + route_spread with g = queue + transit - late.
- [A25] Every leaf relocates at every event, prices layouts by z, dispatches by ATC with margin 0.05 and anticipates no arrivals.
- [A26] The deployed program tries more starts and wider relocation neighborhoods as g rises.
- Seven switches and eight leaves; leaves 110, 10x and 010 are unreachable because c1 > 0 implies c2 > 0 and
  c2 > 0 implies c3 > 0; leaf 000 requires route_spread = 1, queue = 0, transit = 0 and late = 1 at once.
  Effective regimes: g > urgent (width 4, 8 starts, buffer 0.25), 0 < g <= urgent (width 3, 8 starts, buffer 0.5),
  g <= 0 (width 3, 2 starts, buffer 0.5).

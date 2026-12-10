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
- Size rule of a pair (`agent/design/framework_edits.py`, `compile_pair`): U is the incumbent with the edited leaf,
  or the edited leaf alone for a rewrite. A program holds at most 12 leaves and H holds the leaves of U and of the
  incumbent, so when the incumbent with the edited leaf and the incumbent together exceed 12 leaves (an incumbent of
  more than six leaves), U itself becomes the edited leaf alone and H = {switch: condition, then: edited leaf, else:
  incumbent}. An incumbent of 12 leaves is not edited. PCE-U returns U before this rule and never applies it.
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

## Agents, micro-population and round budget (`agent/formal/design_client.py`, `agent/formal/evolution.py:59,213-232,433-541`, `agent/formal/protocol.py:39-45`, `agent/formal/outer.py`)

- An agent of the paper is one role of the inner LLM (DeepSeek-V4.1-Flash, thinking enabled, high reasoning effort):
  a request with its own instruction, input packet and output-token cap. `ROLES` names three requests, diagnosis,
  design and repair. The paper counts two agents, because the repair request reuses the design instruction and only
  returns the slots that failed to compile.
- Diagnosis agent: reads the slot tasks (operator, parent and donor programs with their ideas and the editable leaf)
  and the development evidence, that is, the incumbent, the population members (round, idea, number of editable
  leaves) and the feedback of the last four rounds (compile rate, valid and eligible counts, best discovery
  difference, share of children that repeat the incumbent, panel disagreement, differences on panels A and B,
  promotion difference and change). It writes one hypothesis of at most 400 characters, at most 2,200 output tokens.
- Design agent: reads the same packet plus the hypothesis and the legal grammar, variables and bounds, and writes one
  edit with a condition per slot, at most 7,800 output tokens. One further request of at most 7,800 tokens repairs
  the slots that failed. The default slots are local, crossover, rewrite and transfer. A crossover slot without a
  donor asks for an exploration edit (`_contracts`), which happens while the population holds one program.
- [A41] Both studies registered the same limits per round (3 calls, 17,800 output tokens, 64 candidate and 6 promotion episodes) and started every run from the same cold program.
- [A42] The population holds at most six programs under PCE and its variants and at most three under the EoH and EvoDR adaptations.
- [A43] Every LLM-based design method sends a diagnosis and a design request in every round and repairs failed edits with the design instruction, within the same output-token caps for PCE-T, EoH and EvoDR.
- [A44] Every round of PCE called both agents, and no round made more than three calls or simulated more than 60 candidate episodes.
- Fallback (`evolution._generate`): a diagnosis reply without a valid hypothesis, that is, a reply cut at its cap or a
  text outside 1 to 400 characters, sets the hypothesis to None with the error "No valid diagnosis hypothesis in the
  reply". The design request is still sent and carries the empty hypothesis. Every request is a single message
  (`design_client.request_inner`), so the agents hold no conversation. The output caps include the reasoning tokens
  of the model (claim A66 in `results.md`).
- Roles of the population members: every edit starts from the incumbent (default parent rule `incumbent`), the donor
  of the crossover slot is the first other member (donor rule `recent-best`), and all members are listed in the
  evidence. Selection acts through the paired tests against the incumbent, not within the population.
- The outer LLM of the first study (gpt-6.2-sol) is not part of PCE. No experiment removes the diagnosis agent or
  varies the population size, so neither feature is credited with the gains.
- Round cases (`protocol.py:153-166`): every round of every run has its own 4 + 4 + 4 + 2 cases; discovery and
  confirmation cases hold 8, 16 or 24 orders, promotion cases are full size.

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

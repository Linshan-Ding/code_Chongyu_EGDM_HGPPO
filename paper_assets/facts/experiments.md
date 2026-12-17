# Facts: experimental design (Sections V-A, S1, S3, S4 and S5)

Verified against commit 8785969 of the code repository. Files read: `pce2/panels.py`, `pce2/search.py`,
`pce_rework/panels.py`, `rhca/study/benchmark.py`, `configs/benchmark.yaml`, `configs/calibration.json`,
`docs/protocol.md`, `docs/pce-rework.md`, `docs/pce-r2.md`, `docs/pce-r2-fairness.md`, `docs/current-method.md`,
`docs/current-ablation.md`, `results/RESULTS.md`, `results/*.csv`, `results/study.json.gz`,
`results/ablation/RESULTS.md`, `results/ablation/*.csv`.

## Design-time cases (`configs/benchmark.yaml` panels, `rhca/study/benchmark.py:99-135`)

- 36 configurations: size S, M, L x scenario D1, D3, D4 x load 0.9, 1.2 x relocation multiplier 0.5, 2.0.
- Development: 4 short cases per configuration, 144 cases, 14/32/40 orders for S/M/L. Validation: 1 full case per
  configuration, 36 cases. Tuning (rules only): 36 cases.
- Calibration used rule baselines only: loads 0.9 and 1.2, due factor U[1.5, 1.9], reference rule Urgent-ATC with
  k = 4, short-case lengths 14/32/40 (`configs/calibration.json` chosen); tardy shares at the two loads 29.3% and
  53.6% (`docs/benchmark.md` section 5).

## Test sets of the formal stage (`pce2/panels.py:20-46`)

- Seeds from the namespace `rhca-v2/adaptive/reserved-final`, disjoint from every earlier panel, design pool and the
  R1 holdout (`pce2/panels.py:22, 76-83`; 468 new seeds for pilot and formal together).
- main: 4 cases per configuration, 144 cases (2n with n = 2).
- D4: the 48 D4 cases of main plus 48 extra D4 cases (part `stress`), 96 cases.
- generalisation: 2 cases per configuration of the old generalisation panel: unseen D2 and D5 with the main due
  factor (24 configurations x 2 = 48 cases) and tight due factor U[1.1, 1.5] on D1, D3, D4 (36 x 2 = 72 cases), 120.
- Distinct cases 144 + 48 + 120 = 312; 104 per size. Without the 48 extra D4 cases: 144 + 120 = 264; 88 per size.
- Reporting (author's decision of 2026-12-17): the main text reports main and generalisation; the D4 endpoint is
  reported in Supplementary Section S5. The Holm families below keep all three endpoints.
- Pilot stage: the same construction with n = 1: main 72, D4 48 (24 shared), generalisation 60; 156 distinct cases.

## Evaluated designs (`pce2/panels.py:13-15`, `docs/pce-r2.md`)

- FARS: 5 pilot and 10 formal design runs with seeds `seed_for("rhca-v2/adaptive/<revision>/<phase>/design/<i>")`
  (`pce2/panels.py:49-52`). Every reported evaluation uses replace = false and wait = 0.
- Six compared methods, frozen programs re-simulated on the same cases (no new design runs for them):
  `pce-revised` 10, `pce-random-cases` 10, `eoh` 10, `random-edits` 10, `gphh-10x` 5, `pce-single-agent` 5; every
  replicate of each method is included (`pce2/panels.py:14-15, 55-73`).
- What they are (`docs/protocol.md` 4.1-4.4, `docs/pce-rework.md`): all evolve programs of the program language
  (`docs/dsl.md`) from the same public starting program, on the same development and validation cases.
  - PCE: an LLM diagnosis agent and a design agent propose six typed edits per round; each edit is compiled into an
    unconditional child U and a conditional child H; paired sequential evaluation; promotion by a one-sided sign-flip
    test at 0.10; population cap 6. `pce-random-cases` draws the cases of H at random instead of by condition
    switching; `pce-single-agent` has no separate diagnosis agent.
  - `pce-revised` (R1): designed after the first results were known; starts from the public program and 8 preset
    combinations; 4 rounds of 4 independent LLM requests with 4 edits each (16 requests) plus up to 4 crossover or
    random mutations per round; output a single program or a portfolio of up to three programs with switches on
    observable signals.
  - EoH (Liu et al., ICML 2024): population 4, operators E1, E2, M1, M2, M3 four times each per generation.
  - random edits: the PCE loop with edits from a random generator, no LLM, run until the simulation budget is spent.
  - GPHH-10x: strongly typed tree genetic programming (Nguyen, Mei and Zhang 2017 framework), population 200 for the
    10x budget (40 at 1x), elitism 2, tournament 4, crossover 0.80, mutation 0.15, new batch of 12 short cases per
    generation, final choice on validation; no LLM; ten times the simulation budget.
- Why these six (descriptive, from the old confirmatory means in `results/historical-designs.csv`): R1 and, of the 17
  methods of the pre-registered study, the two strongest PCE variants (random cases 12.692, single agent 12.907), the
  strongest external LLM method (EoH 12.880), the strongest method without an LLM (random edits 12.744) and GPHH with
  ten times the simulation budget. The selection rule itself is not written in the code; the paper states the list.
- LLM of the PCE family, R1 and EoH: DeepSeek-V4.1-Flash High in the re-run batch of 2026-12-12 (AGENTS.md,
  `docs/protocol.md` section 5); the same model as the FARS design runs.
- Budget caps per design run: 80 calls, 3.2 million output tokens, 400,000 simulated orders; methods without an LLM are
  limited by simulated orders only, GPHH-10x by ten times as many (`docs/protocol.md` section 5).

## Pilot criterion (`pce2/panels.py:92`; reported in Supplementary Section S5-D)

- All five pilot designs complete and verified; on each endpoint the mean strictly below the best of the six control
  means and at least 3 of 5 designs below that best mean. Checked retrospectively for FARS: main 5/5, D4 1/5,
  generalisation 5/5; D4 pilot mean 18.846 vs R1 18.476 (`docs/current-method.md`, `results/pilot-ranking.csv`).
- The criterion was passed by the replacement-enabled scheduler R2; the current FARS was fixed afterwards, so the
  formal comparison is retrospective (`docs/current-method.md`).

## Statistics (`pce2/panels.py:93`, `results/formal-contrasts.csv`, `results/ablation/RESULTS.md`)

- Unit = design run; per design the mean over the cases of an endpoint.
- Main comparison: two-sided exact Mann-Whitney test on design means; Holm adjustment over 18 tests (3 endpoints x 6
  controls); Vargha-Delaney A12; difference of means with a two-level bootstrap (designs and cases within
  configuration, cases shared by the two methods), 20,000 resamples; case wins, ties and losses of the design-averaged
  case values.
- Ablation: paired by design; per design the mean of the case differences; exact sign-flip test over the 2^10 = 1,024
  sign vectors; Holm over 12 tests (4 arms x 3 endpoints); two-level bootstrap (`results/ablation/RESULTS.md`).
- Every test is exploratory; the adjustment does not cover the selection of FARS after the results were seen
  (`results/formal-contrasts.csv` column exploratory = True, `docs/current-method.md`).

## Audits (`results/formal-actions.csv`, `docs/current-method.md`, `docs/pce-r2-fairness.md`)

- 3,120 FARS trajectories and 15,600 control trajectories on the 312 cases: no same-event replacement of a worker or a
  robot; FARS deferral count 0 on all panels; controls continue dispatching while a legal start exists.
- All methods share the simulator, objective, order visibility and all constraints; the simulator accepts the same
  actions for every method in the same state. The policy spaces are not nested: the program language has switches
  and priority expressions, FARS has its own move enumeration (`docs/pce-r2-fairness.md` Conclusion).
- Every recorded action sequence is replayed through the simulator, and prefixes are checked to be unchanged when
  future orders are altered (`docs/pce-r2.md`, `pce2/panels.py:128-131`).

## Historical panels (`results/historical-designs.csv`, `results/historical-cases.csv`)

- old-confirmatory 144, old-generalisation 60, old-tiny 24 cases of the pre-registered study; 17 automated design
  methods, R1, FARS and four rules. These panels were seen before FARS existed; descriptive only.

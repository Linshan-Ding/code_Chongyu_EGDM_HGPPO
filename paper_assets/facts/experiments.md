# FARS experiments and data sources

## Cases

The current generator combines three sizes (S, M, L), two demand patterns (D1, D3), two loads (0.9, 1.2) and two
relocation multipliers (0.5, 2.0). This gives 24 configurations. The development panel contains four short cases
per configuration. The validation and tuning panels each contain one full case per configuration. The load and due
date settings are inherited. The rule grid was evaluated again on the retained tuning panel.

The formal comparison in `results/study.json.gz` uses 192 distinct cases, 64 per size. The main set has four
replicates per configuration. The generalization set has 48 cases under unseen demand patterns D2 and D5 and
48 under tighter due dates on D1 and D3. Its due factor ranges from 1.1 to 1.5 for tight due dates and from
1.5 to 1.9 for unseen demand. The pilot uses separate seeds and half the formal counts.

The policies were selected before this retrospective change in reporting scope. Preserve the original design
costs. Do not infer them by multiplying the current panel sizes by the number of search candidates.

## Provenance of the design runs (`pce_ablation/design.py`, `docs/current-ablation.md`)

- Every design run (FARS, the six compared methods, A5) used the original design sets: 144 short development cases
  and 36 full validation cases. These sets included a third arrival scenario, which the benchmark, the panels and the
  manuscript no longer contain. One evaluation on the original development set simulates 4,128 orders and one on the
  original validation set 3,300 (`DEVELOPMENT_ORDERS`, `VALIDATION_ORDERS`).
- In those runs the second score term, the second parent criterion, the finalist list and the second focus used the
  mean on that scenario. The current `pce2/search.py` uses the D3 mean (`mix`) in the same places. No design run was
  repeated, so the evolved parameters and the recorded budgets are those of the original runs.
- A5 charge per pair: (n + 1) x 4,128 + (k + 1) x 3,300 simulated orders, equal to the FARS run of the pair. Over the
  ten pairs n is 25 to 27 and k is 9 or 10; candidate 0 is the start values, and the winner minimises 0.4 development
  plus 0.6 validation score on the original records (`paper_assets/derived/random-search.csv`). These scoring matrices
  are not released. The released files regenerate every draw, check every budget and selected vector and replay
  every test episode.
- The rule settings come from the original tuning cases and were kept. On the 24 current tuning cases each saved
  setting is still the best of its grid except Fixed-ATC, whose best grid point (ATC k = 2) is 0.017 min lower
  (`paper_assets/derived/rules.csv`, claim A22).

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
- The comparator list is inherited. No method was added to or removed from the six baselines on the basis of the revised results.
- LLM of the PCE family, R1 and EoH: DeepSeek-V4.1-Flash High in the re-run batch of 2026-12-12 (AGENTS.md,
  `docs/protocol.md` section 5); the same model as the FARS design runs.
- Budget caps per design run: 80 calls, 3.2 million output tokens, 400,000 simulated orders; methods without an LLM are
  limited by simulated orders only, GPHH-10x by ten times as many (`docs/protocol.md` section 5).

## Statistical units

A case score averages tardiness in minutes across its orders. An independent design averages the case scores
within the test set. Each design has the same weight. The 12 FARS comparisons use two-sided exact Mann–Whitney
tests over design means with Holm correction. Pointwise intervals use 20,000 bootstrap samples of designs and
paired cases within strata. Intervals and rank tests target different statistics.

A1 to A4 share the corresponding FARS program. A5 pairs by actual simulation budget. The ten ablation contrasts
use exact two-sided sign flips over the ten paired design means with a separate Holm correction. Unseen demand
and tight deadlines are descriptive subgroups only. Selection of policy and case scope followed inspection of
results. No correction accounts for this selection.

## Coverage

The formal archive contains 1,920 FARS and 9,600 baseline trajectories. The A5 selection log accounts for 262
random draws and 93 finalists. The two stages also evaluated the starting parameters. The combined charge
matches the FARS total of 1,462,716 simulated orders.

Historical panels have 96 test cases, 48 generalization cases and 24 tiny cases. Historical methods and eight
prior PCE ablations are listed separately in [the ablation notes](../../docs/current-ablation.md). The R1 holdout
has 96 cases. Checkpoint trajectories use case scores from the retained historical test set.

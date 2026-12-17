# Facts: results (Sections V-B to V-G, VI, S2 and S4 to S7)

Verified against commit 8785969 of the code repository. Every number of these claims is computed by
`paper_assets/scripts/derive.py` from the released files (`results/study.json.gz`, `results/*.csv`,
`results/ablation/*`, `configs/tiny_bounds.json`) and printed by `paper_assets/scripts/make_tables.py`, which asserts
each tagged claim below. Numbers that come from the repository documentation alone are listed at the end, with the
document that states them. The derivation and every assertion were run again on 2026-12-17, after the author's decision
to report the D4 set in the supplement only; the released files and the numbers did not change.

Where the D4 set is reported since that decision: every claim on the D4 set (A1 for D4, A1b, A1d, A3, A3b, A12g for
D4, A12h, the D4 rows of A10 to A11b, A13) is stated in Supplementary Section S5 with Table S11 and Fig. S1. The main
text keeps the claims on the main and generalisation sets and states no result of the D4 set (author's decision of
2026-12-17: "删去只留指引").

## Test sets and comparison (Sections V-A, V-B and S5, Tables II, IV, V, S6, S7 and S11, Figs. 3, 4 and S1)

- [A0] The test sets hold 144 main cases, 96 D4 cases (48 shared with the main set), 120 generalization cases
  (48 unseen, 72 tight), 312 distinct cases in all with 104 per size. The main and generalization sets hold 264
  distinct cases with 88 per size. Source: `derived/summary.json` (`cases_all_sets`, `cases_main_text`).
- [A0c] The cases cover 36 configurations of size, scenario, load and relocation multiplier.
- [A1] FARS has the lowest mean of the seven methods on the main, D4 and generalization sets (13.066, 20.806,
  19.436 min). Source: `derived/ranking.csv`.
- [A1b] On the 48 extra D4 cases, FARS has the highest mean of the seven methods (20.624 against 19.840 min for
  PCE-RC). Source: `derived/ranking.csv`, part `stress`.
- [A1d] On the 48 D4 cases of the main set, FARS has the lowest mean of the seven methods (20.987 against 22.251 min
  for PCE-RC), and this mean equals the scenario-D4 level of `derived/factors.csv`. Source: `derived/ranking.csv`,
  part `shared`.
- [A1c] FARS is lowest on both parts of the generalization set, with the larger margin on the tight part (3.9%
  against 1.3%).
- [A2] Main set: every contrast is significant after Holm's adjustment over 18 tests, with every bootstrap interval
  below zero. Source: `derived/contrasts.csv`.
- [A3] D4 set: no contrast is significant (smallest adjusted p 0.38).
- [A3b] D4 set: every difference is negative, and every bootstrap interval includes zero.
- [A4] Generalization set: significant against EoH, RE and GPHH-10x only.
- [A5] Wins exceed losses against every compared method on every set. [A5b] No case is tied.
- [A6] Cases with a mean of at least 30 min under the best compared method have a median ratio just below one (0.99
  on the main set); cases of 1 to 30 min have the lower median ratio (0.86). Source: `derived/case-differences.csv`.
- [A12f] Main set: the best run of FARS is below every run of the compared methods, and every compared method has a
  run below the worst run of FARS.
- [A12g] D4 and generalization sets: the best single run of some compared method is below the best run of FARS.
- [A12h] The runs of every compared method vary more on the D4 set than on the main set.
- D4 set, cases by tardiness: cases of at least 30 min under PCE-RC carry 63.3% of its total tardiness with a median
  ratio of 0.99; cases of 1 to 30 min have a median ratio of 0.92. Over the main and generalization sets the smallest
  such share is 52.9%. Source: `derived/case-differences.csv`.

## Factors and schedules (Section V-C, Fig. 5, Tables S8 and S9)

- [A7] FARS has the lowest main-set mean at every level of size, scenario, load and relocation multiplier.
- [A7b] The margin over the best compared method is larger at eta = 2.0 than at 0.5, and larger in minutes at the high
  load. Source: `derived/factors.csv`.
- [A8] FARS reconfigures more often per episode than every compared method (82.1 against 48.4 to 72.7).
- [A9] FARS has the lowest share of tardy main-set orders (32.5% against 34.6% to 38.7%). Source:
  `derived/behavior.csv`.

## Ablations (Sections V-D and S5-C, Figs. 6 and S1, Table S10)

- [A10] Without forecasts (A1) or rollouts (A4), every design is worse on every set, with adjusted p 0.023, the
  smallest value that ten runs and 12 tests allow. Source: `derived/ablation.csv`.
- [A10b] The forecasts matter far more with tight due dates (2.397 min) than in the unseen scenarios (0.113 min).
- [A10c] On all eight panels, A1 and A4 raise the mean, while A2 and A3 change it by less than 0.7 min with both signs.
- [A11] The pressure response (A2) raises the mean on every set and is significant on the main set only.
- [A11b] The clearance term (A3) is significant on the main set only, with a bootstrap interval that includes zero,
  and its removal lowers the generalization mean.

## Evolved parameters (Section V-E, Fig. 7, Table S3)

- [A12] The forecast count reaches its upper bound of four in nine of the ten runs. Source: `derived/designs.csv`.
- [A12b] The clearance weight and the due buffer rise above their starting values in all ten runs.
- [A12c] The gain rises above its starting value in nine runs.
- [A12d] The shortlist width never falls below its starting value of 10.
- [A12e] Every run of FARS is below the best compared mean on the main set.

## Pilot criterion (Section S5-D, Table S7)

- [A13] The pilot criterion of the earlier version holds for FARS on the main and generalization sets (5 of 5 runs)
  and fails on the D4 set (1 of 5 runs, rank 3). Source: `derived/pilot.csv`.

## Pre-registered study (Sections V-F and S6, Tables VI, S13 and S14, Fig. 8)

- [A14] FARS is first among the automated designs on the test, generalization and tiny panels of the pre-registered
  study. Source: `derived/historical.csv`.
- [A14b] Each of these panels ranks 19 automated designs (17 registered methods, PCE-R and FARS).
- [A14c] FARS is below every rule and the starting program on the three panels.
- [A14d] Every automated design is below every rule and the starting program on the three panels.
- [A17] PCE has a higher test mean than every method of the registered family of eight. Source:
  `derived/registered.csv`.
- [A17b] Only the contrast with PCE-RC is significant after Holm's adjustment (0.560 min, adjusted p 0.031).
- [A20] PCE is above PCE-RC on the cases of every scenario, and D4 carries most (68%) of the gap. Source:
  `derived/diagnosis.json`.
- [A20b] No reply of the pre-registered study reached its token limit.
- [A20c] The coverage of a condition is barely related to its validation difference (Spearman -0.047, p 0.69,
  78 children).
- [A18] PCE-R has the lowest mean on its holdout panel (15.769 min), and its differences to PCE-RC and RE are not
  significant (adjusted p 0.56). Source: `derived/holdout.csv`.
- [A18b] A run of PCE-R returns one program or a portfolio of three (5 and 5 runs).
- [A18c] The portfolios lowered the holdout mean of their runs by 0.098 min, and five runs kept a single program.
  Source: `derived/holdout-single.json`.
- [A19] No case mean of the 167 evaluated runs, rules and starting program lies below the lower bound of its tiny
  case. Source: `derived/tiny.csv`, `configs/tiny_bounds.json`.

## Cost (Section V-G, Fig. 9, Tables S5 and S16)

- [A15] FARS uses fewer LLM calls and output tokens than every compared method with an LLM. Source:
  `derived/costs.csv`.
- [A15b] FARS simulates fewer orders than every compared method.
- [A16] FARS has the lowest decision time per episode on sizes M and L. Source: `derived/decision.csv`.

## Numbers from the repository documentation (not recomputed from released data)

- Calibration (S1): candidate grid, targets, stability check (growth 1.27 for loads 0.9 and 1.1 on size S), selected
  loads 0.9 and 1.2 with range [1.5, 1.9], tardy shares 29.3% and 53.6%, mean tardiness 4.76 and 18.16 min,
  configurations 8.8% to 71.7%, measured utilization 0.58 and 0.77, short-case KS distances 0.088, 0.131 and 0.108.
  Source: `docs/calibration.md`.
- Rule tuning (Table S12): grids and selected settings, tuning means 66.14, 26.54, 13.10 and 26.13 min. Source:
  `docs/benchmark.md` section 6, `configs/tuned_rules.json`.
- Parsing defect of PCE (S6-C): 510 of 610 first-reply edit errors from an echoed operator field, 465 recoverable,
  53 rounds without the need of repair; PCE-RC 666 errors, 616 recoverable. Source: `docs/pce-rework.md` section 1.
- Controller with same-event replacement (S6-E): 6.583, 8.825 and 10.889 min with replacement, 13.135, 20.914 and
  19.472 min without; 5,183 worker and 2,996 robot replacements in 3,120 trajectories, 2,748 with at least one.
  Source: `docs/pce-r2.md`, `docs/pce-r2-fairness.md`.
- Trajectory audit (S7-B): 6,180 FARS trajectories (780 pilot, 3,120 test, 2,280 pre-registered panels) with 545,940
  orders; 624 re-simulated and 2,496 original trajectories on the test sets. Source: `results/manifest.json`
  (`evidence.selected_trajectories`), `docs/current-method.md`.
- Sample replay (S7-B): 180 episodes, the 60 runs of the test sets on cases 0, 48 and 96 (first S, M and L case),
  all equal to the records; run on 2026-12-16 with `pce_current.dataset.replay`.

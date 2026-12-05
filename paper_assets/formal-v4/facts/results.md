# Facts: results (Sections V-B to V-H, S5-S7)

Verified against commit 7c16454 of the code repository. Every number in the manuscript is printed through a
macro or table written by `paper_assets/formal-v4/scripts/make_tables.py`; the values below are for the author's reading.

Sources: `outputs/paper/{main,by-size,transfer,blind-pairwise,design-seeds,mechanism-*}.csv`,
`outputs/formal-v4/formal/{design-costs-by-method,design-budgets,search-curves,outer-activation}.csv`,
`outputs/formal-v4/formal/deployment/fixed-pooled.json`, and the recomputed files in `paper_assets/formal-v4/derived/`
(written by `paper_assets/formal-v4/scripts/derive.py`; the blind all-pairs family is reproduced exactly, 55 of 55 rows).

## Blind panel, 288 cases (Section V-C)

- Mean tardiness (min): fixed-pooled 225.82, adaptive 227.11, always 227.21, random-workflow 227.99, EoH 231.18,
  EvoDR 232.94, Urgent-ATC 235.29, Graph-Residual 236.56, Periodic-ATC 273.29, RH-ALNS 278.16, RH-MILP 301.31.
- fixed-pooled minus baseline, Holm over 55: EoH -5.35 (217 wins, 71 losses), EvoDR -7.12 (232/56), Urgent-ATC -9.47
  (232/56, Holm 0.0123), Graph-Residual -10.73 (243/45), Periodic-ATC -47.47, RH-ALNS -52.34, RH-MILP -75.48; all other
  Holm p equal the floor 55/40,001.
- Relative reduction against the strongest baseline (EoH): 2.32%.
- Against the other workflow controllers: Holm p 1.0 (adaptive), 0.889 (always), 1.0 (random-workflow).
- By size, the rank of fixed-pooled is 4 (S), 2 (M), 1 (L).
- Factor levels: fixed-pooled has the lowest mean of the 11 methods at every level of scenario, load and relocation
  multiplier and at size L.
- Per design seed: fixed-pooled 227.94, 227.49, 225.82; EoH 231.18, 232.90, 230.61; EvoDR 234.11, 234.51, 232.94;
  Graph-Residual 236.56, 237.15, 235.51. The deployed fixed-pooled program comes from seed 307, chosen on the
  selection panel.
- Registered analysis (always against ten, Holm over ten): always beats the seven baselines with Holm p at most 0.0273
  (Urgent-ATC); fixed-pooled minus always 1.39 min with Holm 0.222.

## Transfer panel, 48 cases (Section V-D)

- Means: adaptive 195.07, random-workflow 196.35, fixed-pooled 196.53, always 197.05, EvoDR 199.72, EoH 199.98,
  Urgent-ATC 201.10, Graph-Residual 205.64, Periodic-ATC 238.57, RH-ALNS 241.74, RH-MILP 261.27.
- fixed-pooled minus baseline, Holm over 55: Graph-Residual -9.11 (0.0075), Periodic-ATC -42.04, RH-ALNS -45.21,
  RH-MILP -64.74 (each 0.0014); EoH -3.45, EvoDR -3.19, Urgent-ATC -4.57 (Holm 1.0).

## Search behavior (Section V-B)

- Diagnostic panel (36 cases), incumbent mean over three seeds: every method starts from the cold program at 217.04.
  After 30 rounds: always 208.88, fixed-pooled 209.88, adaptive 210.64, random-workflow 213.18, EoH 216.54, EvoDR 217.09.
- Cumulative charged episodes (candidate plus promotion) after 30 rounds, seed mean: fixed-pooled 1,327, EoH 2,023;
  these equal (3,716 + 266) / 3 and (5,704 + 366) / 3 from `design-costs-by-method.csv`.

## Mechanism (Section V-E)

- fixed-pooled, 90 rounds: 64 conditional children reached confirmation; 29 beat the incumbent; 7 also beat their
  unconditional twin; 22 beat the incumbent only (`outputs/paper/mechanism-summary.json`).
- The deployed program switches on backlog minus stages (open released orders minus number of stages). Then-branch:
  generators weighted_forecast, visible, urgent, neighbors; width 4 with pairs; margin 0.1; 8 trial starts; due buffer
  0.5 horizon. Else-branch: forecast, visible, urgent; no neighbors; margin 0.05; 4 trial starts; buffer 0.1.
  Both branches price layouts by projected tardiness z and dispatch by ATC.

## Workflow controllers and design cost (Sections V-F, V-G)

- Summed wall-clock hours over 90 rounds: always 9.87, adaptive 9.45, random-workflow 4.97, fixed-pooled 5.20,
  EoH 4.39, EvoDR 3.22. DeepSeek output tokens: fixed-pooled 1,258,221 (largest), always 857,581, adaptive 809,229,
  random-workflow 843,058, EoH 718,101, EvoDR 726,597. Candidate episodes: fixed-pooled 3,716 (fewest), always 4,524,
  adaptive 4,308, random-workflow 4,816, EoH 5,704, EvoDR 5,732.
- Outer GPT model (always, adaptive): 90 accepted plans each; 332 and 348 workflow edits requested, all applied.

## Online decision time (Section V-G)

- fixed-pooled on blind: mean per-case P95 decision latency 169 ms; largest per-case P95 996 ms (an L case);
  mean total decision time per case 66 s (S 0.7 s, M 16 s, L 183 s). Rules: per-case P95 below 50 ms.

## Qualitative claims

- [A1] fixed-pooled has the lowest blind mean tardiness of the 11 methods.
- [A2] fixed-pooled beats each of the seven baselines on the blind panel with Holm-adjusted p < 0.05 over all 55 pairs.
- [A3] The differences between fixed-pooled and the other three workflow controllers are not significant (Holm p > 0.05).
- [A4] The blind mean of every fixed-pooled design seed is lower than the blind mean of every EoH, EvoDR and Graph-Residual design seed.
- [A5] At every level of scenario, load, relocation multiplier and size, fixed-pooled has a lower blind mean than each of the seven baselines.
- [A6] In the registered analysis, always beats each of the seven baselines with Holm-adjusted p < 0.05 over its family of 10.
- [A7] On the transfer panel fixed-pooled has a lower mean than each of the seven baselines.
- [A8] The largest per-case P95 decision time of fixed-pooled on the blind panel is below one second.
- [A9] Each outer-rewriting controller (always, adaptive) used more summed design wall-clock hours than fixed-pooled.
- [A10] Every predicate of the adaptive controller evaluated true (348 of 348), so adaptive applied every edit.
- [A11] On the S size, fixed-pooled ranks fourth among the 11 methods, behind the other three workflow controllers.
- [A12] Of the conditional children of fixed-pooled evaluated in confirmation, fewer than half of those that beat the incumbent also beat their unconditional twin.
- [A14] On the transfer panel, fixed-pooled beats Graph-Residual, Periodic-ATC, RH-ALNS and RH-MILP with Holm p < 0.05 over 55 pairs, and its differences to EoH, EvoDR and Urgent-ATC are not significant.
- [A15] After 30 rounds, the mean diagnostic tardiness of the fixed-pooled incumbents is lower than that of EoH and EvoDR, and EvoDR ends no lower than the cold program.
- [A16] fixed-pooled charged the fewest candidate episodes and the most DeepSeek output tokens of the six generative methods.
- [A17] fixed-pooled ranks first at every level of scenario, load and relocation multiplier on the blind panel.
- [A18] Of the conditional children that beat only the incumbent, more than half have the same tardiness as their unconditional twin.
- [A19] Of the 20 incumbent changes of fixed-pooled, exactly one came from a conditional child (seed 307, round 24:
  confirmation 1.72 min below the incumbent and 0.29 min below its twin; promotion gain 11.38 min, the largest of
  the 20 changes, on its own two promotion cases; the second largest is 5.47 min).
- [A21] Per case and size (`paired-differences.csv`), the median difference of fixed-pooled is negative against every
  baseline at every size; the upper quartile is negative at every size against EvoDR, Graph-Residual, Periodic-ATC,
  RH-ALNS and RH-MILP, but not against EoH (S 0.33%, L 0.08%) or Urgent-ATC (S 0.83%).
- [A20] The deployed program is the incumbent of seed 307 from round 30 on; it was generated in round 25 as the
  unconditional crossover child of that conditional child, so it keeps the switch backlog minus stages
  (`incumbent-trajectories.csv`, `mechanism-candidates.csv`, `mechanism-summary.json`).

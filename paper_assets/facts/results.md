# FARS results for manuscript checks

[Derivation](../scripts/derive.py) · [Table checks](../scripts/make_tables.py) · [Data and methods](experiments.md)

These are retrospective comparisons of frozen policies on the retained cases. Mean tardiness is in minutes. The
unit of the tests is the design run. Interpret the adjusted tests as exploratory because method selection and the
reporting scope were determined after inspecting results.

## Formal comparisons

| Set | Cases | FARS | Best of six baselines | Baseline mean | Reduction | Wins / ties / losses | Adjusted p |
| --- | ---: | ---: | --- | ---: | ---: | --- | ---: |
| Main | 96 | 9.106 | Random edits | 9.818 | 7.25% | 75 / 0 / 21 | 0.0007 |
| Generalization | 96 | 19.370 | PCE-R | 20.104 | 3.65% | 62 / 0 / 34 | 0.0465 |

- A0–A5 in the table-generation script are claim identifiers, separate from the ablation labels. FARS has the
  lowest mean among the seven methods on both sets and on the two generalization subsets. All twelve rank tests
  have Holm-adjusted p below 0.05. The 95% bootstrap intervals for mean differences against the best baseline
  are [−1.234, −0.223] on the main set and [−1.599, 0.016] on generalization. The latter includes zero.
  See [contrasts](../derived/contrasts.csv).
- A6–A9. FARS leads at eight of nine factor levels. On size M, GPHH-10× averages 10.828 and FARS 10.853.
  FARS leads in 18 of the 24 individual configurations. It has the smallest share of tardy orders and the
  most reconfigurations per episode among the seven methods. See [factors](../derived/factors.csv),
  [configurations](../derived/configurations.csv) and [behavior](../derived/behavior.csv).

## Ablations

| Variant | Change on main | Adjusted p | Change on generalization | Adjusted p |
| --- | ---: | ---: | ---: | ---: |
| A1 Remove forecasts | +13.78% | 0.0195 | +5.35% | 0.0684 |
| A2 Remove pressure adaptation | +3.38% | 0.1074 | +0.79% | 0.6406 |
| A3 Remove the clearance term | +4.76% | 0.1055 | +0.26% | 0.6406 |
| A4 Remove rollouts | +34.63% | 0.0195 | +29.67% | 0.0195 |
| A5 Matched-budget random search | +2.05% | 0.6406 | +1.33% | 0.6406 |

- A10–A11. After Holm correction over ten paired contrasts, A4 differs on both sets and A1 on the main set.
  Neither A5 interval excludes zero. The data do not establish a significant advantage of LLM-guided search
  over random search. See [paired contrasts](../../results/ablation/contrasts.csv).
- A12–A13. All ten FARS runs enter the analysis. Nine reached the upper bound for the forecast count. The
  best single FARS run has lower mean tardiness than any individual baseline run on each set. On each retained
  pilot panel all five FARS runs beat the best baseline mean. This is a retrospective check.

## Cost and historical panels

- A14. The automated ranks of FARS are 1, 3 and 1 on the historical test, generalization and tiny panels.
  The 17 historical search curves use 505 different frozen checkpoints and their 48,480 retained case scores.
  The FARS and PCE-R points show final designs only. See [historical means](../derived/historical.csv).
- A15–A16. Each FARS design used nine LLM calls. All ten together consumed 1,462,716 simulated orders.
  A5 matched that charge in each pair. The mean FARS policy time was 2.85 ms per decision across 1,436,165
  recorded formal events. This is total decision time divided by event count. It excludes simulator transitions.
- A17–A20. No contrast in the eight-test historical PCE family passed adjustment. PCE-R leads on the retained
  R1 holdout, with four adjusted p values below 0.05. No tiny-case mean fell below its lower bound. See
  [historical tests](../derived/registered.csv), [holdout](../derived/holdout.csv) and [bounds](../derived/tiny.csv).

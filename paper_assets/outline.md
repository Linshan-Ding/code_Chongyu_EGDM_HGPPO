# Outline

status: confirmed (2026-12-16, by the corresponding author: "直接用推荐题目" after the title, the abstract with
explicit evolutionary framing and the outline below were proposed in the session; the optional offline runs of the
starting parameters and of random variation were not requested, so the paper states their absence as a limitation.
Later on 2026-12-16 the author confirmed the restructured abstract with "选择备选B" and then supplied the present
title, which the session adopted with the word "Collaborative" retained because the abstract, the keywords and the
text name the problem that way; the headings below did not change. On 2026-12-17 the author confirmed this title
with "保留 Collaborative")
template: IEEEtran journal, double-anonymous review version with a separate supplementary document
target: IEEE Transactions on Evolutionary Computation (regular paper, at most 14 pages in the review format)
paper method: FARS, the forecast-augmented rollout scheduler of `pce_current.MainPolicy` (code name
`pce-no-replacement-no-wait`, `replace=False`, `wait=0.0`), whose parameters an LLM-guided evolutionary algorithm
(`pce2/search.py`) evolves offline; the earlier program-evolution method PCE appears only as a family of compared
methods and in the pre-registered study
title: LLM-Guided Parameter Evolution for Forecast-Augmented Rollout Scheduling in Reconfigurable Human--Robot Collaborative Assembly
problem name: dynamic scheduling of reconfigurable human--robot collaborative assembly, in the text the RHCA scheduling problem

Evidence boundary, stated in Section V-A and the conclusion: FARS was fixed after the evaluation results were known,
so every comparison is retrospective; the pilot criterion of the original protocol fails on D4 for FARS; the design
runs of FARS allowed same-event replacement and voluntary waiting, which the deployed scheduler disables; the compared
methods differ in representation and budget use; the ablations disable components without re-evolving; neither the
evolutionary search nor the LLM variation is compared against the starting parameters or against random variation.

Figure selection (author's instruction of 2026-12-16: data figures that are unfavourable to the main method should
not be shown): the heatmap of the 36 configurations, whose visual message was the ten configurations without the
lowest mean, is not a figure. Its numbers are Supplementary Table S9, and Section V-C states the count of 26 of 36
configurations. The boundary of this rule: a figure may be left out, but no unfavourable result is removed from the
text, the tables or the supplement, and a figure that is shown is shown whole (all three test sets, all runs).

Check copy (author's instruction of 2026-12-17: mark the unfavourable statements and results of the main text in
blue, and keep the unmarked main file): the sources wrap these passages in `\marked{...}`. `main.tex` prints them
unchanged, and `main-marked.tex`, written by `scripts/make_marked.py`, prints them in blue. The marks cover results
in which FARS is not the best method or a difference is not significant, statements that restrict the evidence, weak
effects of components, qualifiers that restrict a favourable statement, limitations, and the unfavourable results of
PCE. The headings, the text and the results did not change.

## Sections
1. Introduction
2. Literature Review
2.1 Scheduling of Reconfigurable and Human--Robot Collaborative Assembly
2.2 Online Scheduling With Lookahead and Demand Forecasts
2.3 Evolutionary Design of Scheduling Policies With Large Language Models
3. Problem Formulation
3.1 Problem Description
3.2 Mathematical Model
4. Forecast-Augmented Rollout Scheduler and Its Evolution
4.1 Event-Driven Decision Process
4.2 Order Forecast
4.3 Cost Weights Under Demand Pressure
4.4 Rollout Evaluation of Relocations and Starts
4.5 LLM-Guided Parameter Evolution
5. Computational Experiments
5.1 Experimental Setup
5.2 Comparison With Evolutionary Design Methods
5.3 Effect of Problem Factors and Schedule Behavior
5.4 Ablation Study
5.5 Evolved Parameters
5.6 Comparison on the Pre-Registered Panels
5.7 Computational Cost
5.8 Managerial Insights
6. Conclusion

## Appendix

## Back matter
- Acknowledgment

The acknowledgment of the signed version carries the funding and the AI-use statement from submission.yaml; the
review copy carries neither (authors' edit of 2026-12-07). The data and code statement closes the abstract.

## Supplementary material (separate PDF, sections S1 to S6)
- S1 Instance generator, events and test sets, with the bounds of the tiny cases
- S2 FARS in detail: parameter bounds and starting values, search objective, prompt, evolved parameters of every run
- S3 Compared methods: program language, PCE family, EoH, GPHH and random edits; budgets and their use
- S4 Detailed results: single runs, generalisation subsets, all eighteen contrasts, the pilot stage with its failed
  D4 criterion, the means at all factor levels with the schedule statistics, the 36 configurations of the main set,
  ablation subsets and the ablations on the earlier panels
- S5 The pre-registered study: seventeen methods and four rules on three panels, the diagnosis of PCE, the revised
  PCE, and the controller with same-event replacement and its audit
- S6 Reproducibility: public data and commands, trajectory audits, names in the paper and in the code

## Figures, tables and algorithms
- Fig. 1 the system and one decision (schematic, two columns), Section III
- Fig. 2 FARS and its evolution: the offline evolutionary loop with the LLM variation operator, and the decision at
  one event (schematic, two columns), Section IV. Every box carries a pictogram, and the LLM box shows the ChatGPT
  mark once per query, as the author asked on 2026-12-17. The design runs used DeepSeek-V4.1-Flash, so the mark
  stands for an LLM in general; `\def\neutralagent{}` in `figures/fig-framework.tex` draws a neutral tile instead.
  The author confirmed the mark on 2026-12-17 with "保留 ChatGPT 标志", after the note that the design runs used
  another model and that the mark is a trademark of OpenAI
- Fig. 3 mean tardiness of every design run of the seven methods on the three test sets (two columns), Section V-B
- Fig. 4 case means of FARS relative to the best compared method of each test set (two columns), Section V-B
- Fig. 5 reduction in mean tardiness by FARS at every factor level of the main set, Section V-C
- Fig. 6 ablation effects with 95% intervals, Section V-D
- Fig. 7 evolved parameters of the ten runs relative to the starting values and the bounds, Section V-E
- Fig. 8 search progress of the 17 methods of the pre-registered study with the final designs of FARS and PCE-R,
  Section V-F
- Fig. 9 design effort (LLM queries, output tokens, simulated orders) and decision time (two columns), Section V-G
- Table I positioning, Section II
- Table II test sets and instance factors, Table III compared methods, Section V-A
- Table IV mean tardiness on the three test sets, Table V tests against each compared method, Section V-B
- Table VI pre-registered panels, Section V-F
- The means by factor level with the schedule statistics, the 36 configurations and the exact costs are
  Supplementary Tables S8, S9, S5 and S15
- Algorithm 1 the LLM-guided evolution of FARS (outer loop) with the decision at one event (inner part), Section IV-E

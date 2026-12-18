# Outline

status: confirmed (2026-12-16, by the corresponding author: "直接用推荐题目" for the title, abstract and section
outline proposed in the session; the title was confirmed with “Collaborative” retained). Revised on 2026-12-17 at
the author's request without changing the sections: the D4 set and scenario D4 are removed from both documents,
the contributions are stated by the novelty of the problem and of the method, and the cover letter is shortened.
template: IEEEtran journal, double-anonymous review version with a separate supplementary document
target: IEEE Transactions on Evolutionary Computation (regular paper, at most 14 pages in the review format)
paper method: FARS, implemented by `pce_current.MainPolicy`. The repository uses `fars` in result tables.
title: LLM-Guided Parameter Evolution for Forecast-Augmented Rollout Scheduling in Reconfigurable Human--Robot Collaborative Assembly
problem name: dynamic scheduling of reconfigurable human--robot collaborative assembly, in the text the RHCA scheduling problem

## Evidence and reporting scope

- Report the main and generalization sets separately. Each contains 96 simulated instances. The methods were
  selected before this retrospective analysis. Preserve all design runs.
- Describe the fixed online decision rule and distinguish it from offline parameter variation. The current
  generator and selection criteria apply to future searches. The measured policies and costs come from the
  original records.
- Compare all six frozen baselines. Use two-sided design-level rank tests with Holm correction over 12 contrasts.
  State that the generalization interval against PCE-R includes zero.
- Report all five ablations, including the A5 matched-budget random search. It changes the offline search.
  A1 to A4 change online decisions. Neither A5 contrast is significant after correction.
- Use [the verified results](facts/results.md) and [experiment notes](facts/experiments.md) when revising the text.
- Contributions (author's instruction of 2026-12-17): the first item states the new factors of the problem
  relative to scheduling studies of human--robot collaboration with given jobs and to dynamic reconfigurable shops;
  the second states that rollout policies, to our knowledge, have not been applied to these joint decisions and what
  FARS adds to a rollout policy; the third states what the evolutionary algorithm changes relative to the closest
  LLM-guided methods for scheduling, which generate complete rules, heuristics or algorithms; the fourth summarizes
  the evidence, including the A5 result. No first-use claim is made for LLM-guided evolution in this problem class,
  because Huang et al. (2025) applied it to human--robot collaborative manufacturing.
- Provenance: all design runs preceded the restriction of the benchmark to D1 and D3 and used the larger original
  design sets (144 development and 36 validation cases). The paper states this, the score terms that referred to
  the removed scenario, and that no design run was repeated, without reporting any result on the removed cases.
  The author confirmed on 2026-12-17 that this disclosure stays as written (“保留来源说明”).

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

## Supplementary material (separate PDF, sections S1 to S7)
- S1 Instance generator, events and test sets, with the bounds of the tiny cases
- S2 FARS in detail: parameter bounds and starting values, search objective, prompt, evolved parameters of every run
- S3 Compared methods: program language, PCE family, EoH, GPHH and random edits; budgets and their use
- S4 Detailed results: all twelve contrasts, generalisation subsets and pilot means, the means at all factor levels
  with the schedule statistics, the 24 configurations of the main set, ablation subsets and the ablations on the
  earlier panels
- S5 Pairing of the five ablations, random-search budgets, frozen candidates and pilot results
- S6 The pre-registered study: seventeen methods and four rules on three panels, the diagnosis of PCE, the revised
  PCE, and the controller with same-event replacement and its audit
- S7 Reproducibility: public data and commands, trajectory audits, names in the paper and in the code

## Figures, tables and algorithms
- Fig. 1 the system and one decision (schematic, two columns), Section III
- Fig. 2 FARS and its evolution: the offline evolutionary loop with the LLM variation operator, and the decision at
  one event (schematic, two columns), Section IV. Every box carries a pictogram, and the LLM box shows the ChatGPT
  mark once per query, as the author asked on 2026-12-17. The design runs used DeepSeek-V4.1-Flash, so the mark
  stands for an LLM in general; `\def\neutralagent{}` in `figures/fig-framework.tex` draws a neutral tile instead.
  The author confirmed the mark on 2026-12-17 with "保留 ChatGPT 标志", after the note that the design runs used
  another model and that the mark is a trademark of OpenAI
- Fig. 3 mean tardiness of every design run of the seven methods on the main and generalisation sets (two columns),
  Section V-B
- Fig. 4 case means of FARS relative to the best compared method of the main and generalisation sets (two columns),
  Section V-B
- Fig. 5 reduction in mean tardiness by FARS at every factor level of the main set, Section V-C
- Fig. 6 ablation effects with 95% intervals on the main and generalisation sets, Section V-D
- Fig. 7 evolved parameters of the ten runs relative to the starting values and the bounds, Section V-E
- Fig. 8 search progress of the 17 methods of the pre-registered study with the final designs of FARS and PCE-R,
  Section V-F
- Fig. 9 design effort (LLM queries, output tokens, simulated orders) and decision time (two columns), Section V-G
- Table I positioning, Section II
- Table II test sets and instance factors, Table III compared methods, Section V-A
- Table IV mean tardiness on the main and generalisation sets, Table V tests against each compared method on these
  sets, Section V-B
- Table VI pre-registered panels, Section V-F
- Supply detailed factor means, the 24 main configurations, the five ablation results and exact comparison tables
  in the supplement.
- Algorithm 1 the LLM-guided evolution of FARS (outer loop) with the decision at one event (inner part), Section IV-E

# Outline

status: confirmed (2026-12-05, revision rounds requested by the corresponding author: method- and framework-first
framing, the problem as the application setting only, one merged algorithm, more method schematics and data figures;
then the dual-agent and micro-population framing of the title and abstract, a detailed Fig. 1 with agent icons, a
shorter Algorithm 1 with nesting rules, the search-curve figure removed and nine data tables added to fill 14 pages;
then, on 2026-12-07, the automated-algorithm-design framing of the title, abstract and keywords, a conclusion with
three sentences of limitations, the funding sentence of the authors and a data and code statement)
template: IEEEtran journal, double-anonymous review version with a separate supplementary document
target: IEEE Transactions on Evolutionary Computation (regular paper, at most 14 pages in the review format)
paper method: PCE = the second-study arm `pce-incumbent-only` (incumbent-referenced confirmation), chosen post hoc
title: Dual-Agent Paired Conditional Evolution: Automated Algorithm Design for Online Scheduling With Large Language Models

## Sections
1. Introduction
2. Related Work
2.1 Automated Design of Scheduling Heuristics
2.2 Selection Under Costly and Noisy Evaluation
2.3 Automated Algorithm Design With Large Language Models
3. Application Problem and Decision Process
3.1 Problem Description
3.2 Objective and Decision Process
4. Paired Conditional Evolution
4.1 Scheduling Programs
4.2 Dual-Agent Edit Generation
4.3 Paired Conditional Variation
4.4 Incumbent-Referenced Confirmation and Promotion
4.5 Micro-Population, Freeze and Design Procedure
5. Computational Experiments
5.1 Experimental Setup
5.2 Search Behavior
5.3 Comparison With Baselines
5.4 Effect of the Confirmation Rule
5.5 Analysis of Conditional Children
5.6 Computational Cost
5.7 Managerial Insights
6. Conclusion

## Back matter
- Acknowledgment

The acknowledgment carries the funding and the one-sentence AI-use statement from submission.yaml; no CRediT section,
as in the first version. The review copy prints no funding. The data and code statement (macros/availability.tex,
written by make_submission.py) closes the Introduction and Section S6 of the supplement; by the authors' decision of
2026-12-07 the review copy prints the repository address, which names the first author.

## Supplementary material (separate PDF, sections S1 to S6)
- S1 Constraint model and instance generator
- S2 Program language: grammar, variables, generators and limits
- S3 Prompts of the two agents, workflow space and the first-study controllers
- S4 Baseline specifications and tuning
- S5 Detailed results: by size and the first study
- S6 Reproducibility, deviations and audits

## Figures, tables and algorithms
- Fig. 1 framework of PCE: eight steps of a design round with the two agents, freeze and online use (schematic with
  icons, two columns), Section IV
- Fig. 2 paired conditional variation and incumbent-referenced confirmation (schematic, two columns), Section IV-C/D
- Fig. 3 per-case relative differences against the baselines by size, Section V-C
- Fig. 4 three-run test means of the variants and the two pre-specified contrasts (one column), Section V-D
- Fig. 5 conditional children: confirmation differences, twin comparison on the selection panel, stage counts, Section V-E
- Fig. 6 the deployed program: switch tree, settings along the congestion index, decision at a leaf, Section V-E
- Table I positioning (method attributes), Section II
- Table II instance sizes, Table III compared methods, Section V-A
- Table IV selection-panel mean of the selected program after every fifth round, Table V replies of the two agents
  and yield of their edits (two columns), Table VI use of the round limits by PCE, Section V-B
- Table VII deployed programs on the test and transfer panels (two columns), Table VIII test means by factor level
  (two columns), Table IX test and transfer means of the single runs (two columns), Section V-C
- Table X variants of the confirmation rule, Section V-D
- Table XI conditional children that became the incumbent, Table XII edits and children by slot, Section V-E
- Table XIII design cost, Table XIV decision times, Section V-F
- Algorithm 1 design procedure of PCE (outer design loop with nesting rules, inner event decision), Section IV-E

The search-curve figure of the previous round (archive-best program on the selection and diagnostic panels) was
removed on request; Table IV carries its numbers.

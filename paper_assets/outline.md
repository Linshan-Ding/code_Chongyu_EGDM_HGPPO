# Outline

status: confirmed (2026-12-05, revision round requested by the corresponding author: method- and framework-first
framing, the problem as the application setting only, one merged algorithm, more method schematics and data figures)
template: IEEEtran journal, double-anonymous review version with a separate supplementary document
target: IEEE Transactions on Evolutionary Computation (regular paper, at most 14 pages in the review format)
paper method: PCE = the second-study arm `pce-incumbent-only` (incumbent-referenced confirmation), chosen post hoc
title: Paired Conditional Evolution of Online Scheduling Programs With Large Language Models

## Sections
1. Introduction
2. Related Work
2.1 Automated Design of Scheduling Heuristics
2.2 Selection Under Costly and Noisy Evaluation
2.3 Heuristic Design With Large Language Models
3. Application Problem and Decision Process
3.1 Problem Description
3.2 Objective and Decision Process
4. Paired Conditional Evolution
4.1 Scheduling Programs
4.2 Paired Conditional Variation
4.3 Incumbent-Referenced Confirmation and Promotion
4.4 Archive, Freeze and Design Procedure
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

The acknowledgment carries the funding and the AI-use statement from submission.yaml; no CRediT section, as in the
first version.

## Supplementary material (separate PDF, sections S1 to S7)
- S1 Constraint model and instance generator
- S2 Program language: grammar, variables, generators and limits
- S3 Prompts, workflow space and the first-study controllers
- S4 Baseline specifications and tuning
- S5 Detailed results: by size, by factor, per run and the first study
- S6 Decision times and design cost
- S7 Reproducibility, deviations and audits

## Figures, tables and algorithms
- Fig. 1 framework of PCE (schematic with icons, two columns), Section IV
- Fig. 2 paired conditional variation and incumbent-referenced confirmation (schematic, two columns), Section IV-B/C
- Fig. 3 search curves of the archive's selection-best program on the selection and diagnostic panels, Section V-B
- Fig. 4 per-case relative differences against the baselines by size, Section V-C
- Fig. 5 three-run test means of the variants and the two pre-specified contrasts (one column), Section V-D
- Fig. 6 conditional children: confirmation differences, twin comparison on the selection panel, stage counts, Section V-E
- Fig. 7 the deployed program: switch tree, settings along the congestion index, decision at a leaf, Section V-E
- Table I positioning (method attributes), Section II
- Table II instance sizes, Table III compared methods, Section V-A
- Table IV deployed programs on the test and transfer panels (two columns), Section V-C
- Table V variants of the confirmation rule, Section V-D
- Algorithm 1 design procedure of PCE (outer design loop, inner event decision), Section IV-D

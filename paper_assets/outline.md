# Outline

status: confirmed (2026-12-08, restructuring plan approved by the corresponding author: method and problem carry equal
weight, as in the EvoDR paper of the same journal. The title names the problem, the Introduction starts from it, the
related work gains a subsection on it, Section III states the constraint model in the body, the experiments report
the comparison before the analysis of the search, seven tables move to the supplement (five of the search analysis,
the single runs and the promoted conditional children) and the methods table cites the source of every baseline. This replaces the framing of 2026-12-05, method- and
framework-first with the problem as the application setting only. Unchanged from the earlier rounds: the dual-agent
and micro-population framing, the detailed framework figure with agent icons, Algorithm 1 with nesting rules, a
conclusion with three sentences of limitations, the funding sentence of the authors and the data and code statement)
template: IEEEtran journal, double-anonymous review version with a separate supplementary document
target: IEEE Transactions on Evolutionary Computation (regular paper, at most 14 pages in the review format)
paper method: PCE = the second-study arm `pce-incumbent-only` (incumbent-referenced confirmation), chosen post hoc
title: Dual-Agent Paired Conditional Evolution via Large Language Models for Dynamic Scheduling of Reconfigurable Human--Robot Collaborative Assembly
problem name: dynamic scheduling of reconfigurable human--robot collaborative assembly, in the text the RHCA scheduling problem

## Sections
1. Introduction
2. Related Work
2.1 Scheduling of Reconfigurable and Human--Robot Collaborative Assembly
2.2 Automated Design of Scheduling Heuristics Under Costly Evaluation
2.3 Automated Algorithm Design With Large Language Models
3. Problem Formulation
3.1 System and Orders
3.2 Constraint Model
3.3 Semi-Markov Decision Process
4. Paired Conditional Evolution
4.1 Scheduling Programs
4.2 Dual-Agent Edit Generation
4.3 Paired Conditional Variation
4.4 Incumbent-Referenced Confirmation and Promotion
4.5 Micro-Population, Freeze and Design Procedure
5. Computational Experiments
5.1 Experimental Setup
5.2 Comparison With Baselines
5.3 Effect of Problem Factors and Schedule Behavior
5.4 Search Behavior
5.5 Effect of the Confirmation Rule
5.6 Analysis of Conditional Children
5.7 Computational Cost
5.8 Managerial Insights
6. Conclusion

## Back matter
- Acknowledgment

The acknowledgment carries the funding and the one-sentence AI-use statement from submission.yaml; no CRediT section,
as in the first version. The review copy prints no funding. The data and code statement (macros/availability.tex,
written by make_submission.py) closes the Introduction and Section S6 of the supplement; by the authors' decision of
2026-12-07 the review copy prints the repository address, which names the first author.

## Supplementary material (separate PDF, sections S1 to S6)
- S1 Instance generator and events (the constraint model is in Section III-B of the manuscript)
- S2 Program language: grammar, variables, generators and limits
- S3 Prompts of the two agents, workflow space and the first-study controllers
- S4 Baseline specifications and tuning
- S5 Detailed results: by size, the single runs, the first study, and the tables moved from the manuscript (search
  progress, agent replies, round limits, promoted conditional children, edits by slot, decision times)
- S6 Reproducibility, deviations and audits, with the protocol of the schedule re-simulation

## Figures, tables and algorithms
- Fig. 1 the system and one decision: stages, cells and relocation, the three execution modes, the composite action
  at an event (schematic, two columns), Section III
- Fig. 2 framework of PCE: eight steps of a design round with the two agents, freeze and online use (schematic with
  icons, two columns), Section IV
- Fig. 3 paired conditional variation and incumbent-referenced confirmation (schematic, two columns), Section IV-C/D
- Fig. 4 per-case relative differences against the baselines by size, Section V-B
- Fig. 5 three-run test means of the variants and the two pre-specified contrasts (one column), Section V-E
- Fig. 6 conditional children: confirmation differences, twin comparison on the selection panel, stage counts, Section V-F
- Fig. 7 the deployed program: switch tree, settings along the congestion index, decision at a leaf, Section V-F
- Table I positioning (problem and method attributes, vertical column headers), Section II
- Table II instance sizes, Table III compared methods with the reference of every baseline, Section V-A
- Table IV deployed programs on the test and transfer panels (two columns), Section V-B
- Table V test means by factor level (two columns), Table VI schedule behavior of the deployed programs on the
  test panel, from the re-simulation, with the fixed-layout reference, Section V-C
- Table VII variants of the confirmation rule, Section V-E
- Table VIII design cost, Section V-G
- Algorithm 1 design procedure of PCE (outer design loop with nesting rules, inner event decision), Section IV-E
- Supplement: test and transfer means of the single runs, selection-panel mean after every fifth round, replies of
  the two agents and yield of their edits, use of the round limits, conditional children that became the incumbent,
  edits and children by slot, decision times (moved from the manuscript on 2026-12-08)

Tables are numbered in the order of their first citation, so the numbers above follow the text and may shift when a
table moves. The sources of Fig. 1, of Table IV and of Fig. 4 stand before the section that cites them first, so that
each is set at the top of the page on which that section starts.

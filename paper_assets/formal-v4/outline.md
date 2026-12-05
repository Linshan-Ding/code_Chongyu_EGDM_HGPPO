# Outline

status: confirmed (2026-12-03, by the corresponding author's instruction to write the TEVC manuscript in the IEEE template)
template: IEEEtran journal, double-anonymous review version with a separate supplementary document
target: IEEE Transactions on Evolutionary Computation (regular paper, at most 14 pages in the review format)
reference manuscript: none in the IEEE repository; the author block follows the uploaded title page

## Sections
1. Introduction
2. Literature Review
2.1 Scheduling of Human-Robot Collaborative and Reconfigurable Assembly
2.2 Online Scheduling Methods for Dynamic Shops
2.3 Heuristic Design With Large Language Models
3. Problem Formulation
3.1 Problem Description
3.2 Mathematical Model
4. Paired-Confirmation Evolution
4.1 Decision Process
4.2 Scheduling Program Language
4.3 Edit Generation and Conditional Children
4.4 Paired Confirmation
4.5 Offline Design Procedure
5. Computational Experiments
5.1 Experimental Setup
5.2 Search Convergence
5.3 Comparison With Baselines
5.4 Generalization to Unseen Order Counts
5.5 Analysis of Conditional Children
5.6 Sensitivity to the Design Workflow
5.7 Computational Efficiency
5.8 Managerial Insights
6. Conclusion

## Appendix

## Back matter
- Acknowledgment

## Supplementary material (separate PDF, sections S1 to S7)
- S1 Constraint model and instance generator
- S2 Program language: grammar, variables, generators and limits
- S3 Prompts, workflow space and outer controllers
- S4 Baseline specifications and tuning
- S5 Per-seed, per-size and per-factor results; registered analysis; all 55 pairs
- S6 Transfer results and decision times
- S7 Reproducibility: budgets, audits and released records

## Figures, tables and algorithms
- Fig. 1 framework of PCE (schematic, two columns); Fig. 2 event-time execution of a program and the deployed program (schematic)
- Fig. 3 search convergence on the diagnostic panel; Fig. 4 per-case paired differences against the baselines; Fig. 5 conditional children in confirmation
- Table I positioning; Table II instance design; Table III compared methods; Table IV blind results; Table V transfer results; Table VI factor-level means; Table VII workflow controllers and design cost
- Algorithm 1 decision of a program at one event; Algorithm 2 one round of PCE

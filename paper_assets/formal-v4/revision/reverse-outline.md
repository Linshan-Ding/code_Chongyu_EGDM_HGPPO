# Reverse outline (first sentence of every paragraph)

- (1-introduction.tex) \IEEEPARstart{A}{ssembly} systems for high-mix, low-volume production combine human workers and collaborative robots in 
- (1-introduction.tex) Existing methods cover parts of this problem.
- (1-introduction.tex) This paper evolves the scheduler as a program and tests every state condition against an unconditional twin.
- (2-literature.tex) Surveys of human--robot collaboration cover its safety, interfaces and task planning~ .
- (2-literature.tex) Dynamic scheduling reacts to arrivals and disturbances by rescheduling or by dispatching rules~ .
- (2-literature.tex) LLMs can act as variation operators that write and modify code~ or as optimizers driven by scored solutions~ .
- (2-literature.tex) Table~ positions this paper against the closest studies.
- (2-literature.tex) \smallskip
\parbox{\columnwidth}{\scriptsize A check mark means that the title or abstract of the study states the attri
- (3-problem.tex) A reconfigurable human--robot collaborative assembly system has   ordered stages  .
- (3-problem.tex) The product family   defines the routes.
- (3-problem.tex) Relocation changes the layout while production runs.
- (3-problem.tex) The scheduler observes released orders only.
- (3-problem.tex) Let   index the operations  , with   the stage and   the order of operation  .
- (4-method.tex) The online problem is a sequential decision process on the events of Section~ , in the sense of a semi-Markov decision p
- (4-method.tex) A program is a binary tree.
- (4-method.tex) A leaf   is a planner.
- (4-method.tex) Algorithm~ gives the decision at one event.
- (4-method.tex) Each round starts from the incumbent   and a donor, the first other member of the population  .
- (4-method.tex) An edit   changes fields of the active leaf of  , the leaf on the first branch of the tree, and states a condition   ove
- (4-method.tex) The pair separates the effect of an edit from that of its condition.
- (4-method.tex) All comparisons are paired.
- (4-method.tex) The evaluation has three stages.
- (4-method.tex) If the condition   is positive at every decision state that   visits on the cases of  , or at none of them, then   is no
- (4-method.tex) A rule that compares   with   alone admits a switch that is always on whenever the edit itself helps, because the child 
- (4-method.tex) Promotion runs  , the eligible children and the twin of each eligible conditional child on \NPromotion{} full-size cases
- (4-method.tex) Algorithm~ summarizes one round.
- (5-experiments.tex) The three sizes of Table~ are crossed with three arrival scenarios, two load ratios and two relocation multipliers, whic
- (5-experiments.tex) Table~ lists the eleven methods.
- (5-experiments.tex) We report the mean tardiness   in minutes, averaged over the cases of a panel with equal weights.
- (5-experiments.tex) After \NRounds{} rounds, the incumbent of PCE had a lower tardiness than those of EoH and EvoDR on the diagnostic panel,
- (5-experiments.tex) On the blind panel, PCE attained the lowest mean tardiness of the eleven methods, \MeanPCE{} min (Table~ ).
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize   is PCE minus the method,   is adjusted over all 55 pairs and printed as 0
- (5-experiments.tex) The advantage of PCE held across sizes and factor levels.
- (5-experiments.tex) The transfer panel keeps the cells and resources of sizes M and L but changes the order count to \NOrdersTransferM{} and
- (5-experiments.tex) \smallskip
\parbox{\textwidth}{\scriptsize   compares the method with PCE over 55 pairs.
- (5-experiments.tex) The twin test rejected most of the conditional children that beat the incumbent.
- (5-experiments.tex) Accepted switches are rare but consequential.
- (5-experiments.tex) Changing the workflow during the design did not lower the blind mean (Table~ ).
- (5-experiments.tex) The design of PCE took \HoursPCE{} h of wall-clock time over three runs.
- (5-experiments.tex) Three observations carry over to practice.
- (6-conclusion.tex) This paper scheduled a reconfigurable human--robot collaborative assembly system online, with idle workers and robots re
- (6-conclusion.tex) On \NCasesBlind{} blind cases, the frozen program attained the lowest mean tardiness of eleven methods, \MeanPCE{} min.
- (6-conclusion.tex) The evidence has four boundaries.
- (6-conclusion.tex) Three directions follow from these boundaries.

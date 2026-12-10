# Reverse outline (first sentence of every paragraph)

- (main.tex) In reconfigurable human--robot collaborative assembly, workers and robots move between cells while orders arrive, so dyn
- (1-introduction.tex) \IEEEPARstart{R}{econfigurable} assembly systems follow changing demand by rearranging their resources~ , and human--rob
- (1-introduction.tex) Existing studies address parts of this problem.
- (1-introduction.tex) Automated algorithm design replaces this effort by a search over candidate algorithms that are scored on simulated cases
- (1-introduction.tex) Two properties of this setting limit current LLM-driven design.
- (1-introduction.tex) This paper studies the dynamic scheduling of reconfigurable human--robot collaborative assembly (RHCA) and proposes pair
- (2-literature.tex) \smallskip
\parbox{\columnwidth}{\scriptsize For a cited study, a check mark means that its title states the attribute, 
- (2-literature.tex) Reconfigurable manufacturing systems change their structure to follow demand~ , and matrix structures and line-less mobi
- (2-literature.tex) A second group schedules reconfigurable systems.
- (2-literature.tex) Dynamic scheduling reacts to arrivals and disturbances by rescheduling or by dispatching rules~ .
- (2-literature.tex) A designed heuristic is scored by simulation on a finite sample of cases, so its fitness is both costly and noisy~ .
- (2-literature.tex) With LLMs, automated algorithm design searches over program text instead of a fixed set of primitives.
- (2-literature.tex) Table~ summarizes this positioning.
- (3-problem.tex) Fig.~ (a) shows an RHCA system.
- (3-problem.tex) Order   requests one unit of a product   from the family  .
- (3-problem.tex) Resources relocate between cells while production runs.
- (3-problem.tex) Let   be the orders of an instance and   the set of their operations, with   the stage of operation  .
- (3-problem.tex) Orders become known at their release times, and a decision at time   uses only the orders with  .
- (3-problem.tex) A scheduling program   maps each state   to an action  .
- (4-method.tex) Paired conditional evolution (PCE) is an automated algorithm design method that evolves a scheduling program offline and
- (4-method.tex) A program is a binary tree whose internal nodes are switches and whose leaves are planners.
- (4-method.tex) A leaf   decides relocation and dispatching at an event (Fig.~ (c)) and returns a composite action, a relocation plan   
- (4-method.tex) Two agents generate the edits of a round, as steps 2 and 3 of Fig.~ show.
- (4-method.tex) The diagnosis agent explains the recent search.
- (4-method.tex) The design agent turns the hypothesis into edits.
- (4-method.tex) The two roles return different products.
- (4-method.tex) An edit   of the design agent changes fields of the active leaf of  , the leaf on the first branch of the tree, and stat
- (4-method.tex) The pair separates the effect of an edit from that of its condition.
- (4-method.tex) All comparisons are paired.
- (4-method.tex) Discovery runs   and all children on \NDiscovery{} short cases   with 8, 16 or 24 orders for the sizes S, M and L.
- (4-method.tex) If   at every decision state that   visits on the cases of  , then  , and   is eligible under neither  nor  .
- (4-method.tex) Under the twin test, an admitted condition must therefore be on at some decision states of the confirmation cases and of
- (4-method.tex) Promotion runs   and a lineup of eligible programs on \NPromotion{} full-size cases  .
- (4-method.tex) After promotion, the population   becomes the first \NPopulation{} distinct programs of the sequence formed by the new i
- (4-method.tex) The cost of a round is bounded whatever the agents propose.
- (4-method.tex) The archive of a run holds the cold program and every program that has entered  .
- (4-method.tex) Three parts of PCE are specific to the RHCA scheduling problem, namely the program language with its planning leaves, th
- (5-experiments.tex) All instances of the RHCA scheduling problem come from the generator of Section~ .
- (5-experiments.tex) Table~ lists the eleven methods.
- (5-experiments.tex) The results come from two studies on one fixed registry of cases.
- (5-experiments.tex) \smallskip
\parbox{\textwidth}{\scriptsize   is PCE minus the method,   is adjusted over the ten comparisons of each pan
- (5-experiments.tex) We report the mean tardiness   in minutes, averaged over the cases of a panel with equal weights.
- (5-experiments.tex) The deployed program of PCE attained the lowest test mean of the eleven deployed programs, \MeanPCE{} min (Table~ ).
- (5-experiments.tex) The advantage over the baselines held across sizes and design runs.
- (5-experiments.tex) The transfer panel keeps the cells and resources of sizes M and L but sets the order counts to \NOrdersTransferM{} and \
- (5-experiments.tex) \smallskip
\parbox{\textwidth}{\scriptsize The rows give the three arrival scenarios, the two load ratios  , the two rel
- (5-experiments.tex) Table~ gives the test means by factor level.
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize Moves per order counts the relocations per order at the two relocation mult
- (5-experiments.tex) The schedules behind these means were examined in a re-simulation.
- (5-experiments.tex) The programs also differed in their use of collaboration.
- (5-experiments.tex) Over the \MechRounds{} rounds of the three runs of PCE, \MechConfirmed{} conditional children reached confirmation, and 
- (5-experiments.tex) Of the \MechIncOnly{} children that the twin test would have rejected, \MechTied{} had the same confirmation mean as the
- (5-experiments.tex) The remaining \MechWorse{} children had a higher confirmation mean than their twin.
- (5-experiments.tex) A replay examined whether these differences exceed the variation between cases.
- (5-experiments.tex) The replay also counted the decisions at which the new condition of a child was on (Fig.~ (c)).
- (5-experiments.tex) All \MechNominated{} admitted children were nominated for promotion, \MechPassed{} beat the incumbent on the promotion c
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize Test and Transfer give the three-run mean of the per-run frozen programs (m
- (5-experiments.tex) Table~ and Fig.~ compare the three confirmation rules over their design runs.
- (5-experiments.tex) These contrasts do not establish that the rule itself lowers the tardiness, for four reasons.
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize Calls count the calls of the two agents.
- (5-experiments.tex) The rule had a clearer effect on the structure of the evolved programs (Table~ ).
- (5-experiments.tex) The two agents worked under token limits that were often binding (Supplementary Table~ ).
- (5-experiments.tex) The deployed program shows how conditional structure accumulated in one run of PCE (Fig.~ ).
- (5-experiments.tex) The program has \ProgSwitches{} switches and \ProgLeaves{} leaves over \ProgConditions{} conditions, all built on the co
- (5-experiments.tex) Table~ gives the design cost.
- (5-experiments.tex) Online, the frozen program needs neither an LLM call nor a solver.
- (5-experiments.tex) For the operation of an RHCA system, the results carry three messages.
- (6-conclusion.tex) This paper formulated the RHCA scheduling problem, in which idle workers and robots are relocated between cells while or
- (6-conclusion.tex) In three design runs, such a test would have rejected \MechIncOnly{} of the \MechBeatInc{} conditional children that PCE
- (6-conclusion.tex) Three limitations bound these results.
- (6-conclusion.tex) Three directions follow.

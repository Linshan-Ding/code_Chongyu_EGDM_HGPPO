# Reverse outline (first sentence of every paragraph)

- (1-introduction.tex) \IEEEPARstart{O}{nline} scheduling programs decide at every event within a fraction of a second, while the effect of eac
- (1-introduction.tex) Two properties of this setting limit current LLM-driven design.
- (1-introduction.tex) This paper proposes paired conditional evolution (PCE), a dual-agent framework that designs online scheduling programs o
- (2-literature.tex) Dynamic scheduling reacts to arrivals and disturbances by rescheduling or by dispatching rules~ .
- (2-literature.tex) A scheduling heuristic is scored by simulation on a finite sample of cases, so its fitness is both costly and noisy~ .
- (2-literature.tex) LLMs can act as variation operators that write and modify code~ or as optimizers driven by scored solutions~ .
- (2-literature.tex) Table~ positions PCE against the closest studies.
- (3-problem.tex) The application is online scheduling of a reconfigurable human--robot collaborative assembly system.
- (3-problem.tex) Order   requests one unit of a product   from the family  .
- (3-problem.tex) The scheduler observes released orders only.
- (4-method.tex) Paired conditional evolution (PCE) designs a scheduling program offline and deploys it unchanged (Fig.~ ).
- (4-method.tex) A program is a binary tree whose internal nodes are switches and whose leaves are planners.
- (4-method.tex) A leaf   decides relocation and dispatching at an event (Fig.~ (c)).
- (4-method.tex) Two agents generate the edits of a round, as steps 2 and 3 of Fig.~ show.
- (4-method.tex) The diagnosis agent explains the recent search.
- (4-method.tex) The design agent turns the hypothesis into edits.
- (4-method.tex) The two roles return different products.
- (4-method.tex) An edit   of the design agent changes fields of the active leaf of  , the leaf on the first branch of the tree, and stat
- (4-method.tex) The pair separates the effect of an edit from that of its condition.
- (4-method.tex) All comparisons are paired.
- (4-method.tex) Discovery runs   and all children on \NDiscovery{} short cases   with 8, 16 or 24 orders for the sizes S, M and L.
- (4-method.tex) If   at every decision state that   visits on the cases of  , then  , and   is eligible under neither  nor  .
- (4-method.tex) Under the twin test, an admitted condition must therefore switch on some of the confirmation cases and off on others.
- (4-method.tex) Promotion runs   and a lineup of eligible programs on \NPromotion{} full-size cases  .
- (4-method.tex) After promotion, the population   becomes the first \NPopulation{} distinct programs of the sequence formed by the new i
- (4-method.tex) The cost of a round is bounded whatever the agents propose.
- (4-method.tex) The archive of a run holds the cold program and every program that has entered  .
- (5-experiments.tex) The three sizes in Table~ are crossed with three arrival scenarios, two load ratios and two relocation multipliers, whic
- (5-experiments.tex) Table~ lists the eleven methods.
- (5-experiments.tex) The results come from two studies on one fixed registry of cases.
- (5-experiments.tex) We report the mean tardiness   in minutes, averaged over the cases of a panel with equal weights.
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize Each entry is the three-run mean of the lowest selection-panel mean among t
- (5-experiments.tex) Table~ traces the program that the freeze would select after each round.
- (5-experiments.tex) \smallskip
\parbox{\textwidth}{\scriptsize Cut counts the replies that ended at their token limit.
- (5-experiments.tex) Table~ counts what the two agents delivered.
- (5-experiments.tex) The empty hypothesis of Section~ allows an observational comparison of the rounds with and without a valid hypothesis.
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize Mean and Max are taken over the rounds, for the repair call over the \Repai
- (5-experiments.tex) Table~ relates the consumption of PCE to the limits of a round.
- (5-experiments.tex) PCE attained the lowest test mean of the eleven deployed programs, \MeanPCE{} min (Table~ ).
- (5-experiments.tex) \smallskip
\parbox{\textwidth}{\scriptsize   is PCE minus the method,   is adjusted over the ten comparisons of each pan
- (5-experiments.tex) The advantage held across sizes and factor levels.
- (5-experiments.tex) \smallskip
\parbox{\textwidth}{\scriptsize The rows give the three arrival scenarios, the two load ratios  , the two rel
- (5-experiments.tex) \smallskip
\parbox{\textwidth}{\scriptsize Run A uses the design seed 101, run B uses 211 and run C uses 307.
- (5-experiments.tex) The single runs agree with the deployed programs (Table~ ).
- (5-experiments.tex) The transfer panel keeps the cells and resources of sizes M and L but sets the order counts to \NOrdersTransferM{} and \
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize Test and Transfer give the three-run mean of the per-run frozen programs (m
- (5-experiments.tex) Table~ and Fig.~ compare the confirmation rules over their three runs.
- (5-experiments.tex) Four observations qualify this result.
- (5-experiments.tex) The effect of the rule on the structure of the evolved programs is clearer (Table~ ).
- (5-experiments.tex) Fig.~ follows the conditional children of PCE through the stages.
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize   is the paired difference of the conditional child to the incumbent   and 
- (5-experiments.tex) Table~ lists the \MechPromoted{} promotions.
- (5-experiments.tex) The twin comparison on the short confirmation cases was a poor guide to the comparison on full-size cases (Fig.~ (b)).
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize Forwarded edits passed discovery.
- (5-experiments.tex) Table~ splits the edits of PCE by slot.
- (5-experiments.tex) The deployed program shows how conditional structure accumulates under PCE (Fig.~ ).
- (5-experiments.tex) The program has \ProgSwitches{} switches and \ProgLeaves{} leaves over \ProgConditions{} conditions, all built on the co
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize Calls count the calls of the two agents.
- (5-experiments.tex) Table~ gives the design cost.
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize P95 is the mean over the cases of a size of the per-case 95th percentile of
- (5-experiments.tex) Online, the frozen program needs neither an LLM call nor a solver (Table~ ).
- (5-experiments.tex) Four observations carry over to practice.
- (6-conclusion.tex) This paper proposed PCE, a dual-agent framework that designs online scheduling programs offline with a micro-population 
- (6-conclusion.tex) In the online scheduling of a reconfigurable human--robot collaborative assembly system, the deployed program of PCE att
- (6-conclusion.tex) The evidence has the following limitations.
- (6-conclusion.tex) Four directions follow.

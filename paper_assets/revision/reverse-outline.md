# Reverse outline (first sentence of every paragraph)

- (1-introduction.tex) \IEEEPARstart{R}{econfigurable} assembly systems follow changing demand by rearranging their resources~ , and human--rob
- (1-introduction.tex) Existing studies address parts of this problem.
- (1-introduction.tex) Evolutionary computation automates this design.
- (1-introduction.tex) This paper separates the two tasks.
- (2-literature.tex) \smallskip
\parbox{\columnwidth}{\scriptsize For a cited study, a check mark means that its title states the attribute, 
- (2-literature.tex) Reconfigurable manufacturing systems adjust their capacity and functionality by changing their modules~ .
- (2-literature.tex) Dynamic scheduling reacts to events such as order arrivals by rescheduling or by online dispatching~ .
- (2-literature.tex) Lookahead policies choose a decision by simulating its consequences~ .
- (2-literature.tex) Hyper-heuristics search a space of heuristics instead of solutions~ , and genetic programming is the most studied way to
- (2-literature.tex) LLMs have entered evolutionary computation as variation operators and as designers of algorithms~ .
- (2-literature.tex) LLMs also optimize numeric vectors.
- (3-problem.tex) Fig.~ (a) shows a reconfigurable human--robot collaborative assembly system.
- (3-problem.tex) Order   requests one unit of a product   from the family  .
- (3-problem.tex) Resources relocate between cells while production runs.
- (3-problem.tex) Let   be the orders of an instance and   the set of their operations, with   the stage of operation  .
- (4-method.tex) The forecast-augmented rollout scheduler (FARS) decides relocations and operation starts at every event with a fixed dec
- (4-method.tex) Orders become known at their release times, and a decision at time   uses only the orders with  .
- (4-method.tex) FARS is a scheduler   that maps each state   to an action in  .
- (4-method.tex) FARS anticipates the next   orders from the timing and the product mix of the recent releases.
- (4-method.tex) Three signals of the recent releases indicate demand pressure, namely a change of the product mix, a rush of arrivals an
- (4-method.tex) A rollout simulates the released unfinished orders and the forecast orders from the current state to completion under a 
- (4-method.tex) Relocation plans are evaluated only when a reconfiguration is feasible, that is, when the dwell time has passed, coverag
- (4-method.tex) Operation starts are then chosen on   one at a time.
- (4-method.tex) The evolutionary algorithm searches   offline with an archive, three parents per generation and the LLM as the variation
- (4-method.tex) The LLM thus takes the place of the mutation and crossover operators of a conventional evolutionary algorithm.
- (4-method.tex) The design runs evaluated candidates with two options that the deployed scheduler disables.
- (5-experiments.tex) All instances come from the generator of Section~ , whose distributions Supplementary Section~ lists.
- (5-experiments.tex) Every case is a distinct instance.
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize All methods start from the same public starting point and use the same deve
- (5-experiments.tex) Table~ lists the compared methods.
- (5-experiments.tex) Three compared methods are variants of paired conditional evolution (PCE), the program-evolution method of the pre-regis
- (5-experiments.tex) All LLM-based methods, FARS included, called DeepSeek-V4.1-Flash with thinking enabled and high reasoning effort.
- (5-experiments.tex) Each of the \NDesignsFARS{} runs of FARS and the \NDesignsControls{} runs of the compared methods was simulated once on 
- (5-experiments.tex) The comparison is retrospective.
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize   is the mean of FARS minus that of the method in minutes, with the relativ
- (5-experiments.tex) FARS had the lowest mean tardiness of the seven methods on each test set (Table~ ), \MainFARS{} min on the main set, \DF
- (5-experiments.tex) On the D4 set, the differences were negative against every compared method, but every interval included zero and no adju
- (5-experiments.tex) On the generalization set, FARS was \GenRed{}\% below the best compared method, \GenBestName{}.
- (5-experiments.tex) Fig.~ compares the case means of FARS with those of the best compared method of each set.
- (5-experiments.tex) \smallskip
\parbox{\textwidth}{\scriptsize Means over the design runs of each method, with the factor levels of Section~
- (5-experiments.tex) Table~ breaks the main-set means down by factor level.
- (5-experiments.tex) The last two rows of Table~ describe the schedules.
- (5-experiments.tex) Four ablations switch off one part of FARS in each of the ten evolved schedulers and keep all other parameters.
- (5-experiments.tex) Without the rollouts (A4), the mean tardiness rose by \NoRolloutMain{} min or \NoRolloutMainPct{}\% on the main set, by 
- (5-experiments.tex) Without the pressure response (A2), the mean rose by \NoSurgeMain{} min on the main set for \NoSurgeMainWorse{} of the t
- (5-experiments.tex) Fig.~ places the evolved parameters of the ten runs between their bounds (Supplementary Table~ ).
- (5-experiments.tex) The compared methods come from an earlier study whose protocol was locked before its test panels were generated (Supplem
- (5-experiments.tex) These panels were used before FARS existed, so Table~ is descriptive.
- (5-experiments.tex) \smallskip
\parbox{\columnwidth}{\scriptsize Calls and output tokens of the LLM, reasoning included, and simulated order
- (5-experiments.tex) A design run of FARS made \CallsFARS{} LLM calls and received \TokensFARSk{}k output tokens on average, between \TokensF
- (5-experiments.tex) The evolved scheduler makes no LLM call.
- (5-experiments.tex) Comparing relocation plans by rollouts paid off most where relocations were slow.
- (5-experiments.tex) Short-term order forecasts were worth most when due dates were tight, where removing them (A1 in Fig.~ ) added \NoForeca
- (5-experiments.tex) The scheduler decides an event within milliseconds and makes no LLM call during production, so the LLM is needed only wh
- (6-conclusion.tex) This paper formulated the dynamic scheduling of reconfigurable human--robot collaborative assembly as a semi-Markov deci
- (6-conclusion.tex) In a retrospective comparison on \NDistinct{} test instances with six methods that evolve whole scheduling programs, FAR
- (6-conclusion.tex) The evidence has several limitations.
- (6-conclusion.tex) These limits point to the next steps.

# Facts: results (Sections V-B to V-H, S5 and S6)

Every number is printed through `paper_assets/scripts/make_tables.py`; each claim below is asserted there under
its tag, so a changed result stops the build.

## Deployed programs (test panel 288 cases, transfer panel 48 cases)

- [A1] The deployed PCE program has the lowest test mean tardiness of the eleven programs.
- [A2] Post hoc, PCE beats each of the seven baselines on the test panel with Holm p < 0.05 over ten comparisons.
- [A3] Post hoc, the difference to PCE-T+LLM is not significant, those to PCE-T and PCE-U are.
- [A4] The median per-case difference of PCE is negative against every baseline at every size.
- [A5] PCE ranks first on M and L and third on S, behind PCE-T and PCE-T+LLM.
- [A6] Within S and within M, PCE beats EoH, EvoDR and Graph-Residual with Holm p < 0.05 over ten comparisons.
- [A7] On the transfer panel PCE has a lower mean than each baseline.
- [A8] On the transfer panel PCE beats Graph-Residual and the periodic and rolling-horizon methods with Holm p < 0.05, not EoH, EvoDR or Urgent-ATC.
- [A9] On the transfer panel PCE ranks third, behind PCE-T and PCE-U.
- [A30] The largest per-case P95 decision time of PCE on the test panel is below one second.
- [A31] At every level of scenario, load ratio, relocation multiplier and size, PCE beats each of the seven baselines.
- [A32] Every run of PCE has a lower test mean than every run of EoH and EvoDR.

## Confirmation rule (three runs per variant)

- [A10] PCE has the lowest three-run test mean of the three variants.
- [A11] Both pre-specified contrasts favor PCE with Holm p < 0.05 over two.
- [A12] Per run, PCE is lower than PCE-T in two of three seeds and than PCE-U in all three.
- [A13] The first-study runs of PCE-T average within 0.1 min of PCE, more than 1 min below the second-study PCE-T runs.
- [A14] The deployed program of the first-study PCE-T is within 0.1 min of the deployed PCE program on the test panel.
- [A15] No incumbent change of PCE-T came from a conditional child, while some of PCE did.
- [A16] The PCE archive holds more programs with switches than the PCE-T archive, and the PCE-U archive holds none.
- [A17] The program frozen from every PCE run contains at least one switch.
- [A27] On the 36 diagnostic cases, the final archive-best programs of PCE have the highest mean of the three variants.
- [A28] After 30 rounds every variant of PCE has a lower selection-panel mean than EoH and EvoDR.
- [A39] After 30 rounds the diagnostic panel ranks the six LLM-based methods in the same order as the selection panel.
- [A40] After 30 rounds the diagnostic mean of EvoDR is no lower than that of the cold program.
- [A35] On the selection panel, the final archive-best means of the three variants lie within 0.25 min, with PCE highest.
- [A29] PCE charged the most candidate episodes of the three variants and PCE-U the fewest.

## Conditional children of PCE

- [A18] None of the promoted conditional children of PCE had beaten its unconditional twin in confirmation.
- [A19] More than half of the admitted conditional children that do not beat their twin tie with it in confirmation.
- [A20] All but at most one of the tied conditional children also tie with their twin on the selection panel.
- [A21] At least two thirds of the conditional children that lost to their twin in confirmation beat it on the selection panel.
- [A36] At least three quarters of the promoted conditional children tied with their twin on the promotion cases and won by the tie-break on the program hash.
- [A22] The deployed program entered the population as an eligible conditional child, lost its promotion and won the selection panel against its twin.
- [A23] Each of the three switch conditions of the deployed program entered through a conditional child that did not beat its twin.
- [A37] The first two switch conditions of the deployed program reached the incumbent through promotion ties with their twins, and the child that added the third lost its promotion.
- [A76] One tied conditional child differs from its twin on the selection panel, and its mean is the higher one. Of the pairs with a nonzero twin difference in confirmation and an archived twin, fewer than half keep the sign of this difference on the selection panel, and the one child that beat its twin in confirmation and whose twin was archived has the higher selection mean.
- [A77] All but one of the conditional children that reverse the twin comparison on the selection panel come from one design run, one comes from a second run and none from the third.
- [A78] In most reversals the unconditional twin has a selection mean more than 0.4 min above that of the incumbent of its round, while the conditional child stays within 0.25 min of the incumbent. In the other reversals both children have a lower selection mean than the incumbent.
- [A79] The deployed program is one of the conditional children that lost to its twin in confirmation and has the lower selection mean.
- [A82] Several of the conditional children that lost to their twin, all from one design run, add one and the same condition, the negation of the root condition of the deployed program, and each of them reverses on the selection panel. The reversals therefore carry fewer distinct conditions than there are reversals, and the pairs are not independent. The same condition also heads two further admitted children of that run (rounds 13 and 16), which beat their twin in confirmation, so five of the 31 admitted children carry it.
- [A83] In every compiled pair of PCE and PCE-T the first branch of the conditional child is the whole unconditional child ([A38]). Outside rewrites, the unconditional child is the edited leaf alone exactly when the incumbent has more than six leaves (half the limit of 12 leaves). This applied to 30 pairs of PCE, all in rounds 20 to 29 of one run (A), where the incumbent held 8 or 9 leaves, and to no pair of PCE-T, where every edited program was a single leaf. Among the replayed pairs it concerns the twins of rounds 22 and 29 of run A, which both added the shared condition of [A82] and both reverse on the selection panel. An earlier version of the supplement stated that the size rule had applied to no pair; that sentence read the rule as acting on the conditional child only and was wrong.
- [A84] Apart from one rewrite, which replaced the planning leaf by a calendar leaf, the edit behind each of the nine replayed pairs changed one or two fields of the active leaf. The children with the shared condition of [A82] are nested: the first was built on the twin of the deployed program and each later one on its predecessor, and all write the condition identically, so wherever the condition is off they run the twin of the deployed program. Its active leaf is the heavy-congestion leaf of the deployed program, and the twins of these pairs run a leaf with fewer trial starts and a smaller buffer instead. The three pairs therefore repeat one comparison with three variants of the edited leaf.
- [A85] The deployed program is switch(c1, U, P) with U its unconditional twin, and U is P with the heavy-congestion leaf as its active leaf, while the active leaf of P is the moderate-congestion leaf. The two programs therefore prescribe different decisions only in moderate congestion (c1 <= 0 < c2), where the twin runs the heavy-congestion leaf.

## Replay of the conditional children that lost to their twin (Section V-D, V-F and Supplementary Section S5)

The conditional children of PCE that beat the incumbent but lost to their unconditional twin on the confirmation
cases, and these twins, were simulated once more: on the confirmation cases of their round, on the selection panel
and on the diagnostic panel (`paper_assets/scripts/twin_replay.py`, per-episode rows in
`paper_assets/derived/twin-replay.csv`, summaries by `derive.py` twins()). The replay calls no LLM and adds no
instance. It was designed after the selection means of these programs were known, so the paper reports it as
exploratory. The intervals and tests are those of the study (`agent/formal/statistics.py`), with Holm's adjustment
over the pairs. The counts of pairs by the position of their interval are printed as they come out and are not
asserted, because the text follows the result.

- [A80] The replay holds one row for every program and every one of its confirmation, selection and diagnostic cases. It reproduces every recorded confirmation score and every released selection mean, and the replayed means of each pair equal the released selection means and the recorded confirmation difference.
- [A81] No decision of the replayed deployed program ends in a leaf that the implications between its conditions exclude, and the program decides in heavy congestion more often on the selection cases than on the short confirmation cases of its round.
- [A86] On the selection panel, the twin of every pair with the shared condition has a higher mean than the incumbent of its round, which was itself replayed, and the 95% interval of every child of these pairs against that incumbent holds zero (Supplementary Table of child and twin against the incumbent).
- [A87] On the selection panel, the 95% interval of the twin difference lies below zero for some, not all, of the pairs with the shared condition of [A82], all from one run, and it holds zero for every other reversal, that of the deployed program among them. One pair lies above zero, by less than 0.01 min, and it is not a reversal. After Holm's adjustment over the nine pairs, only the pair below zero with the largest difference and the pair above zero stay significant. The diagnostic interval of the deployed program and its twin holds zero as well.
- [A88] For the pairs with the shared condition, the lowest share of decisions with the condition on over the confirmation cases of their rounds exceeds the highest share on the selection panel by more than 15 percentage points.
- [A89] On the diagnostic panel, which no decision used, every twin difference has the sign that it has on the selection panel. The pairs whose diagnostic interval lies below zero carry the shared condition and come from one run, and only the first of the pairs below zero on the selection panel lies below zero on both panels. The pairs whose diagnostic interval lies above zero are not reversals, the pair above zero on the selection panel is among them, and each differs by less than the printed bound, which is at most 0.05 min.
- The shares of decisions by regime that fig-program prints are compared with the macros of the text when the figures are built (`paper_assets/figures/data_program.py`).

## First study

- [A33] Every predicate of the gated controller evaluated true, so it applied every requested edit.
- [A34] In the registered analysis of the first study, PCE-T+LLM beats each of the seven baselines with Holm p < 0.05 over ten.

## Search progress, agents and edits (Supplementary Tables S9 to S13; `paper_assets/scripts/derive.py` search())

The counts come from the round records of the second study (`outputs/pce-ablation-v1/formal/.../round.json`: `inner`,
`slots`, `edits`, `feedback`, `hypothesis`) and, for the first study, from `outputs/formal-v4/formal/inner-receipts.csv`
and `design-budgets.csv`. A reply is cut exactly when it ends at its output cap (`finish_reason == "length"`).

- [A45] After 30 rounds the first-study runs of PCE-T have a lower selection-panel and diagnostic mean than each second-study variant, and the two panels rank the seven series alike.
- [A46] Each of the three variants attained half of its final selection-panel gain within the first ten rounds.
- [A47] Each variant gained more than 5 min on the selection panel over the cold program, EoH less than 3 min and EvoDR less than 1 min.
- [A48] For every LLM-based design method, between a quarter and a half of the diagnosis replies were cut at the output cap.
- The cap of the diagnosis agent is 2,200 tokens for every method of Supplementary Table S10 except PCE-T+LLM, whose outer LLM
  chooses the token split (1,800 to 3,800 tokens for the diagnosis agent) and two to four slots in each round
  (`agent/formal/outer.py`: `TOKEN_SPLITS`, `ALLOCATIONS`). A round has four slots under PCE, PCE-T and PCE-U and
  five under EoH and EvoDR (asserted in `make_tables.py`).
- [A66] In the replies of the second study that were cut at the cap, reasoning tokens account for more than 95% of the output tokens, and for more than 90% in the complete replies.
- [A49] The diagnosis agent of PCE delivered a valid hypothesis in about half of the rounds (46 of 90; 30 replies cut, 14 hypotheses over 400 characters), the fewest of the three variants.
- [A50] Pooled over the three variants, rounds with and without a valid hypothesis changed the incumbent at rates within five percentage points, and the direction of the difference differs between the variants (PCE: lower with a hypothesis).
- [A51] The design reply was cut at the output cap in more than a third of the rounds of PCE, PCE-T and PCE-U and in fewer than a tenth of the rounds of EoH and EvoDR.
- [A52] EoH and EvoDR compiled more than 95% of their requested edits, PCE about four fifths, and PCE-T and PCE-U fewer than PCE.
- [A53] Every round of EoH and EvoDR compiled at least one edit, while more than ten rounds of each variant of PCE compiled none.
- [A67] PCE-U simulated fewer than half as many programs as PCE and charged fewer than three fifths of its candidate episodes.
- [A55] The population of PCE held six programs in more than four fifths of the rounds.
- [A56] Under PCE, local edits supplied the most forwarded edits, eligible children and incumbent changes of the slot operators, and rewrites compiled as often as local edits but led to one incumbent change.
- [A57] The two promoted conditional children that strictly beat their twin on the promotion cases had lost to it in confirmation.
- The study holds no controlled comparison of rounds with and without a hypothesis: the rounds were not assigned at
  random. The paper therefore states that the contribution of the diagnosis agent is not established.

## Factor levels and single runs (Table V and Supplementary Table S7)

- [A59] The best baseline is EoH at eight of the ten factor levels and Urgent-ATC at scenario D1 and at the fast relocation.
- [A60] PCE has the lowest mean of all eleven programs at every factor level except size S.
- [A61] The relative gap of PCE to the best baseline is largest at size S and falls with the size, while the absolute gap grows with the size.
- [A65] For every method, the mean tardiness is higher at the high load ratio, at the slow relocation and in scenario D4 than in D3 than in D1.
- [A62] Each of the 15 runs of PCE, PCE-T, PCE-U and of the first-study PCE-T and PCE-T+LLM has a lower test mean than every run of EoH, EvoDR and Graph-Residual.
- [A63] The program frozen from run B of PCE wraps the leaf frozen from run A of the first-study PCE-T in a switch that is on in every state, and both have the same test and transfer means.
- [A64] On the transfer panel, the runs of the PCE variants and of EoH overlap.

## Design cost and decision times (Table VIII and Supplementary Table S14)

- [A54] PCE compiled fewer edits and charged fewer candidate episodes than EoH and than EvoDR, with more LLM calls and output tokens.
- [A68] PCE needed the repair call in more rounds than EoH and EvoDR.
- [A69] The first-study runs of PCE-T took more than 1.5 times the wall-clock time of their repetition in the second
  study, with the same seeds and limits. Wall-clock times are compared only within a study.
- [A58] At size L, each of the five programs in the planner language has a larger mean P95 decision time than each of the six other programs, and only PCE-T+LLM exceeds one second on a case.

## Schedule behavior and the fixed-layout reference (Table VI; `paper_assets/scripts/schedule_stats.py`)

Post hoc and exploratory. After the test results were known, `schedule_stats.py` simulated the deployed programs of
PCE, EoH, EvoDR, Urgent-ATC, Periodic-ATC and RH-ALNS (three online seeds) once more on the 288 test cases and wrote
`paper_assets/derived/schedule-stats.csv`. The run calls no LLM, changes no file under `outputs/`, `environment/` or
`agent/`, and takes no part in any design, tuning or selection decision. Graph-Residual is not re-simulated because
its trained network is not in the repository, and RH-MILP because its solver stops at a wall-clock limit, so another
machine need not reproduce its schedules. The fixed-layout reference (`Fixed-ATC`) keeps the initial layout and
dispatches by the ATC index with the look-ahead parameter of Urgent-ATC. It was not tuned, it has no published values
and it is a reference, not a compared method.

Definitions. Moves per order is the number of resource relocations of a case divided by its orders. Transit and
busy are the shares of the resource time, the number of resources times the makespan, that the resources spent in
relocation and in processing. The mode shares count operations. A move stays within a stage when the origin and the
target cell belong to the same stage. All statistics are means over the cases with equal weights, for RH-ALNS after
averaging over its three online seeds.

- [A70] The re-simulation reproduces the published mean tardiness of every test case of each of the six methods within 1e-8 min, and their re-simulated test means and factor-level means equal the released ones.
- [A71] PCE and EoH have the lowest test means of the six re-simulated methods and Periodic-ATC and RH-ALNS the highest. The four programs with the lowest tardiness make fewer moves per order than Periodic-ATC and RH-ALNS, and the resources of RH-ALNS spend more time in transit than those of PCE.
- [A72] From the fast to the slow relocation, the four programs with the lowest tardiness make fewer moves per order, while Periodic-ATC and RH-ALNS make more. The load ratio changes the moves per order of PCE less than the relocation multiplier does.
- [A73] PCE and EoH run the highest shares of operations in mode HR and the fixed-layout reference the lowest, and they make a larger share of their moves within a stage than the other re-simulated programs. Periodic-ATC and RH-ALNS reach higher shares of mode HR than EvoDR and Urgent-ATC at a higher tardiness, so the share alone does not order the methods.
- [A74] The fixed-layout reference never relocates and has the highest mean tardiness. Greedy relocation with the same index (Urgent-ATC) lowers it by more than a third, and the program of PCE lowers it further. The gain of greedy relocation is positive at both relocation multipliers and larger at the fast one. The resources of the reference are busy for a smaller share of their time than under every relocating program.
- [A75] PCE has the lowest share of tardy orders of the seven schedules, and this share exceeds 80%. Most orders are tardy under every schedule, which the paper states without naming a cause.
- The analysis does not separate the effect of the number of moves from that of the collaborative operations, and
  it does not show why a program has a lower tardiness. The paper therefore reports these statistics as descriptions.

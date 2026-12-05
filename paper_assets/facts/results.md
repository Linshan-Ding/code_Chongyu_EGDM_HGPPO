# Facts: results (Sections V-B to V-G, S5-S7)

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

## First study

- [A33] Every predicate of the gated controller evaluated true, so it applied every requested edit.
- [A34] In the registered analysis of the first study, PCE-T+LLM beats each of the seven baselines with Holm p < 0.05 over ten.

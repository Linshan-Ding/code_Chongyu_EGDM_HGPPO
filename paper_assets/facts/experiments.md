# Facts: experimental protocol (Section V-A, S4-S7)

Read at commit 13b7419 of the code repository. Between 7c16454 and 13b7419, `git diff --stat` touches no file under
`configs/`, `data/`, `environment/` or `agent/paper/`, so the problem facts verified at 7c16454 still hold. The later commits on the paper branch touch only `paper_assets/`
(`git diff --stat 13b7419 -- . ':(exclude)paper_assets'` is empty), so the lists hold for them as well.

## Studies

- First study `formal-v4` (registered primary `always`): eight design and baseline methods, three design seeds,
  30 rounds, panels of `reproducibility/formal_v4_paper.PANELS`; blind (here: test) and transfer cases evaluated
  and unblinded before the second study.
- Second study `pce-ablation-v1` (`outputs/pce-ablation-v1/summary.json`, analysis =
  supplement_on_previously_unblinded_fixed_cases): arms fixed-pooled (registered primary), pce-incumbent-only and
  pce-u-only; seeds 101, 211, 307; 30 rounds; the original case registry recovered
  (`reproducibility/pce_inputs.py:33-79`), historical comparators copied from the first study
  (`pce_inputs.py:82-110`). Pre-specified contrasts: fixed-pooled vs pce-incumbent-only and pce-incumbent-only vs
  pce-u-only, Holm over 2 (`outputs/manuscript/paired-contrasts.csv`).
- The paper method pce-incumbent-only was chosen after the second study had been evaluated
  (`outputs/manuscript/paper-method.json`: selection = post_hoc_after_supplemental_results).
- Budget deviation: pce-incumbent-only, seed 211, round 15 has 16,641 known output tokens and a repair request that
  timed out with a cap of 7,800 tokens, so the round may have used up to 24,441 tokens against the 17,800 cap
  (`outputs/pce-ablation-v1/round-costs.csv`, `reproducibility/pce-ablation-v1/transport-failures/`). Logical calls
  742 of the registered 810; physical attempts 743.
- Decision times of the second-study arms were measured on a different machine than those of the first-study
  methods (`outputs/pce-ablation-v1/报告.md`).

## Public repository (data and code statement; checked 2026-12-07)

- `https://github.com/Linshan-Ding/code_Chongyu_EGDM_HGPPO` is public, its default branch is `main` (commit 0029340
  on 2026-12-07), it has no license file and its README is in Chinese (GitHub REST API and
  `git ls-tree -r origin/main`).
- `main` holds the code (`agent/`, `environment/`, `data/` with `data/generator.py`, `scripts/`, `reproducibility/`,
  `tests/`) and the results of both studies:
  - first study, `outputs/formal-v4/formal/`: per-case results (`blind/per-case.csv` with 3,168 rows,
    `transfer/per-case.csv`), frozen programs (`deployment/*.json`), `freeze.json` with the catalog and the selection
    scores of 253 archived programs, token receipts of the requests (`inner-receipts.csv`, `outer-receipts.csv`);
  - second study, `outputs/pce-ablation-v1/`: `freeze.json` with the catalog and the selection scores of 114
    archived programs, per-case results (`blind/deployment-cases.csv`, `blind/seed-cases.csv`, `transfer/`), and
    `reproducibility/pce-ablation-v1/pce-run-records.tar.gz` with 20,647 members, among them the 742 requests and
    742 replies of the two agents with their token usage (`receipt.usage`).
- The evidence archive of the first study is not in the repository (only `正式实验证据.zip.sha256`), so the LLM
  requests and replies of the first study and its archived schedules are not public. Section S6 therefore claims
  run records for the second study only.
- `python -m reproducibility` verifies the published files and recomputes the rankings and the paired statistics
  from the per-case results without an LLM call (README of the repository, `reproducibility/__main__.py`).
- The writing chain under `paper_assets/` on `main` is that of pull request 4 (merged 2026-12-05). The later
  commits of the paper branch reach `main` only with a new pull request.

## Statistics (`agent/formal/statistics.py`)

- Deployed comparison: PCE against the ten other deployed programs, Holm over ten (post hoc family,
  `paper_assets/derived/deployed-vs-pce.csv`, reproduces `outputs/manuscript/deployment-ranking.csv`).
- Two-level stratified bootstrap with 10,000 draws; configuration-level sign-permutation test with 40,000 sign
  vectors, seed 20261126.

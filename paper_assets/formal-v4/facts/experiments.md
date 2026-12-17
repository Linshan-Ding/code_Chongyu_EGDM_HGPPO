# Facts: experimental protocol (Section V-A, S4-S6)

Verified against commit 7c16454 of the code repository. Numbers are printed only through the macros that
`paper_assets/formal-v4/scripts/make_tables.py` writes from the result files named below.

## Panels (`agent/formal/protocol.py:98-214`)

- 24 retained physical settings = 3 sizes x scenarios D1, D3 x load 0.65, 0.95 x relocation multiplier 0.5, 2.0.
- Per design seed and round: discovery 4 cases, panel A 4 cases, panel B 4 cases, promotion 2 cases; discovery and confirmation cases are shortened to 8, 16 or 24 orders for S, M, L; promotion cases keep full size. Every case is a distinct registered instance (`protocol.py:149-160`, `evolution.py:119-132`).
- Tuning 36 cases, diagnostic 36 cases, selection 144 cases (4 per setting), blind 288 cases (8 per setting), graph training 108 cases with 12, 24 or 32 orders; transfer 48 cases: M settings with 50 orders and L settings with 100 orders, 2 per setting (`protocol.py:161-182,207-212`).
- All case seeds are distinct (`protocol.py:120-123,213`).

## Methods

- Generative: fixed-pooled, always, adaptive, random-workflow, EoH adaptation, EvoDR adaptation; 3 design seeds x 30 rounds each (`protocol.py:16,103-104`).
- Graph-Residual: graph action-value model (hidden 24, 2 layers) over candidate relocation plans trained on counterfactual continuation tardiness with a Huber loss, AdamW, learning rate 0.001, checks every 5 epochs, patience 8, at most 120 epochs, 3 seeds; ATC dispatch after the chosen plan (`agent/formal/graph_learning.py:183-287`, `protocol.py:201-203`). Best epochs 30, 20, 25 (`outputs/formal-v4/formal/实验结果.md`).
- Periodic-ATC: periodic relocation rule with ATC dispatch; tuned over period {5, 10, 20} min x k {1, 2, 4}; frozen period 20, k 1 (`protocol.py:82-85`, report).
- Urgent-ATC: at every event a greedy relocation of at most two moves that minimizes squared stage clearance times under the urgent workload, then ATC dispatch; tuned k {0.5, 1, 2, 4}; frozen k 1 (`agent/formal/simulation.py:122-139`).
- RH-MILP: rolling-horizon MILP on visible jobs solved by HiGHS; grid time limit {0.1, 0.2, 0.4} s x moves {1, 3}; frozen 0.4 s and 1 move (`protocol.py:87-90`, `agent/baselines/optimization.py`).
- RH-ALNS: rolling-horizon ALNS over the current resource rematching; grid iterations {20, 40, 80} x moves {2, 4}; frozen 20 iterations and 2 moves; online seeds 457, 631, 829 averaged per case (`protocol.py:33,91-94`, `agent/baselines/alns.py`).
- Each rule grid was scored on the 36 tuning cases; the two best settings were scored again on the 144 selection cases, which chose the frozen setting (`agent/formal/selection.py:26-51,96-99`, `rule-tuning.json`). Urgent-ATC: tuning ranked k = 2 (204.35) above k = 1 (207.18); selection chose k = 1.

## Statistics (`agent/formal/statistics.py`)

- Case-equal mean tardiness; paired 95% intervals from 10,000 two-level stratified bootstrap resamples (configurations within size, cases within configuration); paired sign-permutation test at configuration level with 40,000 sign vectors, seed 20261126; Holm correction.
- Registered family: always against the other 10 methods. Post hoc family used in this paper: all 55 unordered pairs, Holm over 55 (`outputs/paper/blind-pairwise.csv`). Transfer comparisons are recomputed with the same code and the same 55-pair family (`paper_assets/formal-v4/scripts/derive.py`, `paper_assets/formal-v4/derived/transfer-pairs.csv`); the registered family is recomputed in `derived/blind-registered.csv` and matches `blind/summary.json`.

## Registration and designation

- The registered primary was always (`protocol.py:14`). The paper reports fixed-pooled, a presentation decision made after the blind evaluation (`reproducibility/paper.py:14-15`, README).

## Qualitative claims

- Listed with the results in `results.md`, each guarded by an assertion in `make_tables.py`.

## Audits

- Schedule replay: 7,776 archived blind schedules and 1,296 transfer schedules replayed; 343,200 and 46,800 order completions checked (`outputs/paper/schedule-replay-audit.json`).
- Online information: 31,906 decisions with identical visible states under perturbed future orders gave identical actions over 27 solver configurations (`outputs/formal-v4/formal/实验结果.md`, `online-information.json`).

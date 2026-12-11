"""Paired conditional evolution of online scheduling programs (study version 2).

Package layout
--------------
problem    instance schema, generator and file formats
sim        discrete-event simulator, feasibility checks, states and actions
dsl        scheduling-program language, switch trees, paired edits, rollout
llm        chat client, sealed requests and receipts, budget ledger, offline stub
search     evaluation service, PCE and its ablations, comparison methods
baselines  dispatching rules, RH-ALNS and the exact MILP reference
study      protocol lock, panels, runner, evaluation, statistics, report
"""

__version__ = "2.0.0"

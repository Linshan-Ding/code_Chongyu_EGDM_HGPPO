#!/usr/bin/env bash
set -euo pipefail

# Slurm executes a spool copy of this file. The submission directory is the project root.
if [[ -n ${SLURM_SUBMIT_DIR:-} ]]; then
  cd -- "$SLURM_SUBMIT_DIR"
else
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
fi
if [[ ! -f scripts/run_all.py ]]; then
  echo 'Start the Slurm job from the extracted project root.' >&2
  exit 2
fi
if [[ $# -eq 0 ]]; then
  echo 'Usage: bash scripts/run_pce_ablation.sh PHASE [OPTIONS]' >&2
  exit 2
fi
phase=$1
shift
python_bin=${PCE_PYTHON:-"$PWD/.venv/bin/python"}
if [[ ! -x "$python_bin" ]]; then
  echo "Python interpreter is unavailable: $python_bin (set PCE_PYTHON to an executable path)" >&2
  exit 2
fi
affinity=$("$python_bin" -c 'import os; print(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)')
allocated=${SLURM_CPUS_PER_TASK:-$affinity}
requested=${PCE_WORKERS:-12}
design=${PCE_DESIGN_WORKERS:-3}
for n in "$affinity" "$allocated" "$requested" "$design"; do
  if [[ ! $n =~ ^[1-9][0-9]*$ ]]; then
    echo "Invalid CPU or worker count: $n" >&2
    exit 2
  fi
done
workers=$requested
if (( allocated < workers )); then workers=$allocated; fi
if (( affinity < workers )); then workers=$affinity; fi
if (( workers < design )); then design=$workers; fi
run_root=${PCE_RUN_ROOT:-"$PWD/result/pce-ablation-v1"}
exec "$python_bin" -u scripts/run_all.py "$@" --profile pce-ablation --phase "$phase" \
  --root "$run_root" --workers "$workers" --design-workers "$design"

#!/bin/bash
# CPU-only post-run verification; no training and no GPU allocation.
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH --nodelist=cmpt046
#SBATCH --gres=none
#SBATCH -c 4
#SBATCH --mem=2G
#SBATCH -t 00:05:00
#SBATCH -J tai_indep_audit
set -euo pipefail
TASK_HOME="$HOME/tai_independent_confirmation_20261202"
TASK_WORK="$(cat "$TASK_HOME/SUBMITTED_WORKDIR")"
BASE=/tmp/tai-december-c115550802-854018
test -f "$TASK_WORK/study/COMPLETE.json"
test -f "$TASK_WORK/study/analysis/VERIFICATION.json"
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$TASK_WORK/src"
"$BASE/venv/bin/python" "$TASK_HOME/audit_checkpoints.py" \
    --study "$TASK_WORK/study" --features "$BASE/work/cache/features.npz" \
    --out "$TASK_HOME/audit_${SLURM_JOB_ID}.json"

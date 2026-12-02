#!/bin/bash
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH --nodelist=cmpt046
#SBATCH --gres=gpu:nvidia_geforce_rtx_5050:1
#SBATCH -c 4
#SBATCH --mem=10G
#SBATCH -t 00:20:00
#SBATCH -J tai_checkpoint
#SBATCH -o logs/%x_%j.out
set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
umask 077
TASK_HOME="$HOME/tai_december_checkpoint_20261202"
BASE=/tmp/tai-december-c115550802-854018
TASK_WORK="${TMPDIR:-/tmp}/tai-checkpoint-${USER}-${SLURM_JOB_ID}"
mkdir "$TASK_WORK"
mkdir "$TASK_WORK/runs"
cp -a "$SLURM_SUBMIT_DIR" "$TASK_WORK/src"
preserve() {
    code=$?
    trap - EXIT
    tar -czf "$TASK_WORK/artifacts.tar.gz" -C "$TASK_WORK" runs src
    cp -n "$TASK_WORK/artifacts.tar.gz" "$TASK_HOME/artifacts_${SLURM_JOB_ID}.tar.gz" || true
    printf 'exit=%s\nworkdir=%s\narchive_bytes=%s\n' "$code" "$TASK_WORK" "$(stat -c %s "$TASK_WORK/artifacts.tar.gz")" > "$TASK_HOME/logs/completion_${SLURM_JOB_ID}.txt"
    exit "$code"
}
trap preserve EXIT
export LD_PRELOAD=/lib/x86_64-linux-gnu/libcuda.so.1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLCONFIGDIR="$TASK_WORK/mpl"
export PYTHONUNBUFFERED=1
PYTHON="$BASE/venv/bin/python"
# Abort rather than redownload/recompute completed work if node-local retention expired.
test -x "$PYTHON"
test -f "$BASE/work/cache/features.npz"
cd "$TASK_WORK/src"
nvidia-smi
"$PYTHON" -c 'import torch; x=torch.ones(2,2,device="cuda"); print(torch.__version__,(x@x).sum().item())'
"$PYTHON" -m unittest experiments.december_improvements.test_checkpoint_study -q
PROTOCOL=experiments/december_improvements/configs/checkpoint_study.json
sha256sum "$PROTOCOL"
for data_seed in 2 3 4 5 6; do
    student_seed=$((data_seed+5))
    "$PYTHON" -u -m experiments.december_improvements.checkpoint_study \
        --cache "$BASE/work/cache/seed${data_seed}/cache.npz" --out "$TASK_WORK/runs" \
        --protocol "$PROTOCOL" --data-seed "$data_seed" --student-seed "$student_seed" --device cuda
done
"$PYTHON" -m experiments.december_improvements.verify "$TASK_WORK/runs/"maxweak_seed{7,8,9,10,11} \
    "$TASK_WORK/runs/"early_1se_seed{7,8,9,10,11}

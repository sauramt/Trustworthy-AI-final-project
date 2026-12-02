#!/bin/bash
# One frozen round, one GPU, no automatic resubmission or broad sweep.
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH --nodelist=cmpt046
#SBATCH --gres=gpu:nvidia_geforce_rtx_5050:1
#SBATCH -c 4
#SBATCH --mem=10G
#SBATCH -t 01:00:00
#SBATCH --signal=B:USR1@120
#SBATCH -J tai_independent
#SBATCH -o logs/%x_%j.out
set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
umask 077
TASK_HOME="${TAI_CONFIRM_HOME:-$HOME/tai_independent_confirmation_20261202}"
BASE=/tmp/tai-december-c115550802-854018
TASK_WORK="${TAI_CONFIRM_RESUME:-${TMPDIR:-/tmp}/tai-independent-${USER}-${SLURM_JOB_ID}}"
PYTHON="$BASE/venv/bin/python"
test -x "$PYTHON"
test -f "$BASE/work/cache/features.npz"
test -f "$BASE/data/cifar-10-batches-py/data_batch_1"
mkdir -p "$TASK_HOME/logs"
exec 9>"$TASK_HOME/active.lock"
flock -n 9 || { echo 'An independent confirmation writer is already active'; exit 2; }
if [ -z "${TAI_CONFIRM_RESUME:-}" ]; then
    test ! -e "$TASK_HOME/SUBMITTED_WORKDIR" || { echo 'Existing study: inspect and resume explicitly; refusing duplicate'; exit 2; }
    mkdir "$TASK_WORK"
    cp -a "$SLURM_SUBMIT_DIR" "$TASK_WORK/src"
    printf '%s\n' "$TASK_WORK" > "$TASK_HOME/SUBMITTED_WORKDIR"
else
    test -d "$TASK_WORK/src"
    test -f "$TASK_WORK/study/identity.json"
fi
printf '%s\n' "$TASK_WORK" > "$TASK_HOME/logs/workdir_${SLURM_JOB_ID}.txt"
preserve() {
    code=$?
    trap - EXIT USR1 TERM
    # Node-local epoch recovery remains in place; archive all results/checkpoints,
    # source, teacher histories and splits to home even on training/test failure.
    tar -czf "$TASK_WORK/artifacts_${SLURM_JOB_ID}.tar.gz" -C "$TASK_WORK" src study
    cp -n "$TASK_WORK/artifacts_${SLURM_JOB_ID}.tar.gz" "$TASK_HOME/artifacts_${SLURM_JOB_ID}.tar.gz"
    sha256sum "$TASK_HOME/artifacts_${SLURM_JOB_ID}.tar.gz" > "$TASK_HOME/logs/archive_${SLURM_JOB_ID}.sha256"
    printf 'exit=%s\nworkdir=%s\n' "$code" "$TASK_WORK" > "$TASK_HOME/logs/completion_${SLURM_JOB_ID}.txt"
    exit "$code"
}
trap preserve EXIT
child=''
stop_child() { if [ -n "$child" ]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; fi; exit 124; }
trap stop_child USR1 TERM
export LD_PRELOAD=/lib/x86_64-linux-gnu/libcuda.so.1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$TASK_WORK/mpl"
cd "$TASK_WORK/src"
mkdir -p "$TASK_WORK/study"
nvidia-smi
df -h "$TASK_WORK" "$TASK_HOME"
"$PYTHON" -c 'import torch; x=torch.ones(2,2,device="cuda"); print(torch.__version__,torch.cuda.get_device_name(0),(x@x).sum().item())'
# Synthetic tests are smoke tests, never CIFAR evidence. Real training starts only
# after recovery-equivalence and saved-prediction verification tests pass.
"$PYTHON" -m unittest experiments.december_improvements.independent_confirmation.test_confirmation -q
PROTOCOL=experiments/december_improvements/independent_confirmation/protocol.json
sha256sum "$PROTOCOL"
"$PYTHON" -m experiments.december_improvements.independent_confirmation.smoke \
    --cache "$BASE/work/cache/seed0/cache.npz" --out "$TASK_WORK/study/gpu_smoke"
"$PYTHON" -m experiments.december_improvements.independent_confirmation.run \
    --protocol "$PROTOCOL" --data "$BASE/data" --features "$BASE/work/cache/features.npz" \
    --out "$TASK_WORK/study" --device cuda &
child=$!
wait "$child"
child=''
# Existing analysis is preserved; the study's completed models are verified before
# any figure/report is produced. A failed analysis can be resumed CPU-only.
"$PYTHON" -m experiments.december_improvements.independent_confirmation.analyze \
    "$TASK_WORK/study" --protocol "$PROTOCOL" --out "$TASK_WORK/study/analysis"

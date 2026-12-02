#!/bin/bash
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH --gres=gpu:nvidia_geforce_rtx_5050:1
#SBATCH -c 4
#SBATCH --mem=10G
#SBATCH -t 01:00:00
#SBATCH -J tai_prepare
#SBATCH -o logs/%x_%j.out
set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
export LD_PRELOAD=/lib/x86_64-linux-gnu/libcuda.so.1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME="${TAI_TORCH_HOME:-$HOME/tai_december_20261202/torch_home}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "${SLURM_SUBMIT_DIR:?}"
PYTHON="${TAI_PYTHON:-$HOME/tai_december_20261202/.venv/bin/python}"
nvidia-smi
"$PYTHON" -u -m experiments.december_improvements.prepare --device cuda "$@"

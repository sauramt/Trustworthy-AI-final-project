#!/bin/bash
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH --exclude=cmpt[047-050,053-055,066-069,082-085,096-099]
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=10G
#SBATCH -t 00:30:00
#SBATCH -J tai_december
#SBATCH -o logs/%x_%j.out
set -euo pipefail
# Submit from REPOSITORY ROOT. Create logs/ before sbatch (Slurm opens it first).
# One seed/job; no implicit arrays, sweeps, feature extraction or downloads.
export LD_PRELOAD=/lib/x86_64-linux-gnu/libcuda.so.1
PYTHON="${TAI_PYTHON:-$HOME/tai_december_20261202/.venv/bin/python}"
export TORCH_HOME="${TAI_TORCH_HOME:-$HOME/tai_december_20261202/torch_home}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${TMPDIR:-/tmp}/tai-december-mpl-${SLURM_JOB_ID}"
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
"$PYTHON" -u -m experiments.december_improvements.run --device cuda --threads 4 "$@"

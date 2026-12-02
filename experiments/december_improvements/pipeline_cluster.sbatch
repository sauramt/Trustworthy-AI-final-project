#!/bin/bash
# A single GPU, a fixed experiment list, and a hard 2 GPU-hour cap.
#SBATCH -A dlp
#SBATCH -p class_nodes
#SBATCH -q dlp_qos
#SBATCH --gres=gpu:nvidia_geforce_rtx_5050:1
#SBATCH -c 4
#SBATCH --mem=10G
#SBATCH -t 02:00:00
#SBATCH -J tai_dec_pipeline
#SBATCH -o logs/%x_%j.out
set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
umask 077
TASK_HOME="${TAI_RESEARCH_HOME:-$HOME/tai_december_20261202}"
TASK_WORK="${TMPDIR:-/tmp}/tai-december-${USER}-${SLURM_JOB_ID}"
mkdir "$TASK_WORK"
mkdir "$TASK_WORK/work" "$TASK_WORK/work/runs" "$TASK_WORK/work/analysis" "$TASK_WORK/work/cache"
cp -a "$SLURM_SUBMIT_DIR" "$TASK_WORK/src"
export LD_PRELOAD=/lib/x86_64-linux-gnu/libcuda.so.1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCH_HOME="$TASK_WORK/torch_home"
export MPLCONFIGDIR="$TASK_WORK/mpl"
export PYTHONUNBUFFERED=1
cd "$TASK_WORK/src"
# Keep even an interrupted job's completed heads/logs. Large raw datasets, runtime
# and redundant teacher hidden matrices stay in task-owned temporary storage.
preserve() {
    code=$?
    trap - EXIT
    printf '%s\n' "$TASK_WORK" > "$TASK_HOME/logs/workdir_${SLURM_JOB_ID}.txt"
    mkdir -p "$TASK_WORK/export"
    cp -a "$TASK_WORK/src" "$TASK_WORK/export/src"
    for name in runs analysis; do
        cp -a "$TASK_WORK/work/$name" "$TASK_WORK/export/$name"
    done
    mkdir -p "$TASK_WORK/export/cache"
    if [ -f "$TASK_WORK/work/cache/features.npz" ]; then
        cp "$TASK_WORK/work/cache/features.npz" "$TASK_WORK/export/cache/"
    fi
    for cache_dir in "$TASK_WORK"/work/cache/seed*; do
        [ -d "$cache_dir" ] || continue
        export_dir="$TASK_WORK/export/cache/$(basename "$cache_dir")"
        mkdir "$export_dir"
        for name in cache.npz split.npz provenance.json teacher.pt; do
            [ ! -f "$cache_dir/$name" ] || cp "$cache_dir/$name" "$export_dir/"
        done
    done
    tar -czf "$TASK_WORK/artifacts.tar.gz" -C "$TASK_WORK/export" .
    # Bound persistent storage; retain smaller table/log archive if raw outputs exceed 280 MiB.
    bytes=$(stat -c %s "$TASK_WORK/artifacts.tar.gz")
    if [ "$bytes" -lt 293601280 ]; then
        cp -n "$TASK_WORK/artifacts.tar.gz" "$TASK_HOME/artifacts_${SLURM_JOB_ID}.tar.gz" || true
    fi
    printf 'exit=%s\nworkdir=%s\narchive_bytes=%s\n' "$code" "$TASK_WORK" "$bytes" > "$TASK_HOME/logs/completion_${SLURM_JOB_ID}.txt"
    exit "$code"
}
trap preserve EXIT
nvidia-smi
/opt/conda/miniconda3/envs/DL_HW/bin/python -m venv --system-site-packages "$TASK_WORK/venv"
PYTHON="$TASK_WORK/venv/bin/python"
"$PYTHON" -m pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128 > "$TASK_HOME/logs/runtime_${SLURM_JOB_ID}.log" 2>&1
"$PYTHON" -c 'import torch; x=torch.randn(32,32,device="cuda"); print(torch.__version__,torch.cuda.get_device_name(0),(x@x).sum().item())'
"$PYTHON" -m unittest experiments.december_improvements.test_experiments -q
"$PYTHON" pilot/pilot.py --prepare --data "$TASK_WORK/data"
"$PYTHON" -m pip freeze > "$TASK_WORK/work/analysis/runtime_freeze.txt"
CONFIG="experiments/december_improvements/configs/screen.json"
for seed in 0 1; do
    extra=()
    if [ "$seed" = 0 ]; then extra+=(--extract); fi
    "$PYTHON" -u -m experiments.december_improvements.prepare --data "$TASK_WORK/data" \
        --features "$TASK_WORK/work/cache/features.npz" --out "$TASK_WORK/work/cache/seed${seed}" \
        --split-seed "$seed" --teacher-seed "$seed" --device cuda "${extra[@]}"
    "$PYTHON" -u -m experiments.december_improvements.run \
        --cache "$TASK_WORK/work/cache/seed${seed}/cache.npz" --config "$CONFIG" --seed "$seed" \
        --device cuda --threads 4 --out "$TASK_WORK/work/runs/screen_seed${seed}"
done
"$PYTHON" -m experiments.december_improvements.select "$TASK_WORK/work/runs/screen_seed0" \
    "$TASK_WORK/work/runs/screen_seed1" --out "$TASK_WORK/work/analysis/selection.json"
"$PYTHON" -m experiments.december_improvements.analyze "$TASK_WORK/work/runs/"screen_seed{0,1} \
    --out "$TASK_WORK/work/analysis/screen"
# Five fresh paired pipeline seeds. No manual expansion or test-based promotion.
for seed in 2 3 4 5 6; do
    "$PYTHON" -u -m experiments.december_improvements.prepare --data "$TASK_WORK/data" \
        --features "$TASK_WORK/work/cache/features.npz" --out "$TASK_WORK/work/cache/seed${seed}" \
        --split-seed "$seed" --teacher-seed "$seed" --device cuda
    "$PYTHON" -u -m experiments.december_improvements.run \
        --cache "$TASK_WORK/work/cache/seed${seed}/cache.npz" \
        --config "$TASK_WORK/work/analysis/selection_config.json" --selection "$TASK_WORK/work/analysis/selection.json" \
        --stage confirm --seed "$seed" --device cuda --threads 4 --out "$TASK_WORK/work/runs/confirm_seed${seed}"
done
"$PYTHON" -m experiments.december_improvements.analyze "$TASK_WORK/work/runs/"confirm_seed{2,3,4,5,6} \
    --out "$TASK_WORK/work/analysis/confirm"
# Fixed teacher/split controls isolate student stochasticity, conditional on cache 0.
for seed in 2 3 4 5 6; do
    "$PYTHON" -u -m experiments.december_improvements.run \
        --cache "$TASK_WORK/work/cache/seed0/cache.npz" \
        --config experiments/december_improvements/configs/student_variation.json \
        --stage screen --seed "$seed" --device cuda --threads 4 \
        --out "$TASK_WORK/work/runs/student_variation_seed${seed}"
done
"$PYTHON" -m experiments.december_improvements.analyze "$TASK_WORK/work/runs/"student_variation_seed{2,3,4,5,6} \
    --out "$TASK_WORK/work/analysis/student_variation"

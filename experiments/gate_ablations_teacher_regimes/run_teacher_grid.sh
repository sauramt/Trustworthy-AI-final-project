#!/usr/bin/env bash
# Study 2: where does the uncertainty gate help? Five teacher settings x 10 seeds, a 5-head ensemble,
# and CIFAR-10-C distribution shift evaluated on the saved checkpoints. GPU recommended
# (the original grid took about 35 min, the shift evaluation about 20 min, on one consumer GPU).
# G3 final project, Trustworthy AI (NYCU 536904).
#
#   base       teacher 3 epochs (as study 1), all methods (MC Dropout + ensemble)
#   weak1      teacher 1 epoch                                              core methods
#   strong10   teacher 10 epochs                                            core methods
#   pairs3     teacher 3 epochs + one-way structured confusions (p = 0.5)  core methods
#   pairs10    teacher 10 epochs + one-way structured confusions (p = 0.5) core methods
# Each seed is saved when it finishes and skipped on a re-run.
set -euo pipefail
cd "$(dirname "$0")"                     # run from this folder: every path below is relative
mkdir -p data gpu_out

# 1. Data: CIFAR-10 (torchvision download) and CIFAR-10-C (Hendrycks & Dietterich 2019, Zenodo, 2.9 GB tar).
[ -f cache/dino_vits16_cifar10.npz ] || python extract_features.py --cifar data --cache cache --download --batch 256
if [ ! -d data/CIFAR-10-C ]; then
  curl -sSL -o data/CIFAR-10-C.tar 'https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1'
  tar xf data/CIFAR-10-C.tar -C data && rm data/CIFAR-10-C.tar
fi

# 2. The settings grid.
CORE=A,B,D0,D50,D75,D100,Drand50,Drand75,D50tot,ceiling
SEEDS="0 1 2 3 4 5 6 7 8 9"
python w2s_gate_v2.py --out gpu_out/base     --methods all   --seeds $SEEDS
python w2s_gate_v2.py --out gpu_out/weak1    --methods $CORE --seeds $SEEDS --teacher-epochs 1
python w2s_gate_v2.py --out gpu_out/strong10 --methods $CORE --seeds $SEEDS --teacher-epochs 10
python w2s_gate_v2.py --out gpu_out/pairs3   --methods $CORE --seeds $SEEDS --teacher-epochs 3  --pair-flip 0.5
python w2s_gate_v2.py --out gpu_out/pairs10  --methods $CORE --seeds $SEEDS --teacher-epochs 10 --pair-flip 0.5

# 3. CIFAR-10-C: corrupted-image features once, then every setting's checkpoints (no retraining).
[ -f cache/dino_vits16_cifar10c.npz ] || python extract_c10c.py --c10c data/CIFAR-10-C --cache cache
for s in base weak1 strong10 pairs3 pairs10; do
  python eval_shift.py --setting gpu_out/$s
done

# 4. Summaries, paired comparisons with 95 % CIs, shift tables and figures; gate diagnostic.
python aggregate_v2.py --root gpu_out
python gate_diag.py gpu_out > gpu_out/analysis/gate_diagnostics.txt

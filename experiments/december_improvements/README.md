# December research experiments

Start with [RESEARCH_PROGRESS.md](RESEARCH_PROGRESS.md), [AUDIT.md](AUDIT.md),
[EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md) and [LITERATURE.md](LITERATURE.md).
The original pilot and its outputs are preserved. Every run/analysis directory is
created exclusively, so repeating a command requires a new output path.

## Local validation

Use the existing Python environment; no install is performed by the scripts.

```sh
MPLCONFIGDIR=/tmp/tai-december-mpl python3 -m unittest \
  experiments.december_improvements.test_experiments \
  experiments.december_improvements.test_reporting -v
MPLCONFIGDIR=/tmp/tai-december-mpl python3 -m unittest discover -s evaluation -p 'test_*.py' -v
bash -n experiments/december_improvements/pipeline_cluster.sbatch
```

Saved-output tests verify every reported synthetic scalar SD, paired effects,
actual sidecar accuracy/ECE/AUROC/AURC and alpha replay. Unit tests also cover
stop-gradient losses, bounded alpha, ties, MC mode/RNG restoration, gold-label
isolation, promotion rules, test-access guards, indexed-cache hash protection and
disjoint splits. Torch 2.8.0, NumPy 2.0.2 and Matplotlib 3.9.4 were used locally.

## Reproduce the synthetic diagnostic (not CIFAR evidence)

```sh
for seed in 0 1 2 3 4; do
  python3 -m experiments.december_improvements.run --synthetic \
    --config experiments/december_improvements/configs/synthetic.json \
    --data-seed 0 --seed "$seed" --out "/tmp/tai-smoke/seed${seed}"
done
MPLCONFIGDIR=/tmp/tai-december-mpl python3 -m experiments.december_improvements.analyze \
  /tmp/tai-smoke/seed{0,1,2,3,4} --out /tmp/tai-smoke-analysis
```

Use `configs/screen.json` instead of `synthetic.json` to reproduce the twenty-epoch
diagnostic in a different output directory. Both hold the generated data fixed and
vary student training only. New per-image records are genuine synthetic predictions;
no historical or CIFAR curves are inferred from them. NPZ probabilities/checkpoints
are retained locally and omitted from Git by default; compact synthetic prediction
sidecars are included for independent verification of the saved report.

## Existing pilot caches: no feature/teacher recomputation

An unchanged pilot `cache_seed0_T3.npz` can be used directly:

```sh
python -m experiments.december_improvements.run \
  --cache /path/to/cache_seed0_T3.npz --seed 0 --stage screen --device cuda \
  --out /path/to/new/screen_seed0
```

A cache with no provenance is labeled `legacy_cache=true`. Its supplied features
and teacher labels are trusted as inputs, not independently certified as DINO.
Screening reads only student/validation arrays. Its image IDs are rows within that
cache; canonical CIFAR indices are additionally available in new indexed caches.
The test split uses canonical CIFAR test order.

For new preparation, `prepare.py` stores raw global train/test DINO features once,
checks splits, saves teachers, and produces small indexed caches referring to that
hashed feature file. Keep the relative `cache/seed*/cache.npz` → `cache/features.npz`
layout when moving artifacts. No student or validation gold label trains the teacher.
Teacher hidden records are auxiliary and do not fit a supervised trust model.

## Bounded HPC pipeline

Job 854018 uses `pipeline_cluster.sbatch`. It stages an immutable source snapshot,
runtime and large data in a task-owned compute-node directory, performs two screens,
freezes using weak validation, and runs the prespecified five-seed evaluations.
It has one RTX 5050 and a hard two-hour limit. **Do not resubmit this command while
854018 is running**; inspect `squeue` and the progress report first.

For a future deliberate reproduction from a repository-root snapshot:

```sh
mkdir -p logs
sbatch experiments/december_improvements/pipeline_cluster.sbatch
```

Single-seed launchers are also provided for cached runs. Use `TAI_PYTHON` to select
an already verified CUDA runtime; their default research-home environment may not
exist because the actual pipeline builds its runtime in node temporary storage.
Never rely only on `torch.cuda.is_available()`: preflight 854016 recognized the
RTX 5050 but lacked a compatible execution kernel.

## Manual screen / freeze / confirm

```sh
python -m experiments.december_improvements.select \
  /path/to/screen_seed0 /path/to/screen_seed1 --out /path/to/selection.json
python -m experiments.december_improvements.run \
  --cache /path/to/cache/seed2/cache.npz --seed 2 --stage confirm --device cuda \
  --selection /path/to/selection.json --config /path/to/selection_config.json \
  --out /path/to/new/confirm_seed2
MPLCONFIGDIR=/tmp/tai-december-mpl python -m experiments.december_improvements.analyze \
  /path/to/confirm_seed{2,3,4,5,6} --out /path/to/new/confirm_analysis
```

Confirm checks protocol and source hashes before opening test arrays. Editing code
after freezing requires a new, documented screen/freeze; do not silently bypass
the check. Exact hashes, seed identities, library versions and checkpoint hashes
are recorded. Source-only snapshots use `SOURCE_REVISION` plus exact source hashes.

## Outputs and storage

Each completed run has `manifest.json`, `results.json`, per-method epoch CSVs,
alpha trajectories, best-head checkpoints, aligned sidecars and full deterministic/
MC probabilities. `results.json` is the completion marker. Analyzer refuses mixed
protocols, training-source hashes, datasets, duplicate student seeds or missing methods.

Summaries include all numeric metrics, sample SD and n, paired differences against
A/B/Cmean/D50/Drand50/D100/CrankRandom when present, actual MC-entropy coverage curves,
and reliability bins per seed. PNG/PDF bands are SD, never SE or confidence intervals.
The gold-validation screen plots are explicitly diagnostic. Training loss combines
changing targets and alpha and therefore need not track validation weak CE.

`batch_stability.py` holds per-image MC predictions fixed and regroups images; its
SD over regroupings differs from the outer SD across seeds. It does not retrain.
The CLI currently follows the original input cache paths in manifests; after moving
a real cache, restore that path or adapt the explicit input path before using it.

The pipeline exit trap archives completed runs, analyses, global features, indexed
caches, teacher checkpoints and split records. It omits downloaded raw CIFAR,
runtime wheels and redundant teacher hidden matrices. Artifacts below 280 MiB are
copied to `~/tai_december_20261202/artifacts_JOBID.tar.gz`; larger archives remain
in the task-owned node directory recorded by `logs/completion_JOBID.txt`, requiring
prompt retrieval. Home quota can still prevent copying, so verify the archive exists
and retain logs; do not assume a successful computation implies successful transfer.

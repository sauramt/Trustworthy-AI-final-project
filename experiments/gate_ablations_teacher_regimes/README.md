# Gate ablations and teacher regimes (runs of 30 Nov 2026)

Two studies built on the group pilot (`pilot/`), run on 30 Nov 2026, before the December protocol in
`experiments/december_improvements/` was frozen. They follow their own protocol (below), so their numbers are
**not comparable with the poster/report table** (independent confirmation, job 856249). Compare methods only
inside one study. Code written with Claude Code; every number below is read from the files named next to it.

## Protocol (both studies)

- Same split as the pilot: 20k teacher / 25k student / 5k validation / standard 10k test (the pilot's
  `stratified_split`, so a seed selects the same images).
- Weak teacher: the pilot's small CNN, 3 epochs (study 2 also varies this). Strong student: frozen DINO
  ViT-S/16 features + MLP head with dropout 0.2.
- Training: confidence loss of Burns et al. (2024) with α_max = 0.5, linear warm-up over the first 20 % of
  steps, 20 epochs. MC Dropout uses 10 passes in training and 20 at test time.
- Checkpoint selection: the epoch with the best weak-label validation accuracy. This differs from the
  group's later frozen rule, which picks an earlier epoch. No true label is used in training or selection.
- **Method names:**
  - A = weak labels only; B = confidence loss; C = per-image α; ceiling = the same student on true labels.
  - D*q* = MI gate that hardens the most certain *q* share of each batch and keeps the soft MC-mean target
    elsewhere. D0 is all soft; D100 hardens the MC-mean target everywhere.
  - Drand*q* = random gate at the same *q*.
  - D50tot / D50data = gate on total uncertainty (predictive entropy of the MC mean) / data uncertainty.
  - `_a25` / `_a75` = α_max 0.25 / 0.75.
  - E* = 5-head ensemble instead of MC Dropout.
- In the poster's names: D50 = MI gate, Drand50 = random gate, D50tot = a gate on predictive entropy.

## Study 1: 10 seeds, the pilot's confounds fixed (CPU; `results/`, `tables/`, `figures/`, `metrics/`, `posthoc/`)

Teacher 0.620 ± 0.014 test accuracy; its labels are wrong on 38 % of the student images. Ceiling 0.955 ± 0.001
(`tables/summary.csv`, `metrics/summary.json`).

- **Accuracy:** no method beats B. D50 − B is −0.000 (D50 better on 6/10 seeds); every weak-label method lies
  in 0.70–0.74 (`tables/paired.csv`).
- **q ablation:**
  - ECE rises with q: D0 0.026 → D100 0.099 (B 0.108).
  - Error-detection AUROC peaks at q = 0.5–0.75 (`figures/q_sweep.png`).
  - Gate minus random gate at the same q: +0.004 for D50 (9/10 seeds), +0.008 for D75 (10/10).
- **α ablation** (`figures/alpha_sweep.png`):
  - α_max 0.25 / 0.5 / 0.75 gives B accuracy 0.709 / 0.715 / 0.739 and ECE 0.072 / 0.108 / 0.135.
  - At α_max 0.75 the gate keeps ECE at 0.070 and has the best AUROC (0.807; better than B on 10/10 seeds),
    but loses 0.016 accuracy (0/10).
- **Gate check:** the images the gate hardens carry 16 % wrong teacher labels, against 60 % on the soft ones
  (random gate 38 % / 38 %; `tables/gate.csv`).
- **Temperature scaling** (`posthoc/temperature_scaling_paired.csv`):
  - One fitted temperature removes the ECE differences. D50 − B becomes +0.001 with a temperature fitted on
    true labels and −0.003 with one fitted on teacher labels.
  - The error-detection gain stays: D50 − B AUROC +0.014 (10/10) after scaling.

## Study 2: teacher settings, ensemble, CIFAR-10-C (GPU; `gpu_out/`)

Five teacher settings × 10 seeds; CIFAR-10-C evaluated on the saved checkpoints, without retraining.
The table shows uncertainty gate minus random gate on error-detection AUROC: mean, [95 % CI], and the seeds on
which the gate is better (`gpu_out/analysis/paired_settings.csv`).

| Setting | Teacher accuracy | q = 0.5 | q = 0.75 |
|---|---|---|---|
| base (as study 1) | 0.626 | +0.006 [0.003, 0.010], 8/10 | +0.007 [0.002, 0.012], 9/10 |
| base, 5-head ensemble | 0.626 | +0.005 [0.001, 0.008], 7/10 | |
| weaker teacher (1 epoch) | 0.499 | +0.004 [−0.001, 0.010], 6/10 | +0.002, 5/10 |
| stronger teacher (10 epochs) | 0.698 | −0.006 [−0.011, −0.001], 1/10 | −0.002, 5/10 |
| systematic errors, 3-epoch teacher | 0.553 | −0.013 [−0.019, −0.006], 1/10 | −0.008, 3/10 |
| systematic errors, 10-epoch teacher | 0.611 | −0.015 [−0.024, −0.006], 1/10 | −0.012, 1/10 |

Systematic errors: whenever the teacher predicts cat, truck or horse, its label becomes dog, automobile or deer
with probability 0.5.

- **The gate's benefit depends on the teacher.** It helps with the base teacher and fades with a weaker one. It
  reverses with a stronger teacher or with systematic errors, even though the gate still picks images with far
  fewer teacher errors (`gpu_out/analysis/gate_diagnostics.txt`).
- **Shift (base setting, CIFAR-10-C):** the gate's advantages grow with severity.
  - AUROC D50 − D100: +0.004 at severity 1, +0.018 at severity 5.
  - ECE D50 − B: −0.047 at severity 1, −0.075 at severity 5.
  - Source: `gpu_out/analysis/shift_paired.csv`, `fig_shift_base.png`.

## Caveats

- Studies 1 and 2 are separate runs (different hardware and random streams). Compare methods within a run.
- The q and α sweeps are reported on the test set; neither was selected on a validation split.
- p-values in the tables are not corrected for multiple comparisons.

## Files

| File | What it does |
|---|---|
| `extract_features.py` | DINO ViT-S/16 features of all 60,000 CIFAR-10 images, once (CPU or GPU) |
| `w2s_gate.py` | Study 1: teacher, weak labels, 20 student heads per seed, all metrics; `--smoke` tests every code path |
| `aggregate.py` | Study 1 tables (CSV + LaTeX), paired tests, figures, `metrics/summary.json` |
| `posthoc.py` | Study 1 post-hoc checks: temperature scaling, ECE binning, tests across q, MI vs total uncertainty |
| `w2s_gate_v2.py` | Study 2: device-agnostic; teacher epochs, structured errors, ensemble; saves checkpoints |
| `extract_c10c.py`, `eval_shift.py` | CIFAR-10-C features, then evaluation of the saved checkpoints |
| `aggregate_v2.py`, `gate_diag.py` | Study 2 summaries, paired comparisons with 95 % CIs, shift tables and figures; gate diagnostic |
| `run_cpu_study.sh`, `run_teacher_grid.sh` | Each study end to end |
| `run_on_colab.ipynb` | Colab: re-aggregates the shipped results, then reruns one teacher setting for a few seeds |

Not included: the per-seed split files (`results/labels_seed*.npz`, which the code re-creates from the seed),
the checkpoints (`gpu_out/*/ckpt/`) and the logs. For the repository, the default data and cache folders were
set to `data/` and `cache/`, and the stored arguments in `results/seed*.json` were changed to match. No number
was changed. `gate_diag.py` received comments only.

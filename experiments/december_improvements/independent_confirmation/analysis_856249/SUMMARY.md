# Independent teacher/split confirmation

Completed: five newly trained teachers and five new disjoint data partitions; 30 heads including the PGR ceiling.
All competitors use the frozen earlier weak-label-only checkpoint rule. No test-based tuning or seed selection.
The canonical test set and DINO features are reused; these are independent training realizations, not an untouched benchmark.

# CIFAR-10 cached frozen DINO features: test results

5 seeds; mean ± sample SD (ddof=1). No confidence intervals.
True validation results are diagnostics only; screening selects using weak-label validation.

| Method | accuracy | pgr | ece | auroc_errors_mc | auroc_copied_mc | acc@80_mc | acc@90_mc | aurc_mc |
|---|---|---|---|---|---|---|---|---|
| A | 0.7296 ± 0.0116 | 0.3303 ± 0.0321 | 0.0273 ± 0.0080 | 0.7786 ± 0.0136 | 0.7188 ± 0.0189 | 0.7994 ± 0.0129 | 0.7660 ± 0.0126 | 0.1149 ± 0.0110 |
| B | 0.7456 ± 0.0135 | 0.3782 ± 0.0375 | 0.0426 ± 0.0296 | 0.7872 ± 0.0115 | 0.7262 ± 0.0175 | 0.8186 ± 0.0122 | 0.7839 ± 0.0130 | 0.1045 ± 0.0116 |
| Dent50 | 0.7345 ± 0.0160 | 0.3455 ± 0.0405 | 0.0206 ± 0.0077 | 0.7924 ± 0.0210 | 0.7349 ± 0.0262 | 0.8089 ± 0.0197 | 0.7723 ± 0.0180 | 0.1070 ± 0.0156 |
| Drand50 | 0.7389 ± 0.0158 | 0.3585 ± 0.0410 | 0.0260 ± 0.0211 | 0.7881 ± 0.0185 | 0.7277 ± 0.0233 | 0.8127 ± 0.0178 | 0.7769 ± 0.0170 | 0.1072 ± 0.0148 |
| D50 | 0.7356 ± 0.0156 | 0.3486 ± 0.0388 | 0.0180 ± 0.0063 | 0.7905 ± 0.0211 | 0.7322 ± 0.0275 | 0.8093 ± 0.0187 | 0.7737 ± 0.0171 | 0.1072 ± 0.0151 |
| ceiling | 0.9538 ± 0.0014 | 1.0000 ± 0.0000 | 0.0086 ± 0.0045 | 0.9428 ± 0.0027 | 0.9211 ± 0.0055 | 0.9959 ± 0.0004 | 0.9861 ± 0.0012 | 0.0042 ± 0.0002 |


## Paired primary comparisons

Differences are method minus baseline, mean ± sample SD across five blocks. Accuracy differences below are percentage points. SD is not a confidence interval.

| Comparison | Metric | Paired difference | Improving blocks |
|---|---|---|---|
| B − A | accuracy | +1.6020 ± 0.5068 | 5/5 (0 ties) |
| B − Drand50 | accuracy | +0.6680 ± 0.5141 | 5/5 (0 ties) |
| Dent50 − B | accuracy | -1.1080 ± 0.6951 | 0/5 (0 ties) |
| Dent50 − Drand50 | accuracy | -0.4400 ± 0.2700 | 0/5 (0 ties) |
| Dent50 − Drand50 | auroc_errors_mc | +0.0043 ± 0.0036 | 4/5 (0 ties) |
| Dent50 − B | auroc_errors_mc | +0.0052 ± 0.0109 | 3/5 (0 ties) |
| Dent50 − Drand50 | ece | -0.0053 ± 0.0145 | 2/5 (0 ties) |
| Dent50 − Drand50 | aurc_mc | -0.0001 ± 0.0029 | 4/5 (0 ties) |

## Direct answers

- B outperforms A in accuracy on 5/5 independent blocks (0 ties).
- Best mean accuracy: B. This is a descriptive ranking, not a newly selected method.
- Best mean ece: D50. This is a descriptive ranking, not a newly selected method.
- Best mean auroc_errors_mc: Dent50. This is a descriptive ranking, not a newly selected method.
- Best mean aurc_mc: B. This is a descriptive ranking, not a newly selected method.

## Interpretation limits

Read per-block differences and variability alongside mean rankings. The independent cohort tests robustness to jointly changing teacher/split/student randomness; it cannot separate those variance components. With five realizations and several reliability endpoints, do not infer universal superiority or significance from mean rankings. Historical experiments remain separate.

The confidence-loss/gate recipes, model architectures, learning rates, schedules and checkpoint policy were frozen before this cohort. Gold student/validation labels are diagnostic only for competitors. The supervised ceiling alone uses gold training/selection labels to define PGR.

Figures: `figures/metrics.pdf`, `figures/training_curves.pdf`, `validation/weak_vs_gold_validation.pdf`, `figures/prediction_curves.pdf`, `figures/risk_coverage.pdf`. All variability is sample SD.

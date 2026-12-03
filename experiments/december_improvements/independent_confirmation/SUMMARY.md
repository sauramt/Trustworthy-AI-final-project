# Independent confirmation — December 3, 2026

**All five new teacher/split realizations completed. B remains the best mean-accuracy method; uncertainty gates show reliability tradeoffs rather than a universal win.**

Five new weak CNN teachers use split seeds 101–105, teacher seeds 201–205 and student seeds 301–305. All five competitors use the frozen `early_1se` weak-label-only checkpoint rule, identical budgets and matched stochastic streams. Five supervised ceiling references define PGR. No methods, seeds or hyperparameters were changed using these results. These independent training realizations reuse the canonical CIFAR test set and DINO features; they are not new test datasets.

## Completed results

All values are mean ± **sample SD** across five paired realizations, not SE or confidence intervals. Accuracy and coverage accuracy are percentages; other metrics are fractions. MC error AUROC and coverage use predictive-entropy ranking.

| Method | Test accuracy (%) ↑ | ECE ↓ | Error AUROC ↑ | PGR ↑ | Acc at 80% (%) ↑ | Acc at 90% (%) ↑ | AURC ↓ |
|---|---|---|---|---|---|---|---|
| A | 72.96 ± 1.16 | 0.0273 ± 0.0080 | 0.7786 ± 0.0136 | 0.3303 ± 0.0321 | 79.94 ± 1.29 | 76.60 ± 1.26 | 0.1149 ± 0.0110 |
| B | 74.56 ± 1.35 | 0.0426 ± 0.0296 | 0.7872 ± 0.0115 | 0.3782 ± 0.0375 | 81.86 ± 1.22 | 78.39 ± 1.30 | 0.1045 ± 0.0116 |
| Dent50 | 73.45 ± 1.60 | 0.0206 ± 0.0077 | 0.7924 ± 0.0210 | 0.3455 ± 0.0405 | 80.89 ± 1.97 | 77.23 ± 1.80 | 0.1070 ± 0.0156 |
| Drand50 | 73.89 ± 1.58 | 0.0260 ± 0.0211 | 0.7881 ± 0.0185 | 0.3585 ± 0.0410 | 81.27 ± 1.78 | 77.69 ± 1.70 | 0.1072 ± 0.0148 |
| D50 | 73.56 ± 1.56 | 0.0180 ± 0.0063 | 0.7905 ± 0.0211 | 0.3486 ± 0.0388 | 80.93 ± 1.87 | 77.37 ± 1.71 | 0.1072 ± 0.0151 |

Teacher test accuracy is **61.90 ± 0.93%**; the per-realization supervised ceiling is **95.38 ± 0.14%**. Gold student/validation labels never train or select competitors; the ceiling explicitly uses supervised labels.

## Answers to the research questions

1. **Does B still beat A? Yes, on all five realizations:** +1.60 ± 0.51 percentage points. B also improves MC error AUROC, 80/90% coverage accuracy and AURC versus A on all five. Its mean ECE is worse; accuracy and calibration are different outcomes.
2. **Does B remain best for accuracy? Yes among the tested weakly supervised methods.** B beats random by +0.67 ± 0.51 pp, Dent50 by +1.11 ± 0.70 pp, and D50 by +1.00 ± 0.66 pp, in all five pairs for each comparison.
3. **Does Dent50 consistently improve AUROC? No.** It has the highest mean MC-entropy error AUROC, and improves over random in 4/5, B in 3/5, and A in 5/5. Dent50 minus random is +.00428 ± .00358; minus B is +.00520 ± .01089. The effect is small and seed-dependent against strong controls.
4. **Does uncertainty beat random on reliability? Sometimes.** Dent50 has slightly lower AURC in 4/5, but its mean paired effect is only −.00012 ± .00287. It loses accuracy and 80/90% coverage accuracy to random on every realization. D50 has the lowest mean ECE (.0180), yet improves ECE over random on only 2/5. Dent50 also improves ECE over random on only 2/5. Lower mean ECE is driven by large differences in a minority of blocks and is not consistent superiority.
AUROC measures how well a model ranks its own errors above its correct predictions. Coverage accuracy and AURC measure the retained predictions' actual error rates, so improved AUROC does not guarantee a safer retained subset. ECE measures confidence calibration and is a separate endpoint.

5. **Are the previous conclusions robust? The central accuracy conclusion is.** Fresh teachers/splits preserve B over A and both gates below B/random in accuracy. The modest Dent50 ranking signal persists on average; the identity of the lowest-mean-ECE method changes. Reliability remains conditional on metric, seed and selection policy. Historical means are not pooled with this cohort.

Dent50 improves A accuracy by only +0.49 ± 0.78 pp with 3/5 wins. Thus even its advantage over the naive baseline is not uniform across the new realizations. The descriptive rankings do not establish statistical significance or universal superiority.

## Training behavior

All scheduled twenty-epoch trajectories completed. Checkpoints were selected at epochs 2–4: A [3,2,3,2,2], B [3,4,4,4,2], Dent50 [3,4,3,3,3], random [3,4,4,3,3], D50 [3,3,3,3,3]. The same weak-only policy can select different epochs for different methods; calibration differences are pipeline effects, not an isolated proof of the gate mechanism.

For B, mean training objective falls from 1.065 to .266, while weak-validation CE rises from .915 to 1.133 and gold diagnostic CE from .697 to 1.204. Mean gold-validation accuracy is 76.73% at epoch 1, 74.60% at epoch 3 and 69.16% at epoch 20. Thus the frozen earlier rule still does not recover the gold-validation optimum; no selector was retuned in response to this diagnostic. The other methods show the same broad pattern. These curves again support increasing imitation of teacher errors after an early useful phase, rather than explosive numerical instability. Gold curves are diagnostics, never selection targets. Different losses have different scales, so compare each trajectory over time rather than comparing raw training-loss levels across methods.

## Artifacts and audit

- [Full test table and paired comparisons](analysis_856249/SUMMARY.md), [all metric statistics](analysis_856249/figures/summary.csv), [all paired per-seed differences](analysis_856249/figures/paired_differences.csv).
- [Accuracy/ECE/AUROC/AURC with sample SD](analysis_856249/figures/metrics.pdf).
- [Training/weak-validation/alpha curves](analysis_856249/figures/training_curves.pdf) and [weak versus gold validation losses/accuracy](analysis_856249/validation/weak_vs_gold_validation.pdf).
- [Actual calibration and accuracy–coverage curves](analysis_856249/figures/prediction_curves.pdf) and [risk–coverage curves](analysis_856249/figures/risk_coverage.pdf).
- [Thirty-model metric verification](analysis_856249/VERIFICATION.json), [CPU inference/600-checkpoint audit](job_records/audit_856250.json), [frozen source manifest](job_records/source_snapshot.json).
- Compact per-realization records and full epoch histories: `results/seed301` through `results/seed305`; new-teacher provenance and training losses: `teacher_provenance/split101` through `split105`.

GPU job **856249** ran **7:59** on one RTX 5050, far below the one-hour cap. Training, testing, analysis and model audits completed, but Slurm reports **FAILED 1:0** because the final full-archive copy exceeded an unreported server-side home quota. This is an export failure, not missing model runs. CPU audit **856250 completed 0:0 in 8 seconds**, verifying all 30 selected models, all 600 epoch checkpoints, exact stratified split reconstruction, normalization, selected weights, all metric arithmetic, and deterministic checkpoint inference. Every predicted class matches; maximum CPU/CUDA probability difference is below 1.5e-6. No training was resubmitted.

**Full raw archive recovery completed**, with SHA-256 `ab5b5dbc42fb4000ea0241a1ec27829b3d01e576c90a48a6202236094d9bc943` matching the independently hashed node-local original (497,221,435 bytes). The archive and all extracted raw artifacts are saved under ignored `downloads/`; compact results/figures remain versioned. CPU recovery job **856253 completed 0:0**. Transfer attempt 856251 was stopped for slow NFS deletion-cache acknowledgements; 856252 was cancelled before execution after a Slurm environment-retrieval hold. The successful transfer resumed from a verified prefix and used persistent acknowledgements. Only temporary transfer buffers and our failed partial home export were removed; no historical or course data were touched. Local verification also passed for all 30 prediction/checkpoint records, and independent Python statistics reproduced all 162 aggregate mean/SD entries. **No jobs remain running or pending.** The complete local raw archive is `downloads/artifacts_856249.tar.gz`; the original archive remains at `/tmp/tai-independent-c115550802-856249/artifacts_856249.tar.gz` on cmpt046. The full Slurm log includes synthetic fixtures before `GPU_SMOKE_PASSED`; only the later five new realizations enter these tables. CPU transfer attempts are infrastructure recovery, not additional experiments.

## December 16 poster and remaining limitations

Include the independent five-realization accuracy/reliability table and paired B−A/B−random gains, plus the validation-loss curves. State: **B wins accuracy; uncertainty modestly improves some error ranking, but does not consistently beat the conventional baselines.** Show the original checkpoint-policy intervention as separate exploratory evidence. Report mean ± sample SD and distinguish ECE, AUROC and AURC rather than naming a universal reliability winner.

No more hyperparameter sweeps are justified by this confirmation. The project is ready for the discussion once presentation layout is finalized. A separate teacher-strength or shifted-data study would test a new generalization question; it is not required to complete this frozen confirmation. Five paired units, one teacher architecture/strength, frozen-feature head uncertainty, shared image pools/test benchmark, selected-epoch/alpha exposure and exploratory development history remain limitations.

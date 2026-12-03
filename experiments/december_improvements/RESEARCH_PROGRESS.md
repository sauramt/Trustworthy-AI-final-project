# Research progress — verified CIFAR results through December 3, 2026

**Main finding, now independently confirmed:** B remains the strongest tested accuracy recipe under the frozen earlier weak-validation rule: **74.56 ± 1.35%**, versus A **72.96 ± 1.16%**, on five new teacher/split/student realizations. B beats A and random in all five pairs. Dent50 has the highest mean MC error AUROC and D50 the lowest mean ECE, but neither gate beats B or random in accuracy on any new realization. These are sample SDs, not SE or confidence intervals.

## Independent confirmation: job 856249, December 3

The protocol was fixed at `9dae491` before this cohort: new split seeds 101–105, freshly trained teacher seeds 201–205 and student seeds 301–305; A/B/Dent50/Drand50/D50, plus a supervised PGR ceiling; the same `early_1se` rule for every competitor. Original CIFAR/DINO features were reused, not the old teachers or splits. Methods, architecture, budgets and hyperparameters were not retuned. All five realizations completed.

| Independent method | Test accuracy (%) | ECE ↓ | MC error AUROC ↑ | MC AURC ↓ |
|---|---|---|---|---|
| A | 72.96 ± 1.16 | .0273 ± .0080 | .7786 ± .0136 | .1149 ± .0110 |
| B | **74.56 ± 1.35** | .0426 ± .0296 | .7872 ± .0115 | **.1045 ± .0116** |
| Dent50 | 73.45 ± 1.60 | .0206 ± .0077 | **.7924 ± .0210** | .1070 ± .0156 |
| Drand50 | 73.89 ± 1.58 | .0260 ± .0211 | .7881 ± .0185 | .1072 ± .0148 |
| D50 | 73.56 ± 1.56 | **.0180 ± .0063** | .7905 ± .0211 | .1072 ± .0151 |

B−A accuracy is **+1.60 ± .51 pp**, B−random **+.67 ± .51 pp**, and B−Dent50 **+1.11 ± .70 pp**, each with 5/5 wins. Dent50−random accuracy is **−.44 ± .27 pp**, with 0/5 wins. Dent50's MC AUROC improves over random by **+.00428 ± .00358** on 4/5 and over B by **+.00520 ± .01089** on 3/5. Against A it improves AUROC on all five but accuracy on only three.

The reliability conclusion remains conditional: both gates have lower mean ECE than random, yet improve it in only 2/5 pairs. B has the lowest mean AURC; Dent50's AURC advantage over random averages only −.00012 ± .00287 despite 4/5 wins, and Dent50 loses 80/90% coverage accuracy to random in all five. There is no universal reliability winner. Five same-sign paired differences do not establish formal statistical significance or universal superiority.

Training curves independently repeat the earlier pattern: B's training loss falls (1.065→.266), while weak-validation CE rises (.915→1.133) and gold diagnostic CE rises (.697→1.204). Its mean gold validation accuracy is 76.73% at epoch 1, 74.60% at epoch 3 and 69.16% at epoch 20. The frozen rule still misses the gold diagnostic optimum; it was not retuned using this observation. Every competitor selects at epochs 2–4 using weak labels alone. Different selected epochs/alpha exposure remain part of each pipeline's effect.

The study used **7:59 of one GPU**, below the one-hour limit. Slurm marks 856249 **FAILED 1:0** because the final home-archive copy hit an unreported server-side quota, after all training/testing/analysis finished. Nothing was retrained. CPU audit **856250 completed 0:0 in eight seconds**, verifying 30 selected models, all 600 epoch states, the five exact stratified partitions, saved metrics and checkpoint inference. Every predicted class matches the CUDA export; probability discrepancies are below 1.5e-6. Full archive recovery completed through CPU-only quota-bounded chunks (856253, completed 0:0); all 497,221,435 bytes match the original SHA-256. Local verification passed for all 30 saved prediction/checkpoint records; independent statistics reproduced all 162 mean/SD entries. No jobs remain running or pending.

[Independent full report](independent_confirmation/SUMMARY.md), [all metrics and paired effects](independent_confirmation/analysis_856249/SUMMARY.md), [accuracy/reliability figure](independent_confirmation/analysis_856249/figures/metrics.pdf), [training curves](independent_confirmation/analysis_856249/figures/training_curves.pdf), [weak versus gold validation](independent_confirmation/analysis_856249/validation/weak_vs_gold_validation.pdf), [risk–coverage curves](independent_confirmation/analysis_856249/figures/risk_coverage.pdf), [checkpoint audit](independent_confirmation/job_records/audit_856250.json).

This confirms robustness to **new training randomness and teacher/split realizations**, not an untouched test benchmark. The canonical image pools, test set and feature extractor are shared, teacher/split/student variation is joint, and methods have exploratory development history. The new cohort is kept separate from every historical result below.

## What completed, and what was verified?

| Job / cohort | Completed work | Evaluation population |
|---|---|---|
| 854018 screening | 14 methods × seeds 0/1 = 28 heads | Validation only; no test access |
| 854018 main evaluation | 10 methods × five fresh pipeline seeds 2–6 = 50 heads | CIFAR-10 test, 10,000 images/run |
| 854018 student variation | Six methods × student seeds 2–6 = 30 heads; fixed teacher/split 0 | Validation only |
| 854785 checkpoint follow-up | Seven methods × fresh student seeds 7–11 = 35 optimization runs; two policies evaluate each trajectory | 70 selected-model test evaluations; reuse teacher/split caches 2–6 |
| 856249 independent confirmation | Five new teachers/splits; six methods × student seeds 301–305 = 30 head runs | 30 selected-model test evaluations; frozen earlier weak-only selector |

Job 854018 completed in **37:47**, and follow-up 854785 in **7:01**, both exit 0:0. Before independent confirmation there were **143 student-head optimization runs and 178 selected-model evaluations**: the follow-up's two selected models share each optimized trajectory. The independent study adds 30 head runs and 30 selected models, for **173 head trajectories and 208 selected-model evaluations**. Teacher training is counted separately; these are not 208 independent training seeds. Historical three-seed pilot runs and 140 synthetic CPU runs are separate evidence and are not pooled.

The downloaded archives match their independently measured remote SHA-256 hashes. Every original head's checkpoint hash, full 20-epoch log, per-image sidecar, class probabilities, selected epoch and metric arithmetic passed verification: **108 checkpoints, 108 prediction sidecars, 108 full-probability files, 108 epoch logs**. Seven teacher checkpoints, disjoint splits, shared feature hashes and archived source hashes also passed. The follow-up verified all **70 selected models**, source/protocol hashes, and identical optimization logs across the two policies. See [original inventory](cluster/job854018_inventory.json) and [follow-up inventory](analysis/checkpoint_comparison_854785/inventory.json).

The cancelled `854018.0` step was our optional, read-only `sha256sum` request, separate from the batch training pipeline. It did not cancel training, evaluation or export. CPU-only replacement job **854814** completed in 9 seconds and verified the original DINO weight file; its checksum is saved in [provenance_854814.log](cluster/provenance_854814.log). These December 2 tasks had no remaining jobs; December 3 confirmation status is documented separately above.

## 1. What changed after Professor Hong's feedback?

We preserved the original pilot and added independent RNG streams for initialization, minibatches, primary dropout, MC estimates, gates and evaluation; bounded/mean-matched alpha controls; MC hard/soft endpoints; entropy and agreement gates; epoch logs; checkpoints; full prediction exports; sample SD and paired comparisons. Candidate promotion was frozen using weak validation only, before the new test evaluation. See [audit](AUDIT.md), [initial protocol](EXPERIMENT_DESIGN.md), and [follow-up protocol](CHECKPOINT_STUDY_PROTOCOL.md).

The fourteen-method screen tested nonlinear alpha Cpower2, batch-relative Crank, shuffled CrankRandom, agreement-aware Dagree50, and entropy gate Dent50 alongside the controls. **Dent50 was promoted**, not the synthetic screen's Dagree50. Its weak-validation mean exceeded random by only 0.04 percentage points, so promotion itself was not strong evidence of a gold-label benefit.

## 2. Original five-seed main test results: job 854018

All use the original maximal weak-validation-accuracy checkpoint policy. Different methods can select different epochs.

| Method | Accuracy (%) | ECE ↓ | MC error AUROC ↑ | MC AURC ↓ |
|---|---|---|---|---|
| A | 71.43 ± 1.91 | .0312 ± .0192 | .7883 ± .0191 | .1200 ± .0191 |
| B | 71.84 ± 3.14 | .1022 ± .0490 | .7907 ± .0246 | .1197 ± .0316 |
| C | 71.00 ± 1.52 | .0806 ± .0231 | .7977 ± .0185 | .1186 ± .0173 |
| Cmean | 72.08 ± 1.82 | .0665 ± .0364 | .7951 ± .0175 | .1139 ± .0178 |
| D0: all soft MC | 72.24 ± 2.37 | .0262 ± .0173 | .7928 ± .0195 | .1134 ± .0218 |
| D100: all hard MC | 72.36 ± 2.99 | .0997 ± .0421 | .7944 ± .0273 | .1147 ± .0302 |
| D50: MI gate | 71.71 ± 1.97 | .0411 ± .0241 | .7982 ± .0211 | .1140 ± .0210 |
| Drand50 | 72.07 ± 1.88 | .0674 ± .0230 | .7954 ± .0192 | .1141 ± .0193 |
| Dent50: entropy gate | 71.83 ± 1.82 | .0450 ± .0276 | .8021 ± .0183 | .1116 ± .0185 |
| Supervised ceiling | 95.45 ± .13 | .0198 ± .0073 | .9448 ± .0027 | .0040 ± .0003 |

Teacher test accuracy is 62.18 ± 1.16%. **D100 has the highest weakly supervised mean accuracy, D0 the lowest ECE, and Dent50 the highest MC-entropy error AUROC and lowest mean AURC.** There is no overall winner. D0/D100 show that soft consistency and MC target averaging matter independently of uncertainty selection.

Dent50 minus random: accuracy **−0.23 ± 0.74 pp**, ECE **−.0225 ± .0125**, error AUROC **+.00671 ± .00387**. ECE and AUROC improve on all five seeds; accuracy improves on only one. Dent50 minus B: accuracy **−.004 ± 1.66 pp**, ECE **−.0572 ± .0344**, AUROC **+.01144 ± .00656**. Against A, accuracy is **+.40 ± 1.18 pp**, with mixed signs, while ECE is worse on average.

Dent50's error-ranking gain also appears with max-softmax uncertainty, but **does not hold universally across scores**: MI-based error AUROC is lower than B/random on four of five seeds. At 80% coverage, Dent50 averages .7961 versus random .7973; AURC effects are mixed across seeds. Do not turn the consistent ECE/MC-AUROC finding into a universal selective-prediction claim.

C loses accuracy to its complete-trajectory mean-alpha control Cmean on all five seeds (**−1.08 ± 1.21 pp**). This argues against an image-allocation advantage under this recipe; differences in selected epochs are part of the resulting pipeline effect. Nonlinear/rank/agreement variants have two screening seeds only and no new test results. Their [validation summary](analysis/cifar_screen_diagnostics_854018/SUMMARY_WITH_VALIDATION.md) preserves all outcomes; they were not silently promoted using gold labels.

Full results include weak validation accuracy, gold diagnostic validation accuracy, PGR, copied-error AUROC, 80/90% coverage, NLL and Brier: [main table](analysis/cifar_confirm_diagnostics_854018/SUMMARY_WITH_VALIDATION.md), [all test metrics](analysis/cifar_confirm_854018/summary.csv), [paired comparisons against A/B/C/D50/random and controls](analysis/cifar_confirm_854018/paired_differences.csv).

## 3. What do the epoch curves show?

[Training curves](analysis/cifar_confirm_854018/training_curves.png), [weak versus gold validation curves](analysis/cifar_confirm_diagnostics_854018/weak_vs_gold_validation.png), and [gate dynamics](analysis/cifar_confirm_854018/gate_dynamics.png) use actual logged epochs, with sample-SD bands.

Training loss decreases, but weak validation CE begins increasing after its early minimum. Gold diagnostic validation CE also rises and gold accuracy declines. Weak validation accuracy changes only slightly near its plateau, so its small late improvements can select much worse gold-label checkpoints. This is evidence of overfitting/teacher imitation, not explosive numerical instability or insufficient convergence. The gold peak is a diagnostic only; no model is selected at that gold peak.

In simple terms: **the student learns useful image structure early, then spends more training effort matching teacher mistakes. A tiny increase in teacher agreement can hide a substantial loss of true accuracy.** Confidence sharpening makes calibration especially sensitive to when the checkpoint is chosen.

D50's post-warm-up hard visits have teacher-error rate .1670 ± .0216, versus .5990 ± .0067 in soft visits. Dent50 separates .1469 ± .0235 versus .6191 ± .0067. Random has approximately .383 in both. However, D50/Dent50 hard targets agree with the teacher about 94.4/95.6% of the time, versus 80.9% for random. Their mean unweighted hard self-gradient norms are .088/.067, versus .250 for random. This supports the hypothesis that low-uncertainty hardening often operates on already-agreeing examples; it does not prove that larger gradients are more useful.

These pooled diagnostics count repeated visits, including epochs after the chosen checkpoint. Selected-prefix diagnostics are also exported. D always keeps weak-label CE weight .5 after warm-up on both subsets: it does not filter noisy teacher labels. For hard B/C targets, alpha cancels completely on teacher/student agreements. These exact loss properties explain why label purity alone cannot demonstrate downstream training benefit.

## 4. Controlled checkpoint follow-up: job 854785

We trained each method once, captured its epoch states without changing optimization, and compared maximal weak accuracy with the **earliest epoch within one approximate binomial SE of maximal weak accuracy**. The tolerance multiplier was fixed at 1, with no sweep. It uses weak validation labels only; it is a selection heuristic, not a confidence guarantee. Reported variability remains sample SD, not that SE.

Fresh student seeds 7–11 reuse teacher/split caches 2–6. Both policies share each exact training trajectory. Development was informed by labeled validation diagnostics and previously seen test results, so this is an exploratory follow-up, not a claim of untouched-benchmark confirmation.

| Method, earlier weak-only rule | Accuracy (%) | ECE ↓ | MC error AUROC ↑ | MC AURC ↓ |
|---|---|---|---|---|
| A | 73.36 ± 1.96 | .0394 ± .0133 | .7856 ± .0192 | .1109 ± .0207 |
| B | **74.82 ± 2.00** | .0312 ± .0180 | .7917 ± .0201 | **.1016 ± .0209** |
| C | 74.18 ± 2.02 | .0349 ± .0095 | .7928 ± .0206 | .1038 ± .0208 |
| D50 | 73.96 ± 2.26 | .0292 ± .0181 | .7940 ± .0217 | .1043 ± .0222 |
| Drand50 | 74.23 ± 2.16 | **.0281 ± .0182** | .7905 ± .0189 | .1048 ± .0212 |
| Dent50 | 73.92 ± 2.24 | .0297 ± .0174 | **.7950 ± .0221** | .1041 ± .0224 |

**B beats A in accuracy on all five matched seeds: +1.45 ± .27 pp. B beats random on all five: +.59 ± .22 pp.** C and Dent50 lose accuracy to B on all five. Dent50 retains the highest mean MC error AUROC, but its advantage over B has mixed signs (3/5 positive), and its ECE advantage over random disappears (worse on 4/5). No uncertainty-aware method consistently beats B and random across the required outcomes.

For B, changing only the selected checkpoint raises mean accuracy from 73.28% to 74.82%: **+1.54 ± 1.40 pp**, four improvements and one tie. Mean ECE changes .0748 → .0312, and AURC .1112 → .1016, with mixed per-seed reliability changes. All six weakly supervised methods improve mean accuracy under the earlier rule. B is the best accuracy/AURC recipe in this follow-up; D0/D100 were not rerun under this policy and must not be compared across policies as if matched.

The earlier rule also changes effective training and alpha exposure. B's selected epoch averages 2.6 versus 6.6, and mean alpha experienced through selection averages .162 versus .307. Therefore this isolates **checkpoint policy as a whole**, not overfitting versus alpha exposure separately. The oracle ceiling also uses its declared supervised policy; PGR references are policy-specific.

[Earlier-rule full table](analysis/checkpoint_early_diagnostics_854785/SUMMARY_WITH_VALIDATION.md), [original-rule replication](analysis/checkpoint_maxweak_diagnostics_854785/SUMMARY_WITH_VALIDATION.md), [paired policy effects](analysis/checkpoint_comparison_854785/paired_policy_summary.csv), [effect plot](analysis/checkpoint_comparison_854785/paired_checkpoint_effects.png).

## 5. What drives seed variation?

Use the same **selected gold-validation accuracy diagnostic** for this comparison, not test SD versus validation SD. For B, SD is 3.69 pp when split/teacher/student all vary, versus 1.38 pp with teacher/split fixed. Corresponding SDs are A 2.56/1.77, C 2.03/1.66, D50 2.34/2.23, random 2.21/1.64 pp. Student randomness alone is substantial; changing teacher/split adds variation, especially for B. Five runs do not identify separate teacher and split variance components. The fixed teacher is one particular teacher, so this is not a formal variance decomposition.

## 6. Strongest defensible contribution and next steps

Our result is **not a new universally superior uncertainty loss**. It is a controlled study showing that:

1. Student uncertainty can distinguish cleaner weak labels and improve some error-ranking/calibration metrics without improving accuracy over matched confidence/random controls.
2. MC averaging, soft consistency, and checkpoint policy are important alternative explanations of apparent gains.
3. Calibration benefits are checkpoint-dependent, while a smaller ranking signal remains. Weak-label agreement is an imperfect model-selection target.

Better nonlinear/rank alpha and the agreement gate did not earn promotion in the two-seed screen. This does not rule out those families universally. Trust Functions targets weak-label correctness using additional correctness supervision; our label-free student-uncertainty gates are different. A future trust-weighted weak-CE or filtering study needs matched random/class-balance controls and explicit labeled-source accounting. Do not call our methods a reproduction of that paper.

For December 16, present the five-seed controlled results, the same-trajectory selection experiment, actual reliability/coverage curves, paired effects, and negative results. The draft [poster PDF](poster_draft_dec16/POSTER_DRAFT.pdf) and [poster outline](POSTER_DRAFT.md) reflect this evidence. Further alpha sweeps are not justified now. The new teacher/split confirmation is now complete and supports the central accuracy conclusion. Another teacher strength or shifted-data study would test broader generalization; those remain uncompleted and no additional sweep is planned.

Limitations: frozen-feature/dropout-head uncertainty; one teacher strength; reused teacher blocks in the follow-up; the same CIFAR test set across runs; exploratory development history; five paired units; bin-dependent ECE; copied-error AUROC excludes other student errors. Consistent signs do not establish universal superiority or formal noninferiority.

## Reproducibility, storage and Git

[README.md](README.md) gives exact analysis/retrieval commands. Compact run JSONs and epoch logs are versioned; full predictions, weights and cached features remain in ignored local bundles and verified HPC archives. Neither original evidence nor Deep Learning Labs files/jobs were overwritten. Archived training source for 854018 matches committed core/run code in `dae44c8`.

Verification reproduces NumPy 1.x float32 ECE bin edges explicitly. NumPy 2.x scalar promotion changes one boundary case by .0000533 ECE; no value was silently changed. NLL has a 2e-6 cross-platform numerical tolerance; discrete/rank metrics remain tightly checked. Source and model hashes are checked independently.

The original GPU jobs and CPU provenance task are complete. The independent GPU job completed its scientific work but failed on quota-limited export; its CPU inference audit passed and artifact recovery is documented in the independent report. No training was restarted. Verified compact results/figures are published directly to main after synchronization, without force push or PR.

# Progress for the professor discussion — December 2, 2026

Prepared November 30, 2026 on `chloe/evaluation`. All numerical findings below come
from the three saved pilot JSONs, seeds 0/1/2, teacher epochs=3. These are preliminary
clean CIFAR-10 results, not the proposed five-seed or corruption study.

## 1. Experimental setup

The seed defines a stratified CIFAR-10 training split: 20,000 teacher, 25,000 student,
5,000 validation; 10,000 held-out test images. A small CNN teacher is trained for three
epochs. The student uses frozen DINO ViT-S/16 features and a 384→256→10 MLP head with
0.2 dropout. Adam lr=0.001, batch=256, 20 epochs; nonzero α ramps over the first 20%
of steps. There are 10 MC training passes and 20 evaluation passes. Weak-label
validation chooses the student checkpoint. The supervised ceiling uses true training
and validation labels. Ground-truth student labels also feed gate diagnostics only.

Teacher test accuracies: 0.6266, 0.5982, 0.6285 (mean 0.6178). The student ceiling is
0.9555 ± 0.0006. The table below uses **sample SD across seeds (ddof=1)**. Seed variation
includes different splits and teachers; all methods share the same test images.

## 2. Implemented methods

| Method | Training intervention |
|---|---|
| A | Weak-label cross-entropy, α=0 |
| B | A02-inspired confidence loss, fixed α=0.5, hard single-pass self-target |
| Bprime | Same as B with fixed α matched to C's mean for each seed (~0.3814) |
| C | Adaptive per-image α from normalized MC predictive entropy; hard self-target |
| Cnorm | C rescaled per batch then capped at 1; saved mean α≈0.5 |
| D25 / D50 / D75 | Fixed α=0.5; lowest-MI q fraction gets hard MC-mean targets, rest gets soft targets |
| Drand50 | Fixed α=0.5; same as D50 with random gating (q=0.5) |
| ceiling | Same student head on true labels (supervised reference) |

D changes target hardening, not α. Bprime controls mean α for C; Drand50 controls gate
selection for D50. D and B also differ in MC-mean versus single-pass self-targets.
The original A02 class-prior thresholding is not reproduced exactly by this multiclass pilot.

## 3. Verified preliminary results

| Method | Accuracy ↑ | ECE ↓ | MC entropy AUROC errors ↑ | MC entropy AUROC copied ↑ |
|---|---|---|---|---|
| A | 0.7150 ± 0.0236 | 0.0326 ± 0.0288 | 0.7950 ± 0.0071 | 0.7396 ± 0.0063 |
| B | 0.7254 ± 0.0440 | 0.0896 ± 0.0514 | 0.7965 ± 0.0025 | 0.7366 ± 0.0087 |
| Bprime | 0.7306 ± 0.0272 | 0.0486 ± 0.0381 | 0.8004 ± 0.0057 | 0.7434 ± 0.0063 |
| C | 0.7283 ± 0.0166 | 0.0511 ± 0.0169 | 0.8046 ± 0.0047 | 0.7463 ± 0.0059 |
| Cnorm | 0.7302 ± 0.0200 | 0.0708 ± 0.0139 | 0.8067 ± 0.0046 | 0.7489 ± 0.0070 |
| D25 | 0.7248 ± 0.0367 | 0.0405 ± 0.0166 | 0.8000 ± 0.0096 | 0.7452 ± 0.0096 |
| D50 | 0.7276 ± 0.0222 | 0.0333 ± 0.0222 | 0.8060 ± 0.0060 | 0.7494 ± 0.0086 |
| D75 | 0.7229 ± 0.0038 | 0.0682 ± 0.0188 | 0.8062 ± 0.0053 | 0.7479 ± 0.0069 |
| Drand50 | 0.7352 ± 0.0361 | 0.0433 ± 0.0273 | 0.8037 ± 0.0071 | 0.7492 ± 0.0118 |

ECE uses deterministic max-softmax confidence and 15 equal-width bins. MC predictive
entropy scores the errors of deterministic predictions. Copied-error AUROC excludes
other student errors; it compares copied errors with correct predictions. See
[SUMMARY_TABLE.md](SUMMARY_TABLE.md) for PGR, ceiling and saved 80%/90% coverage metrics.
The CSVs retain full precision and paired seed effects.

## 4. Main observations

**An accuracy advantage over confidence-loss controls is not established.** Relative to B,
C changes accuracy by −2.39, +3.58, −0.30 percentage points (mean +0.30 pp), while D50
changes it by −1.83, +3.38, −0.88 pp (mean +0.22 pp). Effects have mixed signs and are
small against seed variation. Compared with matched-α Bprime, C has mean −0.23 pp
accuracy (−1.45, +0.33, +0.44 pp). Relative to A, C gains +1.34 pp and D50 gains
+1.26 pp on average; both exceed A on all three saved seeds. This is consistent
preliminary evidence against the naive baseline, but does not establish an accuracy
advantage over the confidence-loss controls or generalization beyond these runs.

**Error ranking shows a modest, consistent signal in selected comparisons.** C's
MC-entropy error AUROC exceeds B in all three seeds by +0.0036, +0.0164, +0.0044
(mean +0.0081). Against Bprime the improvements are +0.0048, +0.0031, +0.0048
(mean +0.0042), suggesting average α alone does not explain all of this association.
D50 exceeds B by +0.0051, +0.0191, +0.0043 (mean +0.0095). These are descriptive
three-seed effects, not a significance claim. Copied-error AUROC is lower than all-error
AUROC throughout, on different subsets; direct difficulty claims need that caveat.

**Calibration gains depend on the comparator.** D50 reduces ECE versus B on all seeds
(mean −0.0563); C reduces ECE on two of three (mean −0.0385). B's seed-1 ECE of 0.1342
contributes heavily. Against A, C and Cnorm have worse mean ECE; D50's 0.0333 is close
to A's 0.0326. Against Bprime, C's mean ECE is slightly worse (0.0511 versus 0.0486).
ECE cannot identify overconfidence versus underconfidence without signed bin residuals.

**D50 has not demonstrated superiority to the random gate.** D50−Drand50 accuracy is
−2.35, +0.75, −0.68 pp (mean −0.76 pp). MC entropy all-error AUROC differences are
−0.00024, +0.00215, +0.00506 (mean +0.00232); copied-error AUROC differences are
−0.00697, +0.00310, +0.00447 (mean +0.00020). Mean ECE is lower by 0.0100, improving
on two seeds. These results do not establish an uncertainty-selection benefit over
random softening. Soft targets may contribute to improvements over B, but the current
experiment does not isolate the full causal mechanism.

**q ablation has no convincing accuracy optimum.** D25/D50/D75 mean accuracies are
0.7248/0.7276/0.7229; their sample SDs are 0.0367/0.0222/0.0038. D50 has the lowest
mean ECE of these settings; D50 and D75 have near-equal mean MC entropy AUROC.
Do not choose a general optimum from three test-set comparisons.

**The gate is associated with teacher-label correctness.** D50 teacher-error rates
for hardened/soft training visits are about 0.155/0.586, 0.163/0.630, 0.168/0.596.
D25 and D75 also show lower teacher-error rates among hardened visits on every seed;
random hard/soft rates are almost equal. Thus uncertainty gating does distinguish
teacher-label quality in this diagnostic (supports H3 association). This is pooled,
repeated training data, not a held-out detector or proof that gating improves learning.
The proposal's suggestion that D≈random necessarily means H3 fails is not supported.

## 5. Current limitations

Aggregate JSONs cannot recover full accuracy–coverage curves, AURC, confidence bin
counts, or reliability diagrams. They save only 80%/90% coverage points plus full-set
accuracy. No checkpoints or per-image outputs are present. Five seeds, second teacher,
shift tests, ensembles, q=0/1, and alternate gate uncertainty types remain unverified.

Weak-label checkpoint selection can reward teacher imitation. Gate statistics include
all post-warm-up epochs rather than just the restored checkpoint, and count repeated
image visits. Their denominators are absent. Cnorm's cap can lower its intended mean
α. Shared seeds do not ensure identical stochastic training trajectories across methods.
The ceiling receives true validation labels, unlike the weakly supervised methods.

Historical proposal tables differ from current JSONs and include experiments without
saved evidence in this checkout. They must not be presented as the same runs. This
contribution preserves those files and all existing training/results files.

The optional exporter in `predictions.py` saves aligned sample IDs, true and teacher
labels, deterministic predictions/confidence, MC entropy and MI with metadata. It is
separate from training and is not integrated into the pilot. The future analysis script
can generate real curves and reliability diagrams when sidecars become available.
See [README.md](README.md) for the exact proposal and reproduction commands.

## 6. Recommended next experiments

1. Agree with training owners on prediction-sidecar export in the next approved runs,
   retaining the existing JSON schema. Add checkpoint and input provenance. No reruns
   or retraining were done for this evaluation contribution.
2. Finish the planned five seeds for B, Bprime, C, Cnorm, D50 and Drand50; predefine
   paired comparisons and an acceptable accuracy loss margin. Separate split and model
   seeds if feasible; use validation rather than test data to choose q or α.
3. Prioritize full coverage curves/AURC and reliability diagrams with bin counts for
   all three ranking scores. Keep deterministic versus MC prediction policies explicit.
   Assess paired test-image uncertainty as well as across-run variation once records exist.
4. Add q=0 and q=1 with MC targets, plus comparable random-gate controls at each tested q,
   to distinguish softening, MC averaging, and uncertainty selection. Audit checkpoint
   dynamics and per-epoch gate counts before any algorithm change.
5. If resources permit, test one stronger teacher and limited CIFAR-10-C noise/blur;
   only then consider ensemble uncertainty. Treat these as future work, not current evidence.

## 7. Three specific questions for the professor

1. Given strong gate/teacher-error separation but no demonstrated gain over Drand50,
   should we center the contribution on this negative downstream finding and reliability
   evaluation, or prioritize a second teacher before extending the method?
2. Is MC-entropy AURC with paired seed differences an appropriate primary reliability
   endpoint, and what accuracy loss margin would make the comparison scientifically useful?
3. For the remaining scope, should we prioritize five seeds plus per-image calibration
   and rejection analysis, or reduce that budget to include one stronger teacher or a
   small CIFAR-10-C stress test?

## Verification and presentation readiness

All 13 evaluation tests passed. Tables match all three source JSONs; the report table
also has an automated numeric check. An independent plotting run reproduced the tables
exactly and all eight PNGs pixel-for-pixel. All eight figure layouts were visually
reviewed, with matching PDF exports. Original files were hash-checked for preservation.
Reproduction commands and the precise per-image export proposal are in README.md.

The aggregate analysis and figures are ready to incorporate into the December 2
presentation, labeled as three-seed preliminary evidence. Full coverage curves and
reliability diagrams remain future work requiring actual image-level exports.
No training/retraining or original experimental result edits were performed.
The Git history records subsequent publication of this evaluation.

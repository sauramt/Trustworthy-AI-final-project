# When Does Uncertainty Help Weak-to-Strong Learning?

Group 3 — NYCU Trustworthy AI — draft for December 16, 2026

**Research question.** Can student uncertainty improve accuracy and reliability
when a strong pretrained classifier learns from weak teacher labels?

**Setup.** CIFAR-10; weak CNN; frozen DINO ViT-S/16 plus MLP. Separate teacher,
student and validation partitions. Student sees weak labels; gold labels are for
teacher training, supervised reference and explicitly separated evaluation.

**Key idea.** Distinguish three quantities: how certain the student is, whether
the teacher label is correct, and whether hardening the self-target helps learning.
An uncertainty score can identify cleaner labels without identifying the most
useful examples to sharpen.

**Methods figure.** Weak-label CE → fixed confidence loss B → uncertainty alpha C
or hard/soft gate D. Place D0 (all soft), D100 (all hard MC) and random gating beside
D50 so target averaging and selection are controlled. Add the validation-selected
candidate only after its actual selection manifest exists.

**Existing evidence — preliminary, three CIFAR seeds.** A: 71.50 ± 2.36%;
B: 72.54 ± 4.40%; C: 72.83 ± 1.66%; D50: 72.76 ± 2.22%; random: 73.52 ± 3.61%.
These are sample SDs, not confidence intervals. D50−random accuracy:
−.76 ± 1.55 percentage points. D50 selects training visits with about 16% wrong
teacher labels versus about 60% in its soft subset, but a downstream advantage
over random is not established.

**New experiment panels — awaiting completed CIFAR evidence.** Reserve space for:

1. Five-seed accuracy, PGR, ECE and error-AUROC with paired differences against A/B/random.
2. Actual test accuracy/risk–coverage curves with seed variability and reliability bins.
3. Epoch training loss, weak validation loss/accuracy, alpha and gate/gradient dynamics.
4. Matched hard/soft/MC controls explaining which mechanisms remain supported.

**Development evidence — separate synthetic diagnostic, not the main result.**
Mean-matched batch-rank alpha underperformed shuffled allocation in five synthetic
student seeds. Method rankings changed between eight and twenty epochs. These
checks motivated careful convergence and allocation controls, not a CIFAR claim.

**Interpretation to update after the main job.** If uncertainty fails to beat B or
random gating, report that directly. The current defensible finding is the gap
between label-quality association and demonstrated training utility. If the new
candidate improves reliability, report the accuracy trade-off and matched-control
effects rather than selecting a single favorable number.

**Limitations.** Frozen-feature/dropout-head uncertainty; one teacher strength;
weak-validation selection bias; exploratory pilot test history; small seed count;
copied-error AUROC's restricted comparison population; no established shift result.
Trust Functions uses correctness supervision and is not reproduced by our
label-free agreement heuristic.

Use `analysis/historical_pilot/figures/gate_diagnostics.pdf` for the existing puzzle.
Replace all “awaiting” panels only with completed, audited outputs. Do not use the
synthetic coverage/reliability figures as CIFAR results.

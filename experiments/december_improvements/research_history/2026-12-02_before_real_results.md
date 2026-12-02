# Research progress — December 2, 2026

**Status:** implementation, historical audit, 140 synthetic training runs and batch
sensitivity diagnostics completed. Real CIFAR pipeline **854018** is running on one
RTX 5050 under a two-hour cap. New CIFAR outcomes are not yet available at this
checkpoint. This report distinguishes completed evidence from scheduled work.

## 1. What was wrong or incomplete?

The original pilot is useful exploratory evidence, but cannot identify the cause of
D's changes relative to B: it changes MC averaging and soft targets as well as the
gate. Extra random-number consumption also changes minibatches/dropout across
methods. Cnorm's clipping need not preserve mean alpha; Bprime matches C's scalar
mean but not its trajectory. Original checkpoints and per-image records are absent,
so missing reliability/coverage/training curves cannot be reconstructed.

The evaluation already used sample SD correctly. The December 2 slide's compact
main table omitted it, so the full uncertainty table should accompany the poster.
Three seeds conflate split, teacher and student variation; they are not three
independent test datasets. Weak-label validation rewards agreement with the teacher,
which may diverge from true accuracy. See [AUDIT.md](AUDIT.md) for verified loss,
MC, supervision, checkpoint and copied-error definitions and each corrective action.

No original pilot, historical result, evaluation or proposal file was changed.
All 13 original evaluation tests passed and the saved input hashes match. Extended
paired reporting now includes PGR and fixed coverage, not just accuracy/ECE/AUROC.

## 2. Which new ideas were tested?

Implemented a separate frozen-feature runner with independent RNG streams, exclusive
outputs, epoch logs, checkpoints, per-image predictions/full probabilities, and
validation-only promotion with a frozen manifest before test access.

The 14-method screen contains A/B/C, complete-trajectory alpha control Cmean,
mean-matched nonlinear Cpower2, batch-relative Crank and shuffled CrankRandom,
MC hard/soft endpoints D100/D0, MI D50, Drand50, entropy Dent50, confident-disagreement
Dagree50, and a gold-label ceiling. Loss/alpha/gate/MC/logging tests passed.

The paper review motivates separating trust in weak labels from uncertainty in the
student. Dagree50 is explicitly a label-free heuristic, not a reproduction of
Trust Functions. A learned correctness probe would require separately accounted
source labels and out-of-sample teacher predictions; it is not included in the
initial experiment. See [LITERATURE.md](LITERATURE.md).

Completed CPU studies use the pilot's Gaussian-feature generator: 4,000 student
examples, 1,000 validation examples, fixed data seed 0, five student seeds 0–4,
14 heads each, at eight and twenty epochs. Both are screening/diagnostic studies;
neither accessed synthetic test outcomes or provides CIFAR evidence. Full tables:
[eight epochs](analysis/synthetic_student_variation/SUMMARY.md),
[twenty epochs](analysis/synthetic_20epochs/SUMMARY.md).

## 3. Which changes genuinely improved performance?

**No new CIFAR improvement is claimed yet.** The completed twenty-epoch synthetic
diagnostics illustrate mechanisms and unsuccessful candidates:

| Method | Synthetic validation accuracy (mean ± sample SD, five student seeds) |
|---|---:|
| A | .7454 ± .0166 |
| B | .7858 ± .0118 |
| C | .7624 ± .0125 |
| Cmean | .7632 ± .0154 |
| Cpower2 | .7696 ± .0044 |
| Crank | .7664 ± .0081 |
| CrankRandom | .7854 ± .0159 |
| D0 | .7472 ± .0037 |
| D100 | .7792 ± .0139 |
| D50 | .7654 ± .0105 |
| Drand50 | .7714 ± .0183 |
| Dent50 | .7576 ± .0103 |
| Dagree50 | .7850 ± .0083 |

Paired synthetic accuracy differences: C−Cmean −.08 ± .58 percentage points;
Crank−CrankRandom −1.90 ± 1.10 pp (negative in all five seeds);
Dagree50−B −.08 ± .97 pp; Dagree50−Drand50 +1.36 ± 1.43 pp (four of five positive).
These do not establish a new broadly superior method. In particular, ranking alpha
by uncertainty can be worse than random reassignment at the same average weight.

At eight epochs Drand50 had the highest weakly supervised mean (.7818 ± .0044),
whereas B has the highest at twenty epochs. The warm-up is a fraction of the full
schedule, so changing epochs also changes its duration: this is not an isolated
late-training ablation. Several eight-epoch methods selected the last epoch, which
motivated inspecting the full planned twenty-epoch setting. No test-based tuning
was performed. Preserve both runs, including unfavorable outcomes.

## 4. Comparison with A, B, C, D50 and random gating

Historical CIFAR test results remain three-seed descriptive evidence:

| Method | Accuracy | ECE | MC-entropy error AUROC |
|---|---|---|---|
| A | .7150 ± .0236 | .0326 ± .0288 | .7950 ± .0071 |
| B | .7254 ± .0440 | .0896 ± .0514 | .7965 ± .0025 |
| C | .7283 ± .0166 | .0511 ± .0169 | .8046 ± .0047 |
| D50 | .7276 ± .0222 | .0333 ± .0222 | .8060 ± .0060 |
| Drand50 | .7352 ± .0361 | .0433 ± .0273 | .8037 ± .0071 |

Sample SD, not SE or confidence intervals. Paired C−A accuracy is +1.34 ± .70 pp;
D50−A +1.26 ± .26 pp. Against B, C is +.30 ± 3.03 pp and D50 +.22 ± 2.77 pp.
D50−random is −.76 ± 1.55 pp. C/D50 beat A on all three seeds but not the stronger
controls consistently. B's seed-1 failure contributes much of their apparent gain
over B. Full PGR, coverage and copied-error reporting is in
[historical tables](analysis/historical_pilot/SUMMARY_TABLE.md) and
[all-metric paired differences](analysis/historical_extended/paired_all_metrics.csv).

Do not pool old and new runs: checkpoint tie rules and stochastic controls changed.
Do not compare synthetic and CIFAR numbers as if they measured the same task.

## 5. What did we learn about uncertainty during training?

The strongest current CIFAR finding is a distinction: **selecting examples with
cleaner teacher labels does not establish that those examples benefit most from
self-target hardening.** D50's hardened training visits contain about 16% teacher
errors versus about 60% among soft visits, yet it has not surpassed random gating.
The gate has label-quality information; the proposal's earlier inference that
D≈random means no such information is incorrect.

D's gate also never filters teacher labels: the weak-label CE coefficient stays
.5 after warm-up on both subsets. Teacher mistakes in the soft subset still enter
the objective. The gate changes where the student sharpens its own predictions,
which is a different intervention from learning which weak labels to trust.

For the synthetic twenty-epoch curves, weak validation CE often keeps decreasing
after true validation accuracy plateaus or declines. A's mean true accuracy at
epoch 20 is .7258, compared with .7454 at the weak-selected checkpoints; selected
epochs vary from 4 to 16. B's selected true accuracy is .7858 versus .7614 at
epoch 20. These diagnostics are consistent with late imitation of systematic weak
errors, not proof of overfitting to gold labels or a reason to select on gold labels.
The curves show no broad explosive instability, but seed-specific selection and
small oscillations matter. They explain why a final-epoch number is insufficient.

Offline regrouping held per-image MC predictions fixed, using saved eight-epoch
D50 heads, five seeds, twenty random regroupings per batch size. Mean per-image
alpha SD for Crank decreases from .04911 ± .00020 at batch 64 to .01675 ± .00025
at batch 512 (outer sample SD across student seeds). D50 hard-allocation SD similarly
falls from .08751 ± .00125 to .03106 ± .00141. This measures companion sensitivity,
not MC estimator noise or downstream batch-size training effects. See
[batch study](analysis/synthetic_batch_stability/summary.csv).

Our working explanation is that hardening easy agreements can spend the confidence
budget on redundant directions, while random hardening covers corrective
disagreements and MC soft targets provide consistency. This remains a hypothesis.
For hard B/C targets there is also an exact observation: when the student and
teacher hard labels agree, alpha cancels from the loss and gradient. Adaptation
therefore matters on disagreements; global mean-alpha matching alone cannot match
that conditional allocation. For D, soft targets can still alter agreements.
This is a testable algebraic mechanism, not a new accuracy result.

A post-hoc probe applies all allocation rules to the **same frozen C head per
seed**, on the fixed synthetic training features, with new diagnostic dropout
draws. About .7088 ± .0300 of hard student/teacher predictions agree. C's global
alpha is .3133 ± .0453, but its mean on disagreements is .2664 ± .0453. Crank has
global mean .5 but disagreement mean .3629 ± .0109, versus .5069 ± .0038 after
random reassignment. Teacher errors occur on .6370 ± .0157 of disagreements versus
.1335 ± .0178 of agreements. Thus an equal global budget can systematically allocate
less self-trust exactly where hard teacher/student labels differ. This is an
observational fixed-head diagnostic, not the actual alpha history of a Crank-trained
model or a causal explanation proved on CIFAR. See
[probe results](analysis/synthetic_alpha_probe/summary.csv).

New CIFAR logs record agreement and self-gradient size for hard/soft subsets to
test its observable implications. Label purity is not a gradient-utility guarantee.

## 6. What should the poster/report include?

Use the research question “When does uncertainty help weak-to-strong training?”
and distinguish student certainty, teacher-label trust and downstream utility.
Show the original three-seed table with sample SD, paired differences against A/B/
random, and the gate-purity versus accuracy puzzle. Add the new five-seed results
only after completion, with matched D0/D100/random controls and real test curves.
Use reliability diagrams and MC-entropy accuracy/risk–coverage curves from saved
per-image predictions; mark training curves' weak versus gold diagnostic targets.

The promising new candidate is **Dagree50 as a hypothesis**, because it targets
confident disagreements at the same hardening budget. The twenty-epoch synthetic
screen's weak-validation rule selected it from seeds 0/1 by only .10 percentage
points over B. That tiny proxy gain does not establish true-label benefit and does
not determine CIFAR promotion. Cpower2/Crank are informative controlled failures
in the synthetic setting and must remain visible.

If the new CIFAR study again fails against B/random, a defensible contribution is
the controlled separation of label-quality association from training utility,
plus a calibrated account of reliability changes. Avoid claiming a new universal
state-of-the-art algorithm or a replication of A02/Trust Functions.
See [POSTER_DRAFT.md](POSTER_DRAFT.md) for a presentation outline with evidence labels.

## 7. Remaining work before December 16

1. Monitor 854018, retrieve/verify its archive, and report exact completed stages and
   seed counts. Pending runs are not completed experiments. The script freezes
   selection before new test access; it does not submit an unlimited search.
2. Verify five fresh CIFAR seeds, paired metrics, sidecar arithmetic, convergence,
   hard/soft agreement and gradient diagnostics. Compare conditional student-only
   SD with full-pipeline SD without claiming an identified variance decomposition.
3. Review primary accuracy and MC-AURC comparisons against both B and random;
   report every planned method/seed and null result. No promotion based on test.
4. If conclusions remain unclear, prioritize interpreting these controls rather
   than adding a new sweep. A learned trust model needs new supervision accounting;
   stronger teachers and CIFAR-10-C remain optional, not already completed work.
5. By December 12–14, settle the evidence-backed narrative, figures and limitations;
   by December 16, use verified main experiments and a draft poster for discussion.

## Reproduction, jobs and Git state

[README.md](README.md) contains exact commands. [EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md)
defines controls, metrics, seeds, resource caps and allowable conclusions.
At this checkpoint, 18 new tests plus 13 original evaluation tests pass, and original
tracked files are unchanged. Source snapshots and result hashes document the code
used before later visualization refinements.

| Job | Purpose | Verified state |
|---|---|---|
| 854016 | Shared Torch 2.6 on RTX 5050 | Failed, 17s; no compatible execution kernel |
| 854017 | Shared Torch 2.6 on GTX 1060 | Completed, 8s; matrix multiplication succeeded |
| 854018 | Bounded real CIFAR screen/confirm/variance pipeline | Running; outcomes pending |

Home runtime installation hit quota; only its newly created partial environment
was removed. The real job builds runtime/data in task-owned node temporary storage,
uses indexed caches, and archives compact reusable features/results. Deep Learning
Labs directories and jobs were not altered. The completed implementation and verified
diagnostics were pushed directly to `origin/main` in commit `dae44c8`; later result
and status updates are separate commits. No force push or PR is used.

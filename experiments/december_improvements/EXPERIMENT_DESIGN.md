# Bounded experiment protocol

Frozen before new CIFAR test access on December 2, 2026. Candidate ideas were informed
by the historical three-seed **test** results; this exploratory history is disclosed.
Fresh seeds on the same test benchmark do not erase it. The automatic screen uses
weak validation only, and there is no test-driven hyperparameter sweep.

## Common settings

CIFAR-10, frozen DINO ViT-S/16, 384→256→10 head, dropout .2, Adam .001,
batch 256, 20 epochs, 10 train / 20 evaluation MC passes, alpha budget .5 and
20% linear warm-up. New checkpoints maximize weak validation accuracy, break ties
with lower weak CE, then keep the earliest exact tie. All methods receive identical
initial weights, minibatch orders and primary dropout masks within a student seed.
MC, random assignment and evaluation use separate deterministic streams. Every
method pays the same training MC diagnostic cost, including A and the ceiling.

True validation accuracy/loss and true student gate labels are **diagnostics**.
They cannot change optimization, checkpoint selection, candidate promotion or alpha.
The ceiling explicitly trains and selects with gold labels and is an oracle reference.
Screening does not load test arrays. Indexed caches reference one hashed global
feature file; normalization is fitted on each student partition only.

## Matrix and supported conclusions

All listed methods run on screening seeds 0/1. Unless noted, comparisons are paired.
Candidate hyperparameters are fixed, not swept. Let `u=H(mean MC p)/log(10)`,
`m=mean MC p`, `h=onehot(argmax(m))`, `r=warm-up ramp`, `a=.5r`.

| Priority / hypothesis | Methods / formulation | Required controls | What it can establish |
|---|---|---|---|
| 1. Gate gains may be MC averaging or soft-target regularization | B uses single-forward hard target; D100 uses h everywhere; D0 uses m everywhere; D50 hardens lowest MI half; Drand50 hardens random half | A, B, D100, D0, Drand50 at identical alpha | Separates MC versus single-pass hard targets, soft fallback, and selection identity |
| 1. Predictive entropy may select differently from MI | Dent50 hardens lowest u half | D50 and Drand50 | Whether the uncertainty statistic changes downstream behavior at matched hard fraction |
| 1. Corrective disagreements may matter more than clean agreeing examples | Dagree50 hardens largest `(1-u)*(1-m[weak])` half | B, D100, D50, Dent50, Drand50 | Tests a label-free disagreement heuristic; does not validate a learned teacher-correctness model |
| 2. C's benefit may just be lower self-trust over time | C uses a(1-u), hard primary-forward target; Cmean replays C's mean alpha at every training step | A, B, Cmean | Isolates image-specific allocation beyond the complete average-alpha trajectory |
| 2. Nonlinear weighting may improve allocation | Cpower2 uses `min(1,c*(1-u)^2)`; c chosen per batch so mean alpha=a | B at mean a, C, Cmean | Tests gamma=2 with average-alpha and warm-up controlled; alpha remains in [0,1] |
| 2. Relative batch uncertainty may avoid entropy-scale drift | Crank uses weights `1-midrank(u)` with bounded mean rescaling to a | B, CrankRandom | Tests image-specific rank allocation beyond the same mean/histogram; ties share average rank |
| 2. Random alpha allocation itself may regularize | CrankRandom randomly permutes rank-derived alpha values | Crank, B | Distinguishes uncertainty alignment from introducing alpha variation |
| 3. Batch composition can perturb the gate without changing the model | Fixed MC scores; 20 regroupings at batch sizes 64/128/256/512 | Global sample identity held fixed | Measures allocation sensitivity only, not the effect of retraining with another batch size |
| 3. Teacher/split changes may dominate student randomness | Fixed teacher/split cache 0; A/B/C/D50/Drand50/ceiling on five student seeds 2–6 | Five full-pipeline confirmatory seeds | Conditional student SD versus combined variation; not an identified variance-component decomposition |

For normalized alpha methods, .5 is the **mean budget**, not a per-image upper bound.
Individual weights can reach 1; the mean after warm-up remains .5. C keeps its
original pointwise .5 cap. B is the fixed-alpha comparator; Cmean is an additional
trajectory-matched control for C. Bprime and Cnorm remain in historical results;
they are replaced by stronger trajectory and exact-mean controls in this module.
D25/D75 remain historical ablations; q is fixed at .5 for new gates to bound search.

Batch-relative entropy means comparing each image's entropy with the current
distribution (ranks/normalization). It is distinct from `H(mean_over_images m_i)`,
which measures diversity of the aggregate class distribution. The batch-sensitivity
script records both quantities and never substitutes batch-average entropy for an
individual uncertainty score.

## Screen, freeze, confirm

1. Screen the 14 methods on split/teacher/student seeds 0 and 1, without test access.
2. Among Cpower2, Crank, Dent50 and Dagree50, choose at most one by mean best weak
   validation accuracy, then lower mean weak CE. It must exceed both B and Drand50
   on this proxy. Otherwise promote no new method. A tiny proxy improvement is a
   reason to investigate, not evidence of gold-label benefit.
3. Write immutable `selection.json` and matching config, source hashes and screen
   input hashes. Confirm rejects changed source/config, synthetic/real mismatch,
   or a reused screening student seed.
4. Evaluate prespecified controls A/B/C/Cmean/D0/D100/D50/Drand50/ceiling and the
   optional candidate on five fresh paired split/teacher/student seeds 2/3/4/5/6.
   If Crank is promoted, add CrankRandom. Do not combine these with historical pilot
   runs: RNG streams and checkpoint ties changed.
5. Run the fixed-cache student-variation controls using validation diagnostics only.
   Do not promote again based on this follow-up.

Primary accuracy comparisons: candidate minus A, B, Drand50. Primary reliability
summary: MC-entropy AURC, supported by fixed 80%/90% coverage, ECE and AUROC.
Report all outcomes, including failures. Mean ± sample SD is descriptive; five seeds
do not by themselves demonstrate statistical significance, equivalence or noninferiority.
No accuracy-loss margin or confidence guarantee is claimed after seeing results.

## Resource cap and stop rules

The real CIFAR pipeline is one job (854018), **one GPU, at most two hours** including
runtime preparation, one full DINO extraction and seven small teachers. Maximum
heads: 28 screen + 55 confirm + 30 student-variation = **113**. No second candidate,
extra gamma/beta/q sweep, ensemble or second teacher strength is launched automatically.
If interrupted, preserve completed artifacts and identify missing methods/seeds.
Do not compare a partial cohort as if it had five seeds.

Two preflight jobs used 17s and 8s respectively. One failed home-directory runtime
install consumed no training GPU and was removed from the task directory only.
The successful fallback check establishes that Torch 2.6 runs on GTX 1060; the actual
pipeline uses an isolated CUDA 12.8 environment in compute-node temporary storage
on RTX 5050, avoiding home quota and all lab environments.

CPU development studies were bounded to two fixed-data cohorts, five student seeds
each, 14 heads/seed, eight and twenty epochs (140 completed synthetic heads total).
An offline regrouping study uses the saved eight-epoch D50 checkpoints. These are
separate synthetic diagnostics and cannot count toward five CIFAR seeds.

## Metrics and interpretation

Save deterministic and MC-mean class probabilities plus sample-level labels,
predictions, confidence, normalized MC entropy and MI. Deterministic accuracy/ECE
and all-error/copied-error AUROC match the pilot's policy. Report NLL/Brier, discrete
`AURC=mean_k(risk at k/N)`, accuracy at 80%/90%, and paired PGR. Copied-error AUROC
excludes other student errors. Undefined metrics are JSON null, never imputed.

Per-epoch logs include mixed training loss, separate weak/self CE, weak validation
CE/accuracy, gold diagnostic validation CE/accuracy, mean/std alpha, entropy, MI,
teacher/student agreement, gradient norm, hard/soft counts, teacher-error counts and
self-gradient norms. Gate counts include warm-up and repeated visits, unlike the
historical pooled post-warm-up diagnostic. Logit-gradient norms describe the self
term before alpha scaling; they are not a causal usefulness measure.

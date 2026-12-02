# Trust estimation versus student uncertainty

Uzunoglu, Zhang and Khashabi, *Trust Functions*, ICML 2026: official
[publication](https://proceedings.mlr.press/v306/uzunoglu26a.html),
[paper](https://arxiv.org/html/2606.01000v1),
[repository](https://github.com/ardauzunoglu/trust-functions). Accessed December 2, 2026.

## What transfers, and what does not

The paper's neural trust function predicts weak-label correctness from teacher
hidden representations with a sigmoid MLP and class-reweighted binary CE. It is
trained on labeled source examples, then applied to unlabeled target examples;
the main training pipeline retains the top-scoring weak labels at a matched
example budget. This estimates trust in the **teacher label**, rather than the
student's uncertainty about its own prediction. Source supervision is required;
it is not a method requiring no correctness labels. Reported data ablations span
100–50,000 source examples, so “a small labeled set is always sufficient” is not
established. The optional risk-controlled threshold also uses target calibration
labels; Appendix I discusses correction for selecting among thresholds.
[Paper, §§2–3, A.2, I](https://arxiv.org/html/2606.01000v1).

The publication reports near-ground-truth weak-to-strong performance in language
and strategy tasks, plus analyses of curriculum, alternative labels and gradient
coherence. Those findings motivate controlled selection studies; they do not
establish equivalent gains on CIFAR-10 or from dropout uncertainty.
[Official publication](https://proceedings.mlr.press/v306/uzunoglu26a.html).

The supplied public repository's root README contains only its title; the root
listing exposes a `docs/` folder rather than a usable training implementation.
We did not reproduce their method or copy unverified training code.
[Repository](https://github.com/ardauzunoglu/trust-functions).

## Our adaptation and supervision accounting (our proposed design)

Dagree50 is a **label-free agreement heuristic**, not a neural trust function:
`score=(1-normalized_student_entropy)*(1-student_MC_probability_of_weak_label)`.
Harden MC self-targets on the highest-scoring half; keep soft targets elsewhere.
This prioritizes confident student/teacher disagreement. It tests whether low
entropy is useful principally when it offers an alternative to the teacher.
The score is not calibrated teacher correctness and can amplify confident mistakes.
The matched controls are D50, Dent50, Drand50, D100 and B.

A closer future image adaptation would train a small correctness probe on held-out
teacher hidden states plus label identity, then filter the student pool. A fair
protocol must account for those labels. Reserve, for example, 2k examples from the
20k teacher partition, train every teacher on the same remaining 18k, fit the probe
only on the reserved out-of-sample predictions, and compare all controls under that
same supervision budget. Keep student/validation/test gold labels unavailable to
the probe. Teacher training examples are unsuitable correctness-training data
without cross-fitting: they can systematically overestimate label reliability.

The cache builder retains teacher checkpoints, probabilities and hidden features,
making that future extension feasible. It currently does not fit a learned trust
probe, use extra gold labels, or assert a risk guarantee. The lower-cost label-free
gate is the initial experiment; the supervised extension is deferred until the
matched-control results justify its cost and changed supervision assumptions.

## Other formulations considered

For detached target `t`, logit gradient is `p-t`. If the student already agrees with
the teacher, increasing the hard self-term may add confidence without changing
label direction. Low uncertainty alone need not identify the examples with the
most useful corrective gradients. Random hardening can spread sharpening across
both agreements and disagreements, while soft MC targets impose consistency. These
are our hypotheses, not established explanations of the historical random-gate lead.

Power weighting changes how sharply self-trust concentrates. Batch rank removes
dependence on entropy's absolute scale, but necessarily makes an image's weight
depend on its companions. Exact mean controls and random reassignment are essential.
Exponential weighting and extra threshold sweeps are deferred: both add hyperparameters
before the basic direction of the intervention has demonstrated value. We also
defer explicit entropy regularization and curricula because they would broaden the
search without first resolving the hard/soft and MC-target confounds.

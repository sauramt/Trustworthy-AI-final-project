# Small follow-up: does weak checkpoint choice obscure method comparisons?

Frozen December 2, 2026 after auditing job 854018 and before this follow-up's test
evaluation. No alpha/gate hyperparameter is searched.

Job 854018 completed 108 heads. Dent50 improved ECE and error AUROC relative to B
and Drand50 consistently, but not accuracy. Meanwhile weak-validation agreement
typically reaches a plateau: differences of a few tenths of a percentage point can
select much later checkpoints. Gold validation curves, used as diagnostics, show
declining accuracy despite this small increase in teacher agreement. This motivates
testing checkpoint choice as a factor in the uncertainty comparison.

**Hypothesis:** a simpler weak-validation-only selection rule reduces sensitivity
to tiny late agreement improvements, and may change the apparent benefits of
uncertainty-aware training relative to its matched controls.

Train A, B, C, D50, Drand50, Dent50 and the supervised ceiling once each for the
same 20-epoch optimization schedule. Capture each epoch's head without consuming
random numbers or changing the optimizer. Evaluate two policies on the exact same
trajectory:

- `maxweak`: maximize weak validation accuracy, then minimize weak CE, earliest exact tie.
- `early_1se`: choose the earliest epoch within `sqrt(p*(1-p)/n_val)` of maximal weak
  validation accuracy p. The multiplier is fixed at 1. No clean label or test outcome
  enters this decision. This binomial standard-error tolerance is a **heuristic for
  selection**, not a confidence guarantee and not the SD reported across seeds.

Reuse the five existing teacher/split caches 2–6 and the one shared DINO feature
file. Pair them with fresh student seeds 7–11 respectively. These are new student
optimization runs, not new teacher/split realizations. Do not pool them with job
854018 or claim an untouched benchmark. Development was informed by labeled
validation diagnostics and previously observed test results; the rule is not a
claim of fully gold-blind research development. Every checkpoint decision itself
uses weak labels only (the oracle ceiling is explicitly supervised).

There are **35 optimization runs and 70 selected-model evaluations**, not 70
independent training seeds. Both policies share initialization, minibatches,
dropout, alpha schedules and gradients within each method/seed. Selected epochs
can have different effective warm-up exposure; that is part of the policy effect.

Compare each policy's methods against A/B/C/D50/Drand50 and pair the two policies
within method and seed. Primary endpoints are accuracy, ECE, MC-entropy error AUROC
and AURC, supported by PGR and fixed coverage. Report both policies and all seeds.
Do not choose a favorable policy or tolerance post hoc and call it confirmatory.

Budget: one RTX 5050, hard **20-minute** cap, expected roughly 7–10 minutes plus
archive transfer. Reuse the already verified node-local Torch runtime and cached
features/teachers. Abort if those inputs have expired; do not silently rerun feature
extraction or download raw data. No Deep Learning Labs environment is modified.

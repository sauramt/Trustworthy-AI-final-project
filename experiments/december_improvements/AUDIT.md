# Audit before the December experiments

Date: December 2, 2026. Historical evidence is preserved in `pilot/`, `evaluation/`
and `ProposalPresentation/`. No historical implementation or result is corrected in place.

## Sources inspected

Read the pilot, Slurm launcher, three result JSONs, evaluation code/tests/tables,
proposal notes and TeX sources. Also extracted all pages of the November 18 proposal
PDF and notes, November 11 discussion PDF, and the seven-page
`../TAI_discussion_dec2.pdf` outside the repository. December 2 slides correctly
distinguish gate association from downstream usefulness. Earlier proposal numbers
and the AlexNet→DINO ViT-B/8 experiment have different provenance and are not pooled.

The 13 existing evaluation tests passed. The three result hashes match
`evaluation/provenance.json`. Recomputed all existing tables and figures into
`analysis/historical_pilot/`; extended paired reporting to every mutually available
metric, including PGR and fixed coverage, in `analysis/historical_extended/`.
This verifies arithmetic and transcription. Historical metric computation cannot
be independently rerun without image predictions/checkpoints, which were not saved.

## Verified implementation

- Teacher/student/validation training partitions are disjoint (20k/25k/5k);
  each CIFAR class has 5k training images, so rounded stratification gives exact sizes.
  The split changes with the seed. The teacher sees only its partition's true labels.
- Frozen DINO ViT-S/16 CLS features (384 dimensions), bicubic resizing to 224,
  ImageNet normalization, autocast on CUDA. Feature standardization uses student
  training features only. The 384→256→10 head uses dropout .2, Adam .001, batch 256,
  20 scheduled epochs. No augmentation or backbone fine-tuning.
- `L_i=(1-alpha_i) CE(z_i,weak_i)+alpha_i CE(z_i,self_target_i)`.
  Targets/uncertainty are detached. Alpha ramps from zero during 20% of scheduled
  steps; the last scheduled epoch is not automatically the chosen checkpoint.
- A: alpha=0. B: fixed .5, hard argmax of the *current dropout-active forward*.
  Bprime: B with C's post-warm-up mean alpha. C: `.5(1-H(mean MC p)/log 10)`.
  Cnorm: divide C's weights by their batch mean, then cap alpha at 1.
- D25/D50/D75: alpha=.5, hard MC-mean argmax on the lowest-MI fraction of each
  batch, detached soft MC mean elsewhere. Drand50 randomizes this fraction.
  All use warm-up. Ten MC passes in training, twenty in test evaluation.
- MC predictive entropy and MI are distinct: `MI=H(mean p)-mean H(p_t)` in nats.
  They describe dropout variation in the head, conditional on a frozen backbone.
  Calling these exact decompositions into real-world aleatoric/epistemic uncertainty
  would overstate what this approximation establishes.
- Student checkpoint selection uses weak validation accuracy; the ceiling receives
  true training and validation labels. True student labels feed gate diagnostics only.
- Accuracy/ECE use deterministic predictions; MC scores rank their errors.
  Copied-error AUROC compares copied mistakes with correct cases, excluding other
  mistakes. Its populations differ across methods. PGR uses each seed's own teacher
  and supervised ceiling; it is not an independent accuracy measurement.

## Problems, implications and changes

| Finding | Consequence | Separate December implementation |
|---|---|---|
| B and D differ in both gate and single-pass versus MC target | D−B cannot isolate gating | Add D100 (all hard MC), D0 (all soft MC), Drand50, D50, Dent50 |
| MC and gate draws advance global RNG before later minibatch permutations | Same seed does not match minibatches or primary dropout masks | Independent sampler/init/primary-forward/MC/gate/evaluation streams |
| Cnorm caps after normalization | Intended mean alpha need not survive clipping | Solve bounded rescaling with exact requested mean, tolerance 1e-5 |
| Bprime matches only one scalar after warm-up | Does not control C's alpha trajectory | Cmean replays C's complete per-step mean, including warm-up |
| C trusts teacher most on uncertain examples | Can emphasize systematic teacher errors | Test confident-disagreement hardening as a separate heuristic |
| No epoch logs or checkpoints; aggregate-only test output | Cannot reconstruct missing training/reliability/coverage curves | CSV epoch logs, best-head checkpoints, full class probabilities and per-image sidecars |
| Original best checkpoint uses weak validation accuracy only | Can favor imitation; ties may select an early, undertrained head | Keep weak-label selection, add weak CE as declared tie-break; log true metrics as diagnostics |
| Seeds change teacher, split and student together | Original SD does not identify source of variation | Expose split/teacher/student seeds; fixed-cache student-variation study |
| Gate diagnostics pool repeated visits after warm-up, even after selected epoch | Cleanliness association is not a downstream causal result | Per-epoch counts, teacher errors, agreements, self-gradient norms; keep repeated-visit interpretation |
| Test-informed exploratory history | Fresh seeds do not make the benchmark untouched | Disclose history; freeze using weak validation only before new test access |

The official [A02 loss implementation](https://github.com/openai/weak-to-strong/blob/main/weak_to_strong/loss.py)
is binary and uses a batch class-prior quantile. The ten-class argmax pilot is an
**A02-inspired adaptation**, not an exact reproduction. D100 is the correct MC-target
endpoint of D; calling it identical to B or the published A02 method is inaccurate.

The original fallback is also not exactly gradient-free: the primary dropout
prediction `p` and detached MC mean `m` generally differ, giving self-gradient `p-m`.
For hard self-target `h`, that gradient is `p-h`. Thus D0 can act as dropout
consistency regularization as well as reducing hardening. New logs measure the
unweighted per-image norm of these self-term logit gradients; they do not directly
measure backbone gradients, causal usefulness, or full optimizer updates.

There is a useful exact identity for B/C's hard targets: if the student's argmax
equals the weak label, both CE terms are identical, so **alpha has no effect on
that example's loss or gradient**. Alpha adaptation acts only on disagreements.
Matching global mean alpha therefore does not match the effective self-trust on
disagreements. This motivates the agreement-aware gate and explains why label
purity of the hardened group is an incomplete mechanism diagnostic. A unit test
verifies this identity. For D, soft MC targets break that identity: changing hard
to soft can still soften agreeing examples. High predictive entropy does not make
hardening harmless, and argmax self-CE is not the same objective as a Shannon
entropy penalty; both points qualify statements in the historical proposal notes.

Also, D's gate **does not filter or downweight weak-label CE**: after warm-up that
term has weight .5 on both hard and soft examples. Only the student's self-target
changes. A cleaner hardened subset therefore does not remove the noisier teacher
labels in the soft subset. This differs fundamentally from filtering weak
supervision and is another reason the purity diagnostic cannot establish benefit.

## Historical paired accuracy effects

Percentage points, mean ± **sample SD of the paired differences**, three seeds:

| Comparison | Accuracy difference |
|---|---:|
| C − A | +1.34 ± 0.70 pp |
| C − B | +0.30 ± 3.03 pp |
| C − Bprime | −0.23 ± 1.06 pp |
| D50 − A | +1.26 ± 0.26 pp |
| D50 − B | +0.22 ± 2.77 pp |
| D50 − Drand50 | −0.76 ± 1.55 pp |

C−B and D50−B accuracy improvements rely on seed 1; the other two effects are
negative. D50's lower ECE versus B (−.0563 ± .0441) and higher error AUROC
(+.00953 ± .00831) hold on all three seeds. Against A, D50's mean ECE difference
is +.00065 ± .01110, and C's is +.01849 ± .01212. Against random gating, D50's
error-AUROC difference is +.00232 ± .00265 with mixed signs. None establishes an
overall winner. Across-seed SD is neither standard error nor a confidence interval.

## Environment audit

The configured account is `c115550802@hpclogin02.cs.nycu.edu.tw`. Direct batch
authentication initially failed: no unlocked SSH-agent identity. The user's local
authenticated ControlMaster socket `/tmp/tai-hpc-control` restored access.
Inspection found no active jobs and no pilot/DINO/CIFAR cache in this account.
The pilot README described another account's `~/tai_pilot` and `~/venv_lab2`.

Job 854016 tested a real matrix multiplication on RTX 5050 and failed after 17s:
shared Torch 2.6.0+cu124 lacks `sm_120` kernels. A CUDA-available/name-only test would
have missed this. The new directory `~/tai_december_20261202` contains its own
environment, code snapshots, data, cache and logs. No lab environment is modified.
The isolated Torch 2.8.0 / torchvision .23.0 CUDA 12.8 install follows the
[official version instructions](https://pytorch.org/get-started/previous-versions/).

## Completed-run verification

Job 854018 completed all twelve planned run directories and 108 heads; 854785
completed 35 fresh student optimizations and 70 policy-specific evaluations.
Archive hashes match remote/local copies. All predictions, class probabilities,
checkpoint hashes, selected epochs, full epoch counts, disjoint splits and archived
source hashes passed the checks in `audit_bundle.py` / `checkpoint_analysis.py`.
The latter checks byte-identical optimization logs across policies, source-protocol
byte hashes and semantic equality of reserialized per-run protocol JSONs.

NumPy 2.x scalar-promotion rules initially moved one confidence-boundary example
between ECE bins relative to the NumPy 1.26 cluster computation. Explicit float32
edges reproduce every saved cluster ECE exactly; the single default-version
difference was .0000533. This was not repaired by changing original results or
loosening accuracy/AUROC checks. NLL allows a 2e-6 cross-platform tolerance for
float32 logarithm/reduction differences (observed differences were a few ULPs).

`854018.0` was an optional read-only checksum step, not part of the batch pipeline.
It was cancelled without affecting the 108 completed model records. Replacement
CPU job 854814 verified the original DINO weight SHA-256:
`1566d50496f27f52f07fea6094fa29b2fdd6fae89da65bdd3ebc3b24ef6b7eb7`.
The future cache builder now includes the actual `dino_deitsmall16_pretrain.pth`
filename in its weight glob. Original cache provenance remains unchanged.

Main five-seed comparisons and the checkpoint follow-up remain separate cohorts.
The follow-up reuses teacher/split blocks but has fresh student seeds; its two
policies share optimization and are not independent repetitions. Choosing earlier
also changes alpha exposure; it does not identify overfitting as the sole cause.

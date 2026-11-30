# Uncertainty evaluation for the December 2, 2026 discussion

Standalone analysis on `chloe/evaluation`. Inputs are the three existing
`pilot/results/results_seed{0,1,2}_T3.json` files. No training imports, model runs,
downloads, result edits, or changes to `pilot/` are needed to generate the saved figures.

## Reproduction

From the repository root, using Python 3.10+:

```sh
python3 -m pip install -r evaluation/requirements.txt
MPLCONFIGDIR=/tmp/chloe-evaluation-mpl python3 evaluation/analyze.py
MPLCONFIGDIR=/tmp/chloe-evaluation-mpl python3 -m unittest discover -s evaluation -p 'test_*.py' -v
```

The environment used here has NumPy 2.0.2 and Matplotlib 3.9.4. Dependencies are not
installed by either script. Matplotlib uses the noninteractive Agg backend; PDFs
embed TrueType fonts. Paths default relative to the script, so analysis also works
from another working directory. To keep a separate reproduction:

```sh
MPLCONFIGDIR=/tmp/chloe-evaluation-mpl python3 evaluation/analyze.py \
  --results-dir pilot/results --output-dir /tmp/chloe-evaluation-reproduction
```

`analyze.py` updates only its output directory. Keep that separate from source results.
It validates seeds, settings, method sets, core metric ranges, and PGR arithmetic.
`provenance.json` records input SHA-256 hashes and library versions. This verifies
transcription and aggregation, not whether the original model metrics were correctly
computed: that requires per-image records, which are absent.

## Outputs and conventions

- `SUMMARY_TABLE.md`: all ten methods, seven metrics, mean ± sample SD (ddof=1).
- `summary.csv`: unrounded seed values and aggregate statistics, including mean α,
  copied-error share and PGR. Each seed has equal weight.
- `paired_differences.csv`: within-seed effects, sample SD of differences, and number
  of seeds improving. ECE improves when the difference is negative.
- `gate_diagnostics.csv`: original training gate rates and soft-minus-hard differences.
- `figures/accuracy_comparison.{pdf,png}`: accuracy with teacher mean and ceiling reference.
- `figures/ece_comparison.{pdf,png}`: deterministic top-label ECE, 15 equal-width bins.
- `figures/auroc_comparison.{pdf,png}`: all-error detection for softmax, MC entropy,
  and MC mutual information; y-axis intentionally restricted to 0.68–0.87 for students.
- `figures/q_ablation.{pdf,png}`: D25/D50/D75 accuracy, ECE and MC entropy AUROC;
  random control exists only at q=0.5. Connecting lines show tested q settings only.
- `figures/training_strategies.{pdf,png}`: separate α adaptation from hard/soft target changes.
- `figures/paired_comparisons.{pdf,png}`: paired seed differences; bars are SD, not confidence intervals.
- `figures/gate_diagnostics.{pdf,png}`: teacher-label errors among hard/soft training visits.
- `figures/saved_coverage_points.{pdf,png}`: separate 80% and 90% retained-accuracy panels.

All current figures use actual saved runs. No reliability diagram or full
accuracy–coverage curve is generated from aggregate JSONs. Full-set accuracy is also
available at 100% coverage; these three points do not determine a full curve or AURC.
Training q is the fraction of **self-targets hardened**, not a test rejection threshold.
Numbers are fractions, not percentages; accuracy differences ×100 are percentage points.
Three seeds are descriptive evidence; no significance or noninferiority claim is made.

## Repository audit

Inspected `pilot/pilot.py`, `pilot/README.md`, all three saved JSONs, the proposal
Markdown notes, and the TeX sources corresponding to all three existing PDF documents
(`discussion_slides`, `G3_proposal_slides`, `G3_proposal_notes`). Historical slides
include an earlier AlexNet → DINO ViT-B/8 experiment without corresponding results in
this checkout; it is not pooled with this pilot. November 18 materials show earlier
A/B/C numbers and say D is not run yet. The current JSONs include D and supersede those
numbers for this evaluation. Existing materials are preserved.

### Implemented setup and strategies

CIFAR-10 stratified split: 20k teacher / 25k student / 5k validation / 10k test.
The split is fixed **within each seed**, and changes between seeds. Teacher: small
CNN, 3 epochs. Student: frozen DINO ViT-S/16 features, standardized on student data,
384→256→10 MLP, dropout=0.2; Adam lr=0.001, batch=256, 20 epochs. The best validation
checkpoint is restored. Student validation uses teacher labels; the ceiling uses true
labels. MC training passes=10, evaluation passes=20. α ramps for 20% of scheduled steps.

| Method | α after warm-up | Self-target |
|---|---|---|
| A | 0 | Weak-label CE only |
| B | Fixed 0.5 | Hard argmax of single dropout-active forward pass |
| Bprime | Fixed, matched to C's average per seed (~0.3814) | Same as B |
| C | Per-image 0.5(1 − normalized MC entropy) | Same hard target as B |
| Cnorm | Per-image α with batch mean rescaling, then capped at 1 | Same hard target as B |
| D25/D50/D75 | Fixed 0.5 | Hard MC-mean argmax for lowest-MI q of batch; MC-mean soft targets elsewhere |
| Drand50 | Fixed 0.5 | Same targets as D50 with random selection |
| ceiling | 0 | Ground-truth CE (reference; uses true validation labels too) |

All fixed nonzero α methods still use the initial warm-up. C and Cnorm are α
adaptation; D and Drand change target selection. D is not adaptive α. Cnorm's clipping
means the batch mean need not equal 0.5, although recorded means are effectively 0.5
in these runs. Bprime controls C's average α, not its per-image weighting or trajectory.
The implemented B is an A02-inspired multiclass adaptation, not a verified replication
of the original class-prior thresholding. D with q=1 would still use the MC-mean target,
whereas B uses a single stochastic pass; they are not exactly identical implementations.

### Saved metrics

Accuracy and ECE use **dropout-off deterministic** predictions. ECE uses the maximum
softmax probability and 15 equal-width confidence bins. Each of three scores—1−max
softmax, normalized MC predictive entropy, and MC mutual information in nats—provides
Acc@80, Acc@90, all-error AUROC, and copied-error AUROC. Higher scores mean more uncertain.
PGR=(student accuracy−teacher accuracy)/(ceiling accuracy−teacher accuracy).
Also saved: share of student errors copied, post-warm-up mean α, and hard/soft gate
teacher-error rates for D and Drand.

Copied-error positives are wrong student predictions equal to the teacher prediction;
negatives are correct student predictions. **Other student errors are excluded.** This
is not copied-versus-other-errors detection, nor teacher-error detection over the full
population. Different methods have different positive and negative subsets.

### Methodological limitations

- MC scores rank the correctness of deterministic predictions, not MC-mean predictions.
  That is a valid policy but needs explicit naming; deterministic ECE says nothing directly
  about calibration of MC-averaged probabilities.
- Three seeds vary split, teacher and head training together, on the same 10k test images.
  They are not three independent test datasets. Use paired effects and more planned seeds;
  current seed SDs are not evidence of statistical separation or equivalence.
- Weak-label validation may favor teacher imitation; ceiling validation has stronger
  supervision. Do not select α/q or calibration parameters using the test set.
- Different MC/RNG consumption across methods means equal seed is not identical minibatch
  order or dropout masks. Preserve the existing training code; discuss controlled RNG
  streams with teammates before a future experiment.
- Gate diagnostics pool repeated post-warm-up training-image visits over all epochs,
  including epochs after the selected checkpoint. Counts and per-epoch/image scores are
  absent; binomial intervals treating visits as independent would be misleading.
- Strong hard/soft teacher-error separation supports gate association (H3), not causal
  downstream improvement. D≈random does **not** imply that the gate has no information,
  contrary to one interpretation in the historical proposal notes.
- ECE is bin-dependent and loses the direction of miscalibration: ECE alone cannot prove
  overconfidence. The original ECE excludes exactly-zero confidence (not feasible for
  finite ten-class max softmax); the future helper includes zero in the first bin.
- AURC, full coverage curves, reliability bins, NLL/Brier, teacher UQ, CIFAR-10-C,
  ensembles, q endpoints and second-teacher experiments are not saved in these JSONs.

## Small backward-compatible export proposal

`predictions.py` is an optional exporter with no Torch dependency and no training logic.
It is **not wired into `pilot.py`**. The smallest future integration is to call it with
arrays already present in `evaluate`, after `soft`, `mc`, `u_model`, `pred`, and `u_mc`
are computed. Keep the existing aggregate return and JSON format unchanged. Write a
new per-method/seed NPZ sidecar, using exclusive creation to refuse overwrite.

Required aligned fields:

| Field | Purpose |
|---|---|
| `sample_id` | Stable CIFAR test index, same order across methods |
| `y_true`, `prediction` | Correctness for coverage, accuracy and calibration |
| `teacher_pred` | Copied-error subset and teacher-error analysis |
| `confidence` | Deterministic max-softmax for reliability bins and ECE |
| `uncertainty_softmax` | 1−confidence (exporter derives it) |
| `uncertainty_mc` | H(mean MC probabilities)/log(10), reproduces current entropy ranking |
| `uncertainty_model` | H(mean p)−mean H(p), reproduces MI ranking, in nats |
| `metadata` | Schema, method, seed, dataset/split, MC passes, checkpoint identity and revision |

Proposed call **inside future evaluation only**, after approval to integrate it:

```python
from evaluation.predictions import save_predictions

save_predictions(
    sidecar_path,  # new unique file, e.g. evaluation/predictions/seed0_D50_test.npz
    sample_id=np.arange(len(y_test)),  # canonical CIFAR-10 test order in this pilot
    y_true=y_test,
    teacher_pred=teacher_test,
    prediction=pred,
    confidence=soft.max(1).values.cpu().numpy(),
    uncertainty_mc=u_mc,
    uncertainty_model=u_model.cpu().numpy(),
    metadata={"method": method_name, "seed": args.seed, "dataset": "CIFAR-10",
              "split": "test", "mc_test": args.mc_test,
              "checkpoint": checkpoint_identity, "code_revision": revision},
)
```

Pass `sidecar_path` and provenance from the caller (e.g. optional evaluation arguments
with defaults `None`) rather than changing any loss or selection behavior. The names
`method_name`, `checkpoint_identity`, and `revision` are caller-supplied placeholders,
not existing pilot variables. This call reuses the same MC draws; no extra forward pass
or RNG consumption is needed. Add the repository root to PYTHONPATH when invoking the
pilot from its own directory. Only the future export call would require that import.

Confidence plus predicted/true label suffices for top-label reliability diagrams.
For MC calibration and NLL/Brier, also save the full deterministic and MC-mean class
probabilities (N×10); per-pass probabilities are only needed to recompute uncertainty
or study its sampling variability. Training gate dynamics need separate epoch, image
ID, MI, hard/soft flag, and teacher/true labels, with counts—test sidecars cannot recover
those training-time decisions.

There are no saved checkpoints in this checkout, and the pilot does not persist heads.
Exact historical sidecars cannot be recovered from JSONs alone. Do not rerun or retrain
these experiments to fill the gap without approval; arrange export in a future approved
run, or evaluate an existing teammate-provided checkpoint if available. Any new stochastic
evaluation must be identified as a new evaluation, not an exact reconstruction.

Once a **real** sidecar exists:

```sh
MPLCONFIGDIR=/tmp/chloe-evaluation-mpl python3 evaluation/analyze_predictions.py \
  evaluation/predictions/seed0_D50_test.npz \
  --output-dir evaluation/per_image_analysis/seed0_D50_test
```

The output directory must be new. This generates PDF/PNG coverage curves and reliability
diagrams with confidence-bin counts, plus exact CSV values. Curves use all k=1…N
prefixes of a stable uncertainty sort; zero coverage is undefined and omitted. Ties
retain input order, matching the pilot; broad ties can affect prefix accuracy. Empty
calibration bins remain empty, not imputed. Output is per run, with no claimed seed
uncertainty. Aggregate across seeds at common coverage only after real sidecars exist.
No example sidecars or synthetic plots are included among discussion figures.

## Verification completed November 30, 2026

- All 13 unittest checks passed, including every summary seed value, sample SD,
  paired differences, both Markdown result tables, gate CSV, provenance hashes,
  and PNG/PDF artifact integrity.
- The future per-image CLI was exercised only on temporary unit-test fixtures,
  including overwrite refusal, confidence-bin boundaries, empty bins, and tied scores.
- An independent `/tmp` reproduction matched all three CSVs, the summary Markdown,
  and provenance byte-for-byte; all eight PNGs matched pixel-for-pixel.
- All eight discussion PNGs were visually inspected for readable labels and layout;
  their PDFs are exported from the same Matplotlib figures.
- Original pilot, result and proposal files were checked against pre-edit SHA-256
  hashes. No model was trained or retrained. There was no pre-existing unit-test suite;
  `pilot.py --smoke` trains synthetic heads and was deliberately not invoked.

Ready for the December 2 presentation as a **preliminary aggregate evaluation**.
Full coverage and calibration figures await real per-image exports.
The Git history records subsequent publication; the initial preparation used no commits or pushes.

## Final scientific review before publication

The final review corrected the progress-summary prose: C and D50 exceed A in accuracy
on all three saved seeds, not just two. Comparisons with B and Bprime remain mixed.
The existing source-backed claim test now checks this distinction. Figure captions
distinguish small seed markers from mean markers, and the q-ablation plot includes
individual random-control seed values. No numerical result or training method changed.

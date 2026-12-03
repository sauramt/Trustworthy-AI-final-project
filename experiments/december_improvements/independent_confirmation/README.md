# Independent teacher/split confirmation

This is one frozen confirmation round, separate from the exploratory jobs 854018 and 854785. It starts from commit `b19a443`. No architecture, loss, hyperparameter, seed, or checkpoint-rule selection may use its test outcomes.

## Frozen design

| Realization | Split RNG | New CNN teacher RNG | Student RNG |
|---|---|---|---|
| 1 | 101 | 201 | 301 |
| 2 | 102 | 202 | 302 |
| 3 | 103 | 203 | 303 |
| 4 | 104 | 204 | 304 |
| 5 | 105 | 205 | 305 |

The historical manifest audit found teacher/split seeds 0–6 and student seeds 0–11. All 15 new role seeds are disjoint from those and from each other. Before submission, inspect any newer cluster jobs/results for collisions. Never replace a seed because its teacher is weak or its result is unfavorable.

Each realization uses the original stratified, exhaustive 20k teacher / 25k student / 5k validation partition of CIFAR's 50k training images. The teacher is a freshly initialized SmallCNN trained for exactly three epochs with the original Adam/lr=.001/batch=128 recipe, on the teacher partition only. Its final epoch supplies weak labels for student and validation partitions and test teacher predictions. Teacher test predictions are only evaluation references. No teacher is selected/retrained from gold validation/test accuracy.

Reuse canonical CIFAR files and the original, globally indexed frozen DINO ViT-S/16 features. No backbone computation/download is allowed. Normalization uses each student partition alone. Methods A, B, Dent50, Drand50 and D50 share features, weak labels, initialization, minibatches, primary dropout and MC streams within a realization. Gate RNG is isolated; stochastic roles use existing core.stream_seed. The **supervised ceiling** is an extra reference for PGR, not a weakly supervised competitor.

All heads: 20 epochs, batch=256, Adam lr=.001, dropout=.2, 10 training / 20 evaluation MC passes, alpha=.5, warmup=.2. All competitors use `early_1se`: earliest epoch whose weak-validation accuracy is within sqrt(p(1-p)/5000) of the maximum. Fixed multiplier one, no sweep. Gold diagnostics do not train/select competitors. Ceiling alone uses gold train/validation labels with the same declared selector. All checkpoints in a block are frozen **before** any test features/labels are loaded for student evaluation.

Primary comparisons: B−A accuracy, Dent50−random MC-entropy error AUROC, and Dent50−B accuracy. Report all requested accuracy, ECE (15 bins), MC error AUROC, PGR, accuracy at 80/90% coverage, and AURC; paired differences against A/B/random with sample SD and win counts. Other uncertainty-score endpoints are secondary. No candidate promotion or pooled historical table is allowed.

## Budget and recovery

Exactly five new teachers + 30 heads (25 competitors, five ceilings). Estimated 12–30 GPU minutes from the previous 35-head run's seven minutes plus CNN training, export and verification. Hard initial cap: **one GPU × one hour**; four CPU cores, 10 GiB RAM. D50 is included because its MC cost matches the other gates. Never overlap another independent-confirmation writer; `flock` and a persistent study pointer guard duplicate submissions. Check all existing user/DLP jobs, available node GPUs, disk and quota first.

Teacher recovery saves model, Adam state, CPU/CUDA RNG and history after each epoch. Student recovery saves model, Adam state, minibatch/gate RNG, step, history and alpha trajectory after each epoch, plus every epoch's weights. Interrupted work resumes at its last complete epoch; an unfinished epoch is replayed deterministically. Completed trajectories, checkpoints and evaluations are hash-checked and skipped. An initial failed run is never silently replaced with a fresh cohort. No automatic resubmission.

The Slurm script requires the existing runtime, dataset and feature cache on `cmpt046` at `/tmp/tai-december-c115550802-854018`. If retention expired, stop and restore those artifacts rather than rerunning feature extraction. The source snapshot is immutable for recovery. A warning signal two minutes before timeout stops training and archives completed work, including partial recovery state, to the study's home directory. Full raw artifacts remain outside Git.

## Commands

From repository root, local synthetic tests (not CIFAR evidence):

```bash
MPLCONFIGDIR=/tmp/tai-confirm-mpl python3 -m unittest \
  experiments.december_improvements.independent_confirmation.test_confirmation -q
bash -n experiments/december_improvements/independent_confirmation/job.sbatch
```

The Slurm script runs those tests and a tiny real-feature **GPU smoke using only historical student/weak-validation data**, before new teachers or full heads. Smoke seed 999901 is outside the confirmation cohort and never enters its analysis.

From a source-only snapshot on HPC, after read-only resource/cache inspection:

```bash
mkdir -p logs
sbatch experiments/december_improvements/independent_confirmation/job.sbatch
```

Read-only inspection helpers are `inspect_hpc.sh` (login node: current jobs, node allocation, filesystem space and quota) and `inspect_node.sh` (cmpt046: dataset/runtime/feature cache, feature hash, free space, historical seed collision audit). The latter needs no GPU; use an authorized compute-node connection or a tiny CPU-only Slurm allocation. Record their actual outputs in `job_records/` before submitting the GPU job. Check user quota separately even when filesystem free space passes. An absent shared socket is restored from a Mac Terminal with `ssh -M -S /tmp/tai-hpc-control -o ControlPersist=8h -fN c115550802@hpclogin02.cs.nycu.edu.tw`.

If the initial budget expires, inspect job state and `SUBMITTED_WORKDIR`, then deliberately resume on the same node using the **same source**:

```bash
export TAI_CONFIRM_RESUME="$(cat "$HOME/tai_independent_confirmation_20261202/SUBMITTED_WORKDIR")"
cd "$TAI_CONFIRM_RESUME/src"
sbatch experiments/december_improvements/independent_confirmation/job.sbatch
```

No resume may run concurrently with the initial job. If node-local storage was reclaimed, first restore its saved archive and original cached features/runtime; preserve the protocol/source hashes. A failed analysis can run CPU-only; it does not require retraining.

Analysis command (requires all five completed realizations, verifies predictions/metrics/checkpoint hashes, teacher identities and disjoint splits):

```bash
python3 -m experiments.december_improvements.independent_confirmation.analyze \
  PATH_TO_STUDY --out NEW_ANALYSIS_DIRECTORY
```

Results include `SUMMARY.md`, paired summary CSV, detailed per-seed differences, metrics with sample-SD bars, actual reliability/coverage and risk–coverage curves, training/validation losses, alpha/gate behavior, and verification inventory. Copy the final analysis, compact per-seed JSON/CSV, job records and source provenance here when completed. Keep raw checkpoints/probability arrays in ignored local/HPC storage. Verify downloaded archive SHA-256 before extraction.

An additional post-run auditor, `audit_checkpoints.py`, runs separately from the frozen training snapshot via the **CPU-only** `audit_cpu.sbatch`. It reconstructs all five stratified partitions, rechecks normalization, all 600 epoch checkpoints and selected-epoch weights, recomputes saved metrics, then loads all 30 selected checkpoints and compares deterministic CPU predictions with the original CUDA exports. Probability tolerance is 2e-5 for cross-device arithmetic; predicted classes must match exactly. MC draws are not replayed across CPU/CUDA devices; their saved arrays and metrics are independently checked. This audit performs no training or checkpoint selection. Wait until the GPU job finishes before submitting it because this account's QoS allows only one submitted job at a time.

**Actual December 3 execution:** GPU job 856249 completed all five realizations, testing and analysis in 7:59, then failed its final home copy because of a server-side quota that `quota -s` did not expose. Do not rerun training based on that Slurm failure. CPU audit 856250 passed. The full node-local archive was recovered with `recover_archive.sbatch` plus the Mac receiver `recover_archive.py`, using one 8 MiB home chunk at a time; CPU recovery 856253 passed. NFS deletion caching made the initial transfer slow, so the final transfer uses persistent acknowledgement contents and producer-owned cleanup. An existing local prefix is hashed against the original archive before resuming. Set its byte count/hash in `RECOVERY_PREFIX.json` in the HPC study home rather than using a custom `sbatch --export` list (which triggered an environment-retrieval hold). Every chunk and the final archive SHA-256 matched. Large raw data are under ignored `downloads/`; only compact records/figures/logs are versioned. CSV bytes are preserved with scoped Git attributes because teacher-history hashes refer to their original CRLF bytes. See [SUMMARY.md](SUMMARY.md) for exact outcomes and [job_records/FINAL_VERIFICATION.json](job_records/FINAL_VERIFICATION.json) for the audit inventory.

## Interpretation limits

New teachers/splits test robustness to jointly changing teacher, split and student randomness. They do not identify separate variance components and are not independent test datasets: all runs reuse the canonical 10k test images and frozen feature extractor. Methods and checkpoint policy have exploratory development history. Five paired samples do not establish universal superiority; SD is not SE or a confidence interval. Report all seeds and all reliability endpoints even when they disagree. "Most reliable" must name the metric rather than hide tradeoffs.

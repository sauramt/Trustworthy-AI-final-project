# Independent confirmation — job 856249

**Submitted December 3, 2026; Slurm job 856249 is running on cmpt046. No final independent CIFAR results yet.**

The frozen design trains five new teachers on five new split realizations and compares A, B, Dent50, Drand50 and D50 with matched earlier weak-label-only checkpoint selection. Five supervised ceiling runs supply per-realization PGR references. See [protocol.json](protocol.json) and [README.md](README.md).

Local implementation is complete. **All 45 regression tests passed**, including exact resumed/uninterrupted equivalence for every student method and the teacher, gold-label isolation, no-duplicate recovery, per-image metric/PGR verification and a synthetic five-block analysis producing all requested figures. The test log is [job_records/local_synthetic_regression.log](job_records/local_synthetic_regression.log). Python compilation and all three shell-script syntax checks passed. Synthetic fixtures are never research evidence.

SSH authentication was restored and verified. There were no existing user jobs; cmpt046 was idle with two RTX 5050 GPUs. Home quota reported no limit and the node had 205 GiB free. CPU batch preflight **856248 completed 0:0**, verifying retained CIFAR, PyTorch, indexed DINO features, and absence of seed collisions. Feature SHA-256: `247b206e8413d98407bdd7ebda50e862ec1dab93656fb1882bb9439b6713e7db`. An earlier read-only `srun` preflight step 856247 failed with a Slurm communication error and performed no training.

GPU job **856249** requests one RTX 5050, four CPU cores, 10 GiB RAM and a hard **one-hour limit**. It uses an immutable source snapshot of commit `9dae491`; all 44 source-file hashes were verified before submission. Protocol, seeds, checkpoint rule and methods are unchanged. Duplicate submission is guarded by persistent job/workdir records and file locks. No historical teacher, head or feature extraction has been rerun.

Persistent HPC logs and eventual full archive: `~/tai_independent_confirmation_20261202/`. Source snapshot and job details: [job_records/source_snapshot.json](job_records/source_snapshot.json), [job_records/job_856249.json](job_records/job_856249.json). The job performs CPU regression and a historical-student/validation-feature GPU smoke before training. Once completed, verify its archive checksum, all five teacher/split identities, every checkpoint/prediction export and recomputed metrics, then publish the independent summary/figures here. Do not infer completion from batch exit alone.

Until this cohort completes, the best verified prior accuracy result remains B at 74.82 ± 2.00%, with reused teacher/split blocks. That number is **not** an independent-confirmation result.

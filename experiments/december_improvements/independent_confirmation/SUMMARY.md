# Independent confirmation — status

**Prepared; not submitted. No independent CIFAR results yet.**

The frozen design trains five new teachers on five new split realizations and compares A, B, Dent50, Drand50 and D50 with matched earlier weak-label-only checkpoint selection. Five supervised ceiling runs supply per-realization PGR references. See [protocol.json](protocol.json) and [README.md](README.md).

Local implementation is complete. **All 45 regression tests passed**, including exact resumed/uninterrupted equivalence for every student method and the teacher, gold-label isolation, no-duplicate recovery, per-image metric/PGR verification and a synthetic five-block analysis producing all requested figures. The test log is [job_records/local_synthetic_regression.log](job_records/local_synthetic_regression.log). Python compilation and all three shell-script syntax checks passed. Synthetic fixtures are never research evidence.

HPC preflight and submission are pending authentication. The prior shared SSH socket `/tmp/tai-hpc-control` is absent; fresh authentication to the correct hostname returned `Permission denied (publickey,password)`. The user has been asked to restore the authenticated shared connection. No GPU allocation has been requested, and no historical experiment has been restarted. GPU availability, active Slurm jobs, node-local cache retention, disk and user quota have **not** been reverified in this turn.

Restore the connection in a local Mac Terminal, entering the password only there:

```bash
ssh -M -S /tmp/tai-hpc-control -o ControlPersist=8h -fN c115550802@hpclogin02.cs.nycu.edu.tw
```

Then run the read-only `inspect_hpc.sh` on the login host and `inspect_node.sh` on cmpt046, check user quota and job availability, transfer a clean immutable source snapshot with `SOURCE_REVISION`, and submit `job.sbatch`. Preserve the submitted job ID here. The job itself performs CPU regression and real-feature GPU smoke tests before full training.

Until this cohort completes, the best verified prior accuracy result remains B at 74.82 ± 2.00%, with reused teacher/split blocks. That number is **not** an independent-confirmation result.

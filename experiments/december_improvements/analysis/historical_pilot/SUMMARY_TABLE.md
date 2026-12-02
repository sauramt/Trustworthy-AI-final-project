# Verified pilot results

Source: results_seed{0,1,2}_T3.json. Mean ± sample SD (ddof=1), n=3.
All values are fractions. Coverage/AUROC use MC predictive entropy; ECE uses deterministic confidence.
Copied-error AUROC compares copied errors with correct cases only; other errors are excluded.

| Method | Accuracy ↑ | PGR ↑ | ECE ↓ | Acc@80% ↑ | Acc@90% ↑ | AUROC errors ↑ | AUROC copied ↑ |
|---|---|---|---|---|---|---|---|
| A | 0.7150 ± 0.0236 | 0.2877 ± 0.0657 | 0.0326 ± 0.0288 | 0.7920 ± 0.0201 | 0.7540 ± 0.0227 | 0.7950 ± 0.0071 | 0.7396 ± 0.0063 |
| B | 0.7254 ± 0.0440 | 0.3210 ± 0.1064 | 0.0896 ± 0.0514 | 0.8018 ± 0.0406 | 0.7650 ± 0.0423 | 0.7965 ± 0.0025 | 0.7366 ± 0.0087 |
| Bprime | 0.7306 ± 0.0272 | 0.3342 ± 0.0764 | 0.0486 ± 0.0381 | 0.8087 ± 0.0234 | 0.7706 ± 0.0261 | 0.8004 ± 0.0057 | 0.7434 ± 0.0063 |
| C | 0.7283 ± 0.0166 | 0.3270 ± 0.0486 | 0.0511 ± 0.0169 | 0.8073 ± 0.0142 | 0.7684 ± 0.0144 | 0.8046 ± 0.0047 | 0.7463 ± 0.0059 |
| Cnorm | 0.7302 ± 0.0200 | 0.3334 ± 0.0435 | 0.0708 ± 0.0139 | 0.8102 ± 0.0163 | 0.7705 ± 0.0181 | 0.8067 ± 0.0046 | 0.7489 ± 0.0070 |
| D25 | 0.7248 ± 0.0367 | 0.3188 ± 0.0851 | 0.0405 ± 0.0166 | 0.8013 ± 0.0299 | 0.7639 ± 0.0340 | 0.8000 ± 0.0096 | 0.7452 ± 0.0096 |
| D50 | 0.7276 ± 0.0222 | 0.3249 ± 0.0653 | 0.0333 ± 0.0222 | 0.8067 ± 0.0190 | 0.7683 ± 0.0206 | 0.8060 ± 0.0060 | 0.7494 ± 0.0086 |
| D75 | 0.7229 ± 0.0038 | 0.3098 ± 0.0443 | 0.0682 ± 0.0188 | 0.8027 ± 0.0059 | 0.7644 ± 0.0051 | 0.8062 ± 0.0053 | 0.7479 ± 0.0069 |
| Drand50 | 0.7352 ± 0.0361 | 0.3487 ± 0.0955 | 0.0433 ± 0.0273 | 0.8125 ± 0.0303 | 0.7757 ± 0.0326 | 0.8037 ± 0.0071 | 0.7492 ± 0.0118 |
| ceiling | 0.9555 ± 0.0006 | 1.0000 ± 0.0000 | 0.0236 ± 0.0035 | 0.9957 ± 0.0008 | 0.9873 ± 0.0002 | 0.9439 ± 0.0029 | 0.9275 ± 0.0031 |

Weak teacher accuracy: 0.6178 ± 0.0170 (PGR=0 by definition); no saved teacher UQ metrics.

## Training strategies

| Method | Strategy | Saved post-warm-up mean α |
|---|---|---|
| A | Weak labels only; alpha=0 | 0.0000 ± 0.0000 |
| B | Fixed alpha=0.5; single-pass hard self-target | 0.5000 ± 0.0000 |
| Bprime | Fixed alpha matched to C per seed; single-pass hard self-target | 0.3814 ± 0.0009 |
| C | Adaptive alpha=0.5*(1-normalized MC entropy); hard self-target | 0.3814 ± 0.0009 |
| Cnorm | Adaptive alpha rescaled per batch, then capped at 1; hard self-target | 0.5000 ± 0.0000 |
| D25 | Fixed alpha=0.5; MI gate, 25% hard MC targets, remainder soft | 0.5000 ± 0.0000 |
| D50 | Fixed alpha=0.5; MI gate, 50% hard MC targets, remainder soft | 0.5000 ± 0.0000 |
| D75 | Fixed alpha=0.5; MI gate, 75% hard MC targets, remainder soft | 0.5000 ± 0.0000 |
| Drand50 | Fixed alpha=0.5; random gate, 50% hard MC targets, remainder soft | 0.5000 ± 0.0000 |
| ceiling | True training and validation labels; alpha=0 (reference) | 0.0000 ± 0.0000 |

Fixed α methods have a linear warm-up; Cnorm's cap may lower its intended batch mean.

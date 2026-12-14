"""Post-hoc checks on the saved CPU run (no training): temperature scaling, calibration-metric robustness, q tests.

G3 final project, Trustworthy AI (NYCU 536904). Answers three questions raised by the literature review of 30 Nov:
1. Is the ECE gap between soft and hard self-targets only a global temperature? Temperature scaling (Guo et al.
   2017) is fitted per run on a random half of the test set (NLL minimisation over T) and evaluated on the other
   half, (a) with TRUE labels (a small trusted set) and (b) with the TEACHER's labels (all a weak-to-strong pipeline
   has). Reports ECE, NLL, Brier and error-detection AUROC before and after scaling: a single temperature can
   reorder max-softmax / entropy across images in the multiclass case, so AUROC is recomputed, not assumed.
2. Robustness of the ECE ordering to the binning: ECE with 10/15/20 equal-width bins and adaptive (equal-mass) ECE.
3. Tests the CPU write-up did not run: Friedman test across q (D0..D100) per metric, paired tests between
   neighbouring q, and paired MI vs total/data uncertainty for flagging the teacher's mislabelled training images.
Inputs : results/seed*.json, results/probs_seed*.npz (w2s_gate.py). Outputs: posthoc/*.csv, posthoc/summary.json.
Run    : python posthoc.py --results results --out posthoc
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import optimize, stats

METHODS = ["A", "B", "C", "D0", "D50", "D100", "Drand50", "ceiling"]


def ece_bins(conf, correct, bins=15, adaptive=False):
    """Equal-width (Guo et al.) or equal-mass (adaptive) expected calibration error on max-softmax confidence."""
    if adaptive:
        edges = np.quantile(conf, np.linspace(0, 1, bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
    else:
        edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def auroc(score, positive):
    """Rank-based AUROC (ties averaged) via scipy's rankdata."""
    positive = positive.astype(bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = stats.rankdata(score)
    return float((r[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def softmax_T(logp, T):
    """Softmax of log-probabilities divided by T (log-probs are logits up to a per-image constant)."""
    z = logp / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_T(logp, y):
    """Temperature minimising the NLL of labels y (bounded scalar search on log T)."""
    def nll(logT):
        p = softmax_T(logp, np.exp(logT))
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()
    return float(np.exp(optimize.minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def scores(p, y):
    """Calibration and error-detection metrics of one probability matrix against true labels y."""
    conf, pred = p.max(1), p.argmax(1)
    correct = (pred == y).astype(float)
    ent = -(p * np.log(np.clip(p, 1e-12, None))).sum(1)
    onehot = np.eye(p.shape[1])[y]
    return {"accuracy": correct.mean(), "ece15": ece_bins(conf, correct, 15), "ece10": ece_bins(conf, correct, 10),
            "ece20": ece_bins(conf, correct, 20), "ece_adaptive15": ece_bins(conf, correct, 15, adaptive=True),
            "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()),
            "brier": float(((p - onehot) ** 2).sum(1).mean()),
            "auroc_maxprob": auroc(1 - conf, correct == 0), "auroc_entropy": auroc(ent, correct == 0)}


def paired_row(d, label, metric, lower_better):
    """Mean paired difference, wins, t-test and Wilcoxon p for an array of per-seed differences."""
    wins = (d < 0).sum() if lower_better else (d > 0).sum()
    return {"comparison": label, "metric": metric, "mean_diff": d.mean(), "std_diff": d.std(ddof=1),
            "x_better": f"{wins}/{len(d)}", "p_ttest": stats.ttest_1samp(d, 0).pvalue,
            "p_wilcoxon": stats.wilcoxon(d).pvalue if np.any(d != 0) else np.nan}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="posthoc")
    p.add_argument("--reps", type=int, default=10, help="random 50/50 test splits per run for temperature scaling")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- 1 + 2: temperature scaling and metric robustness, from saved test probabilities
    rows = []
    for f in sorted(glob.glob(os.path.join(args.results, "probs_seed*.npz"))):
        seed = int(os.path.basename(f)[len("probs_seed"):-4])
        z = np.load(f)
        y, yw = z["y_test"].astype(int), z["teacher_test"].astype(int)
        rng = np.random.default_rng(seed)
        splits = [rng.permutation(len(y)) for _ in range(args.reps)]   # same splits for every method of a seed
        for m in METHODS:
            if f"{m}_soft" not in z:
                continue
            logp = np.log(np.clip(z[f"{m}_soft"].astype(np.float64), 1e-7, None))
            acc = {k: [] for k in ("raw", "ts_true", "ts_weak")}
            temps = {"ts_true": [], "ts_weak": []}
            for perm in splits:
                cal, ev = perm[:len(y) // 2], perm[len(y) // 2:]
                acc["raw"].append(scores(softmax_T(logp[ev], 1.0), y[ev]))
                for key, lab in (("ts_true", y), ("ts_weak", yw)):
                    T = fit_T(logp[cal], lab[cal])
                    temps[key].append(T)
                    acc[key].append(scores(softmax_T(logp[ev], T), y[ev]))
            for key, lst in acc.items():
                row = {"seed": seed, "method": m, "variant": key, **pd.DataFrame(lst).mean().to_dict()}
                if key in temps:
                    row["T"] = float(np.mean(temps[key]))
                rows.append(row)
    ts = pd.DataFrame(rows)
    ts.to_csv(os.path.join(args.out, "temperature_scaling_per_seed.csv"), index=False)
    cols = ["accuracy", "ece15", "ece10", "ece20", "ece_adaptive15", "nll", "brier", "auroc_maxprob", "auroc_entropy", "T"]
    summ = ts.groupby(["method", "variant"])[cols].mean().reset_index()
    summ.to_csv(os.path.join(args.out, "temperature_scaling_summary.csv"), index=False)

    # paired differences after scaling (does the soft-vs-hard ordering survive?)
    prow = []
    for variant in ("raw", "ts_true", "ts_weak"):
        w = ts[ts.variant == variant].pivot_table(index="seed", columns="method", values=cols[:-1])
        for x, yname in (("D50", "B"), ("D0", "D100"), ("D50", "D100"), ("D50", "Drand50"), ("D0", "B")):
            for metric in ("ece15", "ece_adaptive15", "nll", "brier", "auroc_entropy", "auroc_maxprob"):
                if (metric, x) in w and (metric, yname) in w:
                    d = (w[(metric, x)] - w[(metric, yname)]).values
                    prow.append({"variant": variant, **paired_row(d, f"{x} - {yname}", metric,
                                                                  metric in ("ece15", "ece_adaptive15", "nll", "brier"))})
    pd.DataFrame(prow).to_csv(os.path.join(args.out, "temperature_scaling_paired.csv"), index=False)

    # ---- 3: tests on the per-seed JSON metrics
    recs = []
    for f in sorted(glob.glob(os.path.join(args.results, "seed*.json"))):
        s = json.load(open(f))
        for m, r in s["results"].items():
            recs.append({"seed": s["seed"], "method": m, **{k: v for k, v in r.items() if isinstance(v, (int, float))}})
    df = pd.DataFrame(recs)
    qs = ["D0", "D25", "D50", "D75", "D100"]
    trow = []
    for metric in ("auroc_errors_mc", "auroc_copied_mc", "ece", "accuracy"):
        w = df[df.method.isin(qs)].pivot_table(index="seed", columns="method", values=metric)[qs]
        fr = stats.friedmanchisquare(*[w[c].values for c in qs])
        trow.append({"test": "Friedman over q (D0..D100)", "metric": metric, "statistic": fr.statistic, "p": fr.pvalue,
                     "mean_ranks": dict(zip(qs, np.round(w.rank(axis=1, ascending=metric == 'ece').mean().values, 2)))})
        for a, b in (("D25", "D0"), ("D50", "D25"), ("D75", "D50"), ("D100", "D75"), ("D75", "D100"), ("D75", "D0")):
            trow.append({"test": "paired", **paired_row((w[a] - w[b]).values, f"{a} - {b}", metric, metric == "ece")})
    # MI vs total / data entropy for flagging the teacher's mislabelled training images, within method and seed
    for other in ("total", "data"):
        d = (df[f"train_auroc_teacher_err_model"] - df[f"train_auroc_teacher_err_{other}"]).dropna().values
        g = df.assign(d=df["train_auroc_teacher_err_model"] - df[f"train_auroc_teacher_err_{other}"]).groupby("seed").d.mean().values
        trow.append({"test": f"MI - {other} (train AUROC, all methods x seeds)", "metric": "train_auroc_teacher_err",
                     "mean_diff": d.mean(), "x_better": f"{(d > 0).sum()}/{len(d)}",
                     "p_wilcoxon_seed_means": stats.wilcoxon(g).pvalue, "seeds_MI_better": f"{(g > 0).sum()}/{len(g)}"})
    tests = pd.DataFrame(trow)
    tests.to_csv(os.path.join(args.out, "q_and_uncertainty_tests.csv"), index=False)

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"temperature_scaling": summ.to_dict(orient="records"), "ts_paired": prow,
                   "tests": tests.to_dict(orient="records")}, f, indent=1, default=str)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(summ[summ.method.isin(["B", "D0", "D50", "D100", "Drand50"])][["method", "variant", "T", "ece15", "ece_adaptive15", "nll", "brier", "auroc_entropy", "auroc_maxprob"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    pr = pd.DataFrame(prow)
    print(pr[pr.metric.isin(["ece15", "auroc_entropy", "nll"])][["variant", "comparison", "metric", "mean_diff", "x_better", "p_wilcoxon"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    print(tests.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()

"""Aggregate the per-seed results of w2s_gate.py into tables, paired tests and figures.

G3 final project, Trustworthy AI (NYCU 536904). Reads results/seed*.json (one file per seed, written
by w2s_gate.py) and results/probs_seed*.npz, and writes:
  tables/summary.{csv,tex}     mean ± std over seeds of the main metrics, one row per method
  tables/paired.{csv,tex}      paired differences (method X - method Y, same seed) with the number of
                               seeds where X wins, a paired t-test and a Wilcoxon signed-rank test
  tables/gate.{csv,tex}        gate diagnostic: teacher-error rate on hardened vs soft training images,
                               and how well each uncertainty of the trained student flags teacher errors
  figures/*.png (dpi 200)      q sweep, alpha sweep, weak-to-strong accuracy bars, reliability diagram
  metrics/summary.json         everything above in one machine-readable file
Every number in the discussion notes, the poster and the report must come from these files.

Run in WSL with the course venv (pandas, scipy, matplotlib):
    python aggregate.py --results results
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")                     # files only, no display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Metrics shown in the summary table: (column in the JSON, short label, higher is better?)
METRICS = [
    ("accuracy", "Acc.", True),
    ("pgr", "PGR", True),
    ("ece", "ECE", False),
    ("acc@80_mc", "Acc@80%", True),
    ("aurc_mc", "AURC", False),
    ("auroc_errors_mc", "AUROC err.", True),
    ("auroc_copied_mc", "AUROC copied", True),
]
# Paired comparisons: (X, Y, what the difference isolates)
COMPARISONS = [
    ("D50", "B", "gated (MI, q=0.5) vs A02 as in the pilot (two changes at once)"),
    ("D100", "B", "target source only: MC-mean argmax vs single-pass argmax, hardened everywhere"),
    ("D50", "D100", "gate only: harden half (lowest MI) vs harden all, same MC target"),
    ("D50", "D0", "gated vs all-soft (q=0)"),
    ("D0", "D100", "all-soft vs all-hard, same MC target"),
    ("D50", "Drand50", "uncertainty gate vs random gate, q=0.5"),
    ("D25", "Drand25", "uncertainty gate vs random gate, q=0.25"),
    ("D75", "Drand75", "uncertainty gate vs random gate, q=0.75"),
    ("D50tot", "C", "same (total) uncertainty: gate on f_hat vs per-image alpha"),
    ("D50tot", "D50", "gate on total vs model uncertainty"),
    ("D50data", "D50", "gate on data vs model uncertainty"),
    ("C", "B", "per-image alpha vs A02"),
    ("D50_a25", "B_a25", "gated vs A02 at alpha_max=0.25"),
    ("D50_a75", "B_a75", "gated vs A02 at alpha_max=0.75"),
]
PAIRED_METRICS = ["accuracy", "ece", "auroc_errors_mc", "auroc_copied_mc", "aurc_mc", "acc@80_mc"]

# Colours: reference categorical palette (dataviz skill, light mode), validated for CVD on the
# white surface. Entity -> colour is fixed across every figure: uncertainty gate = blue, random
# gate = orange, A02 (B) = neutral gray reference. Text stays in text inks.
BLUE, ORANGE, GRAY, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#666666", "#191919", "#666666", "#e6e6e6"


def load(results_dir):
    """All seed files -> (long DataFrame: seed x method x metric columns, list of seed dicts)."""
    files = sorted(glob.glob(os.path.join(results_dir, "seed*.json")))
    seeds = [json.load(open(f)) for f in files]
    rows = []
    for s in seeds:
        for method, r in s["results"].items():
            rows.append({"seed": s["seed"], "method": method, "teacher_accuracy": s["teacher_accuracy"],
                         **{k: v for k, v in r.items() if isinstance(v, (int, float))}})
    return pd.DataFrame(rows), seeds


def fmt(m, s, digits=3):
    """'0.728 ± 0.022' style cell."""
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def summary_table(df, order):
    """Mean ± std over seeds for each method and metric (plus raw means for the JSON)."""
    g = df.groupby("method")
    rows = []
    for m in order:
        if m not in g.groups:
            continue
        sub = g.get_group(m)
        row = {"method": m, "n_seeds": len(sub)}
        for col, label, _ in METRICS:
            row[label] = fmt(sub[col].mean(), sub[col].std(ddof=1) if len(sub) > 1 else 0.0)
            row[col + "_mean"] = float(sub[col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_table(df):
    """X - Y per seed for each comparison and metric, with paired t and Wilcoxon p-values."""
    wide = df.pivot_table(index="seed", columns="method", values=PAIRED_METRICS)
    rows = []
    for x, y, what in COMPARISONS:
        for metric in PAIRED_METRICS:
            if (metric, x) not in wide or (metric, y) not in wide:
                continue
            d = (wide[(metric, x)] - wide[(metric, y)]).dropna().values
            higher_better = {c: hb for c, _, hb in METRICS}.get(metric, True)
            wins = int((d > 0).sum() if higher_better else (d < 0).sum())
            p_t = stats.ttest_rel(wide[(metric, x)], wide[(metric, y)]).pvalue if len(d) > 1 else np.nan
            p_w = stats.wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else np.nan
            rows.append({"comparison": f"{x} - {y}", "isolates": what, "metric": metric,
                         "mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
                         "x_better_seeds": f"{wins}/{len(d)}", "p_ttest": float(p_t), "p_wilcoxon": float(p_w)})
    return pd.DataFrame(rows)


def gate_table(df, order):
    """Teacher-error rate on hardened / soft training images, and train-set AUROC for teacher errors."""
    cols = ["teacher_err_hardened", "teacher_err_soft", "train_auroc_teacher_err_total",
            "train_auroc_teacher_err_data", "train_auroc_teacher_err_model"]
    rows = []
    for m in order:
        sub = df[df.method == m]
        if sub.empty:
            continue
        row = {"method": m}
        for c in cols:
            row[c] = fmt(sub[c].mean(), sub[c].std(ddof=1)) if c in sub and sub[c].notna().any() else ""
        rows.append(row)
    return pd.DataFrame(rows)


def save_table(t, name, out, caption):
    """CSV for code, LaTeX (booktabs) for the report and the poster."""
    t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    with open(os.path.join(out, f"{name}.tex"), "w") as f:
        f.write(t.to_latex(index=False, escape=True, caption=caption, label=f"tab:{name}"))


def style(ax, title, ylabel):
    """Recessive axes and grid, text in text inks."""
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8)


def mean_sem(df, method, col):
    """Mean and standard error over seeds."""
    v = df[df.method == method][col].values
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)


def fig_q_sweep(df, out):
    """Accuracy, ECE and error-detection AUROC as a function of q, uncertainty vs random gate."""
    qs = [0, 0.25, 0.5, 0.75, 1.0]
    d_names = ["D0", "D25", "D50", "D75", "D100"]
    # q = 0 and q = 1 are the same run for both gates (nothing or everything is hardened)
    r_names = ["D0", "Drand25", "Drand50", "Drand75", "D100"]
    panels = [("accuracy", "Test accuracy", "accuracy"), ("ece", "ECE (lower is better)", "ECE"),
              ("auroc_errors_mc", "Error-detection AUROC", "AUROC")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (col, title, ylab) in zip(axes, panels):
        for names, colour, marker, label in ((d_names, BLUE, "o", "uncertainty gate (MI)"),
                                              (r_names, ORANGE, "s", "random gate")):
            ms = [mean_sem(df, n, col) for n in names]
            ax.errorbar(qs, [m for m, _ in ms], yerr=[s for _, s in ms], color=colour, marker=marker,
                        markersize=7, linewidth=2, capsize=3, label=label)
        b, _ = mean_sem(df, "B", col)
        ax.hlines(b, -0.06, 1.02, color=GRAY, linestyle="--", linewidth=1.2)   # stops before the label
        ax.set_xlim(-0.06, 1.30)                      # room on the right for the reference label
        ax.text(1.05, b, "B (A02)", fontsize=8, color=TEXT2, ha="left", va="center")
        ax.set_xticks(qs)
        ax.set_xlabel("q = share of each batch hardened", fontsize=9, color=TEXT2)
        style(ax, title, ylab)
    axes[0].legend(fontsize=8, frameon=False, loc="best")
    n = df.seed.nunique()
    fig.suptitle(f"Gated self-target: effect of q (mean ± s.e.m. over {n} seeds; q=0 all soft, q=1 all hard)",
                 fontsize=10, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "q_sweep.png"), dpi=200)
    plt.close(fig)


def fig_alpha_sweep(df, out):
    """Same three metrics as a function of alpha_max, for A02 (B) and the gated method (D50)."""
    alphas = [0.25, 0.5, 0.75]
    series = ((["D50_a25", "D50", "D50_a75"], BLUE, "o", "D50 (uncertainty gate)"),
              (["B_a25", "B", "B_a75"], GRAY, "^", "B (A02)"))
    panels = [("accuracy", "Test accuracy", "accuracy"), ("ece", "ECE (lower is better)", "ECE"),
              ("auroc_errors_mc", "Error-detection AUROC", "AUROC")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (col, title, ylab) in zip(axes, panels):
        for names, colour, marker, label in series:
            ms = [mean_sem(df, n, col) for n in names]
            ax.errorbar(alphas, [m for m, _ in ms], yerr=[s for _, s in ms], color=colour, marker=marker,
                        markersize=7, linewidth=2, capsize=3, label=label)
        ax.set_xticks(alphas)
        ax.set_xlabel(r"$\alpha_{\max}$ (weight of the self-target)", fontsize=9, color=TEXT2)
        style(ax, title, ylab)
    axes[0].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle(f"Alpha ablation (mean ± s.e.m. over {df.seed.nunique()} seeds)", fontsize=10,
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "alpha_sweep.png"), dpi=200)
    plt.close(fig)


def fig_w2s_bars(df, out):
    """Weak-to-strong setting at a glance: teacher, students on weak labels, student on true labels."""
    teacher = df.groupby("seed").teacher_accuracy.first()
    bars = [("Weak teacher\n(small CNN)", teacher.mean(), teacher.std(ddof=1)),
            ("Student,\nweak labels (A)",) + mean_sem_std(df, "A"),
            ("Student,\nA02 loss (B)",) + mean_sem_std(df, "B"),
            ("Student,\ngated (D50)",) + mean_sem_std(df, "D50"),
            ("Student,\ntrue labels\n(ceiling)",) + mean_sem_std(df, "ceiling")]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    colours = [GRAY, BLUE, BLUE, BLUE, GRAY]
    x = np.arange(len(bars))
    ax.bar(x, [b[1] for b in bars], yerr=[b[2] for b in bars], color=colours, width=0.62,
           capsize=3, edgecolor="white", linewidth=2)
    for xi, b in zip(x, bars):
        ax.text(xi, b[1] + b[2] + 0.01, f"{b[1]:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_ylim(0, 1.05)
    style(ax, f"CIFAR-10 test accuracy (mean ± std over {df.seed.nunique()} seeds)", "accuracy")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "w2s_bars.png"), dpi=200)
    plt.close(fig)


def mean_sem_std(df, method):
    """(mean, std) over seeds of the accuracy of one method."""
    v = df[df.method == method].accuracy.values
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def fig_reliability(results_dir, out, bins=15):
    """Reliability diagram pooled over seeds (deterministic softmax), B vs D50 vs D0."""
    files = sorted(glob.glob(os.path.join(results_dir, "probs_seed*.npz")))
    if not files:
        return
    series = (("B", GRAY, "^", "B (A02)"), ("D50", BLUE, "o", "D50 (uncertainty gate)"),
              ("D0", ORANGE, "s", "D0 (all soft)"))
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color="#bdbdbd", linewidth=1, linestyle=":")
    edges = np.linspace(0, 1, bins + 1)
    for name, colour, marker, label in series:
        conf, corr = [], []
        for f in files:
            z = np.load(f)
            if f"{name}_soft" not in z:
                continue
            p = z[f"{name}_soft"].astype(np.float32)
            conf.append(p.max(1)); corr.append(p.argmax(1) == z["y_test"])
        if not conf:
            continue
        conf, corr = np.concatenate(conf), np.concatenate(corr)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 50:                          # skip nearly empty bins
                xs.append(conf[m].mean()); ys.append(corr[m].mean())
        ax.plot(xs, ys, color=colour, marker=marker, markersize=6, linewidth=2, label=label)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("confidence (max softmax)", fontsize=9, color=TEXT2)
    style(ax, "Reliability (pooled over seeds)", "accuracy in bin")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "reliability.png"), dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default=".")
    args = p.parse_args()
    df, seeds = load(args.results)
    if df.empty:
        raise SystemExit(f"no seed*.json in {args.results}")
    order = list(dict.fromkeys(df.method))            # the order the methods were run in
    dirs = {k: os.path.join(args.out, k) for k in ("tables", "figures", "metrics")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    n = df.seed.nunique()
    summary = summary_table(df, order)
    paired = paired_table(df)
    gate = gate_table(df, [m for m in order if m.startswith("D")])
    save_table(summary[["method", "n_seeds"] + [lab for _, lab, _ in METRICS]], "summary", dirs["tables"],
               f"CIFAR-10, small-CNN teacher, DINO ViT-S/16 student; mean ± std over {n} seeds.")
    save_table(paired, "paired", dirs["tables"],
               f"Paired differences over {n} seeds (same seed = same split, teacher and initial head).")
    save_table(gate, "gate", dirs["tables"], "Gate diagnostic on the student's training set.")

    fig_q_sweep(df, dirs["figures"])
    fig_alpha_sweep(df, dirs["figures"])
    fig_w2s_bars(df, dirs["figures"])
    fig_reliability(args.results, dirs["figures"])

    teacher = df.groupby("seed").teacher_accuracy.first()
    with open(os.path.join(dirs["metrics"], "summary.json"), "w") as f:
        json.dump({"n_seeds": n, "seeds": sorted(df.seed.unique().tolist()),
                   "teacher_accuracy_mean": float(teacher.mean()), "teacher_accuracy_std": float(teacher.std(ddof=1)),
                   "weak_label_accuracy_student": {s["seed"]: s["weak_label_accuracy_student"] for s in seeds},
                   "summary": summary.to_dict(orient="records"), "paired": paired.to_dict(orient="records"),
                   "gate": gate.to_dict(orient="records")},
                  f, indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(summary[["method", "n_seeds"] + [lab for _, lab, _ in METRICS]].to_string(index=False))
    print()
    print(paired[paired.metric.isin(["accuracy", "ece", "auroc_errors_mc", "auroc_copied_mc"])]
          [["comparison", "metric", "mean_diff", "std_diff", "x_better_seeds", "p_ttest", "p_wilcoxon"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    print(gate.to_string(index=False))


if __name__ == "__main__":
    main()

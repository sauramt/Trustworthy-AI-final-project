"""Aggregate the v2 GPU runs: per-setting summaries, cross-setting paired comparisons, CIFAR-10-C shift.

G3 final project, Trustworthy AI (NYCU 536904). Reads gpu_out/<setting>/seed*.json written by w2s_gate_v2.py
(one directory per teacher setting) and writes into gpu_out/analysis/:
  summary_<setting>.csv        mean ± std over seeds per method (accuracy, ECE, AURC, AUROC errors / copied)
  paired_settings.csv / .tex   key paired comparisons (same seed) in every setting: mean difference, 95 % CI
                               (t), number of seeds where the first method is better, paired t and Wilcoxon p
  shift_by_severity.csv        metrics per method and severity, averaged over corruptions then seeds
  shift_paired.csv             key paired comparisons per severity
  fig_settings_gate.png        uncertainty gate minus random gate (AUROC errors and copied errors) per setting
  fig_shift.png                accuracy, ECE and AUROC vs corruption severity for the main methods
  summary.json                 everything above
Every number used in notes, poster or report must come from these files.

Run: python aggregate_v2.py --root gpu_out
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["accuracy", "ece", "aurc_mc", "auroc_errors_mc", "auroc_copied_mc"]
LOWER_BETTER = {"ece", "aurc_mc"}
COMPARISONS = [
    ("D50", "B", "gated vs A02"),
    ("D50", "Drand50", "uncertainty vs random gate, q=0.5"),
    ("D75", "Drand75", "uncertainty vs random gate, q=0.75"),
    ("D50", "D0", "gated vs all soft"),
    ("D50", "D100", "gated vs all hard (MC target)"),
    ("D50tot", "D50", "total vs model uncertainty gate"),
    ("E50", "Erand50", "ensemble: uncertainty vs random gate, q=0.5"),
    ("E75", "Erand50", "ensemble q=0.75 vs random gate q=0.5"),
    ("E50", "EB", "ensemble: gated vs A02"),
    ("E50", "D50", "ensemble vs MC-Dropout gate, q=0.5"),
    ("E50tot", "E50", "ensemble: total vs model uncertainty gate"),
]
SHIFT_METHODS = ["B", "D0", "D50", "D75", "D100", "Drand50", "E50"]
BLUE, ORANGE, AQUA, GRAY, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#00b894", "#666666", "#191919", "#666666", "#e6e6e6"


def load_setting(d):
    """Seed files of one setting -> (DataFrame seed x method x metrics, shift long DataFrame, seed dicts)."""
    seeds = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "seed*.json")))]
    rows, srows = [], []
    for s in seeds:
        for m, r in s["results"].items():
            rows.append({"seed": s["seed"], "method": m, "teacher_accuracy": s["teacher_accuracy"],
                         **{k: v for k, v in r.items() if isinstance(v, (int, float))}})
            for key, sr in r.get("shift", {}).items():
                corr, sev = key.rsplit("_", 1)
                srows.append({"seed": s["seed"], "method": m, "corruption": corr, "severity": int(sev), **sr})
    for f in sorted(glob.glob(os.path.join(d, "shift_seed*.json"))):      # written by eval_shift.py from checkpoints
        s = json.load(open(f))
        for m, r in s["results"].items():
            for key, sr in r.items():
                corr, sev = key.rsplit("_", 1)
                srows.append({"seed": s["seed"], "method": m, "corruption": corr, "severity": int(sev), **sr})
    return pd.DataFrame(rows), pd.DataFrame(srows), seeds


def paired(wide, x, y, metric):
    """Paired difference x - y over seeds with a t-based 95 % CI and two tests."""
    if (metric, x) not in wide or (metric, y) not in wide:
        return None
    d = (wide[(metric, x)] - wide[(metric, y)]).dropna().values
    if len(d) < 2:
        return None
    better = (d < 0).sum() if metric in LOWER_BETTER else (d > 0).sum()
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    p_w = stats.wilcoxon(d).pvalue if np.any(d != 0) else np.nan
    return {"mean_diff": d.mean(), "ci_low": d.mean() - half, "ci_high": d.mean() + half,
            "x_better": f"{better}/{len(d)}", "p_ttest": stats.ttest_1samp(d, 0).pvalue, "p_wilcoxon": p_w}


def style(ax, title, ylabel):
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="gpu_out")
    p.add_argument("--settings", nargs="*", default=None, help="setting directory names (default: all with seed files)")
    args = p.parse_args()
    out = os.path.join(args.root, "analysis")
    os.makedirs(out, exist_ok=True)
    names = args.settings or sorted(d for d in os.listdir(args.root)
                                    if glob.glob(os.path.join(args.root, d, "seed*.json")) and d not in ("analysis", "timing"))
    summary, prow, shift_frames = {}, [], {}
    for name in names:
        df, sdf, seeds = load_setting(os.path.join(args.root, name))
        teacher = df.groupby("seed").teacher_accuracy.first()
        weak_acc = np.mean([s["weak_label_accuracy_student"] for s in seeds])
        g = df.groupby("method")
        tab = pd.DataFrame({m: {c: f"{g.get_group(m)[c].mean():.3f} ± {g.get_group(m)[c].std(ddof=1):.3f}"
                                for c in METRICS if c in g.get_group(m)} for m in df.method.unique()}).T
        tab.index.name = "method"
        tab.to_csv(os.path.join(out, f"summary_{name}.csv"))
        summary[name] = {"n_seeds": int(df.seed.nunique()), "teacher_accuracy": float(teacher.mean()),
                         "teacher_accuracy_std": float(teacher.std(ddof=1)) if len(teacher) > 1 else 0.0,
                         "weak_label_accuracy": float(weak_acc),
                         "means": {m: {c: float(g.get_group(m)[c].mean()) for c in METRICS if c in g.get_group(m)}
                                   for m in df.method.unique()}}
        wide = df.pivot_table(index="seed", columns="method", values=METRICS)
        for x, y, what in COMPARISONS:
            for metric in METRICS:
                r = paired(wide, x, y, metric)
                if r:
                    prow.append({"setting": name, "comparison": f"{x} - {y}", "isolates": what, "metric": metric, **r})
        if not sdf.empty:
            shift_frames[name] = sdf
        print(f"{name}: {df.seed.nunique()} seeds, teacher {teacher.mean():.3f}, weak-label acc {weak_acc:.3f}")

    ptab = pd.DataFrame(prow)
    ptab.to_csv(os.path.join(out, "paired_settings.csv"), index=False)
    with open(os.path.join(out, "paired_settings.tex"), "w") as f:
        f.write(ptab.to_latex(index=False, float_format="%.4f", caption="Paired differences across teacher settings.",
                              label="tab:paired_settings"))

    # ---- figure: uncertainty gate minus random gate, per setting (95 % CI)
    if not ptab.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, metric, title in zip(axes, ["auroc_errors_mc", "auroc_copied_mc"],
                                     ["Error detection: gate - random", "Copied errors: gate - random"]):
            for k, (comp, colour, marker, lab) in enumerate((("D50 - Drand50", BLUE, "o", "q=0.5"),
                                                             ("D75 - Drand75", ORANGE, "s", "q=0.75"),
                                                             ("E50 - Erand50", AQUA, "D", "ensemble, q=0.5"))):
                sub = ptab[(ptab.comparison == comp) & (ptab.metric == metric)]
                if sub.empty:
                    continue
                xs = np.array([names.index(s) for s in sub.setting]) + (k - 1) * 0.18
                ax.errorbar(xs, sub.mean_diff, yerr=[sub.mean_diff - sub.ci_low, sub.ci_high - sub.mean_diff],
                            fmt=marker, color=colour, markersize=7, capsize=3, linewidth=2, label=lab)
            ax.axhline(0, color=GRAY, linewidth=1)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, fontsize=8)
            style(ax, title, "AUROC difference (95 % CI)")
        axes[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_settings_gate.png"), dpi=200)
        plt.close(fig)

    # ---- shift: per severity, averaged over corruptions then seeds
    shift_rows, shift_pairs = [], []
    for name, sdf in shift_frames.items():
        per_seed = sdf.groupby(["seed", "method", "severity"])[METRICS + ["teacher_accuracy"]].mean().reset_index()
        agg = per_seed.groupby(["method", "severity"]).agg(["mean", "std"]).reset_index()
        agg.columns = ["_".join(c).strip("_") for c in agg.columns]
        agg.insert(0, "setting", name)
        shift_rows.append(agg)
        for sev in sorted(per_seed.severity.unique()):
            w = per_seed[per_seed.severity == sev].pivot_table(index="seed", columns="method", values=METRICS)
            for x, y, what in COMPARISONS[:6]:
                for metric in METRICS:
                    r = paired(w, x, y, metric)
                    if r:
                        shift_pairs.append({"setting": name, "severity": sev, "comparison": f"{x} - {y}", "metric": metric, **r})
        # figure for this setting
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
        colours = {"B": GRAY, "D0": ORANGE, "D50": BLUE, "D75": "#1757ac", "D100": "#bdbdbd", "Drand50": "#f2a600", "E50": AQUA}
        for ax, metric, title in zip(axes, ["accuracy", "ece", "auroc_errors_mc"], ["Accuracy", "ECE (lower is better)", "Error-detection AUROC"]):
            for m in SHIFT_METHODS:
                sub = agg[agg.method == m]
                if sub.empty:
                    continue
                ax.plot(sub.severity, sub[f"{metric}_mean"], marker="o", markersize=5, linewidth=2, color=colours[m], label=m)
            ax.set_xticks([1, 2, 3, 4, 5])
            ax.set_xlabel("CIFAR-10-C severity (mean of corruptions)", fontsize=9, color=TEXT2)
            style(ax, title, metric)
        axes[0].legend(fontsize=7, frameon=False, ncol=2)
        fig.suptitle(f"Distribution shift, setting '{name}'", fontsize=10, color=TEXT, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_shift_{name}.png"), dpi=200)
        plt.close(fig)
    if shift_rows:
        pd.concat(shift_rows).to_csv(os.path.join(out, "shift_by_severity.csv"), index=False)
        pd.DataFrame(shift_pairs).to_csv(os.path.join(out, "shift_paired.csv"), index=False)

    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"settings": summary, "paired": prow,
                   "shift_paired": shift_pairs}, f, indent=1, default=float)
    pd.set_option("display.width", 220)
    show = ptab[ptab.metric.isin(["ece", "auroc_errors_mc", "auroc_copied_mc", "accuracy"])]
    print(show[["setting", "comparison", "metric", "mean_diff", "ci_low", "ci_high", "x_better", "p_wilcoxon"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()

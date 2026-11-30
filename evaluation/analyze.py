"""Read-only analysis of the three saved pilot runs; no torch or training imports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ("A", "B", "Bprime", "C", "Cnorm", "D25", "D50", "D75", "Drand50", "ceiling")
STRATEGIES = {
    "A": "Weak labels only; alpha=0",
    "B": "Fixed alpha=0.5; single-pass hard self-target",
    "Bprime": "Fixed alpha matched to C per seed; single-pass hard self-target",
    "C": "Adaptive alpha=0.5*(1-normalized MC entropy); hard self-target",
    "Cnorm": "Adaptive alpha rescaled per batch, then capped at 1; hard self-target",
    "D25": "Fixed alpha=0.5; MI gate, 25% hard MC targets, remainder soft",
    "D50": "Fixed alpha=0.5; MI gate, 50% hard MC targets, remainder soft",
    "D75": "Fixed alpha=0.5; MI gate, 75% hard MC targets, remainder soft",
    "Drand50": "Fixed alpha=0.5; random gate, 50% hard MC targets, remainder soft",
    "ceiling": "True training and validation labels; alpha=0 (reference)",
}
METRICS = ("accuracy", "pgr", "ece", "acc@80_mc", "acc@90_mc", "auroc_errors_mc",
           "auroc_copied_mc", "share_of_errors_copied", "mean_alpha")
PAIRS = (("B", "A"), ("C", "A"), ("C", "B"), ("C", "Bprime"),
         ("Cnorm", "B"), ("D50", "A"), ("D50", "B"), ("D50", "Drand50"))
COLORS = dict(zip(METHODS, ["#777777", "#377eb8", "#6baed6", "#e69f00", "#b77900",
                           "#66a61e", "#16866b", "#006644", "#984ea3", "#555555"]))
ROOT = Path(__file__).resolve().parents[1]


def load_runs(directory):
    runs = []
    for seed in (0, 1, 2):
        path = Path(directory) / f"results_seed{seed}_T3.json"
        run = json.loads(path.read_text())
        if run["args"]["seed"] != seed or run["args"]["smoke"] or run["args"]["prepare"]:
            raise ValueError(f"Unexpected seed or non-experimental run: {path}")
        if set(run["results"]) != set(METHODS):
            raise ValueError(f"Unexpected method set: {path}")
        if not 0 <= run["teacher_accuracy"] <= 1:
            raise ValueError(f"Invalid teacher accuracy: {path}")
        for method, row in run["results"].items():
            for key in METRICS:
                value = row[key]
                if not np.isfinite(value) or (key != "pgr" and not 0 <= value <= 1):
                    raise ValueError(f"Invalid {method}/{key}: {path}")
            gap = run["results"]["ceiling"]["accuracy"] - run["teacher_accuracy"]
            expected = (row["accuracy"] - run["teacher_accuracy"]) / gap
            if not np.isclose(row["pgr"], expected, atol=1e-12, rtol=0):
                raise ValueError(f"Inconsistent PGR: {path}/{method}")
        runs.append(run)
    args = [{k: v for k, v in r["args"].items() if k not in ("seed", "out", "data")} for r in runs]
    if any(a != args[0] for a in args[1:]):
        raise ValueError("Training/evaluation settings differ across seeds")
    return runs


def values(runs, method, metric):
    return np.array([r["results"][method][metric] for r in runs])


def stats(v):
    return float(np.mean(v)), float(np.std(v, ddof=1))


def formatted(v):
    mean, sd = stats(v)
    return f"{mean:.4f} ± {sd:.4f}"


def save(fig, directory, name, title):
    fig.suptitle(title, fontsize=14)
    fig.text(0.5, 0.005, "CIFAR-10 pilot • n=3 seeds • mean ± sample SD (ddof=1); small markers = seed values",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .94))
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def comparison(ax, runs, methods, metric, title, ylabel=None):
    x = np.arange(len(methods))
    means, sds = np.array([stats(values(runs, m, metric)) for m in methods]).T
    ax.bar(x, means, yerr=sds, capsize=4, color=[COLORS[m] for m in methods], alpha=.75,
           error_kw={"elinewidth": 1})
    for seed, marker in enumerate(("o", "s", "^")):
        ax.scatter(x + (seed - 1) * .12, [values(runs, m, metric)[seed] for m in methods],
                   s=22, marker=marker, color="#222222", zorder=3)
    ax.set_xticks(x, methods, rotation=30, ha="right")
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel or metric)
    ax.set_ylim(0, min(1.05, max(means + sds) * 1.15))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)


def generate(runs, out, source):
    out.mkdir(parents=True, exist_ok=True)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "pdf.fonttype": 42, "axes.titleweight": "medium"})
    rows = []
    for method in METHODS:
        for metric in METRICS:
            v = values(runs, method, metric)
            mean, sd = stats(v)
            rows.append(dict(method=method, strategy=STRATEGIES[method], metric=metric,
                             seed0=v[0], seed1=v[1], seed2=v[2], mean=mean, sample_sd=sd))
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    display_metrics = METRICS[:7]
    header = ["Method", "Accuracy ↑", "PGR ↑", "ECE ↓", "Acc@80% ↑", "Acc@90% ↑", "AUROC errors ↑", "AUROC copied ↑"]
    lines = ["# Verified pilot results", "", "Source: results_seed{0,1,2}_T3.json. Mean ± sample SD (ddof=1), n=3.",
             "All values are fractions. Coverage/AUROC use MC predictive entropy; ECE uses deterministic confidence.",
             "Copied-error AUROC compares copied errors with correct cases only; other errors are excluded.", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for method in METHODS:
        lines.append("| " + " | ".join([method] + [formatted(values(runs, method, k)) for k in display_metrics]) + " |")
    teacher = [r["teacher_accuracy"] for r in runs]
    lines += ["", f"Weak teacher accuracy: {formatted(teacher)} (PGR=0 by definition); no saved teacher UQ metrics.",
              "", "## Training strategies", "", "| Method | Strategy | Saved post-warm-up mean α |", "|---|---|---|"]
    for method in METHODS:
        lines.append(f"| {method} | {STRATEGIES[method]} | {formatted(values(runs, method, 'mean_alpha'))} |")
    lines += ["", "Fixed α methods have a linear warm-up; Cnorm's cap may lower its intended batch mean."]
    (out / "SUMMARY_TABLE.md").write_text("\n".join(lines) + "\n")
    paired = []
    for a, b in PAIRS:
        for metric in ("accuracy", "ece", "auroc_errors_mc", "auroc_copied_mc"):
            diff = values(runs, a, metric) - values(runs, b, metric)
            mean, sd = stats(diff)
            paired.append(dict(comparison=f"{a} - {b}", metric=metric, seed0=diff[0], seed1=diff[1],
                               seed2=diff[2], mean=mean, sample_sd=sd,
                               seeds_improved=int(np.sum(diff < 0 if metric == "ece" else diff > 0))))
    with (out / "paired_differences.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(paired)
    gate_rows = []
    for m in ("D25", "D50", "D75", "Drand50"):
        for r in runs:
            hard, soft = (r["results"][m][k] for k in ("teacher_err_hardened", "teacher_err_soft"))
            gate_rows.append(dict(method=m, seed=r["args"]["seed"], hardened=hard, soft=soft, soft_minus_hardened=soft-hard))
    with (out / "gate_diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(gate_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(gate_rows)
    manifest = {"inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(Path(source).glob("results_seed[012]_T3.json"))},
                "seed_order": [0, 1, 2], "std_ddof": 1,
                "numpy": np.__version__, "matplotlib": matplotlib.__version__}
    (out / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for metric, filename, title, label in (
        ("accuracy", "accuracy_comparison", "Test accuracy across training strategies", "Accuracy ↑"),
        ("ece", "ece_comparison", "Calibration: deterministic predictions, 15 equal-width bins", "ECE ↓")):
        fig, ax = plt.subplots(figsize=(12, 5))
        comparison(ax, runs, METHODS, metric, "True-label ceiling shown as a reference", label)
        if metric == "accuracy":
            ax.axhline(np.mean(teacher), color="black", ls=":", label=f"Teacher mean ({np.mean(teacher):.3f})")
            ax.legend(fontsize=9)
        save(fig, figures, filename, title)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, score, label in zip(axes, ("softmax", "mc", "model"), ("1 − max softmax", "MC predictive entropy", "MC mutual information")):
        comparison(ax, runs, METHODS[:-1], f"auroc_errors_{score}", label, "Error-detection AUROC ↑")
        ax.set_ylim(.68, .87)
    save(fig, figures, "auroc_comparison", "Error detection across uncertainty scores (students only)")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for ax, metric, label in zip(axes, ("accuracy", "ece", "auroc_errors_mc"), ("Accuracy ↑", "ECE ↓", "MC entropy AUROC ↑")):
        q = np.array([.25, .5, .75])
        v = np.array([values(runs, m, metric) for m in ("D25", "D50", "D75")])
        ax.errorbar(q, v.mean(1), yerr=v.std(1, ddof=1), fmt="o-", capsize=5, color=COLORS["D50"], label="D: MI gate")
        for seed in range(3):
            ax.scatter(q + (seed-1)*.008, v[:, seed], color="#333333", s=18)
        control = values(runs, "Drand50", metric)
        ax.errorbar([.5], [control.mean()], yerr=[control.std(ddof=1)], fmt="s", capsize=5, color=COLORS["Drand50"], label="Random gate (q=0.5)")
        ax.scatter(.5 + np.array([-.008, 0, .008]), control, s=18,
                   facecolors="none", edgecolors=COLORS["Drand50"], zorder=4)
        ax.set(xlabel="q: training fraction hardened", ylabel=label, xticks=q)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    save(fig, figures, "q_ablation", "Training q ablation — q is distinct from test coverage")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for col, (metric, label) in enumerate((("accuracy", "Accuracy ↑"), ("ece", "ECE ↓"), ("auroc_errors_mc", "MC entropy AUROC ↑"))):
        comparison(axes[0, col], runs, ("A", "B", "Bprime", "C", "Cnorm"), metric, "Fixed vs per-image α; hard self-targets", label)
        comparison(axes[1, col], runs, ("B", "D25", "D50", "D75", "Drand50"), metric, "Fixed α=0.5; self-target / gate changes", label)
    save(fig, figures, "training_strategies", "Separate α adaptation from hard/soft target gating")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    pairs = (("C", "B"), ("C", "Bprime"), ("Cnorm", "B"), ("D50", "B"), ("D50", "Drand50"))
    for ax, metric, label in zip(axes, ("accuracy", "ece", "auroc_errors_mc"), ("Accuracy difference", "ECE difference (negative better)", "MC entropy AUROC difference")):
        for i, (a, b) in enumerate(pairs):
            d = values(runs, a, metric) - values(runs, b, metric)
            ax.scatter(i + np.array([-.12, 0, .12]), d, color=["#377eb8", "#e69f00", "#984ea3"], s=30)
            ax.errorbar(i, d.mean(), yerr=d.std(ddof=1), fmt="_", color="black", capsize=4)
        ax.axhline(0, color="#555555", ls="--")
        ax.set_xticks(range(len(pairs)), [f"{a} − {b}" for a,b in pairs], rotation=35, ha="right")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.2)
    save(fig, figures, "paired_comparisons", "Paired seed differences: blue=0, orange=1, purple=2")
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, key, label, color in ((-.16, "teacher_err_hardened", "Hardened (hard self-target)", "#16866b"),
                                     (.16, "teacher_err_soft", "Soft self-target", "#e69f00")):
        names = ("D25", "D50", "D75", "Drand50")
        v = np.array([values(runs, m, key) for m in names])
        x = np.arange(4) + offset
        ax.bar(x, v.mean(1), width=.3, yerr=v.std(1, ddof=1), capsize=4, color=color, label=label)
        for seed in range(3):
            ax.scatter(x+(seed-1)*.04, v[:,seed], s=16, color="#222222")
    ax.set(xticks=np.arange(4), xticklabels=names, ylabel="Teacher-label error rate", ylim=(0, .85))
    ax.set_title("Post-warm-up training visits pooled across epochs (not a held-out test)", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=.2)
    save(fig, figures, "gate_diagnostics", "The MI gate separates teacher errors; downstream benefit remains unproven")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, cov in zip(axes, (80, 90)):
        comparison(ax, runs, METHODS[:-1], f"acc@{cov}_mc", f"{cov}% of test images retained (lowest MC entropy)", "Retained accuracy ↑")
    save(fig, figures, "saved_coverage_points", "Saved coverage operating points only — no reconstructed curves")
    print(f"Validated {len(runs)} runs; wrote tables and 8 PDF/PNG figure pairs to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "pilot/results")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    generate(load_runs(args.results_dir), args.output_dir, args.results_dir)


if __name__ == "__main__":
    main()

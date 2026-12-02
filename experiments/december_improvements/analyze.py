"""Aggregate genuine completed runs; SD, paired effects and actual prediction curves."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation.analyze_predictions import calibration_bins, coverage_curve
from evaluation.predictions import load_predictions
from .run import sha256, write_json
from .calibration_compat import calibration

DISPLAY = ("accuracy", "pgr", "ece", "auroc_errors_mc", "auroc_copied_mc", "acc@80_mc", "acc@90_mc", "aurc_mc")
LOWER = {"ece", "nll", "brier", "aurc_mc", "aurc_model", "aurc_softmax", "best_weak_loss"}
HIGHER = {"accuracy", "pgr", "best_weak_accuracy"} | {
    f"{metric}_{score}" for metric in ("acc@80","acc@90","auroc_errors","auroc_copied")
    for score in ("mc","model","softmax")}
BASELINES = ("A", "B", "C", "Cmean", "D50", "Drand50", "D100", "CrankRandom")


def mean_sd(values):
    values = np.array([v for v in values if v is not None], dtype=float)
    values = values[np.isfinite(values)]
    return (float(values.mean()) if len(values) else None,
            float(values.std(ddof=1)) if len(values) > 1 else None, len(values))


def csv_write(path, rows):
    with Path(path).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_runs(paths):
    runs = []
    for path in paths:
        manifest = json.loads((path / "manifest.json").read_text())
        results = json.loads((path / "results.json").read_text())
        runs.append((path, manifest, results))
    runs.sort(key=lambda r: r[1]["student_seed"])
    if len({m["student_seed"] for _, m, _ in runs}) != len(runs):
        raise ValueError("Duplicate student seeds; analyze fixed-data cohorts separately")
    reference = runs[0][1]
    for _, manifest, result in runs:
        for key in ("config", "stage"):
            if manifest[key] != reference[key]:
                raise ValueError(f"Mixed {key} in cohort")
        if manifest["input"]["dataset"] != reference["input"]["dataset"]:
            raise ValueError("Mixed datasets")
        if manifest["input"]["synthetic"] != reference["input"]["synthetic"]:
            raise ValueError("Mixed synthetic and real evidence")
        if set(result["results"]) != set(reference["config"]["methods"]):
            raise ValueError("Incomplete methods")
        for source in ("core.py", "run.py"):
            if manifest["code_sha256"][source] != reference["code_sha256"][source]:
                raise ValueError("Training code differs across runs")
    return runs


def summarize(runs, out):
    out.mkdir(parents=True, exist_ok=False)
    methods = runs[0][1]["config"]["methods"]
    split = runs[0][2]["split"]
    label = runs[0][1]["input"]["dataset"]
    metric_names = list(runs[0][2]["results"][methods[0]])
    stats = []
    for method in methods:
        for metric in metric_names:
            values = [r["results"][method][metric] for _, _, r in runs]
            mean, sd, n = mean_sd(values)
            stats.append(dict(method=method, metric=metric, mean=mean, sample_sd=sd, n=n))
    csv_write(out / "summary.csv", stats)
    pairs = []
    for method in methods:
        for baseline in BASELINES:
            if baseline not in methods or baseline == method:
                continue
            for metric in metric_names:
                diffs = []
                for _, m, r in runs:
                    a, b = r["results"][method][metric], r["results"][baseline][metric]
                    diff = a - b if a is not None and b is not None else None
                    diffs.append(diff)
                    pairs.append(dict(method=method, baseline=baseline, metric=metric,
                                      seed=m["student_seed"], difference=diff, mean=None, sample_sd=None, n=None,
                                      seeds_improving=None))
                mean, sd, n = mean_sd(diffs)
                improve = (sum((d < 0 if metric in LOWER else d > 0) for d in diffs if d is not None)
                           if metric in LOWER | HIGHER else None)
                pairs.append(dict(method=method, baseline=baseline, metric=metric, seed="aggregate", difference=None,
                                  mean=mean, sample_sd=sd, n=n, seeds_improving=improve))
    csv_write(out / "paired_differences.csv", pairs)
    lookup = {(r["method"], r["metric"]): r for r in stats}
    lines = [f"# {label}: {split} results", "", f"{len(runs)} seeds; mean ± sample SD (ddof=1). No confidence intervals.",
             "True validation results are diagnostics only; screening selects using weak-label validation.", "",
             "| Method | " + " | ".join(DISPLAY) + " |", "|---|" + "---|"*len(DISPLAY)]
    for method in methods:
        cells = []
        for metric in DISPLAY:
            row = lookup[method, metric]
            cells.append(f"{row['mean']:.4f} ± {row['sample_sd']:.4f}" if row["sample_sd"] is not None
                         else (f"{row['mean']:.4f} (SD unavailable)" if row["mean"] is not None else "undefined"))
        lines.append("| " + method + " | " + " | ".join(cells) + " |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    write_json(out / "provenance.json", dict(inputs={str(p): {name: sha256(p/name) for name in ("manifest.json", "results.json")}
                                                    for p, _, _ in runs}, std_ddof=1,
                                              dataset=label, split=split, numpy=np.__version__, matplotlib=matplotlib.__version__,
                                              analysis_sha256=sha256(Path(__file__))))
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    focus = [m for m in ("A", "B", "C", "Cmean", "Cpower2", "Crank", "CrankRandom", "D0", "D100", "D50", "Drand50", "Dent50", "Dagree50") if m in methods]
    colors = {m: plt.get_cmap("tab20")(i) for i,m in enumerate(focus)}
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    for ax, metric in zip(axes, ("accuracy", "ece", "auroc_errors_mc", "aurc_mc")):
        for i, method in enumerate(focus):
            row = lookup[method, metric]
            ax.errorbar(i, row["mean"], yerr=row["sample_sd"], fmt="o", capsize=3, color=colors[method])
            ax.scatter(np.full(len(runs), i)+np.linspace(-.12,.12,len(runs)),
                       [r["results"][method][metric] for _, _, r in runs], s=8, color="gray")
        ax.set_xticks(range(len(focus)), focus, rotation=65, ha="right")
        ax.set_title(metric)
        ax.grid(alpha=.2)
    fig.suptitle(f"{label}\n{split}; points + mean ± sample SD across {len(runs)} paired runs", fontsize=10)
    save_figure(fig, out / "metrics")

    histories = {method: [] for method in focus}
    for path, _, _ in runs:
        for method in focus:
            histories[method].append(np.genfromtxt(path/f"{method}_epochs.csv", delimiter=",", names=True))
    fields = ("train_loss", "val_weak_loss", "val_weak_accuracy", "val_true_accuracy_diagnostic", "mean_alpha", "entropy")
    groups = {"training_curves": ("A","B","C","D0","D100","D50","Drand50","Dent50","Dagree50"),
              "alpha_training_curves": ("A","B","C","Cmean","Cpower2","Crank","CrankRandom")}
    for filename, group in groups.items():
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for ax, field in zip(axes.flat, fields):
            for method in group:
                if method not in histories:
                    continue
                values = np.stack([np.atleast_1d(h[field]) for h in histories[method]])
                epoch = np.arange(1, values.shape[1]+1)
                mean = values.mean(0)
                sd = values.std(0, ddof=1) if len(runs) > 1 else np.zeros_like(mean)
                ax.plot(epoch, mean, label=method, linewidth=1.2, color=colors[method])
                if len(runs) > 1:
                    ax.fill_between(epoch, mean-sd, mean+sd, alpha=.10, color=colors[method])
            ax.set_title(field)
            ax.set_xlabel("Epoch")
            ax.grid(alpha=.2)
        axes[0, 0].legend(ncol=2, fontsize=8)
        fig.suptitle(f"{label}\nMean ± sample SD; all scheduled epochs, best checkpoint restored afterward", fontsize=10)
        save_figure(fig, out / filename)

    grid = np.linspace(.01, 1, 100)
    curve_rows, bins_rows = [], []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for method in focus:
        curves = []
        for run_index, (path, manifest, _) in enumerate(runs):
            arrays, _ = load_predictions(path/f"{method}_{split}.npz")
            correct = arrays["prediction"] == arrays["y_true"]
            cov, acc = coverage_curve(correct, arrays["uncertainty_mc"])
            # Exact retained-prefix accuracy at common requested coverages.
            idx = np.clip(np.round(grid*len(correct)).astype(int), 1, len(correct))-1
            curves.append(acc[idx])
            bins, _ = calibration(arrays["confidence"], correct, manifest["numpy"])
            bins_rows.extend(dict(method=method, seed=manifest["student_seed"], **b) for b in bins)
            if method in ("A", "B", "D50", "Drand50", "Dent50", "Dagree50"):
                occupied = [b for b in bins if b["count"]]
                axes[1].scatter([b["mean_confidence"] for b in occupied], [b["accuracy"] for b in occupied],
                                s=12, alpha=.4, color=colors[method], label=method if run_index==0 else None)
        curves = np.stack(curves)
        mean = curves.mean(0)
        sd = curves.std(0, ddof=1) if len(runs)>1 else np.zeros_like(mean)
        line, = axes[0].plot(grid, mean, label=method, color=colors[method])
        if len(runs)>1:
            axes[0].fill_between(grid, mean-sd, mean+sd, color=line.get_color(), alpha=.08)
        curve_rows.extend(dict(method=method, coverage=c, mean_accuracy=a, sample_sd=s if len(runs)>1 else None)
                          for c,a,s in zip(grid, mean, sd))
    axes[0].set(xlabel=f"{split} coverage (fraction retained)", ylabel="Accuracy", title="MC entropy ranking; mean ± SD")
    axes[0].legend(ncol=2, fontsize=7)
    axes[1].plot([0,1],[0,1],"--",color="gray")
    axes[1].legend(fontsize=7)
    axes[1].set(xlabel="Confidence", ylabel="Accuracy in bin", title="Actual per-seed reliability bins", xlim=(0,1), ylim=(0,1))
    fig.suptitle(label, fontsize=10)
    save_figure(fig, out / "prediction_curves")
    csv_write(out / "coverage.csv", curve_rows)
    csv_write(out / "reliability_bins.csv", bins_rows)
    gate_figures(runs, out, colors, label)


def gate_figures(runs, out, colors, label):
    """Only derive quantities supported by saved epoch counts; no imputation."""
    methods=[m for m in ("D50","Drand50","Dent50","Dagree50") if m in runs[0][1]["config"]["methods"]]
    if not methods:
        return
    first=np.genfromtxt(runs[0][0]/f"{methods[0]}_epochs.csv",delimiter=",",names=True)
    if "hard_agree_n" not in first.dtype.names:
        return  # Older synthetic logs did not save these diagnostics.
    rows=[]
    for path,manifest,_ in runs:
        for method in methods:
            h=np.atleast_1d(np.genfromtxt(path/f"{method}_epochs.csv",delimiter=",",names=True))
            for epoch in h:
                hn,sn=epoch["hard_n"],epoch["soft_n"]
                rows.append(dict(method=method,seed=manifest["student_seed"],epoch=int(epoch["epoch"]),
                                 hard_teacher_error=epoch["hard_err"]/hn if hn else None,
                                 soft_teacher_error=epoch["soft_err"]/sn if sn else None,
                                 hard_agreement=epoch["hard_agree_n"]/hn if hn else None,
                                 soft_agreement=epoch["soft_agree_n"]/sn if sn else None,
                                 hard_self_gradient=epoch["hard_mean_self_gradient"],
                                 soft_self_gradient=epoch["soft_mean_self_gradient"],
                                 hard_fraction=hn/(hn+sn) if hn+sn else None))
    csv_write(out/"gate_epoch_diagnostics.csv",rows)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    fields=(("hard_teacher_error","soft_teacher_error"),("hard_agreement","soft_agreement"),
            ("hard_self_gradient","soft_self_gradient"),("hard_fraction",))
    for ax,keys in zip(axes.flat,fields):
        for method in methods:
            for key in keys:
                values=[]
                for _,manifest,_ in runs:
                    values.append([r[key] for r in rows if r["method"]==method and r["seed"]==manifest["student_seed"]])
                values=np.array(values,dtype=float)
                mean=values.mean(0)
                sd=values.std(0,ddof=1) if len(runs)>1 else np.zeros_like(mean)
                epoch=np.arange(1,len(mean)+1)
                style="--" if key.startswith("soft_") else "-"
                ax.plot(epoch,mean,style,color=colors[method],label=f"{method} {key.split('_')[0]}")
                if len(runs)>1:ax.fill_between(epoch,mean-sd,mean+sd,color=colors[method],alpha=.08)
        ax.set_title(" / ".join(keys))
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7,ncol=2)
    fig.suptitle(f"{label}\nGate diagnostics: repeated training visits, mean ± sample SD across seeds",fontsize=10)
    save_figure(fig,out/"gate_dynamics")


def save_figure(fig, path):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(str(path)+"."+ext, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    summarize(load_runs(args.runs), args.out)


if __name__ == "__main__":
    main()

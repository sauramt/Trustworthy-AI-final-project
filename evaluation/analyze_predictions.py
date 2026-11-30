"""Future per-image analysis; requires a real NPZ sidecar, never aggregate JSON."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
try:
    from .predictions import load_predictions
except ImportError:
    from predictions import load_predictions


def coverage_curve(correct, uncertainty):
    """Stable ascending uncertainty; all k=1..N prefixes. Zero coverage is undefined."""
    order = np.argsort(uncertainty, kind="stable")
    k = np.arange(1, len(correct)+1)
    return k / len(correct), np.cumsum(np.asarray(correct)[order]) / k


def calibration_bins(confidence, correct, bins=15):
    """Top-label ECE; (lo, hi], with confidence=0 included in first bin."""
    confidence, correct = np.asarray(confidence), np.asarray(correct)
    edges = np.linspace(0, 1, bins+1)
    indices = np.clip(np.searchsorted(edges, confidence, side="left")-1, 0, bins-1)
    rows = []
    for i in range(bins):
        keep = indices == i
        count = int(keep.sum())
        rows.append(dict(lower=edges[i], upper=edges[i+1], count=count,
                         mean_confidence=float(confidence[keep].mean()) if count else float("nan"),
                         accuracy=float(correct[keep].mean()) if count else float("nan")))
    ece = sum(r["count"] / len(correct) * abs(r["accuracy"]-r["mean_confidence"])
              for r in rows if r["count"])
    return rows, ece


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for one sidecar; refuses an existing directory")
    args = parser.parse_args()
    arrays, metadata = load_predictions(args.sidecar)
    correct = arrays["prediction"] == arrays["y_true"]
    rows, ece = calibration_bins(arrays["confidence"], correct)
    # A new directory prevents silently mixing experiments or overwriting prior analyses.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(8, 5))
    curve_rows = []
    for name, label in (("softmax", "1 − max softmax"), ("mc", "MC entropy"), ("model", "MC mutual information")):
        coverage, accuracy = coverage_curve(correct, arrays[f"uncertainty_{name}"])
        ax.plot(coverage, accuracy, label=label)
        curve_rows.extend(dict(score=name, coverage=c, accuracy=a) for c,a in zip(coverage, accuracy))
    ax.set(xlabel="Test coverage (fraction retained)", ylabel="Retained accuracy", ylim=(0,1.02), xlim=(0,1))
    ax.grid(alpha=.2)
    ax.legend()
    title = f"{metadata.get('method', 'method unspecified')} / seed {metadata.get('seed', 'unspecified')}"
    ax.set_title(f"Accuracy–coverage: {title}")
    fig.tight_layout()
    for extension in ("pdf", "png"):
        fig.savefig(args.output_dir / f"accuracy_coverage.{extension}", dpi=220)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    occupied = [r for r in rows if r["count"]]
    axes[0].plot([0,1], [0,1], "--", color="gray")
    axes[0].scatter([r["mean_confidence"] for r in occupied], [r["accuracy"] for r in occupied])
    axes[0].set(xlabel="Mean confidence in bin", ylabel="Empirical accuracy", xlim=(0,1), ylim=(0,1), title=f"15-bin ECE={ece:.4f}")
    axes[1].bar([(r["lower"]+r["upper"])/2 for r in rows], [r["count"] for r in rows], width=1/15*.9)
    axes[1].set(xlabel="Confidence", ylabel="Bin count", xlim=(0,1), title="Confidence distribution")
    fig.suptitle(f"Reliability: {title}")
    fig.tight_layout()
    for extension in ("pdf", "png"):
        fig.savefig(args.output_dir / f"reliability.{extension}", dpi=220)
    plt.close(fig)
    for name, data in (("coverage.csv", curve_rows), ("calibration_bins.csv", rows)):
        with (args.output_dir / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    print(f"Analyzed {len(correct)} images; accuracy={correct.mean():.6f}; ECE={ece:.6f}")


if __name__ == "__main__":
    main()

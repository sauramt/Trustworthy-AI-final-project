"""Offline batch-composition sensitivity, with per-image MC scores held fixed.

This isolates relative ranking from MC resampling and optimizer changes. It does
not measure the downstream effect of retraining with a different batch size.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pilot.pilot import Head, synthetic_data
from .analyze import csv_write, mean_sd, save_figure
from .core import alpha_values, entropy, gate_mask, predict
from .run import load_data, sha256, write_json


def stability(mean, u, mi, weak, sizes=(64,128,256,512), repetitions=20):
    rows = []
    n = len(u)
    scores = dict(Crank=[], D50=[], Dent50=[])
    rng = np.random.default_rng(20261202)
    generator = torch.Generator().manual_seed(20261202)
    for size in sizes:
        assignments = {method: [] for method in scores}
        entropy_rows = []
        for repetition in range(repetitions):
            order = rng.permutation(n)
            values = {method: np.empty(n) for method in scores}
            for offset in range(0,n,size):
                b = torch.as_tensor(order[offset:offset+size])
                values["Crank"][b] = alpha_values("Crank", u[b], .5, 1., generator).numpy()
                for method in ("D50", "Dent50"):
                    values[method][b] = gate_mask(method, mean[b], u[b], mi[b], weak[b], generator).numpy()
                entropy_rows.append((u[b].mean().item(), (entropy(mean[b].mean(0))/np.log(mean.shape[1])).item()))
            for method in scores:
                assignments[method].append(values[method])
        for method, values in assignments.items():
            values = np.stack(values)
            # Conditional per-image allocation variation across regroupings.
            per_image_sd = values.std(0, ddof=1)
            disagreement = (values != values[0]).mean() if method.startswith("D") else None
            rows.append(dict(method=method, batch_size=size, repetitions=repetitions,
                             mean_image_allocation_sd=float(per_image_sd.mean()),
                             reassignment_fraction_vs_first=disagreement,
                             mean_per_image_entropy=float(np.mean([a for a,b in entropy_rows])),
                             entropy_of_batch_mean=float(np.mean([b for a,b in entropy_rows]))))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    rows = []
    for path in args.runs:
        manifest = json.loads((path/"manifest.json").read_text())
        source = manifest["input"]
        data, _ = load_data(Path(source["cache_path"]) if not source["synthetic"] else None,
                            source["synthetic"], source.get("data_seed",0), "screen")
        # Only load our own checkpoint, never an untrusted pickle.
        checkpoint = torch.load(path/"D50.pt", map_location="cpu", weights_only=False)
        x = torch.tensor((data["student"][0]-checkpoint["normalization_mean"])/checkpoint["normalization_std"])
        model = Head(x.shape[1], dropout=manifest["config"]["dropout"])
        model.load_state_dict(checkpoint["state_dict"])
        arrays = predict(model, x, manifest["student_seed"], manifest["config"]["mc_test"])
        values = stability(torch.tensor(arrays["mc_probabilities"]), torch.tensor(arrays["uncertainty_mc"]),
                           torch.tensor(arrays["uncertainty_model"]), torch.tensor(data["student"][2]))
        rows.extend(dict(seed=manifest["student_seed"], **row) for row in values)
    csv_write(args.out/"batch_stability.csv", rows)
    summary = []
    for method in ("Crank", "D50", "Dent50"):
        for size in (64,128,256,512):
            values = [r["mean_image_allocation_sd"] for r in rows if r["method"]==method and r["batch_size"]==size]
            mean, sd, n = mean_sd(values)
            summary.append(dict(method=method, batch_size=size, mean=mean, sample_sd=sd, n=n))
    csv_write(args.out/"summary.csv", summary)
    write_json(args.out/"provenance.json", dict(dataset=manifest["input"]["dataset"],
                                               checkpoint_sha256={str(p):sha256(p/"D50.pt") for p in args.runs},
                                               policy="Fixed per-image MC scores; 20 regroupings per batch size; no retraining"))
    fig, ax = plt.subplots(figsize=(7,4.5))
    for method in ("Crank", "D50", "Dent50"):
        selected = [r for r in summary if r["method"]==method]
        ax.errorbar([r["batch_size"] for r in selected], [r["mean"] for r in selected],
                    yerr=[r["sample_sd"] or 0 for r in selected], label=method, marker="o", capsize=3)
    ax.set(xlabel="Batch size", ylabel="Mean within-image SD over regroupings",
           title="Batch-relative allocation sensitivity (fixed MC scores)")
    ax.legend()
    fig.suptitle(f"{manifest['input']['dataset']}\nMean ± sample SD over student seeds", fontsize=9)
    save_figure(fig, args.out/"batch_stability")


if __name__ == "__main__":
    main()

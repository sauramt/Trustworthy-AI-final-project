"""Extend historical paired reporting to PGR, coverage and all saved UQ scores."""
import argparse
import json
from pathlib import Path

from evaluation.analyze import ROOT, load_runs
from .analyze import csv_write, mean_sd
from .run import sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    runs = load_runs(ROOT/"pilot/results")
    source = json.loads((ROOT/"evaluation/provenance.json").read_text())["inputs"]
    hashes = {name:sha256(ROOT/"pilot/results"/name) for name in source}
    if hashes != source:
        raise ValueError("Historical inputs differ from the November 30 audit")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for method in runs[0]["results"]:
        for baseline in ("A","B","Bprime","D50","Drand50"):
            if baseline == method:
                continue
            for metric in runs[0]["results"][method]:
                if not all(metric in r["results"][baseline] for r in runs):
                    continue
                differences = [r["results"][method][metric]-r["results"][baseline][metric] for r in runs]
                mean, sd, n = mean_sd(differences)
                rows.append(dict(method=method, baseline=baseline, metric=metric,
                                 seed0=differences[0], seed1=differences[1], seed2=differences[2],
                                 mean=mean, sample_sd=sd, n=n))
    csv_write(args.out/"paired_all_metrics.csv", rows)
    write_json(args.out/"audit.json", dict(input_sha256=hashes, std_ddof=1, original_outputs_unchanged=True,
                                          notes="Arithmetic/source audit; no per-image historical records exist to independently recompute metrics"))


if __name__ == "__main__":
    main()

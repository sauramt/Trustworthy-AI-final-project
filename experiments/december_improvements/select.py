"""Freeze a bounded confirmatory protocol using weak-validation results ONLY."""
import argparse
import json
from pathlib import Path

import numpy as np

from .analyze import load_runs
from .run import sha256, write_json

CANDIDATES = ("Cpower2", "Crank", "Dent50", "Dagree50")
CONTROLS = ("A", "B", "C", "Cmean", "D0", "D100", "D50", "Drand50", "ceiling")


def freeze(paths, out):
    runs = load_runs(paths)
    if any(m["stage"] != "screen" for _, m, _ in runs) or len(runs) < 2:
        raise ValueError("At least two completed screening seeds are required")
    methods = runs[0][1]["config"]["methods"]
    def score(method):
        rows = [r["results"][method] for _, _, r in runs]
        return (float(np.mean([r["best_weak_accuracy"] for r in rows])),
                -float(np.mean([r["best_weak_loss"] for r in rows])))
    candidates = [m for m in CANDIDATES if m in methods]
    if not candidates or not all(m in methods for m in CONTROLS):
        raise ValueError("Screen must include candidates and all prespecified controls")
    candidate = max(candidates, key=score)
    # A candidate must beat both B and the random gate on the weak-validation proxy.
    if score(candidate) <= max(score("B"), score("Drand50")):
        candidate = None
    selected = list(CONTROLS)
    if candidate:
        selected.insert(-1, candidate)
        if candidate == "Crank":
            selected.insert(-1, "CrankRandom")
    protocol = {k:v for k,v in runs[0][1]["config"].items() if k != "methods"}
    write_json(out, dict(candidate=candidate, methods=selected, protocol=protocol,
                         screen_seeds=[m["student_seed"] for _,m,_ in runs],
                         screen_inputs={str(p): sha256(p/"results.json") for p,_,_ in runs},
                         synthetic=runs[0][1]["input"]["synthetic"],
                         code_sha256={p.name:sha256(p) for p in Path(__file__).parent.glob("*.py")},
                         selection_rule="mean best weak-val accuracy; tie: lower weak CE; exceed B and Drand50",
                         scores={m:score(m) for m in candidates+( ["A", "B", "Drand50"] )},
                         exploratory_history="Methods motivated partly by pilot test results; confirm held-out seeds remain exploratory on the same CIFAR test benchmark."))
    config_path = out.with_name(out.stem + "_config.json")
    write_json(config_path, dict(**protocol, methods=selected))
    return candidate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print("Promoted candidate:", freeze(args.runs, args.out))


if __name__ == "__main__":
    main()

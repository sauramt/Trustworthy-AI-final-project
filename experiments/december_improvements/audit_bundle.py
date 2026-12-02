"""Inventory an extracted HPC bundle; successful Slurm exit alone is insufficient."""
import argparse
import json
from pathlib import Path

import numpy as np

from .run import sha256, write_json
from .verify import verify


def audit(root):
    selection=json.loads((root/"analysis/selection.json").read_text())
    expected={**{f"screen_seed{s}":("screen",s) for s in (0,1)},
              **{f"confirm_seed{s}":("confirm",s) for s in range(2,7)},
              **{f"student_variation_seed{s}":("screen",s) for s in range(2,7)}}
    records=[]
    for name,(stage,seed) in expected.items():
        path=root/"runs"/name
        manifest=json.loads((path/"manifest.json").read_text())
        result=json.loads((path/"results.json").read_text())
        if manifest["stage"]!=stage or manifest["student_seed"]!=seed:
            raise ValueError(f"Run identity mismatch: {name}")
        methods=manifest["config"]["methods"]
        if set(result["results"])!=set(methods):raise ValueError(f"Incomplete methods: {name}")
        if stage=="confirm":
            if methods!=selection["methods"]:raise ValueError("Confirm methods differ from selection")
            if manifest["selection_sha256"]!=sha256(root/"analysis/selection.json"):
                raise ValueError("Confirm selection hash differs")
        for source,digest in manifest["code_sha256"].items():
            if sha256(root/"src/experiments/december_improvements"/source)!=digest:
                raise ValueError(f"Source hash mismatch: {name}/{source}")
        split=result["split"]
        for method in methods:
            for suffix in (".pt","_epochs.csv","_alpha.json",f"_{split}.npz",f"_{split}_probabilities.npz"):
                file=path/f"{method}{suffix}"
                if not file.is_file() or not file.stat().st_size:raise ValueError(f"Missing/empty artifact: {file}")
            history=np.atleast_1d(np.genfromtxt(path/f"{method}_epochs.csv",delimiter=",",names=True))
            if len(history)!=manifest["config"]["epochs"]:
                raise ValueError(f"Incomplete epoch log: {name}/{method}")
            with np.load(path/f"{method}_{split}.npz",allow_pickle=False) as z:
                expected_n=10000 if split=="test" else 5000
                if len(z["y_true"])!=expected_n:raise ValueError(f"Wrong population: {name}/{method}")
        records.append(verify(path))
    if set(p.name for p in (root/"runs").iterdir() if p.is_dir())!=set(expected):
        raise ValueError("Unexpected run directories; inventory them before aggregation")
    features=root/"cache/features.npz"
    feature_sha=sha256(features)
    for seed in range(7):
        folder=root/f"cache/seed{seed}"
        metadata=json.loads((folder/"provenance.json").read_text())
        if metadata["features_sha256"]!=feature_sha:raise ValueError("Feature hash mismatch")
        if metadata["teacher_checkpoint_sha256"]!=sha256(folder/"teacher.pt"):
            raise ValueError("Teacher checkpoint hash mismatch")
        if metadata["split_sha256"]!=sha256(folder/"split.npz"):raise ValueError("Split hash mismatch")
        with np.load(folder/"split.npz",allow_pickle=False) as z:
            parts=[z[k] for k in ("teacher","student","val")]
            if [len(a) for a in parts]!=[20000,25000,5000] or len(np.unique(np.concatenate(parts)))!=50000:
                raise ValueError("Invalid/disjointness failure in split")
    return dict(status="passed",runs=records,completed_runs=len(records),
                completed_heads=sum(r["methods_verified"] for r in records),
                screening_seeds=[0,1],confirm_seeds=list(range(2,7)),student_variation_seeds=list(range(2,7)),
                selected_candidate=selection["candidate"],feature_sha256=feature_sha,
                checkpoints=sum(r["methods_verified"] for r in records),
                per_image_sidecars=sum(r["methods_verified"] for r in records),
                full_probability_sidecars=sum(r["methods_verified"] for r in records),
                complete_epoch_logs=sum(r["methods_verified"] for r in records))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    result=audit(args.root)
    write_json(args.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!="runs"},indent=2))


if __name__=="__main__":main()

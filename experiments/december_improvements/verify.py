"""Recompute saved run metrics from actual sidecars/probabilities and audit selection."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.predictions import load_predictions
from .core import metrics
from .calibration_compat import calibration
from .checkpoint_rules import choose_epoch
from .run import sha256


def verify(path):
    manifest=json.loads((path/"manifest.json").read_text())
    result=json.loads((path/"results.json").read_text())
    split=result["split"]
    reference=None
    for method,row in result["results"].items():
        arrays,metadata=load_predictions(path/f"{method}_{split}.npz")
        with np.load(path/f"{method}_{split}_probabilities.npz",allow_pickle=False) as z:
            probabilities={k:z[k] for k in z.files}
        p=probabilities["probabilities"]
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        mc=probabilities["mc_probabilities"]
        if p.shape!=mc.shape or p.shape!=(len(arrays["y_true"]),10):
            raise ValueError(f"Wrong probability shape: {method}")
        if not np.isfinite(mc).all() or (mc<0).any() or (mc>1).any():
            raise ValueError(f"Invalid MC probabilities: {method}")
        np.testing.assert_allclose(mc.sum(1),1,atol=1e-6)
        mc_entropy=-(mc*np.log(np.maximum(mc,1e-12))).sum(1)
        np.testing.assert_allclose(mc_entropy/np.log(10),arrays["uncertainty_mc"],atol=2e-6)
        if (arrays["uncertainty_model"]>mc_entropy+2e-6).any():
            raise ValueError(f"MI exceeds predictive entropy: {method}")
        np.testing.assert_array_equal(p.argmax(1),arrays["prediction"])
        np.testing.assert_allclose(p.max(1),arrays["confidence"],atol=1e-7)
        for score in ("uncertainty_mc","uncertainty_model"):
            np.testing.assert_array_equal(probabilities[score],arrays[score])
        recomputed=metrics(probabilities,arrays["y_true"],arrays["teacher_pred"])
        _,recomputed["ece"]=calibration(arrays["confidence"],arrays["prediction"]==arrays["y_true"],manifest["numpy"])
        for key,value in recomputed.items():
            if row[key] is None:
                if np.isfinite(value):raise ValueError(f"Unexpected undefined metric: {method}/{key}")
            else:
                # NumPy 1.26/x86 (cluster) versus 2.0/ARM (local) float32 log/
                # reduction can differ by a few ULPs; discrete/rank metrics stay strict.
                tolerance=2e-6 if key in ("nll","ece") else 1e-10
                np.testing.assert_allclose(row[key],value,atol=tolerance,rtol=tolerance,err_msg=f"{method}/{key}")
        h=np.genfromtxt(path/f"{method}_epochs.csv",delimiter=",",names=True)
        h=np.atleast_1d(h)
        best=choose_epoch(h,manifest.get("n_validation",5000),manifest.get("checkpoint_rule","maxweak"))
        if best+1 != row["best_epoch"]:raise ValueError(f"Checkpoint selection mismatch: {method}")
        if metadata["checkpoint"] != sha256(path/f"{method}.pt"):
            raise ValueError(f"Checkpoint hash mismatch: {method}")
        aligned=tuple(arrays[k] for k in ("sample_id","y_true","teacher_pred"))
        if reference is not None:
            for a,b in zip(aligned,reference):np.testing.assert_array_equal(a,b)
        reference=aligned
        teacher_accuracy=float((arrays["y_true"]==arrays["teacher_pred"]).mean())
        np.testing.assert_allclose(result["teacher_accuracy"],teacher_accuracy,atol=1e-12)
        gap=result["results"].get("ceiling",{}).get("accuracy",float("nan"))-teacher_accuracy
        pgr=(row["accuracy"]-teacher_accuracy)/gap if gap>0 else float("nan")
        if row["pgr"] is not None:np.testing.assert_allclose(row["pgr"],pgr,atol=1e-12)
    return dict(path=str(path),seed=manifest["student_seed"],split=split,
                methods_verified=len(result["results"]),status="passed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path,nargs="+")
    args=p.parse_args()
    for path in args.runs:print(json.dumps(verify(path)))


if __name__ == "__main__":
    main()

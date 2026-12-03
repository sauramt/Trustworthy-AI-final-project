"""Post-run CPU audit; never trains/selects a model or alters original artifacts.

Run separately from the immutable training snapshot. MC uncertainty is verified
from saved arrays by verify(); CPU dropout draws need not equal CUDA draws.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pilot.pilot import Head, stratified_split
from experiments.december_improvements.checkpoint_rules import choose_epoch
from experiments.december_improvements.run import sha256, write_json
from experiments.december_improvements.verify import verify


def audit(study, features, out):
    protocol=json.loads((study/"protocol.json").read_text())
    identity=json.loads((study/"identity.json").read_text())
    if not (study/"COMPLETE.json").is_file():raise ValueError("Incomplete cohort")
    if sha256(features)!=identity["features_sha256"]:raise ValueError("Changed feature cache")
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    with np.load(features,allow_pickle=False) as z:
        train_x,test_x,train_y=z["train_x"],z["test_x"],z["train_y"]
    records=[]
    for block in protocol["realizations"]:
        cache=study/"cache"/f"split{block['split_seed']}"
        run=study/"runs"/f"seed{block['student_seed']}"
        expected=stratified_split(train_y,protocol["partition_sizes"],block["split_seed"])
        with np.load(cache/"split.npz") as z:
            for name,indices in zip(("teacher","student","val"),expected):
                np.testing.assert_array_equal(z[name],indices)
        mu=train_x[expected[1]].mean(0);sd=train_x[expected[1]].std(0)+1e-6
        x=torch.as_tensor((test_x-mu)/sd,dtype=torch.float32)
        manifest=json.loads((run/"manifest.json").read_text())
        results=json.loads((run/"results.json").read_text())
        verify(run)
        for method in protocol["methods"]:
            checkpoint=torch.load(run/f"{method}.pt",map_location="cpu",weights_only=False)
            np.testing.assert_array_equal(checkpoint["normalization_mean"],mu)
            np.testing.assert_array_equal(checkpoint["normalization_std"],sd)
            if checkpoint["config"]!=manifest["config"]:raise ValueError("Changed saved config")
            history=np.atleast_1d(np.genfromtxt(run/f"{method}_epochs.csv",delimiter=",",names=True))
            if len(history)!=protocol["epochs"]:raise ValueError("Missing training epochs")
            epoch=choose_epoch(history,5000,"early_1se")+1
            if epoch!=checkpoint["best_epoch"] or epoch!=results["results"][method]["best_epoch"]:
                raise ValueError("Saved checkpoint epoch differs from frozen selector")
            for index in range(1,protocol["epochs"]+1):
                state=torch.load(run/"epochs"/method/f"epoch{index:02d}.pt",map_location="cpu",weights_only=True)
                if not all(torch.isfinite(v).all() for v in state.values()):raise ValueError("Nonfinite epoch weights")
                if index==epoch:
                    for key,value in state.items():
                        if not torch.equal(value,checkpoint["state_dict"][key]):raise ValueError("Selected weights differ")
            model=Head(x.shape[1],dropout=protocol["dropout"]);model.load_state_dict(checkpoint["state_dict"]);model.eval()
            with torch.inference_mode():
                actual=torch.cat([model(b).softmax(1) for b in x.split(512)]).numpy()
            with np.load(run/f"{method}_test_probabilities.npz",allow_pickle=False) as z:exported=z["probabilities"]
            np.testing.assert_allclose(actual,exported,atol=2e-5,rtol=2e-5)
            np.testing.assert_array_equal(actual.argmax(1),exported.argmax(1))
            record=dict(split_seed=block["split_seed"],teacher_seed=block["teacher_seed"],
                        student_seed=block["student_seed"],method=method,selected_epoch=epoch,
                        saved_epochs=protocol["epochs"],max_probability_absolute_difference=float(np.abs(actual-exported).max()),
                        predicted_classes_match=True,checkpoint_sha256=sha256(run/f"{method}.pt"))
            records.append(record);print(json.dumps(record),flush=True)
    write_json(out,dict(status="passed",models_verified=len(records),epoch_checkpoints_verified=len(records)*protocol["epochs"],
                       independent_splits_verified=5,feature_sha256=identity["features_sha256"],records=records,
                       audit_sha256=sha256(Path(__file__)),torch=torch.__version__,numpy=np.__version__,
                       policy="CPU deterministic checkpoint inference versus CUDA exports, tolerance 2e-5; exact class agreement. Saved MC metrics independently recomputed; no CPU/CUDA MC draw equivalence assumed."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--study",type=Path,required=True)
    p.add_argument("--features",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();audit(a.study,a.features,a.out)

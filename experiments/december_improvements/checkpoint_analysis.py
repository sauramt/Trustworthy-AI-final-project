"""Audit shared trajectories and compare checkpoint policies within seed/method."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import csv_write,mean_sd,save_figure
from .run import sha256,write_json
from .verify import verify


def analyze(root,out):
    out.mkdir(parents=True,exist_ok=False)
    source_protocol=root/"src/experiments/december_improvements/configs/checkpoint_study.json"
    protocol=json.loads(source_protocol.read_text())
    records=[];diffs=[];epoch_rows=[]
    for seed in protocol["student_seeds"]:
        paths={rule:root/f"runs/{rule}_seed{seed}" for rule in protocol["rules"]}
        loaded={rule:json.loads((p/"results.json").read_text()) for rule,p in paths.items()}
        for rule,path in paths.items():
            manifest=json.loads((path/"manifest.json").read_text())
            if manifest["frozen_protocol_sha256"]!=sha256(source_protocol):raise ValueError("Frozen source protocol hash mismatch")
            if json.loads((path/"protocol.json").read_text())!=protocol:
                raise ValueError("Rendered per-run protocol content differs")
            for source,digest in manifest["code_sha256"].items():
                if sha256(root/"src/experiments/december_improvements"/source)!=digest:raise ValueError("Source mismatch")
            records.append(verify(path))
        for method in protocol["methods"]:
            for suffix in ("_epochs.csv","_alpha.json"):
                if sha256(paths["maxweak"]/f"{method}{suffix}")!=sha256(paths["early_1se"]/f"{method}{suffix}"):
                    raise ValueError("Policies do not share the same optimization trace")
            a,b=loaded["early_1se"]["results"][method],loaded["maxweak"]["results"][method]
            if a["best_epoch"]==b["best_epoch"]:
                with np.load(paths["maxweak"]/f"{method}_test_probabilities.npz") as x,np.load(paths["early_1se"]/f"{method}_test_probabilities.npz") as y:
                    for key in x.files:np.testing.assert_array_equal(x[key],y[key])
            for metric in a:
                difference=a[metric]-b[metric] if a[metric] is not None and b[metric] is not None else None
                diffs.append(dict(seed=seed,method=method,metric=metric,early_minus_max=difference))
            epoch_rows.append(dict(seed=seed,method=method,maxweak_epoch=b["best_epoch"],early_epoch=a["best_epoch"]))
    csv_write(out/"paired_policy_per_seed.csv",diffs);csv_write(out/"selected_epochs.csv",epoch_rows)
    summary=[]
    for method in protocol["methods"]:
        metrics=list(dict.fromkeys(r["metric"] for r in diffs if r["method"]==method))
        for metric in metrics:
            values=[r["early_minus_max"] for r in diffs if r["method"]==method and r["metric"]==metric]
            mean,sd,n=mean_sd(values)
            summary.append(dict(method=method,metric=metric,mean_difference=mean,sample_sd=sd,n=n,
                                positive=sum(v>0 for v in values if v is not None),
                                negative=sum(v<0 for v in values if v is not None),
                                ties=sum(v==0 for v in values if v is not None)))
    csv_write(out/"paired_policy_summary.csv",summary)
    focus=[m for m in protocol["methods"] if m!="ceiling"]
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for ax,metric,label in zip(axes,("accuracy","ece","auroc_errors_mc"),("Accuracy difference ↑","ECE difference ↓","MC error AUROC difference ↑")):
        for i,method in enumerate(focus):
            values=np.array([r["early_minus_max"] for r in diffs if r["method"]==method and r["metric"]==metric])
            ax.errorbar(i,values.mean(),yerr=values.std(ddof=1),fmt="o",capsize=4)
            ax.scatter(i+np.linspace(-.12,.12,len(values)),values,s=15,color="gray")
        ax.axhline(0,ls="--",color="gray");ax.set_xticks(range(len(focus)),focus,rotation=35)
        ax.set_ylabel(label);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Early weak-validation tolerance minus maximal weak accuracy\nSame optimized trajectory; five cached teacher/split blocks, fresh student seeds; mean ± sample SD",fontsize=10)
    save_figure(fig,out/"paired_checkpoint_effects")
    write_json(out/"inventory.json",dict(status="passed",optimization_runs=len(protocol["methods"])*len(protocol["student_seeds"]),
                                         selected_model_evaluations=len(protocol["rules"])*len(protocol["methods"])*len(protocol["student_seeds"]),
                                         verified_records=records,shared_traces_verified=True,
                                         protocol_sha256=sha256(source_protocol),
                                         analysis_sha256=sha256(Path(__file__))))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();analyze(a.root,a.out)


if __name__=="__main__":main()

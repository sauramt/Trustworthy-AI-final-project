"""Selected validation diagnostics, paired tables and trajectory interpretation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import csv_write,mean_sd,save_figure
from .run import sha256,write_json

METRICS=("accuracy","validation_weak_accuracy","validation_true_accuracy_diagnostic","ece","auroc_errors_mc",
         "auroc_copied_mc","pgr","acc@80_mc","acc@90_mc","aurc_mc","nll","brier")


def analyze(paths,out):
    out.mkdir(parents=True,exist_ok=False)
    rows=[];histories={}
    manifests=[]
    for path in sorted(paths):
        manifest=json.loads((path/"manifest.json").read_text());manifests.append(manifest)
        result=json.loads((path/"results.json").read_text())
        for method,metric in result["results"].items():
            h=np.atleast_1d(np.genfromtxt(path/f"{method}_epochs.csv",delimiter=",",names=True))
            chosen=metric["best_epoch"]-1
            warm=int(manifest["config"]["epochs"]*manifest["config"]["warmup"])
            r=dict(seed=manifest["student_seed"],method=method,split=result["split"],**metric,
                   validation_weak_accuracy=float(h["val_weak_accuracy"][chosen]),
                   validation_true_accuracy_diagnostic=float(h["val_true_accuracy_diagnostic"][chosen]),
                   validation_true_loss_diagnostic=float(h["val_true_loss_diagnostic"][chosen]),
                   diagnostic_peak_validation_accuracy=float(h["val_true_accuracy_diagnostic"].max()),
                   diagnostic_selection_gap=float(h["val_true_accuracy_diagnostic"].max()-h["val_true_accuracy_diagnostic"][chosen]),
                   mean_alpha_upto_selected_epoch=float(h["mean_alpha"][:chosen+1].mean()),
                   selected_epoch_mean_alpha=float(h["mean_alpha"][chosen]),
                   final_validation_true_accuracy_diagnostic=float(h["val_true_accuracy_diagnostic"][-1]))
            if method.startswith("D"):
                post=h[warm:]
                for group in ("hard","soft"):
                    count=post[f"{group}_n"].sum()
                    r[f"{group}_teacher_error_postwarmup"]=float(post[f"{group}_err"].sum()/count) if count else None
                    r[f"{group}_agreement_postwarmup"]=float(post[f"{group}_agree_n"].sum()/count) if count else None
                    r[f"{group}_self_gradient_postwarmup"]=float((post[f"{group}_mean_self_gradient"]*post[f"{group}_n"]).sum()/count) if count else None
                    upto=h[:chosen+1];selected_count=upto[f"{group}_n"].sum()
                    r[f"{group}_teacher_error_upto_selected"]=float(upto[f"{group}_err"].sum()/selected_count) if selected_count else None
            rows.append(r);histories.setdefault(method,[]).append(h)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    csv_write(out/"per_seed.csv",[{k:r.get(k) for k in fields} for r in rows])
    methods=list(dict.fromkeys(r["method"] for r in rows))
    summary=[]
    for method in methods:
        for metric in fields:
            if metric in ("seed","method","split"):continue
            mean,sd,n=mean_sd([r.get(metric) for r in rows if r["method"]==method])
            summary.append(dict(method=method,metric=metric,mean=mean,sample_sd=sd,n=n))
    csv_write(out/"summary.csv",summary)
    lookup={(r["method"],r["metric"]):r for r in summary}
    split=rows[0]["split"]
    lines=[f"# Completed CIFAR-10 cohort: {split}","",f"n={len(paths)} paired runs. Mean ± sample SD (ddof=1).",
           "Validation true accuracy is diagnostic at the checkpoint selected by weak labels; ceiling uses gold labels.","",
           "| Method | "+" | ".join(METRICS)+" |","|---|"+"---|"*len(METRICS)]
    for method in methods:
        cells=[]
        for metric in METRICS:
            r=lookup[method,metric]
            cells.append(f"{r['mean']:.4f} ± {r['sample_sd']:.4f}" if r["sample_sd"] is not None else "unavailable")
        lines.append("| "+method+" | "+" | ".join(cells)+" |")
    (out/"SUMMARY_WITH_VALIDATION.md").write_text("\n".join(lines)+"\n")
    focus=[m for m in ("A","B","C","D50","Drand50","Dent50") if m in methods]
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for ax,field in zip(axes.flat,("val_weak_accuracy","val_true_accuracy_diagnostic","val_weak_loss","val_true_loss_diagnostic")):
        for index,method in enumerate(focus):
            values=np.stack([h[field] for h in histories[method]])
            mean=values.mean(0);sd=values.std(0,ddof=1)
            epoch=np.arange(1,len(mean)+1)
            line,=ax.plot(epoch,mean,label=method)
            ax.fill_between(epoch,mean-sd,mean+sd,color=line.get_color(),alpha=.10)
        ax.set(title=field,xlabel="Epoch");ax.grid(alpha=.2)
    axes[0,0].legend(ncol=3)
    fig.suptitle(f"CIFAR-10 {split} cohort; mean ± sample SD over {len(paths)} runs\nGold validation curves are diagnostics, never checkpoint-selection targets")
    save_figure(fig,out/"weak_vs_gold_validation")
    write_json(out/"provenance.json",dict(analysis_sha256=sha256(Path(__file__)),
                                         inputs={str(p):sha256(p/"results.json") for p in paths},
                                         std_ddof=1,diagnostic_policy="Gold validation rows read only after completed training and selection"))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("runs",type=Path,nargs="+");p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();analyze(args.runs,args.out)


if __name__=="__main__":main()

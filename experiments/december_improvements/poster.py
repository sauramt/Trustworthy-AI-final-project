"""Render an evidence-labeled draft poster; optional completed real test cohort."""
import argparse
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import load_runs

ROOT=Path(__file__).resolve().parents[2]
NAVY="#12304a"
BLUE="#176c9c"
ORANGE="#d88526"


def card(fig,x,y,w,h,title,body,width=54):
    ax=fig.add_axes([x,y,w,h])
    ax.set_facecolor("#f2f5f7")
    ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    ax.text(.04,.96,title,va="top",fontweight="bold",fontsize=16,color=NAVY,transform=ax.transAxes)
    lines=[]
    for line in body.split("\n"):
        lines.extend(textwrap.wrap(line,width) if line else [""])
    fontsize=min(12,h*fig.get_figheight()*72*.76/(max(1,len(lines))*1.4))
    ax.text(.04,.84,"\n".join(lines),va="top",fontsize=fontsize,linespacing=1.4,transform=ax.transAxes)
    return ax


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",type=Path,nargs="+")
    p.add_argument("--checkpoint-root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    historical=[json.loads(f.read_text()) for f in sorted((ROOT/"pilot/results").glob("results_seed[012]_T3.json"))]
    source=historical
    label="Historical CIFAR-10 test pilot: 3 seeds"
    if args.cohort:
        cohort=load_runs(args.cohort)
        if len(cohort)<5 or any(m["input"]["synthetic"] or r["split"]!="test" for _,m,r in cohort):
            raise ValueError("Poster's new-results panel requires at least five completed REAL test runs")
        source=[r for _,_,r in cohort]
        label=f"Maximal weak accuracy: {len(cohort)} paired test runs"
    args.out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":12})
    fig=plt.figure(figsize=(18,12.7),facecolor="white")
    banner=fig.add_axes([0,.88,1,.12]);banner.set_facecolor(NAVY)
    banner.set_xticks([]);banner.set_yticks([])
    banner.text(.025,.64,"When Does Uncertainty Help Weak-to-Strong Learning?",fontsize=27,color="white",fontweight="bold")
    banner.text(.025,.20,"Group 3  |  NYCU Trustworthy AI  |  December 16 discussion draft  |  Evidence status explicitly labeled",fontsize=13,color="white")
    card(fig,.025,.56,.29,.29,"Question and setup",
         "Can uncertainty during weak-label training improve accuracy and reliability beyond confidence-loss and random-gate controls?\n\n"
         "CIFAR-10: 20k teacher / 25k student / 5k validation; 10k held-out test.\n"
         "Weak CNN → frozen DINO ViT-S/16 → MLP.\n"
         "The student trains and selects checkpoints using weak labels; gold validation metrics are diagnostics.")
    card(fig,.025,.23,.29,.30,"Controlled interventions",
         "A: weak-label CE only.\nB: fixed alpha, hard single-pass self-target.\nC: uncertainty-adaptive alpha.\n\n"
         "D0 / D100: all soft / all hard MC targets.\nD50: lowest-MI half hardened.\nDrand50: random half hardened.\n"
         "Dent50: predictive-entropy gate.\nDagree50: confident disagreements first.\n\n"
         "Mean-matched nonlinear/rank alpha and shuffled-allocation controls isolate allocation from its average weight.")
    card(fig,.025,.055,.29,.15,"Reliability endpoints",
         "Accuracy, PGR, 15-bin ECE, error/copy AUROC, 80/90% coverage, and actual risk–coverage/AURC.\n"
         "Report paired effects and sample SD; never infer curves from aggregate pilot metrics.")
    order=("A","B","C","Cmean","D0","D100","D50","Drand50","Dent50") if args.cohort else ("A","B","C","D50","Drand50")
    methods=[m for m in order if m in source[0]["results"]]
    # The historical plot shows the prespecified principal methods; full tables retain all controls.
    if not args.cohort:methods=methods[:5]
    ax=fig.add_axes([.38,.59,.27,.23])
    means=[]
    for index,method in enumerate(methods):
        values=np.array([r["results"][method]["accuracy"] for r in source])*100
        means.append(values.mean())
        ax.errorbar(index,values.mean(),yerr=values.std(ddof=1),fmt="o",capsize=5,color=BLUE)
        ax.scatter(index+np.linspace(-.12,.12,len(values)),values,s=14,color="gray",alpha=.7)
    ax.set_xticks(range(len(methods)),methods,rotation=40,ha="right",fontsize=10)
    ax.set(ylabel="Test accuracy (%)",title=label)
    ax.grid(axis="y",alpha=.2)
    ax.text(.5,-.30,"Points = seeds; bars = mean ± sample SD\nSD is not a confidence interval",ha="center",fontsize=11,transform=ax.transAxes)
    ax=fig.add_axes([.355,.325,.31,.17]);ax.axis("off")
    cells=[]
    for method in methods:
        cells.append([method]+[f"{np.mean(v):.3f} ± {np.std(v,ddof=1):.3f}" for v in
                               ([r["results"][method][metric] for r in source] for metric in ("ece","auroc_errors_mc"))])
    table=ax.table(cellText=cells,colLabels=["Method","ECE ↓","MC error AUROC ↑"],loc="center",cellLoc="center")
    table.auto_set_font_size(False);table.set_fontsize(10.5);table.scale(1,1.22)
    ax=fig.add_axes([.39,.075,.25,.19])
    for offset,key,color,name in ((-.17,"teacher_err_hardened",BLUE,"Hard visits"),(.17,"teacher_err_soft",ORANGE,"Soft visits")):
        if args.cohort:
            rows=[]
            for method in ("D50","Drand50"):
                values=[]
                for path in args.cohort:
                    h=np.genfromtxt(path/f"{method}_epochs.csv",delimiter=",",names=True)[4:]
                    group="hard" if key=="teacher_err_hardened" else "soft"
                    values.append(h[f"{group}_err"].sum()/h[f"{group}_n"].sum())
                rows.append(values)
            values=np.array(rows)
        else:
            values=np.array([[r["results"][method][key] for r in historical] for method in ("D50","Drand50")])
        ax.bar(np.arange(2)+offset,values.mean(1),width=.3,yerr=values.std(1,ddof=1),capsize=4,color=color,label=name)
    gate_title=f"New gate diagnostic (n={len(source)})" if args.cohort else "Historical gate diagnostic (n=3)"
    ax.set(xticks=[0,1],xticklabels=["D50","Drand50"],ylabel="Teacher-label error rate",ylim=(0,.75),title=gate_title)
    ax.legend(fontsize=10);ax.grid(axis="y",alpha=.2)
    ax.text(.5,-.20,"Repeated post-warm-up training visits",ha="center",fontsize=10,transform=ax.transAxes)
    card(fig,.70,.56,.275,.29,"Mechanism we test",
         "For hard B/C targets, teacher–student agreement makes both CE terms identical: alpha cancels from loss and gradient.\n\n"
         "D keeps weak-label CE at weight 0.5 on both gate subsets. It changes self-target hardening; it does not filter teacher labels.\n\n"
         "Cleaner selected labels therefore need not identify the most useful corrective gradients.",width=49)
    status=("Dent50 improves error AUROC and ECE versus B/random in all five original evaluation seeds, but accuracy superiority is not established. "
            "The study was selected using weak validation; test history remains exploratory." if args.cohort else
            "New CIFAR pipeline 854018 is in progress (one GPU, two-hour cap). Its panels are not presented as completed results. "
            "Two validation screens freeze at most one candidate, then five fresh paired seeds evaluate it.")
    if args.checkpoint_root:
        r=args.checkpoint_root
        old=[json.loads((r/f"runs/maxweak_seed{s}/results.json").read_text())["results"] for s in range(7,12)]
        early=[json.loads((r/f"runs/early_1se_seed{s}/results.json").read_text())["results"] for s in range(7,12)]
        b=np.array([x["B"]["accuracy"] for x in early]);a=np.array([x["A"]["accuracy"] for x in early])
        delta=np.array([x["B"]["accuracy"]-y["B"]["accuracy"] for x,y in zip(early,old)])
        status=(f"Earlier weak-only selection: B reaches {100*b.mean():.2f} ± {100*b.std(ddof=1):.2f}% accuracy.\n"
                f"Paired gains: +{100*delta.mean():.2f} ± {100*delta.std(ddof=1):.2f} pp from checkpoint choice; "
                f"+{100*(b-a).mean():.2f} ± {100*(b-a).std(ddof=1):.2f} pp over matched A.\n\n"
                "B beats the gates in accuracy. Their calibration advantage weakens with matched selection.\n\n"
                "Five fresh student seeds reuse five teacher/split blocks; exploratory follow-up.")
    card(fig,.70,.295,.275,.235,"Checkpoint choice matters",status,width=49)
    card(fig,.70,.055,.275,.215,"Limits and defensible claim",
         "Uncertainty gating can improve error ranking without improving accuracy. Its reliability effects depend on checkpoint policy; there is no universal winner.\n\n"
         "One teacher strength; frozen-feature head uncertainty; weak-validation bias; small seed count. A label-free agreement gate is not a reproduction of supervised Trust Functions.",width=49)
    fig.text(.025,.015,"Reproduction and full evidence: github.com/sauramt/Trustworthy-AI-final-project  •  experiments/december_improvements",fontsize=11,color=NAVY)
    fig.savefig(args.out/"POSTER_DRAFT.pdf",bbox_inches="tight")
    fig.savefig(args.out/"POSTER_DRAFT.png",dpi=120,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":main()

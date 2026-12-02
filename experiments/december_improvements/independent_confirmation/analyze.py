"""Verify and report the five independent blocks without pooling prior results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..analyze import DISPLAY, LOWER, csv_write, load_runs, save_figure, summarize
from ..run import sha256, write_json
from ..study_analysis import analyze as validation_analysis
from ..verify import verify
from .common import validate_protocol


def analyze(root, out, protocol_path):
    protocol=validate_protocol(json.loads(protocol_path.read_text()))
    if not (root/"COMPLETE.json").exists():
        raise ValueError("All five independent realizations must complete before final analysis")
    paths=[root/"runs"/f"seed{b['student_seed']}" for b in protocol["realizations"]]
    teachers=[];splits=[];inventory=[]
    identity=json.loads((root/"identity.json").read_text())
    if identity["protocol_sha256"]!=sha256(protocol_path):raise ValueError("Study protocol hash changed")
    for block,path in zip(protocol["realizations"],paths):
        m=json.loads((path/"manifest.json").read_text())
        if m["cohort"]!="independent_confirmation_v1" or m["checkpoint_rule"]!="early_1se":
            raise ValueError("Mixed cohort or checkpoint policy")
        if m["study_code_sha256"]!=identity["source_sha256"]:raise ValueError("Source hashes differ across blocks")
        if m["frozen_protocol_sha256"]!=sha256(protocol_path):raise ValueError("Per-run protocol hash changed")
        for key in ("split_seed","teacher_seed"):
            if m["input"][key]!=block[key]:raise ValueError("Wrong teacher/split realization")
        teacher=root/"cache"/f"split{block['split_seed']}"
        provenance=json.loads((teacher/"provenance.json").read_text())
        if provenance["features_sha256"]!=identity["features_sha256"]:raise ValueError("Wrong shared DINO features")
        for name,digest in provenance["artifacts_sha256"].items():
            if sha256(teacher/name)!=digest:raise ValueError(f"Changed teacher artifact {name}")
        if sha256(teacher/"split.npz")!=provenance["split_sha256"] or provenance["split_sha256"]!=m["input"]["split_sha256"]:
            raise ValueError("Split provenance changed")
        if sha256(teacher/"teacher.pt")!=m["input"]["teacher_checkpoint_sha256"]:
            raise ValueError("Teacher checkpoint provenance changed")
        with np.load(teacher/"split.npz") as z:
            indices=[z[k] for k in ("teacher","student","val")]
            if [len(x) for x in indices]!=protocol["partition_sizes"]:raise ValueError("Partition sizes changed")
            np.testing.assert_array_equal(np.sort(np.concatenate(indices)),np.arange(50000))
        teachers.append(sha256(teacher/"teacher.pt"));splits.append(sha256(teacher/"split.npz"))
        if sha256(teacher/"cache.npz")!=m["input"]["cache_sha256"]:raise ValueError("Teacher cache identity changed")
        inventory.append(verify(path))
    if len(set(teachers))!=5 or len(set(splits))!=5:raise ValueError("Repeated teacher/split artifacts")
    out.mkdir(parents=True,exist_ok=False)
    runs=load_runs(paths)
    summarize(runs,out/"figures")
    validation_analysis(paths,out/"validation")
    # Use actual saved retained-prefix curves, not aggregate accuracy interpolation.
    coverage=np.genfromtxt(out/"figures/coverage.csv",delimiter=",",names=True,dtype=None,encoding="utf-8")
    fig,ax=plt.subplots(figsize=(8,5))
    risk_rows=[]
    for method in protocol["methods"]:
        rows=coverage[coverage["method"]==method]
        if not len(rows):continue # supervised ceiling excluded from competitor plots
        mean=1-rows["mean_accuracy"];sd=rows["sample_sd"]
        line,=ax.plot(rows["coverage"],mean,label=method)
        ax.fill_between(rows["coverage"],mean-sd,mean+sd,color=line.get_color(),alpha=.10)
        risk_rows.extend(dict(method=method,coverage=float(c),mean_risk=float(r),sample_sd=float(s))
                         for c,r,s in zip(rows["coverage"],mean,sd))
    ax.set(xlabel="Fraction retained",ylabel="Error rate",title="Independent teacher/split confirmation\nMC entropy risk–coverage; mean ± sample SD, n=5")
    ax.legend();ax.grid(alpha=.2);save_figure(fig,out/"figures/risk_coverage")
    csv_write(out/"figures/risk_coverage.csv",risk_rows)
    pairs=[]
    for method in protocol["methods"]:
        if method=="ceiling":continue
        for baseline in ("A","B","Drand50"):
            if method==baseline:continue
            for metric in DISPLAY:
                values=np.array([r["results"][method][metric]-r["results"][baseline][metric] for _,_,r in runs])
                pairs.append(dict(method=method,baseline=baseline,metric=metric,mean_difference=float(values.mean()),
                             sample_sd=float(values.std(ddof=1)),n=5,
                             wins=int((values<0 if metric in LOWER else values>0).sum()),ties=int((values==0).sum())))
    csv_write(out/"paired_summary.csv",pairs)
    lines=["# Independent teacher/split confirmation", "", "Completed: five newly trained teachers and five new disjoint data partitions; 30 heads including the PGR ceiling.",
           "All competitors use the frozen earlier weak-label-only checkpoint rule. No test-based tuning or seed selection.",
           "The canonical test set and DINO features are reused; these are independent training realizations, not an untouched benchmark.","",
           (out/"figures/SUMMARY.md").read_text(),"", "## Paired primary comparisons", "",
           "Differences are method minus baseline, mean ± sample SD across five blocks. Accuracy differences below are percentage points. SD is not a confidence interval.","",
           "| Comparison | Metric | Paired difference | Improving blocks |", "|---|---|---|---|"]
    comparisons=[("B","A","accuracy"),("B","Drand50","accuracy"),("Dent50","B","accuracy"),
                 ("Dent50","Drand50","accuracy"),("Dent50","Drand50","auroc_errors_mc"),
                 ("Dent50","B","auroc_errors_mc"),("Dent50","Drand50","ece"),("Dent50","Drand50","aurc_mc")]
    for method,baseline,metric in comparisons:
        r=next(x for x in pairs if (x["method"],x["baseline"],x["metric"])==(method,baseline,metric))
        scale=100 if metric=="accuracy" else 1
        lines.append(f"| {method} − {baseline} | {metric} | {r['mean_difference']*scale:+.4f} ± {r['sample_sd']*scale:.4f} | {r['wins']}/5 ({r['ties']} ties) |")
    focus=[m for m in protocol["methods"] if m!="ceiling"]
    means={m:{metric:np.mean([r["results"][m][metric] for _,_,r in runs]) for metric in DISPLAY} for m in focus}
    lines += ["", "## Direct answers", ""]
    ba=next(r for r in pairs if (r["method"],r["baseline"],r["metric"])==("B","A","accuracy"))
    lines.append(f"- B outperforms A in accuracy on {ba['wins']}/5 independent blocks ({ba['ties']} ties).")
    for metric in ("accuracy","ece","auroc_errors_mc","aurc_mc"):
        winner=(min if metric in LOWER else max)(focus,key=lambda m:means[m][metric])
        lines.append(f"- Best mean {metric}: {winner}. This is a descriptive ranking, not a newly selected method.")
    lines += ["", "## Interpretation limits", "",
              "Read per-block differences and variability alongside mean rankings. The independent cohort tests robustness to jointly changing teacher/split/student randomness; it cannot separate those variance components. With five realizations and several reliability endpoints, do not infer universal superiority or significance from mean rankings. Historical experiments remain separate.",
              "", "The confidence-loss/gate recipes, model architectures, learning rates, schedules and checkpoint policy were frozen before this cohort. Gold student/validation labels are diagnostic only for competitors. The supervised ceiling alone uses gold training/selection labels to define PGR.",
              "", "Figures: `figures/metrics.pdf`, `figures/training_curves.pdf`, `validation/weak_vs_gold_validation.pdf`, `figures/prediction_curves.pdf`, `figures/risk_coverage.pdf`. All variability is sample SD."]
    (out/"SUMMARY.md").write_text("\n".join(lines)+"\n")
    write_json(out/"VERIFICATION.json",dict(status="passed",realizations=5,teachers=5,models_verified=30,
                 records=inventory,teacher_sha256=teachers,split_sha256=splits,protocol_sha256=sha256(protocol_path),
                 analysis_sha256=sha256(Path(__file__))))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--protocol",type=Path,default=Path(__file__).with_name("protocol.json"))
    a=p.parse_args();analyze(a.root,a.out,a.protocol)


if __name__=="__main__":main()

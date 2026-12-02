"""Post-hoc alpha allocation on fixed synthetic heads; never retrains or selects."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pilot.pilot import Head, synthetic_data
from .analyze import csv_write, mean_sd
from .core import alpha_values, mc_stats, rng_stream
from .run import sha256, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path,nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    rows=[]
    for path in args.runs:
        manifest=json.loads((path/"manifest.json").read_text())
        if not manifest["input"]["synthetic"]:raise ValueError("This diagnostic is explicitly synthetic only")
        checkpoint=torch.load(path/"C.pt",map_location="cpu",weights_only=False)
        data=synthetic_data(manifest["input"]["data_seed"])["student"]
        x=torch.tensor((data[0]-checkpoint["normalization_mean"])/checkpoint["normalization_std"])
        weak=torch.tensor(data[2])
        model=Head(x.shape[1],dropout=manifest["config"]["dropout"])
        model.load_state_dict(checkpoint["state_dict"])
        generator=torch.Generator().manual_seed(20261202)
        allocated={method:[] for method in ("C","Crank","CrankRandom","B")}
        agreements=[]
        for index,start in enumerate(range(0,len(x),256)):
            b=x[start:start+256]
            model.train()
            with torch.no_grad(),rng_stream(manifest["student_seed"],"posthoc_primary",index,torch.device("cpu")):
                own=model(b).argmax(1)
            with rng_stream(manifest["student_seed"],"posthoc_mc",index,torch.device("cpu")):
                _,u,_=mc_stats(model,b,10)
            agreements.extend((own==weak[start:start+256]).numpy())
            for method in allocated:
                allocated[method].extend(alpha_values(method,u,.5,1.,generator).numpy())
        agree=np.array(agreements)
        for method,values in allocated.items():
            values=np.array(values)
            rows.append(dict(seed=manifest["student_seed"],allocation=method,
                             agreement_share=float(agree.mean()),mean_alpha=float(values.mean()),
                             mean_alpha_on_disagreements=float(values[~agree].mean()),
                             mean_alpha_on_agreements=float(values[agree].mean()),
                             teacher_error_on_disagreements=float((data[2][~agree]!=data[1][~agree]).mean()),
                             teacher_error_on_agreements=float((data[2][agree]!=data[1][agree]).mean())))
    csv_write(args.out/"per_seed.csv",rows)
    summary=[]
    for method in allocated:
        for metric in ("agreement_share","mean_alpha","mean_alpha_on_disagreements","mean_alpha_on_agreements",
                       "teacher_error_on_disagreements","teacher_error_on_agreements"):
            mean,sd,n=mean_sd([r[metric] for r in rows if r["allocation"]==method])
            summary.append(dict(allocation=method,metric=metric,mean=mean,sample_sd=sd,n=n))
    csv_write(args.out/"summary.csv",summary)
    write_json(args.out/"provenance.json",dict(dataset="SYNTHETIC; fixed C heads only",
                                               policy="Post-hoc steady-state allocations; no training or method selection",
                                               script_sha256=sha256(Path(__file__)),
                                               checkpoints={str(p):sha256(p/"C.pt") for p in args.runs}))


if __name__ == "__main__":
    main()

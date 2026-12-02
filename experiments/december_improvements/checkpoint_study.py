"""Train once, evaluate two weak-validation selectors on the identical trajectory."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch

from evaluation.predictions import save_predictions
from .checkpoint_rules import choose_epoch
from .core import metrics,predict,train
from .run import load_data,sha256,source_revision,write_json


def run(cache, out, protocol_path, data_seed, student_seed, device):
    protocol=json.loads(protocol_path.read_text())
    cfg={k:protocol[k] for k in ("epochs","batch","lr","dropout","mc_train","mc_test","alpha","warmup","methods")}
    if list(zip(protocol["data_seeds"],protocol["student_seeds"])).count((data_seed,student_seed))!=1:
        raise ValueError("Seed pair is outside frozen protocol")
    data,provenance=load_data(cache,False,data_seed,"screen")
    if provenance.get("split_seed")!=data_seed:raise ValueError("Wrong cached teacher/split")
    mu,sd=data["student"][0].mean(0),data["student"][0].std(0)+1e-6
    features={k:torch.as_tensor((v[0]-mu)/sd,dtype=torch.float32,device=device) for k,v in data.items()}
    labels={k:tuple(torch.as_tensor(a,dtype=torch.long,device=device) for a in v[1:]) for k,v in data.items()}
    paths={rule:out/f"{rule}_seed{student_seed}" for rule in protocol["rules"]}
    for path in paths.values():path.mkdir(parents=True,exist_ok=False)
    results={rule:{} for rule in protocol["rules"]}
    start=time.monotonic()
    for rule,path in paths.items():
        manifest=dict(schema_version=1,stage="confirm",student_seed=student_seed,data_seed=data_seed,
                      config=cfg,input=provenance,checkpoint_rule=rule,n_validation=len(data["val"][1]),
                      frozen_protocol_sha256=sha256(protocol_path),numpy=np.__version__,torch=torch.__version__,
                      code_revision=source_revision(),
                      code_sha256={p.name:sha256(p) for p in Path(__file__).parent.glob("*.py")},
                      shared_optimization_id=f"checkpoint-v1-data{data_seed}-student{student_seed}",
                      supervision="Weak labels train/select all students; ceiling alone uses gold labels",
                      development_history=protocol["development_history"])
        write_json(path/"manifest.json",manifest)
        write_json(path/"protocol.json",protocol)
    test=None
    for method in protocol["methods"]:
        states={}
        def capture(epoch,model,row):
            states[epoch]={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        ceiling=method=="ceiling"
        model,info=train(method,features["student"],labels["student"][0 if ceiling else 1],
                         features["val"],labels["val"][0 if ceiling else 1],cfg,student_seed,
                         true=labels["student"][0],truev=labels["val"][0],epoch_callback=capture)
        epochs={rule:choose_epoch(info["history"],len(data["val"][1]),rule)+1 for rule in protocol["rules"]}
        # Both policy choices are frozen before opening test arrays.
        if test is None:
            all_data,_=load_data(cache,False,data_seed,"confirm")
            test=all_data["test"]
            xt=torch.as_tensor((test[0]-mu)/sd,dtype=torch.float32,device=device)
        for rule,path in paths.items():
            epoch=epochs[rule]
            model.load_state_dict(states[epoch])
            with (path/f"{method}_epochs.csv").open("x",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(info["history"][0]),lineterminator="\n")
                w.writeheader();w.writerows(info["history"])
            checkpoint=path/f"{method}.pt"
            with checkpoint.open("xb") as f:
                torch.save(dict(state_dict=states[epoch],normalization_mean=mu,normalization_std=sd,
                                best_epoch=epoch,student_seed=student_seed,config=cfg),f)
            arrays=predict(model,xt,student_seed,cfg["mc_test"])
            row=metrics(arrays,test[1],test[2])
            h=info["history"][epoch-1]
            row.update(best_epoch=epoch,best_weak_accuracy=h["val_weak_accuracy"],
                       best_weak_loss=h["val_weak_loss"],val_true_accuracy_diagnostic=h["val_true_accuracy_diagnostic"],
                       val_true_loss_diagnostic=h["val_true_loss_diagnostic"],
                       mean_alpha=float(np.mean(info["alpha_trajectory"])))
            write_json(path/f"{method}_alpha.json",info["alpha_trajectory"])
            p=arrays["probabilities"]
            save_predictions(path/f"{method}_test.npz",sample_id=np.arange(len(test[1])),y_true=test[1],teacher_pred=test[2],
                             prediction=p.argmax(1),confidence=p.max(1),uncertainty_mc=arrays["uncertainty_mc"],
                             uncertainty_model=arrays["uncertainty_model"],metadata=dict(method=method,seed=student_seed,
                                 split="test",dataset=provenance["dataset"],mc_test=cfg["mc_test"],checkpoint=sha256(checkpoint),
                                 code_revision=source_revision(),checkpoint_rule=rule,selected_epoch=epoch,input=provenance))
            with (path/f"{method}_test_probabilities.npz").open("xb") as f:np.savez_compressed(f,**arrays)
            results[rule][method]=row
        print(f"data={data_seed} student={student_seed} {method}: selected epochs {epochs}",flush=True)
    teacher_accuracy=float((test[1]==test[2]).mean())
    for rule,path in paths.items():
        gap=results[rule]["ceiling"]["accuracy"]-teacher_accuracy
        for row in results[rule].values():row["pgr"]=(row["accuracy"]-teacher_accuracy)/gap if gap>0 else float("nan")
        write_json(path/"results.json",dict(results=results[rule],teacher_accuracy=teacher_accuracy,split="test",
                                           wall_seconds=time.monotonic()-start,shared_optimization=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--protocol",type=Path,required=True);p.add_argument("--data-seed",type=int,required=True)
    p.add_argument("--student-seed",type=int,required=True);p.add_argument("--device",default="cuda")
    args=p.parse_args();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    run(args.cache,args.out,args.protocol,args.data_seed,args.student_seed,torch.device(args.device))


if __name__=="__main__":main()

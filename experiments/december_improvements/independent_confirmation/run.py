"""Run the locked five-block study, with completed-method and epoch recovery."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from evaluation.predictions import save_predictions
from ..checkpoint_rules import choose_epoch
from ..core import metrics, predict
from ..run import load_data, sha256, source_revision, write_json
from ..verify import verify
from .common import atomic_json, atomic_torch, immutable_json, source_hashes, validate_protocol
from .prepare import prepare
from .training import train_resumable


def run_block(cache, out, protocol_path, block, device):
    protocol=json.loads(protocol_path.read_text())
    cfg={k:protocol[k] for k in ("epochs","batch","lr","dropout","mc_train","mc_test","alpha","warmup","methods")}
    data,provenance=load_data(cache,False,block["split_seed"],"screen")
    for key in ("split_seed","teacher_seed"):
        if provenance.get(key)!=block[key]:raise ValueError(f"Wrong {key} cache")
    mu,sd=data["student"][0].mean(0),data["student"][0].std(0)+1e-6
    features={k:torch.as_tensor((v[0]-mu)/sd,dtype=torch.float32,device=device) for k,v in data.items()}
    labels={k:tuple(torch.as_tensor(a,dtype=torch.long,device=device) for a in v[1:]) for k,v in data.items()}
    out.mkdir(parents=True,exist_ok=True)
    hashes=source_hashes()
    manifest=dict(schema_version=1,stage="confirm",student_seed=block["student_seed"],data_seed=block["split_seed"],
                  teacher_seed=block["teacher_seed"],config=cfg,input=provenance,checkpoint_rule="early_1se",
                  n_validation=len(data["val"][1]),frozen_protocol_sha256=sha256(protocol_path),
                  numpy=np.__version__,torch=torch.__version__,code_revision=source_revision(),
                  code_sha256={p.name:sha256(p) for p in Path(__file__).resolve().parents[1].glob("*.py")},
                  study_code_sha256=hashes,development_history=protocol["development_history"],
                  cohort="independent_confirmation_v1",rng_policy="Matched init/sampler/forward/MC, independent gate/evaluation streams")
    immutable_json(out/"manifest.json",manifest);immutable_json(out/"protocol.json",protocol)
    if (out/"results.json").exists():
        print(verify(out),flush=True)
        return
    methods=protocol["methods"]
    # Freeze all method checkpoints using weak validation before opening test data.
    for method in methods:
        completed=out/f"{method}_selection.json"
        if completed.exists():
            selected=json.loads(completed.read_text())
            if sha256(out/f"{method}.pt")!=selected["checkpoint_sha256"]:raise ValueError("Changed selected checkpoint")
            print(f"Skip completed trajectory/selection {out.name}/{method}",flush=True)
            continue
        ceiling=method=="ceiling"
        model,history,trajectory=train_resumable(method,features["student"],labels["student"][0 if ceiling else 1],
                      features["val"],labels["val"][0 if ceiling else 1],cfg,block["student_seed"],out/"epochs"/method,
                      true=labels["student"][0],truev=labels["val"][0])
        epoch=choose_epoch(history,len(data["val"][1]),"early_1se")+1
        state=torch.load(out/"epochs"/method/f"epoch{epoch:02d}.pt",map_location="cpu",weights_only=True)
        atomic_torch(out/f"{method}.pt",dict(state_dict=state,normalization_mean=mu,normalization_std=sd,
                                           best_epoch=epoch,student_seed=block["student_seed"],config=cfg))
        with (out/f"{method}_epochs.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(history[0]),lineterminator="\n");w.writeheader();w.writerows(history)
        atomic_json(out/f"{method}_alpha.json",trajectory)
        h=history[epoch-1]
        atomic_json(completed,dict(best_epoch=epoch,best_weak_accuracy=h["val_weak_accuracy"],
                                  best_weak_loss=h["val_weak_loss"],
                                  val_true_accuracy_diagnostic=h["val_true_accuracy_diagnostic"],
                                  val_true_loss_diagnostic=h["val_true_loss_diagnostic"],
                                  mean_alpha=float(np.mean(trajectory)),checkpoint_sha256=sha256(out/f"{method}.pt")))
    test=load_data(cache,False,block["split_seed"],"confirm")[0]["test"]
    xt=torch.as_tensor((test[0]-mu)/sd,dtype=torch.float32,device=device)
    from pilot.pilot import Head
    results={}
    for method in methods:
        record=out/f"{method}_metrics.json"
        if record.exists():
            saved=json.loads(record.read_text())
            for name,digest in saved["artifact_sha256"].items():
                if sha256(out/name)!=digest:raise ValueError(f"Changed completed evaluation {name}")
            results[method]=saved["metrics"]
            continue
        selected=json.loads((out/f"{method}_selection.json").read_text())
        state=torch.load(out/f"{method}.pt",map_location="cpu",weights_only=False)
        model=Head(mu.shape[0],dropout=cfg["dropout"]).to(device);model.load_state_dict(state["state_dict"])
        arrays=predict(model,xt,block["student_seed"],cfg["mc_test"])
        row=metrics(arrays,test[1],test[2]);row.update({k:v for k,v in selected.items() if k!="checkpoint_sha256"})
        p=arrays["probabilities"]
        # Interrupted exports can be regenerated from a frozen checkpoint. Completed
        # evaluations are hash-checked above and never overwritten.
        for name in (f"{method}_test.npz",f"{method}_test_probabilities.npz"):
            if (out/name).exists():(out/name).unlink()
        save_predictions(out/f"{method}_test.npz",sample_id=np.arange(len(test[1])),y_true=test[1],teacher_pred=test[2],
                         prediction=p.argmax(1),confidence=p.max(1),uncertainty_mc=arrays["uncertainty_mc"],
                         uncertainty_model=arrays["uncertainty_model"],metadata=dict(method=method,seed=block["student_seed"],
                         split="test",dataset=provenance["dataset"],mc_test=cfg["mc_test"],
                         checkpoint=selected["checkpoint_sha256"],checkpoint_rule="early_1se",
                         selected_epoch=selected["best_epoch"],code_revision=source_revision(),input=provenance))
        with (out/f"{method}_test_probabilities.npz").open("xb") as f:np.savez_compressed(f,**arrays)
        atomic_json(record,dict(metrics=row,artifact_sha256={name:sha256(out/name) for name in
                                (f"{method}_test.npz",f"{method}_test_probabilities.npz")}))
        results[method]=row
        print(f"Completed independent evaluation split={block['split_seed']} method={method}",flush=True)
    teacher_accuracy=float((test[1]==test[2]).mean())
    gap=results["ceiling"]["accuracy"]-teacher_accuracy
    for row in results.values():row["pgr"]=(row["accuracy"]-teacher_accuracy)/gap if gap>0 else None
    atomic_json(out/"results.json",dict(results=results,teacher_accuracy=teacher_accuracy,split="test",cohort="independent_confirmation_v1"))
    atomic_json(out/"VERIFIED.json",verify(out))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol",type=Path,default=Path(__file__).with_name("protocol.json"))
    p.add_argument("--data",type=Path,required=True);p.add_argument("--features",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--device",default="cuda")
    args=p.parse_args();protocol=validate_protocol(json.loads(args.protocol.read_text()))
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True,exist_ok=True)
    immutable_json(args.out/"protocol.json",protocol)
    immutable_json(args.out/"identity.json",dict(protocol_sha256=sha256(args.protocol),source_sha256=source_hashes(),
                   features_sha256=sha256(args.features),numpy=np.__version__,torch=torch.__version__))
    device=torch.device(args.device)
    start=time.monotonic()
    for block in protocol["realizations"]:
        cache=prepare(args.data,args.features,args.out/"cache"/f"split{block['split_seed']}",block,protocol,device)
        run_block(cache,args.out/"runs"/f"seed{block['student_seed']}",args.protocol,block,device)
    atomic_json(args.out/"COMPLETE.json",dict(realizations=5,teachers=5,optimization_runs=30,
                protocol_sha256=sha256(args.protocol),wall_seconds=time.monotonic()-start))


if __name__=="__main__":main()

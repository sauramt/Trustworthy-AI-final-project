"""GPU smoke on a tiny subset of old student/weak-validation features, never test."""
import argparse
import json
from pathlib import Path

import torch

from ..run import load_data
from .training import train_resumable


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    data,_=load_data(a.cache,False,0,"screen")
    cfg=dict(epochs=2,batch=128,lr=.001,dropout=.2,mc_train=10,mc_test=20,alpha=.5,warmup=.2)
    mu,sd=data["student"][0].mean(0),data["student"][0].std(0)+1e-6
    x=torch.as_tensor((data["student"][0][:512]-mu)/sd,dtype=torch.float32,device="cuda")
    xv=torch.as_tensor((data["val"][0][:256]-mu)/sd,dtype=torch.float32,device="cuda")
    y=torch.as_tensor(data["student"][2][:512],device="cuda")
    yv=torch.as_tensor(data["val"][2][:256],device="cuda")
    truth=torch.as_tensor(data["student"][1][:512],device="cuda")
    truthv=torch.as_tensor(data["val"][1][:256],device="cuda")
    for method in ("A","B","Dent50","Drand50","D50"):
        train_resumable(method,x,y,xv,yv,cfg,999901,a.out/method,true=truth,truev=truthv)
    print(json.dumps(dict(status="GPU_SMOKE_PASSED",test_data_accessed=False,research_evidence=False)),flush=True)


if __name__=="__main__":main()

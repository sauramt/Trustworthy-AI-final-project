import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .checkpoint_rules import choose_epoch
from .checkpoint_study import run
from .core import train
from .verify import verify
from .calibration_compat import calibration


class CheckpointStudyTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_rule_never_reads_gold_diagnostics(self):
        h=[dict(val_weak_accuracy=p,val_weak_loss=l,val_true_accuracy_diagnostic=t)
           for p,l,t in [(.65,1.,1.),(.697,.9,0.),(.70,.8,1.),(.699,.7,0.)]]
        self.assertEqual(choose_epoch(h,5000,"maxweak"),2)
        self.assertEqual(choose_epoch(h,5000,"early_1se"),1)
        changed=copy.deepcopy(h)
        for row in changed:row["val_true_accuracy_diagnostic"]=42
        self.assertEqual(choose_epoch(changed,5000,"early_1se"),1)
        h[3]["val_weak_accuracy"]=.70
        self.assertEqual(choose_epoch(h,5000,"maxweak"),3)

    def test_capture_does_not_change_optimization(self):
        x=torch.randn(30,4);y=torch.arange(30)%10
        cfg=dict(epochs=2,batch=10,lr=.001,dropout=.2,mc_train=2,alpha=.5,warmup=.2)
        a,ia=train("D50",x,y,x,y,cfg,7)
        states={}
        def capture(epoch,model,row):states[epoch]={k:v.clone() for k,v in model.state_dict().items()}
        b,ib=train("D50",x,y,x,y,cfg,7,epoch_callback=capture)
        self.assertEqual(len(states),2)
        self.assertTrue(all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict()))
        self.assertEqual(ia["best_epoch"],ib["best_epoch"])

    def test_full_study_smoke_and_verification(self):
        rng=np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cache=root/"cache.npz"
            payload={}
            for split,n in (("student",40),("val",30),("test",40)):
                y=np.arange(n)%10
                payload.update({f"{split}_x":rng.normal(size=(n,4)).astype(np.float32),
                                f"{split}_y":y,f"{split}_weak":(y+1)%10})
            np.savez(cache,**payload,metadata=np.array(json.dumps(dict(split_seed=2))))
            protocol=dict(methods=["A","B","ceiling"],rules=["maxweak","early_1se"],data_seeds=[2],student_seeds=[7],
                          epochs=2,batch=16,lr=.001,dropout=.2,mc_train=2,mc_test=2,alpha=.5,warmup=.2,
                          development_history="UNIT TEST FIXTURE ONLY")
            protocol_path=root/"protocol.json";protocol_path.write_text(json.dumps(protocol))
            run(cache,root/"runs",protocol_path,2,7,torch.device("cpu"))
            for rule in protocol["rules"]:
                result=verify(root/f"runs/{rule}_seed7")
                self.assertEqual(result["methods_verified"],3)

    def test_legacy_float32_boundary_is_explicit(self):
        conf=np.array([.8,.9],dtype=np.float32)
        rows,ece=calibration(conf,np.array([True,False]),"1.26.4")
        self.assertEqual(sum(r["count"] for r in rows),2)
        self.assertEqual(rows[11]["count"],1) # .8 belongs to the bin ending at float32(.8).
        self.assertTrue(np.isfinite(ece))


if __name__=="__main__":unittest.main()

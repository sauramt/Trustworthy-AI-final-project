"""Small synthetic regression fixtures; none are CIFAR research evidence."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ..checkpoint_rules import choose_epoch
from ..core import train
from ..run import sha256
from ..verify import verify
from .common import atomic_json, validate_protocol
from .run import run_block
from .training import train_resumable
from .prepare import fit_teacher


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.protocol=json.loads(Path(__file__).with_name("protocol.json").read_text())
        self.cfg={k:self.protocol[k] for k in ("epochs","batch","lr","dropout","mc_train","mc_test","alpha","warmup","methods")}
        self.cfg.update(epochs=3,batch=16,mc_train=2,mc_test=2)
        generator=torch.Generator().manual_seed(997)
        self.x=torch.randn(40,4,generator=generator); self.y=torch.arange(40)%10
        self.true=(self.y+1)%10

    def test_frozen_seed_roles_and_policy(self):
        validate_protocol(self.protocol)
        changed=copy.deepcopy(self.protocol);changed["realizations"][0]["teacher_seed"]=2
        with self.assertRaises(ValueError):validate_protocol(changed)
        changed=copy.deepcopy(self.protocol);changed["checkpoint_rule"]="maxweak"
        with self.assertRaises(ValueError):validate_protocol(changed)

    def test_teacher_recovery_matches_original_training(self):
        from pilot.pilot import train_teacher
        images=np.random.default_rng(998).integers(0,256,(24,32,32,3),dtype=np.uint8)
        labels=np.arange(24)%10
        cfg=dict(teacher_epochs=3,teacher_batch=128,teacher_lr=.001)
        expected=train_teacher(images,labels,3,torch.device("cpu"),201)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            with self.assertRaises(InterruptedError):
                fit_teacher(images,labels,cfg,201,out,dict(fixture=True),torch.device("cpu"),stop_after=1)
            actual,h=fit_teacher(images,labels,cfg,201,out,dict(fixture=True),torch.device("cpu"))
            self.assertEqual(len(h),3)
            for key in actual.state_dict():self.assertTrue(torch.equal(actual.state_dict()[key],expected.state_dict()[key]))

    def test_recovery_exactly_matches_original_recipe_all_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            for method in self.protocol["methods"]:
                states={}
                def capture(epoch,model,row):
                    states[epoch]={k:v.clone() for k,v in model.state_dict().items()}
                _,info=train(method,self.x,self.y,self.x,self.y,self.cfg,301,
                             true=self.true,truev=self.true,epoch_callback=capture)
                directory=Path(tmp)/method
                with self.assertRaises(InterruptedError):
                    train_resumable(method,self.x,self.y,self.x,self.y,self.cfg,301,directory,
                                    true=self.true,truev=self.true,stop_after=1)
                first_hash=sha256(directory/"epoch01.pt")
                model,h,trajectory=train_resumable(method,self.x,self.y,self.x,self.y,self.cfg,301,directory,
                                                  true=self.true,truev=self.true)
                self.assertEqual(first_hash,sha256(directory/"epoch01.pt"))
                self.assertEqual(info["alpha_trajectory"],trajectory)
                for actual,expected in zip(h,info["history"]):
                    self.assertEqual(actual.keys(),expected.keys())
                    for key in actual:
                        np.testing.assert_equal(actual[key],expected[key],err_msg=f"{method}/{key}")
                for epoch in range(1,4):
                    saved=torch.load(directory/f"epoch{epoch:02d}.pt",weights_only=True)
                    for key in saved:self.assertTrue(torch.equal(saved[key],states[epoch][key]),f"{method}/{epoch}/{key}")

    def test_gold_diagnostics_never_change_training_or_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,ha,_=train_resumable("Dent50",self.x,self.y,self.x,self.y,self.cfg,301,Path(tmp)/"a",true=self.y,truev=self.y)
            b,hb,_=train_resumable("Dent50",self.x,self.y,self.x,self.y,self.cfg,301,Path(tmp)/"b",true=self.true,truev=self.true)
            for key in a.state_dict():self.assertTrue(torch.equal(a.state_dict()[key],b.state_dict()[key]))
            self.assertEqual(choose_epoch(ha,40,"early_1se"),choose_epoch(hb,40,"early_1se"))

    def test_end_to_end_predictions_pgr_and_no_duplicate_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);block=self.protocol["realizations"][0]
            p=copy.deepcopy(self.protocol);p.update(epochs=2,batch=16,mc_train=2,mc_test=2)
            protocol=root/"protocol.json";atomic_json(protocol,p)
            rng=np.random.default_rng(999)
            payload={}
            for split,n in (("student",40),("val",30),("test",40)):
                y=np.arange(n)%10
                payload.update({f"{split}_x":rng.normal(size=(n,4)).astype(np.float32),
                                f"{split}_y":y,f"{split}_weak":(y+1)%10})
            cache=root/"cache.npz"
            np.savez(cache,**payload,metadata=np.array(json.dumps(dict(split_seed=101,teacher_seed=201))))
            out=root/"run"
            run_block(cache,out,protocol,block,torch.device("cpu"))
            self.assertEqual(verify(out)["methods_verified"],6)
            hashes={str(f.relative_to(out)):sha256(f) for f in out.rglob("*") if f.is_file()}
            run_block(cache,out,protocol,block,torch.device("cpu"))
            self.assertEqual(hashes,{str(f.relative_to(out)):sha256(f) for f in out.rglob("*") if f.is_file()})
            # A changed frozen protocol must never reuse completed results.
            p["alpha"]=.4;protocol.write_text(json.dumps(p))
            with self.assertRaises(ValueError):run_block(cache,out,protocol,block,torch.device("cpu"))

    def test_five_block_analysis_from_saved_predictions(self):
        from .analyze import analyze
        from .common import source_hashes
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"study";root.mkdir()
            p=copy.deepcopy(self.protocol);p.update(epochs=2,batch=16,mc_train=2,mc_test=2)
            protocol=Path(tmp)/"protocol.json";atomic_json(protocol,p)
            atomic_json(root/"identity.json",dict(protocol_sha256=sha256(protocol),source_sha256=source_hashes(),features_sha256="FIXTURE"))
            for block in p["realizations"]:
                teacher=root/"cache"/f"split{block['split_seed']}";teacher.mkdir(parents=True)
                permutation=np.roll(np.arange(50000),block["split_seed"])
                np.savez(teacher/"split.npz",teacher=permutation[:20000],student=permutation[20000:45000],val=permutation[45000:])
                (teacher/"teacher.pt").write_bytes(f"SYNTHETIC FIXTURE {block['teacher_seed']}".encode())
                (teacher/"teacher_outputs.npz").write_bytes(b"FIXTURE")
                (teacher/"teacher_epochs.csv").write_text("epoch,train_loss\n1,1\n")
                metadata=dict(**block,features_sha256="FIXTURE",split_sha256=sha256(teacher/"split.npz"),teacher_checkpoint_sha256=sha256(teacher/"teacher.pt"))
                payload={};rng=np.random.default_rng(block["split_seed"])
                for split,n in (("student",40),("val",30),("test",40)):
                    y=np.arange(n)%10
                    payload.update({f"{split}_x":rng.normal(size=(n,4)).astype(np.float32),f"{split}_y":y,f"{split}_weak":(y+1)%10})
                np.savez(teacher/"cache.npz",**payload,metadata=np.array(json.dumps(metadata)))
                metadata["artifacts_sha256"]={name:sha256(teacher/name) for name in ("teacher.pt","cache.npz","teacher_outputs.npz","teacher_epochs.csv")}
                atomic_json(teacher/"provenance.json",metadata)
                run_block(teacher/"cache.npz",root/"runs"/f"seed{block['student_seed']}",protocol,block,torch.device("cpu"))
            atomic_json(root/"COMPLETE.json",dict(fixture=True))
            out=Path(tmp)/"analysis";analyze(root,out,protocol)
            self.assertEqual(json.loads((out/"VERIFICATION.json").read_text())["models_verified"],30)
            summary=(out/"SUMMARY.md").read_text()
            self.assertIn("sample SD",summary)
            self.assertTrue((out/"figures/risk_coverage.pdf").is_file())
            self.assertTrue((out/"validation/weak_vs_gold_validation.pdf").is_file())


if __name__=="__main__":unittest.main()

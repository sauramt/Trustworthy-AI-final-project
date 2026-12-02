import argparse
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluation.predictions import load_predictions
from pilot.pilot import auroc, ece
from .analyze import load_runs, mean_sd
from .prepare import validate_split
from .run import DEFAULT, load_data, run, sha256
from .select import freeze

BASE = Path(__file__).parent


class ReportingTest(unittest.TestCase):
    def test_saved_statistics_and_predictions(self):
        for cohort in ("synthetic_student_variation", "synthetic_20epochs"):
            paths = sorted((BASE/"results"/cohort).glob("seed[0-4]"))
            if not paths:
                self.skipTest("Optional saved synthetic cohort is not installed")
            runs = load_runs(paths)
            self.assertEqual(len(runs), 5)
            with (BASE/"analysis"/cohort/"summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                values = [r["results"][row["method"]][row["metric"]] for _,_,r in runs]
                mean, sd, n = mean_sd(values)
                self.assertAlmostEqual(float(row["mean"]), mean)
                self.assertAlmostEqual(float(row["sample_sd"]), sd)
                self.assertEqual(int(row["n"]), n)
            for path, manifest, result in runs:
                for method, metric in result["results"].items():
                    arrays, metadata = load_predictions(path/f"{method}_val.npz")
                    correct = arrays["prediction"] == arrays["y_true"]
                    self.assertAlmostEqual(metric["accuracy"], correct.mean())
                    self.assertAlmostEqual(metric["ece"], ece(arrays["confidence"], correct))
                    self.assertAlmostEqual(metric["auroc_errors_mc"], auroc(arrays["uncertainty_mc"], ~correct))
                    order = np.argsort(arrays["uncertainty_mc"], kind="stable")
                    aurc = (np.cumsum(~correct[order])/np.arange(1,len(correct)+1)).mean()
                    self.assertAlmostEqual(metric["aurc_mc"], aurc)
                    self.assertIn("SYNTHETIC", metadata["dataset"])
                    self.assertEqual(metadata["split"], "val")

    def test_paired_statistics_and_alpha_trajectory(self):
        paths = sorted((BASE/"results/synthetic_20epochs").glob("seed[0-4]"))
        if not paths:
            self.skipTest("Optional saved synthetic cohort is not installed")
        runs = load_runs(paths)
        with (BASE/"analysis/synthetic_20epochs/paired_differences.csv").open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if row["seed"] == "aggregate":
                diffs = [r["results"][row["method"]][row["metric"]] - r["results"][row["baseline"]][row["metric"]]
                         for _,_,r in runs]
                self.assertAlmostEqual(float(row["mean"]), np.mean(diffs))
                self.assertAlmostEqual(float(row["sample_sd"]), np.std(diffs,ddof=1))
        for path,_,_ in runs:
            c=json.loads((path/"C_alpha.json").read_text())
            mean=json.loads((path/"Cmean_alpha.json").read_text())
            np.testing.assert_allclose(c,mean,atol=1e-7)

    def test_confirm_requires_selection_before_data_access(self):
        with self.assertRaisesRegex(ValueError, "frozen selection"):
            run(argparse.Namespace(config=DEFAULT, stage="confirm", selection=None))

    def test_promotion_ignores_true_metrics(self):
        cfg=json.loads(DEFAULT.read_text())
        with tempfile.TemporaryDirectory() as temp:
            tmp=Path(temp)
            paths=[]
            for seed in (0,1):
                path=tmp/f"seed{seed}"
                path.mkdir()
                manifest=dict(student_seed=seed,config=cfg,stage="screen",input=dict(dataset="SYNTHETIC",synthetic=True),
                              code_sha256={"core.py":"same", "run.py":"same"})
                result=dict(results={m:dict(best_weak_accuracy=.6,best_weak_loss=1.,accuracy=.1) for m in cfg["methods"]})
                result["results"]["Dagree50"]["best_weak_accuracy"]=.7
                (path/"manifest.json").write_text(json.dumps(manifest))
                (path/"results.json").write_text(json.dumps(result))
                paths.append(path)
            self.assertEqual(freeze(paths,tmp/"selection1.json"),"Dagree50")
            for path in paths:
                result=json.loads((path/"results.json").read_text())
                for method,row in result["results"].items():
                    row["accuracy"] = 0 if method=="Dagree50" else 1
                (path/"results.json").write_text(json.dumps(result))
            self.assertEqual(freeze(paths,tmp/"selection2.json"),"Dagree50")
            result=json.loads((paths[0]/"results.json").read_text())
            result["results"]["B"]["best_weak_accuracy"]=1.
            (paths[0]/"results.json").write_text(json.dumps(result))
            self.assertIsNone(freeze(paths,tmp/"selection3.json"))

    def test_split_partition_validation(self):
        validate_split((np.array([0,2]),np.array([1,3])),4)
        with self.assertRaises(ValueError):
            validate_split((np.array([0,2]),np.array([2,3])),4)

    def test_sd_undefined_when_only_one_seed(self):
        self.assertEqual(mean_sd([None,.5]),(.5,None,1))
        self.assertEqual(mean_sd([None,float("nan")]),(None,None,0))

    def test_indexed_cache_roundtrip_and_hash_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            features=root/"features.npz"
            np.savez(features,train_x=np.arange(24,dtype=float).reshape(6,4),train_y=np.arange(6))
            metadata=dict(cache_format="indexed_features_v1", features_path="features.npz",
                          features_sha256=sha256(features),split_seed=0)
            cache=root/"cache.npz"
            np.savez(cache,student_id=np.array([0,2,4]),student_weak=np.array([0,1,4]),
                     val_id=np.array([1,3,5]),val_weak=np.array([1,3,5]),metadata=np.array(json.dumps(metadata)))
            data,_=load_data(cache,False,0,"screen")
            np.testing.assert_equal(data["student"][1], [0,2,4])
            # There are deliberately no test features/labels in this fixture.
            self.assertEqual(set(data), {"student","val"})
            with features.open("ab") as f:f.write(b"modified")
            with self.assertRaisesRegex(ValueError,"provenance"):
                load_data(cache,False,0,"screen")


if __name__ == "__main__":
    unittest.main()

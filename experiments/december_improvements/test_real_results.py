"""Checks on compact real evidence; full binary artifacts are audited separately."""
import csv
import json
from pathlib import Path
import statistics
import unittest

import numpy as np

from .checkpoint_rules import choose_epoch

BASE=Path(__file__).parent


class RealResultsTests(unittest.TestCase):
    def test_verified_inventories(self):
        main=json.loads((BASE/"cluster/job854018_inventory.json").read_text())
        self.assertEqual(main["status"],"passed")
        self.assertEqual(main["completed_heads"],108)
        self.assertEqual(main["confirm_seeds"],[2,3,4,5,6])
        self.assertEqual(main["selected_candidate"],"Dent50")
        follow=json.loads((BASE/"analysis/checkpoint_comparison_854785/inventory.json").read_text())
        self.assertEqual(follow["status"],"passed")
        self.assertEqual(follow["optimization_runs"],35)
        self.assertEqual(follow["selected_model_evaluations"],70)
        self.assertTrue(follow["shared_traces_verified"])

    def test_summary_numbers_independently_match_raw_json(self):
        for analysis,folder,pattern in [
            ("cifar_confirm_854018","cifar_854018","confirm_seed*"),
            ("checkpoint_early_854785","checkpoint_854785","early_1se_seed*"),
            ("checkpoint_maxweak_854785","checkpoint_854785","maxweak_seed*")]:
            paths=sorted((BASE/"results"/folder).glob(pattern))
            self.assertEqual(len(paths),5)
            runs=[json.loads((p/"results.json").read_text())["results"] for p in paths]
            with (BASE/"analysis"/analysis/"summary.csv").open() as f:rows=list(csv.DictReader(f))
            for row in rows:
                values=[r[row["method"]][row["metric"]] for r in runs]
                self.assertEqual(int(row["n"]),5)
                self.assertAlmostEqual(float(row["mean"]),statistics.mean(values),places=12)
                self.assertAlmostEqual(float(row["sample_sd"]),statistics.stdev(values),places=12)

    def test_policy_epochs_and_shared_logs(self):
        root=BASE/"results/checkpoint_854785"
        for seed in range(7,12):
            left=root/f"maxweak_seed{seed}";right=root/f"early_1se_seed{seed}"
            for rule,path in (("maxweak",left),("early_1se",right)):
                r=json.loads((path/"results.json").read_text())["results"]
                for method,row in r.items():
                    h=np.genfromtxt(path/f"{method}_epochs.csv",delimiter=",",names=True)
                    self.assertEqual(row["best_epoch"],choose_epoch(h,5000,rule)+1)
                    self.assertEqual((left/f"{method}_epochs.csv").read_text(),(right/f"{method}_epochs.csv").read_text())

    def test_focal_claims_keep_paired_signs(self):
        main=[json.loads((BASE/f"results/cifar_854018/confirm_seed{s}/results.json").read_text())["results"] for s in range(2,7)]
        for baseline in ("A","B","Drand50"):
            self.assertTrue(all(r["Dent50"]["auroc_errors_mc"]>r[baseline]["auroc_errors_mc"] for r in main))
        for baseline in ("B","Drand50"):
            self.assertTrue(all(r["Dent50"]["ece"]<r[baseline]["ece"] for r in main))
        early=[json.loads((BASE/f"results/checkpoint_854785/early_1se_seed{s}/results.json").read_text())["results"] for s in range(7,12)]
        for baseline in ("A","C","D50","Drand50","Dent50"):
            self.assertTrue(all(r["B"]["accuracy"]>r[baseline]["accuracy"] for r in early))
        differences=[r["B"]["accuracy"]-r["A"]["accuracy"] for r in early]
        self.assertAlmostEqual(statistics.mean(differences),.01452,places=12)
        self.assertAlmostEqual(statistics.stdev(differences),.002722498852157656,places=12)


if __name__=="__main__":unittest.main()

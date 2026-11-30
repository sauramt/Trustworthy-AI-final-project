"""Numerical/source checks; synthetic arrays are unit fixtures, never report data."""
import csv
import json
import hashlib
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyze import METHODS, METRICS, PAIRS, ROOT, load_runs, stats, values
from analyze_predictions import calibration_bins, coverage_curve
from predictions import load_predictions, save_predictions


class AggregateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = load_runs(ROOT / "pilot/results")

    def test_saved_seeds_and_pgr(self):
        self.assertEqual([r["args"]["seed"] for r in self.runs], [0,1,2])
        for r in self.runs:
            self.assertEqual(r["results"]["ceiling"]["pgr"], 1)
            self.assertAlmostEqual(r["results"]["C"]["mean_alpha"], r["results"]["Bprime"]["mean_alpha"], places=7)

    def test_generated_summary_against_every_source_value(self):
        with (ROOT / "evaluation/summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(METHODS)*len(METRICS))
        for row in rows:
            v = [r["results"][row["method"]][row["metric"]] for r in self.runs]
            self.assertEqual([float(row[f"seed{i}"]) for i in range(3)], v)
            self.assertAlmostEqual(float(row["mean"]), statistics.mean(v), places=14)
            self.assertAlmostEqual(float(row["sample_sd"]), statistics.stdev(v), places=14)

    def test_paired_table(self):
        with (ROOT / "evaluation/paired_differences.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(PAIRS)*4)
        for row in rows:
            a,b = row["comparison"].split(" - ")
            d = values(self.runs,a,row["metric"])-values(self.runs,b,row["metric"])
            np.testing.assert_allclose([float(row[f"seed{i}"]) for i in range(3)],d,rtol=0,atol=1e-15)
            self.assertAlmostEqual(float(row["sample_sd"]), statistics.stdev(d), places=14)

    def test_source_backed_key_claims(self):
        r = self.runs
        for method in ("C", "D50"):
            self.assertTrue(np.all(values(r,method,"accuracy") > values(r,"A","accuracy")))
        self.assertTrue(np.all(values(r,"D50","ece") < values(r,"B","ece")))
        self.assertTrue(np.all(values(r,"D50","auroc_errors_mc") > values(r,"B","auroc_errors_mc")))
        self.assertAlmostEqual(stats(values(r,"D50","accuracy")-values(r,"Drand50","accuracy"))[0],-.0076)
        for m in ("D25","D50","D75"):
            self.assertTrue(np.all(values(r,m,"teacher_err_hardened") < values(r,m,"teacher_err_soft")))

    def test_markdown_results_match_sources(self):
        for filename, metrics in (("SUMMARY_TABLE.md", METRICS[:7]),
                                  ("PROGRESS_SUMMARY.md", ("accuracy","ece","auroc_errors_mc","auroc_copied_mc"))):
            lines=(ROOT / "evaluation" / filename).read_text().splitlines()
            for method in METHODS if filename == "SUMMARY_TABLE.md" else METHODS[:-1]:
                row=next(line for line in lines if line.startswith(f"| {method} | 0."))
                cells=[c.strip() for c in row.split("|")[2:-1]]
                expected=[f"{np.mean(values(self.runs,method,k)):.4f} ± {np.std(values(self.runs,method,k),ddof=1):.4f}" for k in metrics]
                self.assertEqual(cells,expected)

    def test_gate_csv_and_provenance(self):
        with (ROOT / "evaluation/gate_diagnostics.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),12)
        for row in rows:
            original=self.runs[int(row["seed"])]["results"][row["method"]]
            self.assertEqual(float(row["hardened"]),original["teacher_err_hardened"])
            self.assertEqual(float(row["soft"]),original["teacher_err_soft"])
        manifest=json.loads((ROOT / "evaluation/provenance.json").read_text())
        for filename,digest in manifest["inputs"].items():
            self.assertEqual(hashlib.sha256((ROOT / "pilot/results" / filename).read_bytes()).hexdigest(),digest)

    def test_figure_artifacts(self):
        from PIL import Image
        folder=ROOT / "evaluation/figures"
        self.assertEqual(len(list(folder.glob("*.png"))),8)
        for png in folder.glob("*.png"):
            with Image.open(png) as im:
                im.verify()
            self.assertTrue(png.with_suffix(".pdf").read_bytes().startswith(b"%PDF"))

    def test_reject_wrong_seed(self):
        with tempfile.TemporaryDirectory() as d:
            for i,r in enumerate(self.runs):
                (Path(d)/f"results_seed{i}_T3.json").write_text(json.dumps(r))
            p = Path(d)/"results_seed1_T3.json"
            r = json.loads(p.read_text())
            r["args"]["seed"] = 0
            p.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                load_runs(d)


class PredictionTests(unittest.TestCase):
    def fixture(self, path):
        save_predictions(path, sample_id=np.arange(4), y_true=[0,1,0,1], teacher_pred=[0,0,1,1],
                         prediction=[0,0,0,1], confidence=[1,.5,.7,.8],
                         uncertainty_mc=[0,.9,.4,.3], uncertainty_model=[0,.2,.1,.05],
                         metadata={"method":"UNIT_TEST_ONLY", "seed":0})

    def test_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"predictions.npz"
            self.fixture(p)
            before=p.read_bytes()
            a,m=load_predictions(p)
            self.assertEqual(m["schema_version"],1)
            np.testing.assert_array_equal(a["prediction"],[0,0,0,1])
            with self.assertRaises(FileExistsError):
                self.fixture(p)
            self.assertEqual(p.read_bytes(),before)

    def test_coverage_ties_and_endpoint(self):
        cov,acc=coverage_curve([1,0,1,0],[.1,.1,.2,.3])
        np.testing.assert_allclose(cov,[.25,.5,.75,1])
        np.testing.assert_allclose(acc,[1,.5,2/3,.5])

    def test_calibration_edges_empty_bins_and_ece(self):
        rows,ece=calibration_bins([0,.5,1],[0,1,1],bins=4)
        self.assertEqual([r["count"] for r in rows],[1,1,0,1])
        self.assertTrue(np.isnan(rows[2]["accuracy"]))
        self.assertAlmostEqual(ece,1/6)

    def test_future_plot_cli_on_temp_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"fixture.npz"
            self.fixture(p)
            out=Path(d)/"analysis"
            command=[sys.executable,str(ROOT/"evaluation/analyze_predictions.py"),str(p),"--output-dir",str(out)]
            subprocess.run(command,check=True,capture_output=True,text=True)
            for name in ("accuracy_coverage","reliability"):
                self.assertTrue((out/f"{name}.pdf").read_bytes().startswith(b"%PDF"))
                self.assertGreater((out/f"{name}.png").stat().st_size,1000)
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)

    def test_reject_unaligned_arrays(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                save_predictions(Path(d)/"bad.npz",sample_id=[0],y_true=[0,1],teacher_pred=[0,1],
                                 prediction=[0,1],confidence=[.8,.8],uncertainty_mc=[.2,.2],
                                 uncertainty_model=[.01,.01],metadata={})
            self.assertFalse((Path(d)/"bad.npz").exists())


if __name__ == "__main__":
    unittest.main()

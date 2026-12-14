"""Gate diagnostic per teacher setting: are the images a gate hardens really the ones with correct teacher labels?

G3 final project, Trustworthy AI (NYCU 536904). Reads the per-seed files written by w2s_gate_v2.py
(gpu_out/<setting>/seed*.json) and prints, for each teacher setting and each gated method, means over seeds of:
  hard   teacher-error rate on the training images whose self-target was hardened (after warm-up)
  soft   teacher-error rate on the images that kept a soft self-target
  trainAUROC MI / tot   how well the trained student's model uncertainty (mutual information) and total
                        uncertainty (predictive entropy) flag the teacher's mislabelled training images
A random gate (Drand50) should show hard = soft = the teacher's base error rate.
The printed output of the run is saved in gpu_out/analysis/gate_diagnostics.txt.

Usage: python gate_diag.py gpu_out > gpu_out/analysis/gate_diagnostics.txt
"""
import glob   # list the seed files of one setting
import json   # read one seed file
import sys    # the root folder comes from the command line

import numpy as np   # means over seeds (nan-aware lookup below)

root = sys.argv[1]   # folder holding one sub-folder per teacher setting, e.g. gpu_out

# The five teacher settings of run_teacher_grid.sh, in the order of the write-up.
for s in ["base", "weak1", "strong10", "pairs3", "pairs10"]:
    files = sorted(glob.glob(f"{root}/{s}/seed*.json"))   # one file per seed
    out = []
    # Gated methods: MI gate at q = 0.5 and 0.75, total-uncertainty gate, and the random-gate control.
    for m in ["D50", "D75", "D50tot", "Drand50"]:
        # Teacher-error rate on hardened / soft images; nan if a file lacks the field.
        h = [json.load(open(f))["results"][m].get("teacher_err_hardened", np.nan) for f in files]
        so = [json.load(open(f))["results"][m].get("teacher_err_soft", np.nan) for f in files]
        # AUROC of each uncertainty for flagging teacher-mislabelled training images.
        tm = [json.load(open(f))["results"][m]["train_auroc_teacher_err_model"] for f in files]
        tt = [json.load(open(f))["results"][m]["train_auroc_teacher_err_total"] for f in files]
        out.append(f"{m}: hard {np.mean(h):.3f} soft {np.mean(so):.3f} trainAUROC MI {np.mean(tm):.3f} tot {np.mean(tt):.3f}")
    print(s, "|", " ; ".join(out))   # one line per setting

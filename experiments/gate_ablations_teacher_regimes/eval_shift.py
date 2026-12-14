"""Evaluate saved v2 checkpoints on CIFAR-10-C (no retraining).

G3 final project, Trustworthy AI (NYCU 536904). w2s_gate_v2.py saves, per setting and seed, the teacher, every
student head and the normalisation statistics (gpu_out/<setting>/ckpt/). This script reloads them and evaluates
every head on the CIFAR-10-C corruptions x severities 1-5 (Hendrycks & Dietterich 2019) with the same metrics as
the clean test set. The teacher labels the corrupted images too (with the same structured flips as in training
when the setting has them), so copied errors stay defined. The gate acts only during training: what this measures
is how the trained students' accuracy, calibration and error detection hold up under shift.

Usage : python eval_shift.py --setting gpu_out/base [--seeds 0 1 ...]
Inputs: cache/dino_vits16_cifar10c.npz (extract_c10c.py), data/CIFAR-10-C/*.npy
Output: gpu_out/<setting>/shift_seed{s}.json  ({method: {"<corruption>_<severity>": metrics}})
"""
import argparse
import json
import os

import numpy as np
import torch

import w2s_gate_v2 as v2
from w2s_gate import NUM_CLASSES, SmallCNN


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setting", required=True)
    p.add_argument("--c10c", default="data/CIFAR-10-C")
    p.add_argument("--cache", default="cache")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--corruptions", nargs="+", default=v2.CORRUPTIONS)
    p.add_argument("--mc-test", type=int, default=20)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--ens-k", type=int, default=5)
    args = p.parse_args()
    dev = v2.DEV
    z = np.load(os.path.join(args.cache, "dino_vits16_cifar10c.npz"))
    labels = np.load(os.path.join(args.c10c, "labels.npy"))
    images = {c: np.load(os.path.join(args.c10c, f"{c}.npy")) for c in args.corruptions}
    ck = os.path.join(args.setting, "ckpt")
    for seed in args.seeds:
        meta_path = os.path.join(ck, f"seed{seed}_meta.npz")
        out_path = os.path.join(args.setting, f"shift_seed{seed}.json")
        if not os.path.exists(meta_path) or os.path.exists(out_path):
            continue
        meta = np.load(meta_path)
        mu, sd, flip = meta["mu"], meta["sd"], float(meta["pair_flip"])
        teacher = SmallCNN().to(dev)
        teacher.load_state_dict(torch.load(os.path.join(ck, f"seed{seed}_teacher.pt"), map_location=dev))
        rng = np.random.default_rng(20_000 + seed)            # flips of the teacher's labels on shifted images
        tlab = {c: v2.pair_flip(v2.teacher_predict(teacher, images[c]), flip, rng) for c in args.corruptions}
        xs = {c: torch.as_tensor((z[c] - mu) / sd, dtype=torch.float32, device=dev) for c in args.corruptions}
        res = {}
        for f in sorted(os.listdir(ck)):
            if not f.startswith(f"seed{seed}_") or not f.endswith(".pt") or f.endswith("_teacher.pt"):
                continue
            name = f[len(f"seed{seed}_"):-3]
            mode, cfg = v2.ALL_METHODS[name]
            model = (v2.Ensemble(z[args.corruptions[0]].shape[1], k=args.ens_k, dropout=args.dropout) if cfg.get("ens")
                     else v2.Head(z[args.corruptions[0]].shape[1], dropout=args.dropout)).to(dev)
            model.load_state_dict(torch.load(os.path.join(ck, f), map_location=dev))
            res[name] = {}
            for c in args.corruptions:
                soft, mean, u = v2.predictive_big(model, xs[c], args.mc_test)
                for s in range(5):
                    sl = slice(s * 10000, (s + 1) * 10000)
                    m = v2.metrics(soft[sl], mean[sl], {k: v[sl] for k, v in u.items()}, labels[sl], tlab[c][sl])
                    m["teacher_accuracy"] = float((tlab[c][sl] == labels[sl]).mean())
                    res[name][f"{c}_{s + 1}"] = m
        with open(out_path, "w") as fh:
            json.dump({"seed": seed, "results": res}, fh, indent=1)
        print(f"{args.setting} seed {seed}: {len(res)} methods evaluated under shift", flush=True)


if __name__ == "__main__":
    main()

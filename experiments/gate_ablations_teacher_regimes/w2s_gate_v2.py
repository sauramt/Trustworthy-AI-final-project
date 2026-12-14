"""Uncertainty-gated weak-to-strong, v2: GPU, harder teachers, distribution shift, ensemble student.

G3 final project, Trustworthy AI (NYCU 536904), Fall 2026. Extends `w2s_gate.py` (the 10-seed CPU run of
30 Nov, kept unchanged as the provenance of those numbers) and reuses its helpers (split, teacher network,
head, MC Dropout statistics, metrics). New in v2:

1. Device-agnostic (CUDA when available) so a full grid of settings runs on one laptop GPU.
2. Harder / different teachers, to test where the uncertainty gate should matter more:
   --teacher-epochs E   weaker (1) or stronger (10) small-CNN teacher (the CPU run used 3);
   --pair-flip p        STRUCTURED teacher errors: one-way confusions inside three similar pairs: whenever the
                        teacher predicts cat, truck or horse, the label becomes dog, automobile or deer with
                        probability p (one-way so that the labels stay informative; a symmetric swap at
                        p = 0.5 would not be learnable). The flip is part of the teacher (applied to its labels
                        on the student, validation, test and shifted test images).
3. Distribution shift (--shift): every head is also evaluated on CIFAR-10-C (Hendrycks & Dietterich 2019)
   corruptions x severities 1-5, with the same metrics; the teacher labels the corrupted images too, so
   "copied errors" stay defined under shift.
4. Ensemble student (methods E*): 5 independently initialised heads trained together; the gate and all
   uncertainty scores use the ensemble's disagreement (U09's second estimator) instead of MC Dropout.
   Tests whether the weak model-uncertainty signal of the CPU run is a property of MC Dropout on a small head.

Methods (alpha_max = 0.5, A02 warm-up 20 %): A, B, C, D0/25/50/75/100, Drand25/50/75, D50tot, ceiling as in
w2s_gate.py; ensemble versions EA (weak labels only), EB (A02, each member hardens its own argmax),
E0/E50/E75/E100 (gated on ensemble mutual information), Erand50 (random gate), E50tot (total uncertainty).

Usage:
    python w2s_gate_v2.py --out gpu_out/base --seeds 0 1 2 --shift
    python w2s_gate_v2.py --out gpu_out/weak --teacher-epochs 1
    python w2s_gate_v2.py --out gpu_out/pairs --pair-flip 0.5
Inputs: <cache>/dino_vits16_cifar10.npz (extract_features.py); for --shift also
        <cache>/dino_vits16_cifar10c.npz (extract_c10c.py) and the CIFAR-10-C .npy images in --c10c.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# helpers shared with the CPU run (identical code, so results stay comparable)
from w2s_gate import (NUM_CLASSES, Head, SmallCNN, accuracy_at_coverage, auroc, aurc, ece, entropy,
                      load_cifar, mc_stats, stratified_split)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAIRS = [(3, 5), (9, 1), (7, 4)]                     # one-way: cat->dog, truck->automobile, horse->deer
CORRUPTIONS = ["gaussian_noise", "defocus_blur", "contrast", "jpeg_compression"]

# name -> (mode, settings). Modes: "A", "B", "C", "Cnorm", "G" (gated self-target), "ceiling".
# "ens": True trains a 5-member ensemble instead of one MC-Dropout head.
ALL_METHODS = {
    "A": ("A", {}), "B": ("B", {}), "C": ("C", {}),
    "D0": ("G", {"q": 0.0, "gate": "model"}), "D25": ("G", {"q": 0.25, "gate": "model"}),
    "D50": ("G", {"q": 0.5, "gate": "model"}), "D75": ("G", {"q": 0.75, "gate": "model"}),
    "D100": ("G", {"q": 1.0, "gate": "model"}),
    "Drand25": ("G", {"q": 0.25, "gate": "random"}), "Drand50": ("G", {"q": 0.5, "gate": "random"}),
    "Drand75": ("G", {"q": 0.75, "gate": "random"}),
    "D50tot": ("G", {"q": 0.5, "gate": "total"}),
    "EA": ("A", {"ens": True}), "EB": ("B", {"ens": True}),
    "E0": ("G", {"q": 0.0, "gate": "model", "ens": True}),
    "E50": ("G", {"q": 0.5, "gate": "model", "ens": True}),
    "E75": ("G", {"q": 0.75, "gate": "model", "ens": True}),
    "E100": ("G", {"q": 1.0, "gate": "model", "ens": True}),
    "Erand50": ("G", {"q": 0.5, "gate": "random", "ens": True}),
    "E50tot": ("G", {"q": 0.5, "gate": "total", "ens": True}),
    "ceiling": ("ceiling", {}),
}
PRESETS = {
    "core": ["A", "B", "C", "D0", "D25", "D50", "D75", "D100", "Drand25", "Drand50", "Drand75", "D50tot", "ceiling"],
    "ens": ["EA", "EB", "E0", "E50", "E75", "E100", "Erand50", "E50tot"],
}
PRESETS["all"] = PRESETS["core"] + PRESETS["ens"]


# ----------------------------------------------------------------------------- teacher (device-aware)
def to_tensor_32(images):
    """uint8 NHWC array -> CIFAR-normalised float NCHW tensor on DEV."""
    x = torch.from_numpy(images).to(DEV).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], device=DEV).view(1, 3, 1, 1)
    return (x - mean) / std


def train_teacher(images, labels, epochs, seed):
    """Small CNN trained on its own 20k images with TRUE labels (same recipe as the CPU run)."""
    torch.manual_seed(seed)
    model = SmallCNN().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, y = to_tensor_32(images), torch.from_numpy(labels).to(DEV)
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(x), device=DEV).split(128):
            opt.zero_grad()
            F.cross_entropy(model(x[b]), y[b]).backward()
            opt.step()
    return model


@torch.no_grad()
def teacher_predict(model, images):
    """Hard teacher labels, computed in chunks of 2000 images."""
    model.eval()
    out = []
    for i in range(0, len(images), 2000):
        out.append(model(to_tensor_32(images[i:i + 2000])).argmax(1).cpu())
    return torch.cat(out).numpy()


def pair_flip(labels, p, rng):
    """Structured teacher errors: ONE-WAY confusions (cat->dog, truck->automobile, horse->deer) with probability p.

    One-directional on purpose: a symmetric swap at p = 0.5 would make the weak label independent of the true
    class inside each pair (not learnable). With one-way flips the teacher stays informative for any p < 1:
    it is systematically biased towards dog, automobile and deer.
    """
    if p <= 0:
        return labels
    out = labels.copy()
    flip = rng.random(len(labels)) < p                 # one coin per image
    for src, dst in PAIRS:
        out[flip & (labels == src)] = dst
    return out


# ----------------------------------------------------------------------------- student
class Ensemble(nn.Module):
    """K independently initialised MLP heads; forward returns stacked logits (K, N, C)."""

    def __init__(self, dim, k=5, dropout=0.2):
        super().__init__()
        self.members = nn.ModuleList([Head(dim, dropout=dropout) for _ in range(k)])

    def forward(self, x):
        return torch.stack([m(x) for m in self.members])


@torch.no_grad()
def ens_stats(model, x):
    """Ensemble mean softmax and the three uncertainties from member disagreement (members in eval mode)."""
    was_training = model.training
    model.eval()
    probs = F.softmax(model(x), -1)                     # (K, N, C)
    model.train(was_training)
    mean = probs.mean(0)
    total, data = entropy(mean), entropy(probs).mean(0)
    return mean, {"total": total, "data": data, "model": (total - data).clamp_min(0)}


@torch.no_grad()
def predictive(model, x, passes):
    """(deterministic prediction, mean used for uncertainty, uncertainties) for either student type."""
    if isinstance(model, Ensemble):
        mean, u = ens_stats(model, x)
        return mean, mean, u
    model.eval()
    soft = F.softmax(model(x), 1)                       # dropout off
    mc, u = mc_stats(model, x, passes)                  # dropout on, T passes
    return soft, mc, u


def batched(fn, x, size=8192):
    """Apply fn to x in chunks and concatenate (keeps the 50k-image shift sets within GPU memory)."""
    outs = [fn(x[i:i + size]) for i in range(0, len(x), size)]
    return outs


def predictive_big(model, x, passes):
    """predictive() on a large tensor, chunked."""
    parts = batched(lambda c: predictive(model, c, passes), x)
    soft = torch.cat([p[0] for p in parts]); mean = torch.cat([p[1] for p in parts])
    u = {k: torch.cat([p[2][k] for p in parts]) for k in ("total", "data", "model")}
    return soft, mean, u


def train_head(mode, cfg, x, y, x_val, y_val, args, seed, y_true=None):
    """Train one student (MC-Dropout head or ensemble) with the A02 loss and the method's self-target."""
    torch.manual_seed(seed)
    ens = cfg.get("ens", False)
    model = (Ensemble(x.shape[1], k=args.ens_k, dropout=args.dropout) if ens
             else Head(x.shape[1], dropout=args.dropout)).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_total = args.epochs * math.ceil(len(x) / args.batch)
    warmup = max(1, int(args.warmup * steps_total))
    alpha_max = cfg.get("alpha", args.alpha_max)
    q, gate_type = cfg.get("q"), cfg.get("gate")
    step, best_acc, best_state = 0, -1.0, None
    gate = {"hard_n": 0, "hard_err": 0, "soft_n": 0, "soft_err": 0}
    for _ in range(args.epochs):
        model.train()
        for b in torch.randperm(len(x), device=DEV).split(args.batch):
            ramp = min(1.0, step / warmup)
            out = model(x[b])
            members = list(out) if ens else [out]        # list of (B, C) logits, one per member

            # ---- per-image alpha
            if mode in ("A", "ceiling"):
                alpha = torch.zeros(len(b), device=DEV)
            elif mode in ("B", "G"):
                alpha = torch.full((len(b),), alpha_max * ramp, device=DEV)
            elif mode in ("C", "Cnorm"):                 # MC-Dropout head only
                _, u = mc_stats(model, x[b], args.mc_train)
                w = 1.0 - u["total"] / math.log(NUM_CLASSES)
                if mode == "Cnorm":
                    w = w / w.mean().clamp_min(1e-6)
                alpha = (alpha_max * ramp * w).clamp(max=1.0)
            else:
                raise ValueError(mode)

            # ---- gated self-target, shared by all members
            target = None
            if mode == "G":
                mean, u = ens_stats(model, x[b]) if ens else mc_stats(model, x[b], args.mc_train)
                n_hard = int(round(q * len(b)))
                order = torch.randperm(len(b), device=DEV) if gate_type == "random" else u[gate_type].argsort()
                hard = torch.zeros(len(b), dtype=torch.bool, device=DEV)
                hard[order[:n_hard]] = True
                target = torch.where(hard.unsqueeze(1), F.one_hot(mean.argmax(1), NUM_CLASSES).float(), mean)
                if y_true is not None and ramp >= 1.0:
                    err = y[b] != y_true[b]
                    gate["hard_n"] += int(hard.sum()); gate["hard_err"] += int((err & hard).sum())
                    gate["soft_n"] += int((~hard).sum()); gate["soft_err"] += int((err & ~hard).sum())

            # ---- A02 loss per member, averaged over members
            loss = 0.0
            for lg in members:
                if target is not None:
                    self_loss = -(target * F.log_softmax(lg, 1)).sum(1)
                else:                                    # A02: the member's own single-pass argmax
                    self_loss = F.cross_entropy(lg, lg.detach().argmax(1), reduction="none")
                loss = loss + ((1 - alpha) * F.cross_entropy(lg, y[b], reduction="none")
                               + alpha * self_loss).mean()
            loss = loss / len(members)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        with torch.no_grad():                            # early stopping on weak-label validation accuracy
            soft = predictive(model, x_val, 1)[0] if ens else F.softmax(model.eval()(x_val), 1)
            acc = (soft.argmax(1) == y_val).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    info = {}
    if gate["hard_n"]:
        info["teacher_err_hardened"] = gate["hard_err"] / gate["hard_n"]
    if gate["soft_n"]:
        info["teacher_err_soft"] = gate["soft_err"] / gate["soft_n"]
    return model, info


def metrics(soft, mean, u, y, teacher):
    """The metric set of the CPU run for one (prediction, uncertainty) pair on one labelled set."""
    soft_np = soft.cpu().numpy()
    pred = soft_np.argmax(1)
    correct = (pred == y).astype(float)
    wrong = correct == 0
    copied = wrong & (pred == teacher)
    keep = (correct == 1) | copied
    s_mc = (u["total"] / math.log(NUM_CLASSES)).cpu().numpy()
    s_model = u["model"].cpu().numpy()
    return {
        "accuracy": float(correct.mean()),
        "ece": ece(soft_np.max(1), correct),
        "acc@80_mc": accuracy_at_coverage(s_mc, correct, 0.8),
        "aurc_mc": aurc(s_mc, correct),
        "auroc_errors_mc": auroc(s_mc, wrong),
        "auroc_errors_model": auroc(s_model, wrong),
        "auroc_copied_mc": auroc(s_mc[keep], copied[keep]),
        "share_of_errors_copied": float(copied.sum() / max(1, wrong.sum())),
    }


# ----------------------------------------------------------------------------- one seed
def run_seed(seed, args, feats, images, shift):
    t0 = time.time()
    (tr_img, tr_y), (te_img, te_y) = images
    i_teacher, i_student, i_val = stratified_split(tr_y, [20000, 25000, 5000], seed)
    teacher = train_teacher(tr_img[i_teacher], tr_y[i_teacher], args.teacher_epochs, seed)
    rng = np.random.default_rng(10_000 + seed)           # the structured-error coin flips of this seed
    weak = {k: pair_flip(teacher_predict(teacher, img), args.pair_flip, rng)
            for k, img in (("student", tr_img[i_student]), ("val", tr_img[i_val]), ("test", te_img))}
    teacher_acc = float((weak["test"] == te_y).mean())
    ckdir = os.path.join(args.out, "ckpt")                # checkpoints: lets eval_shift.py evaluate without retraining
    os.makedirs(ckdir, exist_ok=True)
    torch.save(teacher.state_dict(), os.path.join(ckdir, f"seed{seed}_teacher.pt"))
    shift_teacher = {}
    if shift is not None:                                 # teacher labels of every corrupted test image
        for c in args.corruptions:
            shift_teacher[c] = pair_flip(teacher_predict(teacher, shift["images"][c]), args.pair_flip, rng)

    fx, tx = feats["train_x"], feats["test_x"]
    mu, sd = fx[i_student].mean(0), fx[i_student].std(0) + 1e-6
    T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=DEV)
    xs, xv, xt = T((fx[i_student] - mu) / sd), T((fx[i_val] - mu) / sd), T((tx - mu) / sd)
    ys_true, ys_weak = T(tr_y[i_student], torch.long), T(weak["student"], torch.long)
    yv_true, yv_weak = T(tr_y[i_val], torch.long), T(weak["val"], torch.long)
    train_err = (weak["student"] != tr_y[i_student])
    xshift = {c: T((shift["feats"][c] - mu) / sd) for c in args.corruptions} if shift is not None else {}
    np.savez(os.path.join(ckdir, f"seed{seed}_meta.npz"), mu=mu, sd=sd, test_weak=weak["test"],
             student=i_student, val=i_val, teacher=i_teacher, teacher_epochs=args.teacher_epochs, pair_flip=args.pair_flip)
    print(f"[seed {seed}] teacher acc {teacher_acc:.4f}, weak-label acc {1 - train_err.mean():.4f} "
          f"({time.time() - t0:.0f} s)", flush=True)

    results = {}
    for name in args.methods:
        mode, cfg = ALL_METHODS[name]
        if mode == "ceiling":
            model, info = train_head("ceiling", cfg, xs, ys_true, xv, yv_true, args, seed)
        else:
            model, info = train_head(mode, cfg, xs, ys_weak, xv, yv_weak, args, seed, y_true=ys_true)
        torch.save(model.state_dict(), os.path.join(ckdir, f"seed{seed}_{name}.pt"))
        soft, mean, u = predictive(model, xt, args.mc_test)
        res = metrics(soft, mean, u, te_y, weak["test"])
        _, _, utr = predictive(model, xs, args.mc_test)   # does the student's uncertainty flag teacher errors?
        for k in ("total", "data", "model"):
            res[f"train_auroc_teacher_err_{k}"] = auroc(utr[k].cpu().numpy(), train_err)
        res.update(info)
        if xshift:                                        # severity s = rows s*10000 ... (s+1)*10000 - 1
            res["shift"] = {}
            for c in args.corruptions:
                soft_c, mean_c, u_c = predictive_big(model, xshift[c], args.mc_test)
                for s in range(5):
                    sl = slice(s * 10000, (s + 1) * 10000)
                    res["shift"][f"{c}_{s + 1}"] = metrics(
                        soft_c[sl], mean_c[sl], {k: v[sl] for k, v in u_c.items()},
                        te_y, shift_teacher[c][sl])
                    res["shift"][f"{c}_{s + 1}"]["teacher_accuracy"] = float((shift_teacher[c][sl] == te_y).mean())
        results[name] = res
        print(f"[seed {seed}] {name:8s} acc {res['accuracy']:.4f} ece {res['ece']:.4f} "
              f"auroc {res['auroc_errors_mc']:.4f} ({time.time() - t0:.0f} s)", flush=True)

    if "ceiling" in results:
        gap = results["ceiling"]["accuracy"] - teacher_acc
        for r in results.values():
            r["pgr"] = (r["accuracy"] - teacher_acc) / gap if gap > 0 else float("nan")
    out = {"seed": seed, "teacher_accuracy": teacher_acc, "weak_label_accuracy_student": float(1 - train_err.mean()),
           "seconds": time.time() - t0, "args": {k: v for k, v in vars(args).items()}, "results": results}
    with open(os.path.join(args.out, f"seed{seed}.json"), "w") as f:
        json.dump(out, f, indent=1)


def main():
    global DEV
    p = argparse.ArgumentParser()
    p.add_argument("--cifar", default="data")
    p.add_argument("--c10c", default="data/CIFAR-10-C")
    p.add_argument("--cache", default="cache")
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--methods", default="core", help="preset (core, ens, all) or comma-separated names")
    p.add_argument("--teacher-epochs", type=int, default=3)
    p.add_argument("--pair-flip", type=float, default=0.0)
    p.add_argument("--shift", action="store_true")
    p.add_argument("--corruptions", nargs="+", default=CORRUPTIONS)
    p.add_argument("--ens-k", type=int, default=5)
    p.add_argument("--alpha-max", type=float, default=0.5)
    p.add_argument("--warmup", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--mc-train", type=int, default=10)
    p.add_argument("--mc-test", type=int, default=20)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    if args.device:
        DEV = torch.device(args.device)
    args.methods = PRESETS.get(args.methods, None) or args.methods.split(",")
    os.makedirs(args.out, exist_ok=True)
    print(f"device {DEV}; methods {args.methods}", flush=True)

    feats = dict(np.load(os.path.join(args.cache, "dino_vits16_cifar10.npz")))
    images = load_cifar(args.cifar)
    assert (feats["train_y"] == images[0][1]).all() and (feats["test_y"] == images[1][1]).all()
    shift = None
    if args.shift:
        z = np.load(os.path.join(args.cache, "dino_vits16_cifar10c.npz"))
        labels = np.load(os.path.join(args.c10c, "labels.npy"))
        assert (labels == np.tile(images[1][1], 5)).all(), "CIFAR-10-C labels do not match the test set order"
        shift = {"feats": {c: z[c] for c in args.corruptions},
                 "images": {c: np.load(os.path.join(args.c10c, f"{c}.npy")) for c in args.corruptions}}
    for seed in args.seeds:
        if os.path.exists(os.path.join(args.out, f"seed{seed}.json")):
            print(f"[seed {seed}] done already, skipped")
            continue
        run_seed(seed, args, feats, images, shift)


if __name__ == "__main__":
    main()

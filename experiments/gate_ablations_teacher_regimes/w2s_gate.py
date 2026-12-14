"""Uncertainty-gated weak-to-strong generalization on CIFAR-10: re-run with the confounds fixed.

G3 final project, Trustworthy AI (NYCU 536904), Fall 2026. Built on the group pilot
(`pilot/pilot.py` in the group repo, Djamel, 16 Nov 2026): same data split, same weak teacher, same
frozen DINO ViT-S/16 student with an MLP head, same training loop, same metrics. What changes:

1. Confound fixes found in the pilot (recorded 17 Nov in PROJECT.md):
   (a) Self-target source. Method B (A02) hardens the argmax of ONE dropout pass, the gated method D
       hardens the argmax of the MC mean of 10 passes, so D vs B differed in two ways at once.
       -> D100 = gated method with q = 1: the MC-mean target hardened everywhere. D100 - B isolates
          the target source; D50 - D100 isolates the gate.
   (b) Uncertainty type. C weights by TOTAL uncertainty (entropy of the MC mean), D gates on MODEL
       uncertainty (mutual information). -> D50tot gates on total uncertainty (same as C) and
       D50data on data uncertainty (mean entropy of the passes), so all three U09 terms are tested.
   (c) No all-soft control. -> D0 = q = 0: the soft MC mean everywhere, never hardened. D50 - D0
       separates "gated" from "soft".
   (d) 3 seeds. -> 10 seeds by default; aggregate.py runs paired tests on the per-seed differences.
2. Professor's feedback on the 18 Nov proposal:
   - q ablation: q in {0, 0.25, 0.5, 0.75, 1} for the uncertainty gate, and a random gate at
     q in {0.25, 0.5, 0.75} (at q = 0 and q = 1 the random and the uncertainty gates coincide).
   - alpha ablation: alpha_max in {0.25, 0.5, 0.75} for B and for D50 (A02's linear warm-up kept).
3. Extra evaluation: AURC (area under the risk-coverage curve, promised on the 18 Nov slide 8) and,
   on the student's own training set, the AUROC of each uncertainty for the images the teacher
   mislabelled (does the trained student's uncertainty point at the teacher's errors?).

Methods (alpha_max = 0.5 and A02's 20 % linear warm-up unless the name says otherwise):
    A           cross-entropy on weak labels only (alpha = 0)
    B           A02 confidence loss, self-target = argmax of the single training pass (as the pilot)
    C           alpha per image: alpha_i = alpha_max * (1 - u_i), u_i = normalised MC entropy (total)
    Cnorm       C rescaled so that the batch mean of alpha_i equals alpha_max
    Bprime      B with alpha equal to the mean alpha_i used by C
    D{q}        gated self-target: hard one-hot(argmax MC mean) on the share q of the batch with the
                lowest MODEL uncertainty, soft MC mean elsewhere; q in {0, 25, 50, 75, 100}
    Drand{q}    same with a random gate (control), q in {25, 50, 75}
    D50tot      D50 gated on TOTAL uncertainty;  D50data: gated on DATA uncertainty
    B_a25/B_a75, D50_a25/D50_a75   alpha_max = 0.25 / 0.75
    ceiling     same head trained on true labels (upper bound for PGR)

Inputs : <cache>/dino_vits16_cifar10.npz (extract_features.py) and the CIFAR-10 images (teacher).
Outputs: results/seed{s}.json (all metrics), results/probs_seed{s}.npz (test probabilities of the
         main methods, for figures), results/labels_seed{s}.npz (split indices and weak labels).
Usage  : python w2s_gate.py --seeds 0 1 2 3 4 5 6 7 8 9      (CPU, a few minutes per seed)
         python w2s_gate.py --smoke                          (synthetic data, seconds, no files needed)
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

NUM_CLASSES = 10

# ----------------------------------------------------------------------------- method table
# Each entry: (name, mode, settings). Modes: "A", "B", "C", "Cnorm", "G" (gated self-target),
# "ceiling". Order matters: Bprime needs the mean alpha that C used, so C must come first.
METHODS = [
    ("A", "A", {}),
    ("B", "B", {}),
    ("C", "C", {}),
    ("Cnorm", "Cnorm", {}),
    ("Bprime", "B", {"alpha_from": "C"}),
    ("D0", "G", {"q": 0.0, "gate": "model"}),
    ("D25", "G", {"q": 0.25, "gate": "model"}),
    ("D50", "G", {"q": 0.5, "gate": "model"}),
    ("D75", "G", {"q": 0.75, "gate": "model"}),
    ("D100", "G", {"q": 1.0, "gate": "model"}),
    ("Drand25", "G", {"q": 0.25, "gate": "random"}),
    ("Drand50", "G", {"q": 0.5, "gate": "random"}),
    ("Drand75", "G", {"q": 0.75, "gate": "random"}),
    ("D50tot", "G", {"q": 0.5, "gate": "total"}),
    ("D50data", "G", {"q": 0.5, "gate": "data"}),
    ("B_a25", "B", {"alpha": 0.25}),
    ("B_a75", "B", {"alpha": 0.75}),
    ("D50_a25", "G", {"q": 0.5, "gate": "model", "alpha": 0.25}),
    ("D50_a75", "G", {"q": 0.5, "gate": "model", "alpha": 0.75}),
    ("ceiling", "ceiling", {}),
]
# Methods whose test-set probabilities are saved for figures (reliability diagrams, examples)
SAVE_PROBS = ("A", "B", "C", "D0", "D50", "D100", "Drand50", "ceiling")


# ----------------------------------------------------------------------------- data
def stratified_split(labels, sizes, seed):
    """Split indices into consecutive parts of the given sizes, stratified by class.

    Copied unchanged from the pilot, so a given seed selects exactly the same images as there.
    """
    rng = np.random.default_rng(seed)
    parts = [[] for _ in sizes]
    total = sum(sizes)
    for c in range(NUM_CLASSES):
        idx = rng.permutation(np.where(labels == c)[0])   # this class's images, shuffled
        start = 0
        for k, size in enumerate(sizes):
            n = round(len(idx) * size / total)               # same class balance in every part
            parts[k].append(idx[start:start + n])
            start += n
    return [np.sort(np.concatenate(p)) for p in parts]


def load_cifar(root, download=False):
    """CIFAR-10 images (uint8 NHWC) and labels; downloads only when asked (--download)."""
    from torchvision.datasets import CIFAR10
    train = CIFAR10(root, train=True, download=download)
    test = CIFAR10(root, train=False, download=download)
    return (train.data, np.array(train.targets)), (test.data, np.array(test.targets))


# -------------------------------------------------------------------------- weak teacher
class SmallCNN(nn.Module):
    """AlexNet-style network for 32x32 images (the pilot's weak teacher, unchanged)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Linear(256, NUM_CLASSES))

    def forward(self, x):
        return self.classifier(self.features(x))


def to_tensor_32(images):
    """uint8 NHWC array -> CIFAR-normalised float NCHW tensor."""
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
    return (x - mean) / std


def train_teacher(images, labels, epochs, seed):
    """Train the weak teacher on its own 20k images with TRUE labels (only place they are used)."""
    torch.manual_seed(seed)
    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, y = to_tensor_32(images), torch.from_numpy(labels)
    for _ in range(epochs):                       # few epochs on purpose: the teacher must be weak
        model.train()
        for b in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            F.cross_entropy(model(x[b]), y[b]).backward()
            opt.step()
    return model


@torch.no_grad()
def teacher_predict(model, images):
    """Hard labels of the teacher (these are the weak labels the student learns from)."""
    model.eval()
    x = to_tensor_32(images)
    return torch.cat([model(x[i:i + 1000]).argmax(1) for i in range(0, len(x), 1000)]).numpy()


# ----------------------------------------------------------------------------- student head
class Head(nn.Module):
    """MLP head on the frozen 384-d DINO features; dropout makes MC Dropout possible."""

    def __init__(self, dim, hidden=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, NUM_CLASSES))

    def forward(self, x):
        return self.net(x)


def entropy(p):
    """Shannon entropy in nats along the last axis (clamped so that 0 log 0 = 0)."""
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


@torch.no_grad()
def mc_stats(model, x, passes):
    """MC Dropout: mean softmax and the three U09 uncertainties over `passes` stochastic passes.

    total = H(mean p)                 (predictive entropy)
    data  = mean_t H(p_t)             (expected entropy, aleatoric)
    model = total - data              (mutual information, epistemic; clamped at 0)
    """
    was_training = model.training
    model.train()                                  # dropout ON for the stochastic passes
    probs = torch.stack([F.softmax(model(x), 1) for _ in range(passes)])   # (T, N, K)
    model.train(was_training)
    mean = probs.mean(0)
    total = entropy(mean)
    data = entropy(probs).mean(0)
    return mean, {"total": total, "data": data, "model": (total - data).clamp_min(0)}


def train_head(mode, cfg, x, y, x_val, y_val, args, seed, y_true=None, alpha_c=None):
    """Train one student head and return (best model by validation accuracy, info dict).

    mode / cfg: see METHODS. y and y_val are the labels the student may see (weak labels, or true
    labels for the ceiling). y_true is never used for training: it only feeds the gate diagnostic.
    """
    torch.manual_seed(seed)                        # same initial head for every method of a seed
    model = Head(x.shape[1], dropout=args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_total = args.epochs * math.ceil(len(x) / args.batch)
    warmup = max(1, int(args.warmup * steps_total))                # A02: linear ramp of alpha
    alpha_max = cfg.get("alpha", args.alpha_max)
    if cfg.get("alpha_from") == "C":               # Bprime: same mean alpha as C used
        alpha_max = alpha_c
    q, gate_type = cfg.get("q"), cfg.get("gate")
    step, best_acc, best_state, alphas = 0, -1.0, None, []
    gate = {"hard_n": 0, "hard_err": 0, "soft_n": 0, "soft_err": 0}
    for _ in range(args.epochs):
        model.train()
        for b in torch.randperm(len(x)).split(args.batch):
            ramp = min(1.0, step / warmup)          # 0 -> 1 over the first 20 % of steps
            logits = model(x[b])                    # the training pass (dropout on, with grad)

            # ---- per-image weight alpha of the self-target term
            if mode in ("A", "ceiling"):
                alpha = torch.zeros(len(b))
            elif mode in ("B", "G"):
                alpha = torch.full((len(b),), alpha_max * ramp)
            elif mode in ("C", "Cnorm"):
                mean, u = mc_stats(model, x[b], args.mc_train)
                w = 1.0 - u["total"] / math.log(NUM_CLASSES)   # 1 - normalised entropy
                if mode == "Cnorm":                 # rescale: batch mean of alpha_i = alpha_max
                    w = w / w.mean().clamp_min(1e-6)
                alpha = (alpha_max * ramp * w).clamp(max=1.0)
            else:
                raise ValueError(mode)

            # ---- the self-target and its cross-entropy
            if mode == "G":
                mean, u = mc_stats(model, x[b], args.mc_train)   # T passes, no gradient
                n_hard = int(round(q * len(b)))
                if gate_type == "random":
                    order = torch.randperm(len(b))
                else:                                # lowest uncertainty of the chosen type first
                    order = u[gate_type].argsort()
                hard = torch.zeros(len(b), dtype=torch.bool)
                hard[order[:n_hard]] = True
                target = torch.where(hard.unsqueeze(1),
                                     F.one_hot(mean.argmax(1), NUM_CLASSES).float(), mean)
                self_loss = -(target * F.log_softmax(logits, 1)).sum(1)   # CE with a soft target
                if y_true is not None and ramp >= 1.0:   # gate diagnostic, after warm-up only
                    err = y[b] != y_true[b]                # teacher mislabelled this image
                    gate["hard_n"] += int(hard.sum()); gate["hard_err"] += int((err & hard).sum())
                    gate["soft_n"] += int((~hard).sum()); gate["soft_err"] += int((err & ~hard).sum())
            else:
                own = logits.detach().argmax(1)      # A02 f_hat: argmax of this single pass
                self_loss = F.cross_entropy(logits, own, reduction="none")

            # ---- A02 confidence loss, written per image: (1 - a) CE(f, f_w) + a CE(f, target)
            loss = ((1 - alpha) * F.cross_entropy(logits, y[b], reduction="none")
                    + alpha * self_loss).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ramp >= 1.0:
                alphas.append(alpha.mean().item())
            step += 1
        model.eval()                                 # early stopping on labels the student may see
        with torch.no_grad():
            acc = (model(x_val).argmax(1) == y_val).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    info = {"mean_alpha": float(np.mean(alphas)) if alphas else 0.0, "alpha_max": alpha_max}
    if gate["hard_n"]:
        info["teacher_err_hardened"] = gate["hard_err"] / gate["hard_n"]
    if gate["soft_n"]:
        info["teacher_err_soft"] = gate["soft_err"] / gate["soft_n"]
    return model, info


# ----------------------------------------------------------------------------- metrics
def ece(conf, correct, bins=15):
    """Expected calibration error with 15 equal-width confidence bins (as the pilot)."""
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def accuracy_at_coverage(uncertainty, correct, coverage):
    """Accuracy on the `coverage` share of images with the lowest uncertainty."""
    keep = np.argsort(uncertainty, kind="stable")[:int(round(coverage * len(correct)))]
    return float(correct[keep].mean())


def aurc(uncertainty, correct):
    """Area under the risk-coverage curve: mean error rate over all coverage levels (lower = better)."""
    err = 1.0 - correct[np.argsort(uncertainty, kind="stable")]
    return float((np.cumsum(err) / np.arange(1, len(err) + 1)).mean())


def auroc(score, positive):
    """P(score of a positive > score of a negative), ties count half (rank formula, as the pilot)."""
    positive = positive.astype(bool)
    n_pos, n_neg = positive.sum(), (~positive).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    sorted_score = score[order]
    start = 0                                        # average the ranks of tied scores
    for end in range(1, len(score) + 1):
        if end == len(score) or sorted_score[end] != sorted_score[start]:
            ranks[order[start:end]] = (start + 1 + end) / 2.0
            start = end
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@torch.no_grad()
def evaluate(model, x_test, y_test, teacher_test, args, x_train=None, train_err=None):
    """All test metrics of one head, plus the training-set teacher-error diagnostic."""
    model.eval()
    soft = F.softmax(model(x_test), 1)                         # deterministic prediction
    mc, u = mc_stats(model, x_test, args.mc_test)              # 20 MC Dropout passes
    pred = soft.argmax(1).numpy()
    correct = (pred == y_test).astype(float)
    wrong = correct == 0
    copied = wrong & (pred == teacher_test)                    # same mistake as the teacher
    keep = (correct == 1) | copied                             # copied errors vs correct answers
    res = {
        "accuracy": float(correct.mean()),
        "ece": ece(soft.max(1).values.numpy(), correct),
        "share_of_errors_copied": float(copied.sum() / max(1, wrong.sum())),
    }
    scores = {"softmax": (1 - soft.max(1).values).numpy(),     # 1 - max softmax
              "mc": (u["total"] / math.log(NUM_CLASSES)).numpy(),   # normalised MC entropy
              "model": u["model"].numpy()}                     # mutual information
    for name, s in scores.items():
        res[f"acc@80_{name}"] = accuracy_at_coverage(s, correct, 0.8)
        res[f"acc@90_{name}"] = accuracy_at_coverage(s, correct, 0.9)
        res[f"aurc_{name}"] = aurc(s, correct)
        res[f"auroc_errors_{name}"] = auroc(s, wrong)
        res[f"auroc_copied_{name}"] = auroc(s[keep], copied[keep])
    if x_train is not None:            # does the trained student's uncertainty flag teacher errors?
        _, u_tr = mc_stats(model, x_train, args.mc_test)
        for name in ("total", "data", "model"):
            res[f"train_auroc_teacher_err_{name}"] = auroc(u_tr[name].numpy(), train_err)
    return res, soft.numpy(), mc.numpy(), u["model"].numpy()


# ----------------------------------------------------------------------------- one seed
def synthetic_data(seed):
    """Small stand-in for the real pipeline (used by --smoke), copied from the pilot."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 1.0, (NUM_CLASSES, 64))

    def make(n):
        y = rng.integers(0, NUM_CLASSES, n)
        x = centres[y] + rng.normal(0, 2.2, (n, 64))
        confuse = rng.random(n) < np.where(y % 2 == 0, 0.45, 0.10)   # class-dependent errors
        weak = np.where(confuse, (y + 1) % NUM_CLASSES, y)
        return x.astype(np.float32), y, weak

    return {"student": make(4000), "val": make(1000), "test": make(3000)}


def run_seed(seed, args, feats=None, images=None):
    """Teacher, weak labels, all student heads and all metrics for one seed. Returns the result dict."""
    t0 = time.time()
    torch.manual_seed(seed)
    if args.smoke:
        d = synthetic_data(seed)
        teacher_acc = float((d["test"][2] == d["test"][1]).mean())
        split = None
    else:
        (tr_img, tr_y), (te_img, te_y) = images
        i_teacher, i_student, i_val = stratified_split(tr_y, [20000, 25000, 5000], seed)
        teacher = train_teacher(tr_img[i_teacher], tr_y[i_teacher], args.teacher_epochs, seed)
        weak = {"student": teacher_predict(teacher, tr_img[i_student]),
                "val": teacher_predict(teacher, tr_img[i_val]),
                "test": teacher_predict(teacher, te_img)}
        teacher_acc = float((weak["test"] == te_y).mean())
        fx, fy, tx = feats["train_x"], feats["train_y"], feats["test_x"]
        assert (fy == tr_y).all(), "feature cache and CIFAR-10 labels are not aligned"
        d = {"student": (fx[i_student], tr_y[i_student], weak["student"]),
             "val": (fx[i_val], tr_y[i_val], weak["val"]),
             "test": (tx, te_y, weak["test"])}
        split = {"teacher": i_teacher, "student": i_student, "val": i_val}
        np.savez(os.path.join(args.out, f"labels_seed{seed}.npz"), **split,
                 weak_student=weak["student"], weak_val=weak["val"], weak_test=weak["test"])
    print(f"[seed {seed}] teacher test accuracy {teacher_acc:.4f} ({time.time() - t0:.0f} s)", flush=True)

    # standardise the features with statistics of the student set only
    mu, sd = d["student"][0].mean(0), d["student"][0].std(0) + 1e-6
    t = lambda a, dtype: torch.as_tensor(np.asarray(a), dtype=dtype)
    xs, xv, xt = (t((d[k][0] - mu) / sd, torch.float32) for k in ("student", "val", "test"))
    ys_true, ys_weak = t(d["student"][1], torch.long), t(d["student"][2], torch.long)
    yv_true, yv_weak = t(d["val"][1], torch.long), t(d["val"][2], torch.long)
    y_test, teacher_test = np.asarray(d["test"][1]), np.asarray(d["test"][2])
    train_err = (ys_weak != ys_true).numpy()                  # teacher errors on the student set
    weak_acc = float(1 - train_err.mean())

    results, probs, alpha_c = {}, {}, None
    for name, mode, cfg in METHODS:
        if args.only and name not in args.only:
            continue
        if mode == "ceiling":
            model, info = train_head("ceiling", cfg, xs, ys_true, xv, yv_true, args, seed)
        else:
            model, info = train_head(mode, cfg, xs, ys_weak, xv, yv_weak, args, seed,
                                     y_true=ys_true, alpha_c=alpha_c)
        if name == "C":
            alpha_c = info["mean_alpha"]
        res, soft, mc, um = evaluate(model, xt, y_test, teacher_test, args, xs, train_err)
        res.update(info)
        results[name] = res
        if name in SAVE_PROBS:
            probs[name] = (soft, mc, um)
        print(f"[seed {seed}] {name:8s} acc {res['accuracy']:.4f}  ece {res['ece']:.4f}  "
              f"auroc_err {res['auroc_errors_mc']:.4f}  ({time.time() - t0:.0f} s)", flush=True)

    if "ceiling" in results:                                   # PGR needs the ceiling
        gap = results["ceiling"]["accuracy"] - teacher_acc
        for r in results.values():
            r["pgr"] = (r["accuracy"] - teacher_acc) / gap if gap > 0 else float("nan")

    out = {"seed": seed, "teacher_accuracy": teacher_acc, "weak_label_accuracy_student": weak_acc,
           "seconds": time.time() - t0, "args": vars(args), "results": results}
    tag = "smoke" if args.smoke else f"seed{seed}"
    with open(os.path.join(args.out, f"{tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    if probs:
        np.savez_compressed(os.path.join(args.out, f"probs_{tag}.npz"), y_test=y_test,
                            teacher_test=teacher_test,
                            **{f"{k}_{n}": v.astype(np.float16) for k, tri in probs.items()
                               for n, v in zip(("soft", "mc", "umodel"), tri)})
    return out


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cifar", default="data")
    p.add_argument("--cache", default="cache")
    p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--only", nargs="*", default=None, help="run only these method names")
    p.add_argument("--teacher-epochs", type=int, default=3)
    p.add_argument("--alpha-max", type=float, default=0.5)
    p.add_argument("--warmup", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--mc-train", type=int, default=10)
    p.add_argument("--mc-test", type=int, default=20)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--download", action="store_true", help="download CIFAR-10 into --cifar first")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    if args.smoke:                       # a quick end-to-end check of every code path
        args.out = os.path.join(args.out, "smoke")
        args.epochs = 4
        os.makedirs(args.out, exist_ok=True)
        run_seed(0, args)
        print("smoke test OK")
        return

    os.makedirs(args.out, exist_ok=True)
    feats = dict(np.load(os.path.join(args.cache, "dino_vits16_cifar10.npz")))
    images = load_cifar(args.cifar, args.download)
    for seed in args.seeds:
        if os.path.exists(os.path.join(args.out, f"seed{seed}.json")):
            print(f"[seed {seed}] already done, skipped")
            continue
        run_seed(seed, args, feats, images)


if __name__ == "__main__":
    main()

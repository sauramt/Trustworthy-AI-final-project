"""Controlled confidence-loss experiments on frozen features (ten classes).

All self-targets and alpha weights are stop-gradient. No ground-truth student
labels enter this module's training objective or checkpoint selection.
"""
import contextlib
import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pilot.pilot import Head, auroc, ece, accuracy_at_coverage

METHODS = ("A", "B", "C", "Cmean", "Cpower2", "Crank", "CrankRandom",
           "D0", "D100", "D50", "Drand50", "Dent50", "Dagree50", "ceiling")


def stream_seed(seed, role, index=0):
    message = f"december-v1/{seed}/{role}/{index}".encode()
    return int.from_bytes(hashlib.sha256(message).digest()[:4], "little")


@contextlib.contextmanager
def rng_stream(seed, role, index, device):
    """MC, evaluation and diagnostics cannot advance training's RNG state."""
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(stream_seed(seed, role, index))
        yield


def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


@torch.no_grad()
def mc_stats(model, x, passes):
    if passes < 2:
        raise ValueError("Use at least two MC passes")
    flags = {module: module.training for module in model.modules()}
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()
    try:
        p = torch.stack([model(x).softmax(-1) for _ in range(passes)])
    finally:
        for module, flag in flags.items():
            module.training = flag
    mean = p.mean(0)
    h = entropy(mean)
    return mean, h / math.log(mean.shape[-1]), (h - entropy(p).mean(0)).clamp_min(0)


def midrank(x):
    """Ranks in [0,1]; equal values share their average rank; singleton -> 0.5."""
    if len(x) == 1:
        return torch.full_like(x, .5)
    _, inverse, counts = torch.unique(x, sorted=True, return_inverse=True, return_counts=True)
    end = counts.cumsum(0)
    average = (end - counts + end - 1).to(x.dtype) / 2
    return average[inverse] / (len(x) - 1)


def bounded_mean(weights, target):
    """Find min(1, c*w) with the requested mean, including after clipping.

    Positive floor prevents unattainable means for zero-valued weights. The floor
    is a numerical convention, not an additional tunable hyperparameter.
    """
    if not 0 <= target <= 1 or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid alpha weights/target")
    if target in (0, 1):
        return torch.full_like(weights, target)
    w = weights.detach().clamp_min(1e-6)
    if torch.equal(w, w[:1].expand_as(w)):
        return torch.full_like(w, target)
    lo, hi = 0., 1. / w.min().item()
    for _ in range(48):
        scale = (lo + hi) / 2
        if (w * scale).clamp(max=1).mean().item() < target:
            lo = scale
        else:
            hi = scale
    return (w * ((lo + hi) / 2)).clamp(max=1)


def alpha_values(method, u, maximum, ramp, generator, replay=None):
    target = maximum * ramp
    if method in ("A", "ceiling"):
        return torch.zeros_like(u)
    if method == "C":
        return (target * (1 - u)).clamp(0, 1)
    if method == "Cmean":
        if replay is None:
            raise ValueError("Cmean requires C's complete per-step alpha trajectory")
        return torch.full_like(u, replay)
    if method == "Cpower2":
        return bounded_mean((1 - u).clamp_min(0).square(), target)
    if method in ("Crank", "CrankRandom"):
        alpha = bounded_mean(1 - midrank(u), target)
        if method == "CrankRandom":
            order = torch.randperm(len(u), generator=generator).to(u.device)
            alpha = alpha[order]
        return alpha
    return torch.full_like(u, target)


def gate_mask(method, mean, u, mi, weak, generator, q=.5):
    n = len(u)
    if method == "D0":
        q = 0.
    elif method == "D100":
        q = 1.
    if method == "Drand50":
        order = torch.randperm(n, generator=generator).to(u.device)
    else:
        score = mi if method == "D50" else u
        if method == "Dagree50":
            # Harden confident disagreements first, rather than easy agreements.
            support = mean.gather(1, weak[:, None]).squeeze(1)
            score = -(1 - u) * (1 - support)
        order = torch.argsort(score, stable=True)
    mask = torch.zeros(n, dtype=torch.bool, device=u.device)
    mask[order[:round(q * n)]] = True
    return mask


def mixed_loss(logits, weak, target, alpha):
    weak_ce = F.cross_entropy(logits, weak, reduction="none")
    self_ce = -(target.detach() * logits.log_softmax(-1)).sum(-1)
    return ((1 - alpha.detach()) * weak_ce + alpha.detach() * self_ce).mean(), weak_ce, self_ce


@torch.no_grad()
def validation(model, x, weak, true=None, batch=1024):
    model.eval()
    logits = torch.cat([model(b) for b in x.split(batch)])
    result = dict(val_weak_loss=F.cross_entropy(logits, weak).item(),
                  val_weak_accuracy=(logits.argmax(1) == weak).float().mean().item())
    if true is not None:
        result.update(val_true_loss_diagnostic=F.cross_entropy(logits, true).item(),
                      val_true_accuracy_diagnostic=(logits.argmax(1) == true).float().mean().item())
    return result


def train(method, x, weak, xv, weakv, cfg, seed, *, true=None, truev=None, replay=None, epoch_callback=None):
    """Independent model, minibatch, forward-dropout, MC and gate streams.

    true/truev supply detached diagnostics only. For ceiling, the CALLER explicitly
    supplies true training/validation targets in weak/weakv instead.
    """
    if method not in METHODS:
        raise ValueError(method)
    torch.manual_seed(stream_seed(seed, "init"))
    model = Head(x.shape[1], dropout=cfg["dropout"]).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sampler = torch.Generator().manual_seed(stream_seed(seed, "sampler"))
    gate_rng = torch.Generator().manual_seed(stream_seed(seed, "gate"))
    steps = cfg["epochs"] * math.ceil(len(x) / cfg["batch"])
    warmup = max(1, int(steps * cfg["warmup"]))
    if replay is not None and len(replay) != steps:
        raise ValueError("Alpha replay length differs from scheduled steps")
    best, state, best_epoch, step = (-1., -float("inf")), None, 0, 0
    history, trajectory = [], []
    for epoch in range(cfg["epochs"]):
        model.train()
        sums = dict(train_loss=0., train_weak_ce=0., train_self_ce=0., mean_alpha=0.,
                    alpha_std=0., entropy=0., mutual_information=0., agreement=0.,
                    grad_norm=0., self_gradient_size=0., hard_n=0, hard_err=0,
                    soft_n=0, soft_err=0, hard_agree_n=0, soft_agree_n=0)
        hard_gradient_sum, soft_gradient_sum = 0., 0.
        for indices in torch.randperm(len(x), generator=sampler).split(cfg["batch"]):
            b = indices.to(x.device)
            ramp = min(1., step / warmup) if cfg["warmup"] else 1.
            # Identical primary forward masks across methods, despite MC work.
            torch.manual_seed(stream_seed(seed, "train_forward", step))
            logits = model(x[b])
            with rng_stream(seed, "mc_train", step, x.device):
                mean, u, mi = mc_stats(model, x[b], cfg["mc_train"])
            alpha = alpha_values(method, u, cfg["alpha"], ramp, gate_rng,
                                 replay[step] if replay is not None else None)
            trajectory.append(alpha.mean().item())
            if method.startswith("D"):
                hard = gate_mask(method, mean, u, mi, weak[b], gate_rng)
                target = torch.where(hard[:, None], F.one_hot(mean.argmax(1), 10).float(), mean)
                sums["hard_n"] += int(hard.sum())
                sums["soft_n"] += int((~hard).sum())
                agree = mean.argmax(1) == weak[b]
                sums["hard_agree_n"] += int((hard & agree).sum())
                sums["soft_agree_n"] += int((~hard & agree).sum())
                grad_size = (logits.detach().softmax(1) - target).norm(dim=1)
                hard_gradient_sum += grad_size[hard].sum().item()
                soft_gradient_sum += grad_size[~hard].sum().item()
                if true is not None:
                    errors = weak[b] != true[b]
                    sums["hard_err"] += int((hard & errors).sum())
                    sums["soft_err"] += int((~hard & errors).sum())
            else:
                target = F.one_hot(logits.detach().argmax(1), 10).float()
            loss, weak_ce, self_ce = mixed_loss(logits, weak[b], target, alpha)
            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.stack([p.grad.square().sum() for p in model.parameters()]).sum().sqrt()
            optimizer.step()
            diagnostics = dict(train_loss=loss.item(), train_weak_ce=weak_ce.mean().item(),
                               train_self_ce=self_ce.mean().item(), mean_alpha=alpha.mean().item(),
                               alpha_std=alpha.std(unbiased=False).item(), entropy=u.mean().item(),
                               mutual_information=mi.mean().item(),
                               agreement=(mean.argmax(1) == weak[b]).float().mean().item(),
                               grad_norm=grad_norm.item(),
                               self_gradient_size=(logits.detach().softmax(1) - target).norm(dim=1).mean().item())
            for key, value in diagnostics.items():
                sums[key] += len(b) * value
            step += 1
        counts = {k: int(v) for k, v in sums.items() if k.endswith(("_n", "_err"))}
        row = {k: v / len(x) for k, v in sums.items() if k not in counts}
        row.update(counts)
        row["hard_mean_self_gradient"] = hard_gradient_sum / counts["hard_n"] if counts["hard_n"] else float("nan")
        row["soft_mean_self_gradient"] = soft_gradient_sum / counts["soft_n"] if counts["soft_n"] else float("nan")
        row.update(epoch=epoch + 1, **validation(model, xv, weakv, truev))
        # Diagnostic true labels are never consulted here. Earliest exact tie wins.
        key = (row["val_weak_accuracy"], -row["val_weak_loss"])
        if key > best:
            best, best_epoch = key, epoch + 1
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(row)
        if epoch_callback is not None:
            epoch_callback(epoch+1, model, dict(row))
    model.load_state_dict(state)
    return model, dict(best_epoch=best_epoch, best_weak_accuracy=best[0],
                       best_weak_loss=-best[1], history=history, alpha_trajectory=trajectory)


@torch.no_grad()
def predict(model, x, seed, passes, batch=512):
    model.eval()
    probabilities, means, entropies, mis = [], [], [], []
    for index, b in enumerate(x.split(batch)):
        probabilities.append(model(b).softmax(1).cpu().numpy())
        with rng_stream(seed, "mc_evaluate", index, x.device):
            mean, u, mi = mc_stats(model, b, passes)
        means.append(mean.cpu().numpy())
        entropies.append(u.cpu().numpy())
        mis.append(mi.cpu().numpy())
    return dict(probabilities=np.concatenate(probabilities), mc_probabilities=np.concatenate(means),
                uncertainty_mc=np.concatenate(entropies), uncertainty_model=np.concatenate(mis))


def metrics(arrays, truth, teacher):
    p = arrays["probabilities"]
    prediction, confidence = p.argmax(1), p.max(1)
    correct = prediction == truth
    copied = ~correct & (prediction == teacher)
    keep = correct | copied
    scores = dict(softmax=1 - confidence, mc=arrays["uncertainty_mc"], model=arrays["uncertainty_model"])
    result = dict(accuracy=float(correct.mean()), ece=ece(confidence, correct),
                  nll=float(-np.log(p[np.arange(len(truth)), truth].clip(1e-12)).mean()),
                  brier=float(((p - np.eye(p.shape[1])[truth]) ** 2).sum(1).mean()),
                  share_of_errors_copied=float(copied.sum() / max(1, (~correct).sum())))
    for name, score in scores.items():
        order = np.argsort(score, kind="stable")
        risk = np.cumsum(~correct[order]) / np.arange(1, len(truth) + 1)
        result.update({f"aurc_{name}": float(risk.mean()),
                       f"acc@80_{name}": accuracy_at_coverage(score, correct, .8),
                       f"acc@90_{name}": accuracy_at_coverage(score, correct, .9),
                       f"auroc_errors_{name}": auroc(score, ~correct),
                       f"auroc_copied_{name}": auroc(score[keep], copied[keep])})
    return result

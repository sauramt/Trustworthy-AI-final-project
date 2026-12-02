"""The existing core.train recipe with epoch-boundary optimizer/RNG recovery.

Losses, streams, schedules and diagnostics use the original core functions.
No validation or test result changes the optimization trajectory.
"""
import math

import torch
from torch.nn import functional as F

from pilot.pilot import Head
from ..core import (alpha_values, gate_mask, mc_stats, mixed_loss, rng_stream,
                    stream_seed, validation)
from .common import atomic_torch


def train_resumable(method, x, weak, xv, weakv, cfg, seed, directory, *, true, truev, stop_after=None):
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(stream_seed(seed, "init"))
    model = Head(x.shape[1], dropout=cfg["dropout"]).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sampler = torch.Generator().manual_seed(stream_seed(seed, "sampler"))
    gate_rng = torch.Generator().manual_seed(stream_seed(seed, "gate"))
    steps = cfg["epochs"] * math.ceil(len(x) / cfg["batch"])
    warmup = max(1, int(steps * cfg["warmup"]))
    history, trajectory, step = [], [], 0
    resume_path = directory / "resume.pt"
    identity = dict(method=method, config=cfg, seed=seed, n_student=len(x), n_validation=len(xv))
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Training resume identity changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler.set_state(saved["sampler"])
        gate_rng.set_state(saved["gate"])
        history, trajectory, step = saved["history"], saved["trajectory"], saved["step"]
    for epoch in range(len(history), cfg["epochs"]):
        model.train()
        sums = dict(train_loss=0., train_weak_ce=0., train_self_ce=0., mean_alpha=0.,
                    alpha_std=0., entropy=0., mutual_information=0., agreement=0.,
                    grad_norm=0., self_gradient_size=0., hard_n=0, hard_err=0,
                    soft_n=0, soft_err=0, hard_agree_n=0, soft_agree_n=0)
        hard_gradient_sum, soft_gradient_sum = 0., 0.
        for indices in torch.randperm(len(x), generator=sampler).split(cfg["batch"]):
            b = indices.to(x.device)
            ramp = min(1., step / warmup) if cfg["warmup"] else 1.
            torch.manual_seed(stream_seed(seed, "train_forward", step))
            logits = model(x[b])
            with rng_stream(seed, "mc_train", step, x.device):
                mean, u, mi = mc_stats(model, x[b], cfg["mc_train"])
            alpha = alpha_values(method, u, cfg["alpha"], ramp, gate_rng)
            trajectory.append(alpha.mean().item())
            if method.startswith("D"):
                hard = gate_mask(method, mean, u, mi, weak[b], gate_rng)
                target = torch.where(hard[:, None], F.one_hot(mean.argmax(1), 10).float(), mean)
                sums["hard_n"] += int(hard.sum()); sums["soft_n"] += int((~hard).sum())
                agree = mean.argmax(1) == weak[b]
                sums["hard_agree_n"] += int((hard & agree).sum())
                sums["soft_agree_n"] += int((~hard & agree).sum())
                grad_size = (logits.detach().softmax(1) - target).norm(dim=1)
                hard_gradient_sum += grad_size[hard].sum().item()
                soft_gradient_sum += grad_size[~hard].sum().item()
                errors = weak[b] != true[b]
                sums["hard_err"] += int((hard & errors).sum())
                sums["soft_err"] += int((~hard & errors).sum())
            else:
                target = F.one_hot(logits.detach().argmax(1), 10).float()
            loss, weak_ce, self_ce = mixed_loss(logits, weak[b], target, alpha)
            optimizer.zero_grad(); loss.backward()
            grad_norm = torch.stack([p.grad.square().sum() for p in model.parameters()]).sum().sqrt()
            optimizer.step()
            diagnostics = dict(train_loss=loss.item(), train_weak_ce=weak_ce.mean().item(),
                               train_self_ce=self_ce.mean().item(), mean_alpha=alpha.mean().item(),
                               alpha_std=alpha.std(unbiased=False).item(), entropy=u.mean().item(),
                               mutual_information=mi.mean().item(),
                               agreement=(mean.argmax(1) == weak[b]).float().mean().item(),
                               grad_norm=grad_norm.item(),
                               self_gradient_size=(logits.detach().softmax(1) - target).norm(dim=1).mean().item())
            for key, value in diagnostics.items(): sums[key] += len(b) * value
            step += 1
        counts = {k: int(v) for k, v in sums.items() if k.endswith(("_n", "_err"))}
        row = {k: v / len(x) for k, v in sums.items() if k not in counts}
        row.update(counts)
        row["hard_mean_self_gradient"] = hard_gradient_sum / counts["hard_n"] if counts["hard_n"] else float("nan")
        row["soft_mean_self_gradient"] = soft_gradient_sum / counts["soft_n"] if counts["soft_n"] else float("nan")
        row.update(epoch=epoch + 1, **validation(model, xv, weakv, truev))
        history.append(row)
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        atomic_torch(directory / f"epoch{epoch+1:02d}.pt", state)
        atomic_torch(resume_path, dict(identity=identity, model=state, optimizer=optimizer.state_dict(),
                                      sampler=sampler.get_state(), gate=gate_rng.get_state(),
                                      history=history, trajectory=trajectory, step=step))
        print(f"{method} epoch={epoch+1}/{cfg['epochs']} train={row['train_loss']:.4f} weak_val={row['val_weak_accuracy']:.4f}", flush=True)
        if stop_after is not None and epoch + 1 == stop_after:
            raise InterruptedError("Test-only epoch-boundary interruption")
    return model, history, trajectory

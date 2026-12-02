import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .core import (METHODS, alpha_values, bounded_mean, entropy, gate_mask, mc_stats,
                   metrics, mixed_loss, rng_stream, train)
from .run import load_data, write_json


class ExperimentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_mixed_target_equivalence_and_stop_gradient(self):
        logits = torch.randn(7, 10, requires_grad=True)
        alpha = torch.linspace(0, 1, 7, requires_grad=True)
        target = torch.randn(7, 10).softmax(1).requires_grad_()
        weak = torch.arange(7)
        loss, _, _ = mixed_loss(logits, weak, target, alpha)
        expected = F.cross_entropy(logits, (1-alpha.detach()[:, None])*F.one_hot(weak, 10)
                                   + alpha.detach()[:, None]*target.detach())
        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertIsNone(alpha.grad)
        self.assertIsNone(target.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_bounded_means_even_when_clipped(self):
        for target in (0., .01, .5, .99, 1.):
            for weights in (torch.tensor([0., 1e-9, 1., 1000.]), torch.ones(3), torch.zeros(3)):
                alpha = bounded_mean(weights, target)
                self.assertAlmostEqual(alpha.mean().item(), target, places=5)
                self.assertTrue(((alpha >= 0) & (alpha <= 1)).all())

    def test_alpha_is_inactive_on_hard_teacher_student_agreements(self):
        logits=torch.randn(6,10,requires_grad=True)
        weak=logits.detach().argmax(1)
        target=F.one_hot(weak,10).float()
        loss,_,_=mixed_loss(logits,weak,target,torch.linspace(0,1,6))
        mixed_gradient=torch.autograd.grad(loss,logits,retain_graph=True)[0]
        weak_loss=F.cross_entropy(logits,weak)
        weak_gradient=torch.autograd.grad(weak_loss,logits)[0]
        self.assertTrue(torch.allclose(loss,weak_loss,atol=1e-7))
        self.assertTrue(torch.allclose(mixed_gradient,weak_gradient,atol=1e-7))

    def test_alpha_rank_ties_and_shuffle(self):
        u = torch.tensor([.1, .3, .3, .9])
        g = torch.Generator().manual_seed(5)
        rank = alpha_values("Crank", u, .5, 1., g)
        random = alpha_values("CrankRandom", u, .5, 1., g)
        self.assertEqual(rank[1], rank[2])
        self.assertTrue(torch.allclose(rank.sort().values, random.sort().values))
        for mode in ("Cpower2", "Crank", "CrankRandom"):
            self.assertAlmostEqual(alpha_values(mode, u, .5, .4, g).mean().item(), .2, places=5)
        self.assertTrue(torch.equal(alpha_values("Crank", torch.ones(4), .5, 1., g), torch.full((4,), .5)))

    def test_gates_endpoints_counts_and_agreement(self):
        mean = torch.tensor([[.9, .1], [.1, .9], [.6, .4], [.4, .6]])
        u = torch.tensor([.1, .2, .3, .4])
        mi = u.flip(0)
        weak = torch.zeros(4, dtype=torch.long)
        g = torch.Generator().manual_seed(3)
        for mode in ("D50", "Drand50", "Dent50", "Dagree50"):
            self.assertEqual(gate_mask(mode, mean, u, mi, weak, g).sum(), 2)
        self.assertEqual(gate_mask("D0", mean, u, mi, weak, g).sum(), 0)
        self.assertEqual(gate_mask("D100", mean, u, mi, weak, g).sum(), 4)
        self.assertTrue(gate_mask("Dagree50", mean, u, mi, weak, g)[1])
        self.assertTrue(torch.equal(gate_mask("D50", mean, u, mi, weak, g), torch.tensor([False, False, True, True])))

    def test_mc_restores_modes_and_rng(self):
        model = nn.Sequential(nn.Linear(3, 5), nn.BatchNorm1d(5), nn.Dropout(.2), nn.Linear(5, 10))
        model.train()
        model[1].eval()
        flags = [m.training for m in model.modules()]
        running = model[1].running_mean.clone()
        x = torch.ones(20, 3)
        before = torch.random.get_rng_state().clone()
        with rng_stream(7, "test", 0, torch.device("cpu")):
            mean, h, mi = mc_stats(model, x, 30)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(flags, [m.training for m in model.modules()])
        self.assertTrue(torch.equal(running, model[1].running_mean))
        self.assertTrue(torch.allclose(mean.sum(1), torch.ones(20)))
        self.assertTrue(((h >= 0) & (h <= 1 + 1e-6)).all())
        self.assertTrue((mi >= 0).all())
        model[2].p = 0
        _, _, mi = mc_stats(model, x, 3)
        self.assertTrue(torch.allclose(mi, torch.zeros_like(mi), atol=1e-6))

    def test_truth_cannot_change_training_or_checkpoint(self):
        g = torch.Generator().manual_seed(2)
        x = torch.randn(24, 4, generator=g)
        weak = torch.arange(24) % 10
        cfg = dict(epochs=2, batch=8, lr=.001, dropout=.2, mc_train=2, alpha=.5, warmup=.2)
        a, info_a = train("D50", x, weak, x, weak, cfg, 8, true=weak, truev=weak)
        b, info_b = train("D50", x, weak, x, weak, cfg, 8, true=(weak+1)%10, truev=(weak+1)%10)
        self.assertTrue(all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict()))
        self.assertEqual(info_a["best_epoch"], info_b["best_epoch"])
        self.assertNotEqual(info_a["history"][0]["hard_err"], info_b["history"][0]["hard_err"])

    def test_all_methods_smoke_and_exact_alpha_replay(self):
        x = torch.randn(20, 4)
        weak = torch.arange(20) % 10
        cfg = dict(epochs=1, batch=8, lr=.001, dropout=.2, mc_train=2, alpha=.5, warmup=.2)
        replay = None
        for method in METHODS:
            _, info = train(method, x, weak, x, weak, cfg, 0, replay=replay if method == "Cmean" else None)
            self.assertTrue(np.isfinite(info["history"][0]["train_loss"]))
            if method in ("D50","Drand50","Dent50","Dagree50"):
                epoch=info["history"][0]
                self.assertEqual(epoch["hard_n"],10)
                self.assertEqual(epoch["soft_n"],10)
                self.assertLessEqual(epoch["hard_agree_n"],epoch["hard_n"])
                self.assertLessEqual(epoch["soft_agree_n"],epoch["soft_n"])
                self.assertTrue(np.isfinite(epoch["hard_mean_self_gradient"]))
                self.assertTrue(np.isfinite(epoch["soft_mean_self_gradient"]))
            if method == "C":
                replay = info["alpha_trajectory"]
            if method == "Cmean":
                np.testing.assert_allclose(replay, info["alpha_trajectory"], atol=1e-7)

    def test_screen_does_not_require_or_load_test_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.npz"
            np.savez(path, **{f"{s}_{k}": v for s in ("student", "val") for k, v in
                             (("x", np.ones((4, 2))), ("y", np.arange(4)), ("weak", np.arange(4)))})
            data, _ = load_data(path, False, 0, "screen")
            self.assertEqual(set(data), {"student", "val"})
            with self.assertRaises(KeyError):
                load_data(path, False, 0, "confirm")

    def test_exact_metrics_and_undefined_auroc(self):
        arrays = dict(probabilities=np.array([[.9, .1], [.8, .2], [.1, .9], [.7, .3]]),
                      uncertainty_mc=np.array([.1, .9, .2, .8]), uncertainty_model=np.array([.1, .9, .2, .8]))
        truth = np.array([0, 1, 1, 1])
        result = metrics(arrays, truth, np.zeros(4, dtype=int))
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["auroc_errors_mc"], 1.)
        self.assertAlmostEqual(result["aurc_mc"], (0+0+1/3+2/4)/4)
        self.assertEqual(entropy(torch.tensor([[1., 0.]])).item(), 0.)

    def test_json_refuses_overwrite_and_marks_undefined(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"a.json"
            write_json(path, dict(undefined=float("nan")))
            self.assertIsNone(json.loads(path.read_text())["undefined"])
            with self.assertRaises(FileExistsError):
                write_json(path, {})


if __name__ == "__main__":
    unittest.main()

"""python -m experiments.december_improvements.run --help"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from evaluation.predictions import save_predictions
from pilot.pilot import synthetic_data
from .core import METHODS, metrics, predict, train

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = Path(__file__).with_name("configs") / "screen.json"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Source-only cluster snapshots retain their base revision plus exact
        # per-file hashes. They need no writable Git checkout or credentials.
        return (ROOT / "SOURCE_REVISION").read_text().strip()


def write_json(path, data):
    # JSON null explicitly represents an undefined AUROC/PGR, never a fabricated value.
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    with Path(path).open("x") as f:
        json.dump(clean(data), f, indent=2, allow_nan=False)
        f.write("\n")


def load_data(cache, synthetic, data_seed, stage):
    keys = ("student", "val", "test") if stage == "confirm" else ("student", "val")
    if synthetic:
        all_data = synthetic_data(data_seed)
        return {k: all_data[k] for k in keys}, {"dataset": "SYNTHETIC Gaussian features; NOT CIFAR-10",
                                               "data_seed": data_seed, "synthetic": True}
    if cache is None:
        raise ValueError("Supply an existing pilot-compatible cache or explicitly use --synthetic")
    with np.load(cache, allow_pickle=False) as z:
        metadata = json.loads(str(z["metadata"])) if "metadata" in z else {}
        if metadata.get("cache_format") == "indexed_features_v1":
            feature_path = cache.parent / metadata["features_path"]
            if sha256(feature_path) != metadata["features_sha256"]:
                raise ValueError("Feature file differs from indexed cache provenance")
            with np.load(feature_path, allow_pickle=False) as features:
                data = {}
                for key in keys:
                    prefix = "test" if key == "test" else "train"
                    ids = z[f"{key}_id"]
                    data[key] = (features[f"{prefix}_x"][ids], features[f"{prefix}_y"][ids], z[f"{key}_weak"].copy())
        else:
            data = {k: tuple(z[f"{k}_{v}"].copy() for v in ("x", "y", "weak")) for k in keys}
    for key, (x, truth, weak) in data.items():
        if x.ndim != 2 or len(x) != len(truth) or truth.shape != weak.shape or not len(x):
            raise ValueError(f"Malformed cache split {key}")
        if not np.isfinite(x).all() or not np.isin(truth, range(10)).all() or not np.isin(weak, range(10)).all():
            raise ValueError(f"Invalid features/labels in {key}")
        if truth.dtype.kind not in "iu" or weak.dtype.kind not in "iu":
            raise ValueError("Cache labels must be integer arrays")
    metadata.update(cache_sha256=sha256(cache), cache_path=str(cache.resolve()),
                    synthetic=False, dataset="CIFAR-10 cached frozen DINO features",
                    legacy_cache="split_seed" not in metadata)
    return data, metadata


def run(args):
    cfg = json.loads(args.config.read_text())
    required = {"epochs", "batch", "lr", "dropout", "mc_train", "mc_test", "alpha", "warmup", "methods"}
    if set(cfg) != required or not 0 <= cfg["alpha"] <= 1 or not 0 <= cfg["warmup"] <= 1:
        raise ValueError("Invalid or unrecognized configuration")
    if min(cfg[k] for k in ("epochs", "batch")) < 1 or min(cfg[k] for k in ("mc_train", "mc_test")) < 2:
        raise ValueError("Invalid epochs, batch or MC passes")
    if cfg["lr"] <= 0 or not 0 <= cfg["dropout"] < 1:
        raise ValueError("Invalid learning rate/dropout")
    methods = cfg["methods"]
    if not methods or len(set(methods)) != len(methods) or any(m not in METHODS for m in methods):
        raise ValueError("Invalid method list")
    if "Cmean" in methods and ("C" not in methods or methods.index("C") > methods.index("Cmean")):
        raise ValueError("C must precede its alpha-trajectory control Cmean")
    if args.stage == "confirm":
        if args.selection is None:
            raise ValueError("Confirmatory test access requires a frozen selection manifest")
        selection = json.loads(args.selection.read_text())
        protocol = {k: v for k, v in cfg.items() if k != "methods"}
        if selection["protocol"] != protocol or selection["methods"] != methods:
            raise ValueError("Config differs from the frozen protocol/methods")
        if args.seed in selection["screen_seeds"] and not args.synthetic:
            raise ValueError("Confirmatory student seeds must be held out from screening")
        if selection["synthetic"] != args.synthetic:
            raise ValueError("Cannot transfer a synthetic selection to CIFAR or vice versa")
        hashes = {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}
        if selection["code_sha256"] != hashes:
            raise ValueError("Code changed after selection; rerun screening and freeze a new protocol")
    data, provenance = load_data(args.cache, args.synthetic,
                                 args.data_seed if args.data_seed is not None else args.seed, args.stage)
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    # No test features participate in normalization, selection or training.
    mu, sd = data["student"][0].mean(0), data["student"][0].std(0) + 1e-6
    features = {k: torch.as_tensor((v[0] - mu) / sd, dtype=torch.float32, device=device) for k, v in data.items()}
    labels = {k: (torch.as_tensor(v[1], dtype=torch.long, device=device),
                  torch.as_tensor(v[2], dtype=torch.long, device=device)) for k, v in data.items()}
    # Exclusive directory creation is also a duplicate-job guard.
    args.out.mkdir(parents=True, exist_ok=False)
    revision = source_revision()
    manifest = dict(schema_version=1, config=cfg, student_seed=args.seed, stage=args.stage,
                    input=provenance, code_revision=revision,
                    code_sha256={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
                    selection_sha256=sha256(args.selection) if args.selection else None,
                    torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                    device=str(device), threads=args.threads,
                    checkpoint_policy="max weak validation accuracy, then min weak CE, earliest tie",
                    diagnostic_policy="true student/validation labels never affect gradients or selection",
                    rng_policy="independent init, sampler, forward, MC, gate and evaluation streams")
    write_json(args.out / "manifest.json", manifest)
    results, replay = {}, None
    start = time.monotonic()
    split = "test" if args.stage == "confirm" else "val"
    for method in methods:
        ceiling = method == "ceiling"
        y, yv = labels["student"][0 if ceiling else 1], labels["val"][0 if ceiling else 1]
        model, info = train(method, features["student"], y, features["val"], yv, cfg, args.seed,
                            true=labels["student"][0], truev=labels["val"][0],
                            replay=replay if method == "Cmean" else None)
        if method == "C":
            replay = info["alpha_trajectory"]
        with (args.out / f"{method}_epochs.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(info["history"][0]))
            writer.writeheader()
            writer.writerows(info["history"])
        checkpoint = args.out / f"{method}.pt"
        with checkpoint.open("xb") as f:
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "normalization_mean": mu, "normalization_std": sd,
                        "best_epoch": info["best_epoch"], "config": cfg, "student_seed": args.seed}, f)
        arrays = predict(model, features[split], args.seed, cfg["mc_test"])
        truth, teacher = data[split][1:]
        result = metrics(arrays, truth, teacher)
        info.pop("history")
        result.update({k: v for k, v in info.items() if k != "alpha_trajectory"})
        result["mean_alpha"] = float(np.mean(info["alpha_trajectory"]))
        result["mean_alpha_postwarmup"] = float(np.mean(info["alpha_trajectory"][int(cfg["warmup"] * len(info["alpha_trajectory"])):]))
        write_json(args.out / f"{method}_alpha.json", info["alpha_trajectory"])
        p = arrays["probabilities"]
        save_predictions(args.out / f"{method}_{split}.npz", sample_id=np.arange(len(truth)),
                         y_true=truth, teacher_pred=teacher, prediction=p.argmax(1), confidence=p.max(1),
                         uncertainty_mc=arrays["uncertainty_mc"], uncertainty_model=arrays["uncertainty_model"],
                         metadata=dict(method=method, seed=args.seed, split=split, dataset=provenance["dataset"],
                                       mc_test=cfg["mc_test"], checkpoint=sha256(checkpoint),
                                       code_revision=revision, input=provenance))
        with (args.out / f"{method}_{split}_probabilities.npz").open("xb") as f:
            np.savez_compressed(f, **arrays)
        results[method] = result
        print(f"{method}: best epoch={result['best_epoch']}, weak-val={result['best_weak_accuracy']:.4f}, "
              f"{split} true accuracy (diagnostic for screen)={result['accuracy']:.4f}", flush=True)
        # Checkpoint and sidecars survive interruption; completion marker written last.
    teacher_acc = float((data[split][1] == data[split][2]).mean())
    gap = results.get("ceiling", {}).get("accuracy", float("nan")) - teacher_acc
    for result in results.values():
        result["pgr"] = (result["accuracy"] - teacher_acc) / gap if gap > 0 else float("nan")
    write_json(args.out / "results.json", dict(results=results, teacher_accuracy=teacher_acc,
                                               split=split, wall_seconds=time.monotonic() - start))
    print(f"Completed {len(results)} heads in {time.monotonic()-start:.1f}s: {args.out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="Read-only pilot-compatible cache_seed*_T3.npz")
    p.add_argument("--synthetic", action="store_true", help="Explicit synthetic study, never CIFAR evidence")
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--seed", type=int, default=0, help="Student stochasticity seed")
    p.add_argument("--data-seed", type=int, help="Synthetic data seed; hold fixed to isolate student variation")
    p.add_argument("--stage", choices=("screen", "confirm"), default="screen")
    p.add_argument("--selection", type=Path)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, required=True, help="New run directory; overwrite refused")
    run(p.parse_args())


if __name__ == "__main__":
    main()

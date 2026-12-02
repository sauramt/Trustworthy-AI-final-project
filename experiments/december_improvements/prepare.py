"""Prepare reusable features / independently seeded teachers without changing pilot.

Run on a GPU node after pilot.py --prepare has downloaded CIFAR and DINO. Existing
pilot caches can instead be passed directly to run.py with no preparation at all.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn import functional as F

from pilot.pilot import (dino_features, load_cifar, stratified_split, to_tensor_32,
                         train_teacher)
from .run import sha256, write_json


def validate_split(parts, n):
    merged = np.concatenate(parts)
    if len(merged) != n or len(np.unique(merged)) != n or not np.array_equal(np.sort(merged), np.arange(n)):
        raise ValueError("Split does not form a disjoint, exhaustive partition")


@torch.no_grad()
def teacher_outputs(model, images, device):
    model.eval()
    probabilities, hidden = [], []
    for offset in range(0, len(images), 256):
        x = to_tensor_32(images[offset:offset+256], device)
        h = model.classifier[:-1](model.features(x))
        probabilities.append(F.softmax(model.classifier[-1](h), 1).cpu().numpy())
        hidden.append(h.cpu().numpy())
    return np.concatenate(probabilities), np.concatenate(hidden)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True, help="Global raw CIFAR DINO features; new or existing")
    p.add_argument("--out", type=Path, required=True, help="New teacher/cache directory")
    p.add_argument("--split-seed", type=int, required=True)
    p.add_argument("--teacher-seed", type=int, required=True)
    p.add_argument("--teacher-epochs", type=int, default=3)
    p.add_argument("--extract", action="store_true", help="Explicit permission to compute missing global features")
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    (images, labels), (test, test_labels) = load_cifar(str(args.data))
    if not args.features.exists():
        if not args.extract:
            raise ValueError("No feature cache. Use --extract explicitly once on a GPU node")
        args.features.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive lock prevents concurrent feature extraction jobs. Interrupted
        # extraction leaves the lock for deliberate operator inspection/removal.
        lock = args.features.with_suffix(".lock")
        with lock.open("x") as f:
            f.write(f"pid={os.getpid()}\n")
        tr_x, te_x = dino_features(images, device), dino_features(test, device)
        metadata = dict(dataset="CIFAR-10", backbone="DINO ViT-S/16; pilot's bicubic 224 preprocessing",
                        pilot_sha256=sha256(Path(__file__).resolve().parents[2]/"pilot/pilot.py"),
                        torch=torch.__version__, train_images_sha256=__import__("hashlib").sha256(images.tobytes()).hexdigest(),
                        note="torch.hub dino:main uses installed cache; archive hub source and weight hashes alongside this cache")
        torch_home = Path(os.environ.get("TORCH_HOME", Path.home()/".cache/torch"))
        # Official ViT-S/16 weights are named dino_deitsmall16_pretrain.pth.
        metadata["dino_weight_files"] = {str(f):sha256(f) for f in (torch_home/"hub/checkpoints").glob("*.pth")}
        hub = torch_home/"hub/facebookresearch_dino_main"
        metadata["dino_hub_sources"] = {str(f.relative_to(hub)):sha256(f) for f in hub.glob("*.py")}
        with args.features.open("xb") as f:
            np.savez(f, train_x=tr_x, test_x=te_x, train_y=labels, test_y=test_labels,
                     metadata=np.array(json.dumps(metadata)))
        lock.unlink()
    with np.load(args.features, allow_pickle=False) as z:
        train_x, test_x = z["train_x"], z["test_x"]
        if not np.array_equal(z["train_y"], labels) or not np.array_equal(z["test_y"], test_labels):
            raise ValueError("Global cache labels/order differ from CIFAR data")
    if train_x.shape != (50000, 384) or test_x.shape != (10000, 384):
        raise ValueError("Expected full canonical CIFAR DINO ViT-S/16 features")
    it, istudent, iv = stratified_split(labels, [20000,25000,5000], args.split_seed)
    validate_split((it,istudent,iv), len(labels))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/"split.npz").open("xb") as f:
        np.savez(f, teacher=it, student=istudent, val=iv)
    teacher = train_teacher(images[it], labels[it], args.teacher_epochs, device, args.teacher_seed)
    with (args.out/"teacher.pt").open("xb") as f:
        torch.save(teacher.state_dict(), f)
    probabilities, hidden = teacher_outputs(teacher, images, device)
    test_probabilities, test_hidden = teacher_outputs(teacher, test, device)
    metadata = dict(split_seed=args.split_seed, teacher_seed=args.teacher_seed, teacher_epochs=args.teacher_epochs,
                    teacher_checkpoint_sha256=sha256(args.out/"teacher.pt"),
                    split_sha256=sha256(args.out/"split.npz"), features_sha256=sha256(args.features),
                    cache_format="indexed_features_v1",
                    features_path=os.path.relpath(args.features.resolve(), args.out.resolve()),
                    supervision="Teacher true labels only on teacher partition; head sees student weak labels")
    payload = {}
    for key, indices in (("student",istudent),("val",iv)):
        payload.update({f"{key}_weak":probabilities[indices].argmax(1), f"{key}_id":indices})
    payload.update(test_weak=test_probabilities.argmax(1),
                   test_id=np.arange(len(test)), metadata=np.array(json.dumps(metadata)))
    with (args.out/"cache.npz").open("xb") as f:
        np.savez(f, **payload)
    # Auxiliary records enable future teacher-confidence/trust work. In-sample
    # teacher hidden states MUST NOT train a correctness model without cross-fitting.
    with (args.out/"teacher_outputs.npz").open("xb") as f:
        np.savez_compressed(f, train_probabilities=probabilities, train_hidden=hidden,
                            test_probabilities=test_probabilities, test_hidden=test_hidden)
    write_json(args.out/"provenance.json", metadata)
    print(args.out/"cache.npz")


if __name__ == "__main__":
    main()

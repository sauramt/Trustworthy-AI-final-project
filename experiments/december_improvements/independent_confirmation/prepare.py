"""New weak CNN teachers on new disjoint splits; existing CIFAR/DINO only."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pilot.pilot import SmallCNN, load_cifar, stratified_split, to_tensor_32
from ..prepare import teacher_outputs, validate_split
from ..run import sha256
from .common import atomic_json, atomic_torch, immutable_json


def fit_teacher(images, labels, protocol, seed, out, identity, device, stop_after=None):
    """Exactly pilot.train_teacher, adding epoch recovery and detached loss logs."""
    torch.manual_seed(seed)
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=protocol["teacher_lr"])
    x, y = to_tensor_32(images,device), torch.as_tensor(labels,device=device)
    history = []
    resume = out / "teacher_resume.pt"
    if resume.exists():
        saved = torch.load(resume,map_location="cpu",weights_only=False)
        if saved["identity"] != identity: raise ValueError("Teacher resume identity changed")
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda": torch.cuda.set_rng_state(saved["cuda_rng"],device)
    for epoch in range(len(history),protocol["teacher_epochs"]):
        model.train(); total = 0.
        for b in torch.randperm(len(x),device=device).split(protocol["teacher_batch"]):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x[b]),y[b]); loss.backward(); optimizer.step()
            total += loss.item()*len(b)
        history.append(dict(epoch=epoch+1,train_loss=total/len(x)))
        atomic_torch(resume,dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),
                                history=history,cpu_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None))
        print(f"Teacher seed={seed} epoch={epoch+1} loss={total/len(x):.4f}",flush=True)
        if stop_after is not None and epoch+1==stop_after:
            raise InterruptedError("Test-only teacher interruption")
    return model, history


def prepare(data_path, features_path, out, block, protocol, device):
    out.mkdir(parents=True, exist_ok=True)
    if not (data_path / "cifar-10-batches-py/data_batch_1").is_file():
        raise FileNotFoundError("Existing CIFAR-10 dataset required; no download authorized by this runner")
    (images, labels), (test, test_labels) = load_cifar(str(data_path))
    with np.load(features_path, allow_pickle=False) as z:
        if z["train_x"].shape != (50000,384) or z["test_x"].shape != (10000,384):
            raise ValueError("Wrong canonical DINO feature shapes")
        np.testing.assert_array_equal(z["train_y"], labels)
        np.testing.assert_array_equal(z["test_y"], test_labels)
        # Check image ordering against the original feature-extraction provenance.
        feature_metadata = json.loads(str(z["metadata"]))
        if feature_metadata["train_images_sha256"] != hashlib.sha256(images.tobytes()).hexdigest():
            raise ValueError("Images/order differ from cached feature provenance")
    parts = stratified_split(labels, protocol["partition_sizes"], block["split_seed"])
    validate_split(parts, len(labels))
    if [len(p) for p in parts] != protocol["partition_sizes"]:
        raise ValueError("Wrong teacher/student/validation sizes")
    it, istudent, iv = parts
    split_path = out / "split.npz"
    if split_path.exists():
        with np.load(split_path) as z:
            for key, indices in zip(("teacher","student","val"),parts):
                np.testing.assert_array_equal(z[key], indices)
    else:
        with split_path.open("xb") as f: np.savez(f, teacher=it, student=istudent, val=iv)
    identity = dict(**block, teacher_epochs=protocol["teacher_epochs"], teacher_lr=protocol["teacher_lr"],
                    teacher_batch=protocol["teacher_batch"], split_sha256=sha256(split_path),
                    features_sha256=sha256(features_path))
    immutable_json(out / "identity.json", identity)
    if (out / "provenance.json").exists():
        saved = json.loads((out / "provenance.json").read_text())
        for name in ("teacher.pt","cache.npz","teacher_outputs.npz","teacher_epochs.csv"):
            if sha256(out/name) != saved["artifacts_sha256"][name]:
                raise ValueError(f"Completed teacher artifact changed: {name}")
        print(f"Reusing completed independent teacher {block}",flush=True)
        return out / "cache.npz"
    model,history=fit_teacher(images[it],labels[it],protocol,block["teacher_seed"],out,identity,device)
    atomic_torch(out / "teacher.pt",{k:v.detach().cpu() for k,v in model.state_dict().items()})
    with (out/"teacher_epochs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["epoch","train_loss"]);writer.writeheader();writer.writerows(history)
    # Fixed final teacher epoch: no gold validation/test selection or retry.
    probabilities, hidden = teacher_outputs(model,images,device)
    test_probabilities, test_hidden = teacher_outputs(model,test,device)
    metadata = dict(**identity,teacher_checkpoint_sha256=sha256(out/"teacher.pt"),
                    cache_format="indexed_features_v1",features_path=os.path.relpath(features_path.resolve(),out.resolve()),
                    supervision="Teacher sees gold labels only on teacher partition; weak-only student training/selection")
    payload = {}
    for key,indices in (("student",istudent),("val",iv)):
        payload.update({f"{key}_weak":probabilities[indices].argmax(1),f"{key}_id":indices})
    payload.update(test_weak=test_probabilities.argmax(1),test_id=np.arange(len(test)),
                   metadata=np.array(json.dumps(metadata)))
    for name,arrays in (("cache.npz",payload),("teacher_outputs.npz",dict(train_probabilities=probabilities,
                        train_hidden=hidden,test_probabilities=test_probabilities,test_hidden=test_hidden))):
        temporary=out/(name+".tmp")
        with temporary.open("wb") as f:np.savez_compressed(f,**arrays)
        os.replace(temporary,out/name)
    metadata["artifacts_sha256"]={name:sha256(out/name) for name in
                                ("teacher.pt","cache.npz","teacher_outputs.npz","teacher_epochs.csv")}
    atomic_json(out/"provenance.json",metadata)
    return out/"cache.npz"

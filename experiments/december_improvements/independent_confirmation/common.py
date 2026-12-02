"""Atomic recovery files and immutable study identity."""
import json
import os
from pathlib import Path

import torch

from ..run import sha256


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Resume identity mismatch: {path}")
    else:
        # Single-writer Slurm lock is acquired before study entry.
        atomic_json(path, value)


def source_hashes():
    root = Path(__file__).resolve().parents[3]
    paths = [root / "pilot/pilot.py", root / "evaluation/predictions.py"]
    paths += sorted(Path(__file__).resolve().parent.glob("*.py"))
    paths += sorted(Path(__file__).resolve().parent.parent.glob("*.py"))
    return {str(p.relative_to(root)): sha256(p) for p in paths}


def validate_protocol(protocol):
    expected = ["A", "B", "Dent50", "Drand50", "D50", "ceiling"]
    if protocol["methods"] != expected or protocol["checkpoint_rule"] != "early_1se":
        raise ValueError("Independent confirmation methods/checkpoint rule are frozen")
    blocks = protocol["realizations"]
    if len(blocks) != 5:
        raise ValueError("Exactly five independent realizations required")
    used = set(protocol["historical_split_teacher_seeds"] + protocol["historical_student_seeds"])
    seeds = [b[k] for b in blocks for k in ("split_seed", "teacher_seed", "student_seed")]
    if len(set(seeds)) != 15 or set(seeds) & used:
        raise ValueError("New roles require distinct, previously unused seeds")
    if protocol["partition_sizes"] != [20000, 25000, 5000]:
        raise ValueError("Teacher/student/validation separation changed")
    return protocol

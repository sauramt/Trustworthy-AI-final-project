"""Optional export of arrays already produced by pilot.evaluate; never trains a model."""
import json
from pathlib import Path
import numpy as np

ARRAY_KEYS = ("sample_id", "y_true", "teacher_pred", "prediction", "confidence",
              "uncertainty_softmax", "uncertainty_mc", "uncertainty_model")


def validate(arrays):
    """Validate an aligned classification sidecar; reject malformed or ambiguous inputs."""
    for key in ARRAY_KEYS:
        if key not in arrays:
            raise ValueError(f"Missing array: {key}")
    n = len(arrays["y_true"])
    for key in ARRAY_KEYS:
        a = np.asarray(arrays[key])
        if a.ndim != 1 or len(a) != n or not n:
            raise ValueError(f"{key} must be a nonempty aligned vector")
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite {key}")
    if len(np.unique(arrays["sample_id"])) != n:
        raise ValueError("Duplicate sample IDs")
    for key in ("y_true", "teacher_pred", "prediction", "sample_id"):
        a = np.asarray(arrays[key])
        if not np.equal(a, a.astype(np.int64)).all() or (a < 0).any():
            raise ValueError(f"{key} must contain nonnegative integer IDs")
    for key in ("confidence", "uncertainty_softmax", "uncertainty_mc"):
        if ((arrays[key] < 0) | (arrays[key] > 1)).any():
            raise ValueError(f"{key} must be in [0, 1]")
    if (arrays["uncertainty_model"] < 0).any():
        raise ValueError("Mutual information must be nonnegative")
    if not np.allclose(arrays["uncertainty_softmax"], 1-arrays["confidence"], atol=1e-7):
        raise ValueError("Softmax uncertainty must equal 1-confidence")


def save_predictions(path, *, sample_id, y_true, teacher_pred, prediction, confidence,
                     uncertainty_mc, uncertainty_model, metadata):
    """Write a NEW NPZ sidecar, refusing overwrite; arguments are CPU numpy arrays.

    confidence / prediction must come from dropout-OFF softmax. uncertainty_mc is
    H(mean MC probabilities)/log(K); uncertainty_model is MI in nats.
    metadata should identify method, seed, dataset/split, mc_test, checkpoint and code revision.
    """
    arrays = {"sample_id": np.asarray(sample_id), "y_true": np.asarray(y_true),
              "teacher_pred": np.asarray(teacher_pred), "prediction": np.asarray(prediction),
              "confidence": np.asarray(confidence), "uncertainty_mc": np.asarray(uncertainty_mc),
              "uncertainty_model": np.asarray(uncertainty_model)}
    arrays["uncertainty_softmax"] = 1-arrays["confidence"]
    validate(arrays)
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Use an explicit .npz filename")
    payload = json.dumps({**metadata, "schema_version": 1,
                          "prediction_rule": "deterministic softmax argmax",
                          "confidence_rule": "deterministic max softmax",
                          "mc_score": "predictive entropy divided by log(K)",
                          "model_score": "MC mutual information in nats"}, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays, metadata=np.array(payload))


def load_predictions(path):
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in ARRAY_KEYS}
        metadata = json.loads(str(z["metadata"]))
    validate(arrays)
    if metadata.get("schema_version") != 1:
        raise ValueError("Unsupported sidecar version")
    return arrays, metadata

"""Explicit calibration bin edges reproduce recorded NumPy-1.x float32 behavior."""
import numpy as np

from evaluation.analyze_predictions import calibration_bins


def calibration(confidence, correct, numpy_version):
    if int(numpy_version.split(".")[0])>=2:
        return calibration_bins(confidence,correct)
    # NumPy 1.x compared float32 probabilities to scalar edges in float32.
    # NumPy 2.x scalar promotion can change the bin of a boundary probability.
    confidence=np.asarray(confidence,dtype=np.float32)
    correct=np.asarray(correct)
    edges=np.linspace(0,1,16).astype(np.float32)
    rows=[]
    for index,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        keep=(confidence>lo)&(confidence<=hi)
        if index==0:keep|=confidence==0
        count=int(keep.sum())
        rows.append(dict(lower=float(lo),upper=float(hi),count=count,
                         mean_confidence=float(confidence[keep].mean()) if count else float("nan"),
                         accuracy=float(correct[keep].mean()) if count else float("nan")))
    value=sum(r["count"]/len(correct)*abs(r["accuracy"]-r["mean_confidence"]) for r in rows if r["count"])
    return rows,value

"""Weak-label-only checkpoint policies; no gold diagnostic field is read."""
import math


def choose_epoch(history, n_validation, rule):
    if n_validation<1 or not len(history):raise ValueError("Empty validation/history")
    best=max(range(len(history)),key=lambda i:(history[i]["val_weak_accuracy"],-history[i]["val_weak_loss"]))
    if rule=="maxweak":return best
    if rule!="early_1se":raise ValueError(rule)
    p=float(history[best]["val_weak_accuracy"])
    tolerance=math.sqrt(p*(1-p)/n_validation)
    return next(i for i,row in enumerate(history) if row["val_weak_accuracy"]>=p-tolerance)

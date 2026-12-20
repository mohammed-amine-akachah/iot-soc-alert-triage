import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def ece_score(proba, y_true, n_bins=15):
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def brier_score(proba, y_true):
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def all_metrics(proba, y_true, n_bins=15):
    pred = proba.argmax(axis=1)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
        "ece": ece_score(proba, y_true, n_bins),
        "brier": brier_score(proba, y_true),
    }
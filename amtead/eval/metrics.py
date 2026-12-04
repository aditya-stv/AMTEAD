"""Threshold-free and operating-point metrics, with trace-block bootstrap CIs."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def tpr_at_fpr(y, s, fpr_target):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_target, fpr, tpr))


def threshold_metrics(y, s, thr):
    p = s > thr
    tp, fp = int((p & (y == 1)).sum()), int((p & (y == 0)).sum())
    fn, tn = int((~p & (y == 1)).sum()), int((~p & (y == 0)).sum())
    return {"tpr": tp / max(1, tp + fn), "fpr": fp / max(1, fp + tn),
            "acc": (tp + tn) / max(1, len(y)), "precision": tp / max(1, tp + fp),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn)}


def false_alarms_per_hour(fpr, rate_hz, stride):
    """A window is scored every ``stride`` samples, i.e. 3600*rate/stride windows per hour."""
    return fpr * 3600.0 * np.asarray(rate_hz, float) / stride


def summary(y, s, thr=None, rate_hz=None, stride=5):
    y, s = np.asarray(y), np.asarray(s)
    out = {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)),
           "tpr@1fpr": tpr_at_fpr(y, s, 0.01), "tpr@5fpr": tpr_at_fpr(y, s, 0.05),
           "pos_rate": float(y.mean()), "n": int(len(y))}
    if thr is not None:
        thr = np.broadcast_to(thr, s.shape)
        m = threshold_metrics(y, s, thr)
        out.update({f"op_{k}": v for k, v in m.items()})
        if rate_hz is not None:
            neg = y == 0
            # false alarms per hour of benign operation: each window advances stride/rate seconds
            hours = (stride / np.asarray(rate_hz, float)[neg]).sum() / 3600.0
            out["op_fa_per_hour"] = float((s[neg] > thr[neg]).sum() / max(hours, 1e-9))
    return out


def block_bootstrap(y, s, groups, fn=lambda y, s: roc_auc_score(y, s), n=500, seed=0, alpha=0.05):
    """Resample whole traces (groups) with replacement; returns (point, lo, hi)."""
    y, s, groups = np.asarray(y), np.asarray(s), np.asarray(groups)
    ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(fn(y[idx], s[idx]))
    return float(fn(y, s)), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))

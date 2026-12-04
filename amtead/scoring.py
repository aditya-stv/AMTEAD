"""Score standardisation, fusion and label-free (conformal) thresholds.

Scores from different detectors live on different scales. Each is mapped to a robust z-score using
held-out *normal* calibration windows (median / IQR-based), then fused by the mean. Thresholds are
split-conformal quantiles of calibration normal scores: under exchangeability the false-positive
rate on new normal data is at most alpha (+1/(n+1)). Optionally per host, so a noisy host does not
inflate alarms on a quiet one.
"""
from __future__ import annotations

import numpy as np


class RobustStd:
    def fit(self, s):
        self.med = float(np.median(s))
        q75, q25 = np.percentile(s, [75, 25])
        self.scale = float(max(q75 - q25, 1e-9))
        return self

    def __call__(self, s):
        return (np.asarray(s) - self.med) / self.scale

    def state(self):
        return {"med": self.med, "scale": self.scale}


def fuse(cal_scores: dict, test_scores: dict, weights=None, two_sided=()):
    """cal/test: name -> raw scores. Returns (fused_cal, fused_test, standardisers).

    Components listed in ``two_sided`` contribute |z|: for a reconstruction model an unusually
    *low* error is also a deviation (a saturated server under attack produces smoother, more
    predictable counters than in normal operation)."""
    names = list(cal_scores)
    w = np.ones(len(names)) if weights is None else np.asarray([weights[n] for n in names], float)
    w = w / w.sum()
    stds = {n: RobustStd().fit(cal_scores[n]) for n in names}
    f = lambda n, s: np.abs(stds[n](s)) if n in two_sided else stds[n](s)
    fc = sum(wi * f(n, cal_scores[n]) for wi, n in zip(w, names))
    ft = sum(wi * f(n, test_scores[n]) for wi, n in zip(w, names))
    return fc, ft, stds


def conformal_threshold(cal_scores, alpha):
    s = np.sort(np.asarray(cal_scores))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha))) - 1
    return float(s[min(max(k, 0), n - 1)])


class ConformalThreshold:
    """Global or per-group (e.g. per host) split-conformal thresholds."""

    def __init__(self, alpha=0.01, per_group=True, min_group=50):
        self.alpha, self.per_group, self.min_group = alpha, per_group, min_group

    def fit(self, cal_scores, groups=None):
        self.thr = {"__all__": conformal_threshold(cal_scores, self.alpha)}
        if self.per_group and groups is not None:
            groups = np.asarray(groups)
            for g in np.unique(groups):
                m = groups == g
                if m.sum() >= self.min_group:
                    self.thr[g] = conformal_threshold(np.asarray(cal_scores)[m], self.alpha)
        return self

    def __call__(self, groups=None, n=None):
        if not self.per_group or groups is None:
            return np.full(n if n is not None else len(groups), self.thr["__all__"])
        return np.array([self.thr.get(g, self.thr["__all__"]) for g in groups], float)

    def state(self):
        return {"alpha": self.alpha, "per_group": self.per_group, "thr": self.thr}


def evt_threshold(cal_scores, alpha, tail=0.1):
    """Peaks-over-threshold: fit a generalised Pareto distribution to the top ``tail`` fraction of
    calibration scores and extrapolate to alpha. Useful when alpha*n is small."""
    from scipy.stats import genpareto
    s = np.sort(np.asarray(cal_scores))
    u = np.quantile(s, 1 - tail)
    exc = s[s > u] - u
    if len(exc) < 20:
        return conformal_threshold(s, alpha)
    c, _, scale = genpareto.fit(exc, floc=0)
    return float(u + genpareto.ppf(1 - alpha / tail, c, loc=0, scale=scale))

"""Vectorised window features and context-relative scaling.

Groups (used for ablation):
  level   - mean, median of each counter                          (load-dependent)
  spread  - std, IQR, range, CV                                    (partly load-dependent)
  shape   - skewness, kurtosis
  dynamics- lag-1 autocorrelation, std and mean |.| of first difference
  spectral- low-band power fraction and spectral entropy of the de-meaned window
  ratio   - instructions/cycles, branches/instructions (level and variability), cross-correlations
            (scale-free: insensitive to overall load)
"""
from __future__ import annotations

import numpy as np

CH = ("cyc", "ins", "br")
EPS = 1e-9


def _names():
    n, g = [], []
    for c in CH:
        for f, grp in (("mean", "level"), ("median", "level"), ("std", "spread"), ("iqr", "spread"),
                       ("range", "spread"), ("cv", "spread"), ("skew", "shape"), ("kurt", "shape"),
                       ("ac1", "dynamics"), ("dstd", "dynamics"), ("dabs", "dynamics"),
                       ("lowfrac", "spectral"), ("spent", "spectral")):
            n.append(f"{f}_{c}")
            g.append(grp)
    for f in ("ipc_mean", "ipc_cv", "bpi_mean", "bpi_cv", "corr_cyc_ins", "corr_cyc_br", "corr_ins_br"):
        n.append(f)
        g.append("ratio")
    return n, g


FEATURE_NAMES, FEATURE_GROUPS = _names()
GROUPS = ("level", "spread", "shape", "dynamics", "spectral", "ratio")


def extract(W: np.ndarray) -> np.ndarray:
    """W: (n, L, 3) raw windows -> (n, 46) features."""
    W = np.asarray(W, float)
    n, L, _ = W.shape
    mu = W.mean(1)
    sd = W.std(1)
    med = np.median(W, 1)
    q75, q25 = np.percentile(W, [75, 25], axis=1)
    rng = W.max(1) - W.min(1)
    Z = (W - mu[:, None]) / (sd[:, None] + EPS)
    skew = (Z ** 3).mean(1)
    kurt = (Z ** 4).mean(1) - 3
    ac1 = (Z[:, 1:] * Z[:, :-1]).mean(1)
    D = np.diff(W, axis=1)
    P = np.abs(np.fft.rfft(W - mu[:, None], axis=1)) ** 2
    P = P[:, 1:]                                   # drop DC
    tot = P.sum(1) + EPS
    k = max(1, P.shape[1] // 4)
    lowfrac = P[:, :k].sum(1) / tot
    p = P / tot[:, None]
    spent = -(p * np.log(p + EPS)).sum(1) / np.log(P.shape[1])
    per = [mu, med, sd, q75 - q25, rng, sd / (np.abs(mu) + EPS), skew, kurt, ac1,
           D.std(1), np.abs(D).mean(1), lowfrac, spent]
    per_ch = np.stack(per, axis=2)                 # (n, 3, 13)
    feats = [per_ch.reshape(n, -1)]
    ipc = W[:, :, 1] / (W[:, :, 0] + EPS)
    bpi = W[:, :, 2] / (W[:, :, 1] + EPS)
    cc = np.stack([(Z[:, :, a] * Z[:, :, b]).mean(1) for a, b in ((0, 1), (0, 2), (1, 2))], 1)
    feats.append(np.column_stack([ipc.mean(1), ipc.std(1) / (np.abs(ipc.mean(1)) + EPS),
                                  bpi.mean(1), bpi.std(1) / (np.abs(bpi.mean(1)) + EPS), cc]))
    F = np.concatenate(feats, 1)
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)


def group_mask(groups):
    return np.array([g in groups for g in FEATURE_GROUPS])


class ContextScaler:
    """Robust (median/IQR) scaling, either global or per host, followed by a signed-log squash.

    mode = "pooled" : one set of statistics from all reference windows
    mode = "per_host": statistics from each host's own normal reference windows
    """

    def __init__(self, mode="per_host", squash=True):
        self.mode, self.squash = mode, squash
        self.stats = {}

    @staticmethod
    def _robust(F):
        med = np.median(F, 0)
        iqr = np.subtract(*np.percentile(F, [75, 25], 0))
        return med, np.where(iqr > EPS, iqr, np.maximum(F.std(0), 1.0))

    def fit(self, F, hosts):
        self.stats["__all__"] = self._robust(F)
        if self.mode == "per_host":
            for h in np.unique(hosts):
                m = hosts == h
                if m.sum() >= 20:
                    self.stats[h] = self._robust(F[m])
        return self

    def transform(self, F, hosts):
        out = np.empty_like(F, dtype=float)
        for h in np.unique(hosts):
            m = hosts == h
            med, iqr = self.stats.get(h if self.mode == "per_host" else "__all__", self.stats["__all__"])
            out[m] = (F[m] - med) / iqr
        if self.squash:
            out = np.sign(out) * np.log1p(np.abs(out))
        return out

    def state(self):
        return {"mode": self.mode, "squash": self.squash,
                "stats": {k: [v[0].tolist(), v[1].tolist()] for k, v in self.stats.items()}}

    @classmethod
    def from_state(cls, s):
        o = cls(s["mode"], s["squash"])
        o.stats = {k: (np.array(a), np.array(b)) for k, (a, b) in s["stats"].items()}
        return o


def raw_window_scale(W, hosts, scaler_stats):
    """Per-host robust scaling of raw windows for the sequence model. scaler_stats: host -> (med, iqr) per channel."""
    out = np.empty_like(W, dtype=float)
    for h in np.unique(hosts):
        m = hosts == h
        med, iqr = scaler_stats.get(h, scaler_stats["__all__"])
        out[m] = (W[m] - med) / iqr
    return np.sign(out) * np.log1p(np.abs(out))


def raw_stats(W, hosts, per_host=True):
    flat = lambda X: X.reshape(-1, X.shape[-1])
    def rob(X):
        X = flat(X)
        med = np.median(X, 0)
        iqr = np.subtract(*np.percentile(X, [75, 25], 0))
        return med, np.where(iqr > EPS, iqr, 1.0)
    st = {"__all__": rob(W)}
    if per_host:
        for h in np.unique(hosts):
            st[h] = rob(W[hosts == h])
    return st

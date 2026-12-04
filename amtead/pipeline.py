"""Shared experiment pipeline: features -> context scaling -> detectors -> calibrated scores."""
from __future__ import annotations

import time

import numpy as np

from .features.window_features import ContextScaler, extract, group_mask, raw_stats, raw_window_scale
from .models import baselines as B
from .models import neural as N

PARTS = ("train", "cal", "ref", "sup_train", "test")


def context_groups(ws, context):
    if context == "per_host":
        return ws.host
    if context == "per_host_type":
        return ws.host_type
    return np.full(len(ws), "__all__", dtype=object)


def prepare(split, context="per_host", groups=None, squash=True):
    """Return a dict with scaled features ``F[part]`` and scaled raw windows ``W[part]``."""
    mode = "pooled" if context == "pooled" else "per_host"
    feats = {k: extract(split[k].X) for k in PARTS if k in split}
    if groups is not None:
        m = group_mask(groups)
        feats = {k: v[:, m] for k, v in feats.items()}
    g = {k: context_groups(split[k], context) for k in feats}
    sc = ContextScaler(mode, squash).fit(feats["ref"], g["ref"])
    F = {k: sc.transform(v, g[k]) for k, v in feats.items()}
    rs = raw_stats(split["ref"].X, g["ref"], per_host=(mode == "per_host"))
    W = {k: raw_window_scale(split[k].X, g[k], rs) for k in ("train", "cal", "test")}
    return {"F": F, "W": W, "scaler": sc, "raw_stats": rs, "split": split, "context": context}


NEURAL = {
    "AE": lambda s: N.ContractiveAE(lam=0.0, seed=s),
    "CAE": lambda s: N.ContractiveAE(lam=1e-2, seed=s),
    "DeepSVDD": lambda s: N.DeepSVDD(seed=s),
    "SeqAE": lambda s: N.SeqAE(seed=s),
}


def run_method(name, P, seed=0, n_labelled=200):
    """Fit one method; return dict(cal=..., test=..., fit_s=..., n_params=...)."""
    F, W, sp = P["F"], P["W"], P["split"]
    t0 = time.perf_counter()
    if name in B.UNSUPERVISED:
        m = B.UNSUPERVISED[name]() if name not in ("IsolationForest",) else B.IForest(seed)
        m.fit(F["train"])
        cal, test = m.score(F["cal"]), m.score(F["test"])
        npar = None
    elif name in B.SUPERVISED:
        m = B.SUPERVISED[name](seed).fit(F["sup_train"], sp["sup_train"].y)
        cal, test = m.score(F["cal"]), m.score(F["test"])
        npar = None
    elif name == "DeepSAD":
        ya = sp["sup_train"].y == 1
        rng = np.random.default_rng(seed)
        idx = rng.choice(np.flatnonzero(ya), min(n_labelled, ya.sum()), replace=False)
        m = N.DeepSAD(seed=seed).fit(F["train"], F["sup_train"][idx])
        cal, test, npar = m.score(F["cal"]), m.score(F["test"]), N.n_params(m)
    elif name == "SeqAE":
        m = NEURAL[name](seed).fit(W["train"])
        cal, test, npar = m.score(W["cal"]), m.score(W["test"]), N.n_params(m)
    elif name in NEURAL:
        m = NEURAL[name](seed).fit(F["train"])
        cal, test, npar = m.score(F["cal"]), m.score(F["test"]), N.n_params(m)
    else:
        raise KeyError(name)
    return {"cal": np.asarray(cal, float), "test": np.asarray(test, float),
            "fit_s": time.perf_counter() - t0, "n_params": npar, "model": m}

"""Single inference path shared by training, the production CLI, the simulator and the server.

A ``Detector`` bundles everything needed to score new raw windows with *frozen* constants:

    feature extractor -> per-host ContextScaler -> component models -> robust standardisers
    -> mean fusion -> per-host conformal threshold -> tier (k-of-n) and CUSUM alarm

Saved as a directory: ``config.json`` (all constants, human readable) + ``<component>.pt``
(state_dicts only; no pickled objects, so loading never executes code).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from .features.window_features import ContextScaler, extract, raw_window_scale
from .models import baselines as B
from .models import neural as N
from .scoring import ConformalThreshold, RobustStd

DEFAULT_COMPONENTS = ("LOF", "|SeqAE")   # "|" = two-sided (|z|) component


class Detector:
    def __init__(self, components=DEFAULT_COMPONENTS, alpha=0.01, cusum_k=0.0, cusum_h=None,
                 tier_window=10):
        self.components = tuple(components)
        self.names = tuple(c.lstrip("|") for c in self.components)
        self.two_sided = {c.lstrip("|") for c in self.components if c.startswith("|")}
        self.alpha, self.cusum_k, self.cusum_h, self.tier_window = alpha, cusum_k, cusum_h, tier_window
        self.models, self.std = {}, {}
        self._S, self._hist = {}, {}

    # ------------------------------------------------------------------ fit
    def fit(self, split, seed=0, context="per_host"):
        from .pipeline import prepare, run_method
        from .sequential import calibrate_cusum_h, sequences
        P = prepare(split, context)
        self.scaler, self.raw_stats, self.context = P["scaler"], P["raw_stats"], context
        cal = {}
        for c in self.names:
            r = run_method(c, P, seed)
            self.models[c] = r["model"]
            self.std[c] = RobustStd().fit(r["cal"])
            cal[c] = r["cal"]
        fused_cal = self._fuse(cal)
        hosts = split["cal"].host
        self.thr = ConformalThreshold(self.alpha, per_group=True).fit(fused_cal, hosts)
        if self.cusum_h is None:
            ex = fused_cal - self.thr(hosts)
            seqs = sequences(split["cal"].trace_idx, split["cal"].start, np.clip(ex, -5, 5), split["cal"].rate_hz)
            self.cusum_h = calibrate_cusum_h([s[1] for s in seqs], self.cusum_k, [5 / s[2][0] for s in seqs])
        return self

    def _fuse(self, raw):
        z = [np.abs(self.std[c](raw[c])) if c in self.two_sided else self.std[c](raw[c]) for c in self.names]
        return np.mean(z, axis=0)

    # ---------------------------------------------------------------- score
    def explain(self, W: np.ndarray, hosts, timings: dict | None = None) -> dict:
        """Every intermediate of the scoring path for (n, 25, 3) raw windows.

        Returns features (raw, 46), scaled features, per-component raw scores and standardised
        z-scores (two-sided components as |z|), and the fused score. ``timings`` (optional dict) is
        filled with per-stage wall time in ms.
        """
        t = [time.perf_counter()]
        W = np.asarray(W, float)
        hosts = np.asarray(hosts, dtype=object) if not np.isscalar(hosts) else np.full(len(W), hosts, dtype=object)
        g = hosts if self.context == "per_host" else np.full(len(W), "__all__", dtype=object)
        F_raw = extract(W)
        t.append(time.perf_counter())
        F = self.scaler.transform(F_raw, g)
        t.append(time.perf_counter())
        raw, z = {}, {}
        for c in self.names:
            if c == "SeqAE":
                raw[c] = self.models[c].score(raw_window_scale(W, g, self.raw_stats))
            else:
                raw[c] = self.models[c].score(F)
            zc = self.std[c](raw[c])
            z[c] = np.abs(zc) if c in self.two_sided else zc
            t.append(time.perf_counter())
        fused = np.mean([z[c] for c in self.names], axis=0)
        t.append(time.perf_counter())
        if timings is not None:
            stages = ["features", "scaler", *self.names, "fusion"]
            timings.update({s: (b - a) * 1e3 for s, a, b in zip(stages, t[:-1], t[1:])})
        return {"features": F_raw, "scaled": F, "raw": raw, "z": z, "fused": fused}

    def score(self, W: np.ndarray, hosts) -> np.ndarray:
        """W: (n, 25, 3) raw HPC windows (cycles, instructions, branches). Returns fused z-scores."""
        return self.explain(W, hosts)["fused"]

    def advance(self, state: dict | None, z: float, host: str):
        """Pure streaming update: (state before the window, its fused score) -> (decision, new state).

        state = {"S": CUSUM statistic, "hist": last ``tier_window`` exceedances}; None starts fresh.
        """
        state = state or {"S": 0.0, "hist": []}
        thr = float(self.thr([host])[0])
        ex = float(np.clip(z - thr, -5, 5))
        S = max(0.0, float(state["S"]) + ex - self.cusum_k)
        h = (list(state["hist"]) + [bool(ex > 0)])[-self.tier_window:]
        tier = int(min(4, (sum(h) * 5) // (self.tier_window + 1)))
        res = {"score": float(z), "threshold": thr, "exceed": ex > 0, "excess": ex, "cusum": S,
               "alarm": bool(S > self.cusum_h), "tier": tier}
        return res, {"S": S, "hist": h}

    def step(self, window: np.ndarray, host: str) -> dict:
        """Streaming decision for one new window from one host."""
        z = float(self.score(window[None], [host])[0])
        res, st = self.advance({"S": self._S.get(host, 0.0), "hist": self._hist.get(host, [])}, z, host)
        self._S[host], self._hist[host] = st["S"], st["hist"]
        return res

    # ----------------------------------------------------------- save/load
    def save(self, path):
        os.makedirs(path, exist_ok=True)
        cfg = {"version": 2, "components": self.components, "alpha": self.alpha, "context": self.context,
               "cusum_k": self.cusum_k, "cusum_h": self.cusum_h, "tier_window": self.tier_window,
               "scaler": self.scaler.state(),
               "raw_stats": {k: [v[0].tolist(), v[1].tolist()] for k, v in self.raw_stats.items()},
               "standardisers": {c: s.state() for c, s in self.std.items()},
               "thresholds": self.thr.state(), "models": {}}
        for c, m in self.models.items():
            if c == "SeqAE":
                torch.save(m.net.state_dict(), os.path.join(path, f"{c}.pt"))
                cfg["models"][c] = {"L": m.net.L, "ch": m.ch, "latent": m.latent}
            elif c in B.UNSUPERVISED:
                ref = getattr(m.m, "_fit_X", None)
                np.savez_compressed(os.path.join(path, f"{c}.npz"), X=ref)
                cfg["models"][c] = {"kind": "refit"}
            elif c in ("DeepSVDD", "DeepSAD"):
                torch.save({"net": m.net.state_dict(), "c": m.c}, os.path.join(path, f"{c}.pt"))
                cfg["models"][c] = {"dims": list(m.dims), "d_in": m.net[0].in_features}
            else:
                torch.save({"enc": m.enc.state_dict(), "dec": m.dec.state_dict()}, os.path.join(path, f"{c}.pt"))
                cfg["models"][c] = {"dims": list(m.dims), "lam": m.lam, "d_in": m.enc[0].in_features}
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(cfg, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        d = cls(cfg["components"], cfg["alpha"], cfg["cusum_k"], cfg["cusum_h"], cfg["tier_window"])
        d.context = cfg["context"]
        d.scaler = ContextScaler.from_state(cfg["scaler"])
        d.raw_stats = {k: (np.array(a), np.array(b)) for k, (a, b) in cfg["raw_stats"].items()}
        for c, s in cfg["standardisers"].items():
            d.std[c] = RobustStd()
            d.std[c].med, d.std[c].scale = s["med"], s["scale"]
        t = cfg["thresholds"]
        d.thr = ConformalThreshold(t["alpha"], t["per_group"])
        d.thr.thr = t["thr"]
        for c, mc in cfg["models"].items():
            if mc.get("kind") == "refit":
                X = np.load(os.path.join(path, f"{c}.npz"))["X"]
                d.models[c] = B.UNSUPERVISED[c]().fit(X)
                continue
            sd = torch.load(os.path.join(path, f"{c}.pt"), weights_only=True)
            if c == "SeqAE":
                m = N.SeqAE(ch=mc["ch"], latent=mc["latent"])
                m.net = N.SeqAE._Net(mc["L"], mc["ch"], mc["latent"])
                m.net.load_state_dict(sd)
                m.net.eval()
            elif c in ("DeepSVDD", "DeepSAD"):
                m = N.DeepSVDD(dims=tuple(mc["dims"]))
                m._build(mc["d_in"])
                m.net.load_state_dict(sd["net"])
                m.c = sd["c"]
                m.net.eval()
            else:
                m = N.ContractiveAE(dims=tuple(mc["dims"]), lam=mc["lam"])
                m.enc = N._mlp((mc["d_in"], *m.dims))
                m.dec = N._mlp((m.dims[-1], *m.dims[-2::-1], mc["d_in"]))
                m.enc.load_state_dict(sd["enc"])
                m.dec.load_state_dict(sd["dec"])
                m.enc.eval()
                m.dec.eval()
            d.models[c] = m
        return d


def latency_benchmark(det: Detector, host: str, n=500, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.lognormal(20, 0.3, size=(n, 25, 3))
    t = []
    for i in range(n):
        t0 = time.perf_counter()
        det.score(W[i:i + 1], [host])
        t.append(time.perf_counter() - t0)
    t = np.array(t[20:]) * 1e3
    t0 = time.perf_counter()
    det.score(W, [host] * n)
    batch_ms = (time.perf_counter() - t0) * 1e3 / n
    return {"single_p50_ms": float(np.median(t)), "single_p99_ms": float(np.percentile(t, 99)),
            "batched_ms_per_window": batch_ms}

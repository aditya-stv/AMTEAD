"""Request-level replay of the CICEV2023 authentication logs through admission policies.

The server is a single FIFO queue with service rate C (requests/s) and a bounded wait of
``max_wait`` seconds (tail drop: a request that would wait longer is rejected without consuming
capacity). C is provisioned at ``headroom`` x the legitimate request rate observed in the run, so
without an attack legitimate traffic always fits.

Detector state comes from real out-of-sample HPC anomaly scores for the matching trace, mapped onto
the log's time axis. Policies:

* none          - admit everything
* block         - drop every request while the detector alarms (binary)
* tiered        - admit with probability p[tier]; tier from the share of recent windows over threshold
* tiered_hyst   - as tiered, but de-escalate only after ``hold`` seconds without a higher tier
* id_bucket     - per-charger-ID token bucket, always on (no detector)
* gated_bucket  - per-ID token bucket, enforced only while the detector alarms
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ADMIT = np.array([1.0, 0.75, 0.5, 0.25, 0.1])


@dataclass
class Requests:
    t: np.ndarray        # seconds from run start
    ident: np.ndarray    # integer charger id
    attack: np.ndarray   # bool

    @property
    def duration(self):
        return float(self.t.max()) if len(self.t) else 0.0


def load_log(path, t_offset=0.0, id_map=None):
    d = pd.read_csv(path, usecols=["CS ID", "Type", "Date_Time"])
    t = pd.to_datetime(d["Date_Time"])
    t = (t - t.min()).dt.total_seconds().to_numpy()
    o = np.argsort(t, kind="stable")
    id_map = {} if id_map is None else id_map
    ids = np.array([id_map.setdefault(x, len(id_map)) for x in d["CS ID"].to_numpy()])
    return Requests(t[o] + t_offset, ids[o], (d["Type"].to_numpy() == "attack")[o]), id_map


def concat(a: Requests, b: Requests):
    return Requests(np.concatenate([a.t, b.t]), np.concatenate([a.ident, b.ident]),
                    np.concatenate([a.attack, b.attack]))


class Timeline:
    """Piecewise-constant detector state sampled at window times."""

    def __init__(self, times, tier, alarm):
        o = np.argsort(times)
        self.times, self.tier, self.alarm = np.asarray(times)[o], np.asarray(tier)[o], np.asarray(alarm)[o]

    def at(self, t):
        i = np.searchsorted(self.times, t, side="right") - 1
        i = np.clip(i, 0, len(self.times) - 1)
        before = t < self.times[0]
        return np.where(before, 0, self.tier[i]), np.where(before, False, self.alarm[i])


def tiers_from_exceed(exceed, n=10):
    """Tier 0..4 from the number of threshold exceedances in the last n windows."""
    c = np.convolve(np.asarray(exceed, int), np.ones(n, int), mode="full")[:len(exceed)]
    return np.minimum(4, (c * 5) // (n + 1)).astype(int)


def hysteresis(times, tier, hold=10.0):
    out = np.empty_like(tier)
    cur, last_hi = 0, -np.inf
    for i, (t, k) in enumerate(zip(times, tier)):
        if k >= cur:
            cur, last_hi = k, t
        elif t - last_hi > hold:
            cur, last_hi = k, t
        out[i] = cur
    return out


def simulate(req: Requests, timeline: Timeline, policy: str, C: float, max_wait=2.0,
             bucket_rate=1.0, bucket_burst=5.0, seed=0):
    rng = np.random.default_rng(seed)
    tier, alarm = timeline.at(req.t)
    n = len(req.t)
    admit = np.ones(n, bool)
    if policy == "block":
        admit = ~alarm
    elif policy in ("tiered", "tiered_hyst"):
        admit = rng.random(n) < ADMIT[tier]
    elif policy in ("id_bucket", "gated_bucket"):
        tokens, last = {}, {}
        for i in range(n):
            if policy == "gated_bucket" and not alarm[i]:
                continue
            k, t = req.ident[i], req.t[i]
            tok = min(bucket_burst, tokens.get(k, bucket_burst) + (t - last.get(k, t)) * bucket_rate)
            last[k] = t
            if tok >= 1.0:
                tokens[k] = tok - 1.0
            else:
                tokens[k] = tok
                admit[i] = False
    elif policy != "none":
        raise KeyError(policy)

    served = np.zeros(n, bool)
    delay = np.full(n, np.nan)
    W, s = 0.0, 1.0 / C
    for i in np.flatnonzero(admit):
        t = req.t[i]
        start = max(t, W)
        if start - t > max_wait:
            continue
        W = start + s
        served[i] = True
        delay[i] = W - t
    return served, delay, admit


def metrics(req: Requests, served, delay, mask=None):
    m = np.ones(len(req.t), bool) if mask is None else mask
    leg, att = m & ~req.attack, m & req.attack
    d = delay[leg & served]
    return {"legit_served": float(served[leg].mean()) if leg.any() else np.nan,
            "attack_admitted": float(served[att].mean()) if att.any() else np.nan,
            "legit_p95_delay_s": float(np.percentile(d, 95)) if len(d) else np.nan}

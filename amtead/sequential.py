"""Sequential decision rules on per-window anomaly scores.

Single-window decisions on 25-sample windows are noisy. Two standard fixes:

* k-of-n   : alarm when at least k of the last n windows exceed the per-window threshold.
* CUSUM    : S_t = max(0, S_{t-1} + z_t - k); alarm when S_t > h (Page, 1954). z_t is the
             calibrated (robust-standardised) score; k is the reference drift; h sets the
             false-alarm rate and is calibrated on held-out normal sequences.
"""
from __future__ import annotations

import numpy as np


def k_of_n(exceed: np.ndarray, k: int, n: int) -> np.ndarray:
    e = np.asarray(exceed, int)
    c = np.convolve(e, np.ones(n, int), mode="full")[:len(e)]
    return c >= k


def cusum(z: np.ndarray, k: float) -> np.ndarray:
    S = np.empty(len(z))
    s = 0.0
    for i, v in enumerate(z):
        s = max(0.0, s + v - k)
        S[i] = s
    return S


def cusum_alarms(z, k, h, reset=True):
    """Boolean alarms; with reset=True the statistic restarts after each alarm (counting alarms)."""
    out = np.zeros(len(z), bool)
    s = 0.0
    for i, v in enumerate(z):
        s = max(0.0, s + v - k)
        if s > h:
            out[i] = True
            if reset:
                s = 0.0
    return out


def sequences(trace_idx, start, *arrays):
    """Split window-level arrays into per-trace sequences ordered by start index."""
    out = []
    for t in np.unique(trace_idx):
        m = np.flatnonzero(trace_idx == t)
        m = m[np.argsort(start[m])]
        out.append((t, *(a[m] for a in arrays)))
    return out


def calibrate_cusum_h(z_seqs, k, seconds_per_window, target_fa_per_hour=1.0, grid=None):
    """Smallest h whose alarm rate on normal sequences is <= target (alarms per hour)."""
    grid = np.linspace(0.5, 200, 400) if grid is None else grid
    hours = sum(len(z) * spw for z, spw in zip(z_seqs, seconds_per_window)) / 3600.0
    S_max = None
    for h in grid:
        n_alarm = sum(cusum_alarms(z, k, h).sum() for z in z_seqs)
        if n_alarm / hours <= target_fa_per_hour:
            return float(h)
        S_max = h
    return float(S_max)


def first_alarm(alarms):
    idx = np.flatnonzero(alarms)
    return int(idx[0]) if len(idx) else None

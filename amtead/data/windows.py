"""Sliding windows with provenance, so splits can be checked for shared samples."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WindowSet:
    X: np.ndarray          # (n, L, 3) raw windows
    y: np.ndarray          # (n,)
    trace_idx: np.ndarray  # (n,) index into the trace list
    start: np.ndarray      # (n,) first sample index in the trace
    end: np.ndarray        # (n,) one past the last sample
    host: np.ndarray       # (n,) host id
    host_type: np.ndarray
    config: np.ndarray
    rate_hz: np.ndarray

    def __len__(self):
        return len(self.y)

    def subset(self, m):
        return WindowSet(*(getattr(self, f)[m] for f in self.__dataclass_fields__))


def window_trace(n: int, length: int, stride: int, lo: int = 0, hi: int | None = None):
    """Start indices of windows fully inside [lo, hi)."""
    hi = n if hi is None else hi
    return np.arange(lo, hi - length + 1, stride)


def make_windows(traces, length=25, stride=5, ranges=None) -> WindowSet:
    """``ranges``: optional dict trace_index -> (lo_frac, hi_frac) or a list of such pairs;
    windows must lie fully inside one pair."""
    cols = {k: [] for k in WindowSet.__dataclass_fields__}
    for ti, t in enumerate(traces):
        n = len(t)
        if ranges is not None:
            if ti not in ranges:
                continue
            rr = ranges[ti]
            rr = [rr] if isinstance(rr[0], (int, float)) else rr
        else:
            rr = [(0.0, 1.0)]
        starts = np.concatenate([window_trace(n, length, stride, int(round(a * n)), int(round(b * n)))
                                 for a, b in rr]).astype(int)
        if len(starts) == 0:
            continue
        idx = starts[:, None] + np.arange(length)[None, :]
        cols["X"].append(t.data[idx])
        k = len(starts)
        cols["y"].append(np.full(k, t.label))
        cols["trace_idx"].append(np.full(k, ti))
        cols["start"].append(starts)
        cols["end"].append(starts + length)
        cols["host"].append(np.full(k, t.host, dtype=object))
        cols["host_type"].append(np.full(k, t.host_type, dtype=object))
        cols["config"].append(np.full(k, t.config, dtype=object))
        cols["rate_hz"].append(np.full(k, t.rate_hz))
    if not cols["X"]:
        raise ValueError("no windows")
    return WindowSet(**{k: np.concatenate(v) for k, v in cols.items()})

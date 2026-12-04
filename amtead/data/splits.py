"""Leakage-free evaluation protocols.

Every protocol returns windows built from disjoint *sample ranges* of each trace, so no raw sample
can appear in two splits. Roles:

* ``train``     normal windows used to fit detectors
* ``cal``       normal windows used for score standardisation and label-free thresholds
* ``ref``       normal windows used for per-host reference statistics (context)
* ``sup_train`` labelled windows, only for the supervised upper bound / semi-supervised variant
* ``test``      evaluation windows (both labels)

Two ways of cutting a trace:

* chronological: train [0, .6), cal [.6, .8), test [.8, 1). Tests extrapolation in time. Normal
  CICEV2023 runs end with a phase of 1.5-2.5x higher CPU load that the first 60 % never shows, so
  this is a stress test of temporal drift.
* blocked: the trace is cut into 10 equal blocks with the role pattern T T C T X T T C T X
  (T train, C calibrate, X test), rotated by the trace index so that across traces every role sees
  every position of a run (including the high-load end phase). Windows never straddle block edges.
"""
from __future__ import annotations

import numpy as np

from .windows import WindowSet, make_windows

TRAIN, CAL, TEST = (0.0, 0.6), (0.6, 0.8), (0.8, 1.0)
_NB = 10
_B = lambda ids: [(i / _NB, (i + 1) / _NB) for i in ids]
B_TRAIN, B_CAL, B_TEST = _B((0, 1, 3, 5, 6, 8)), _B((2, 7)), _B((4, 9))
FULL = (0.0, 1.0)
_PATTERN = "TTCTXTTCTX"


def rotated_blocks(i, role):
    pat = _PATTERN[-(i % _NB):] + _PATTERN[:-(i % _NB)] if i % _NB else _PATTERN
    return [(b / _NB, (b + 1) / _NB) for b, r in enumerate(pat) if r == role]




def _ranges(traces, pick, frac):
    return {i: frac for i, t in enumerate(traces) if pick(t)}


def _ranges_any(traces, pick, frac):
    if isinstance(frac, str):
        return {i: rotated_blocks(i, frac) for i, t in enumerate(traces) if pick(t)}
    return _ranges(traces, pick, frac)


def _build(traces, spec, length, stride):
    return {k: make_windows(traces, length, stride, ranges=_ranges_any(traces, p, f))
            for k, (p, f) in spec.items()}


def _cat(a, b):
    return WindowSet(**{f: np.concatenate([getattr(a, f), getattr(b, f)]) for f in WindowSet.__dataclass_fields__})


def chrono_all(traces, length=25, stride=5):
    """All scenarios, chronological cut (temporal-extrapolation stress test)."""
    n = lambda t: t.label == 0
    a = lambda t: True
    return _build(traces, {"train": (n, TRAIN), "cal": (n, CAL), "ref": (n, TRAIN),
                           "sup_train": (a, TRAIN), "test": (a, TEST)}, length, stride)


def blocked_all(traces, length=25, stride=5):
    """All scenarios, rotated blocked cut: same operating regimes, disjoint samples."""
    def rng(pick, role):
        return {i: rotated_blocks(i, role) for i, t in enumerate(traces) if pick(t)}
    n = lambda t: t.label == 0
    a = lambda t: True
    mk = lambda r: make_windows(traces, length, stride, ranges=r)
    return {"train": mk(rng(n, "T")), "cal": mk(rng(n, "C")), "ref": mk(rng(n, "T")),
            "sup_train": mk(rng(a, "T")), "test": mk(rng(a, "X"))}


# cross-trace protocols: seen traces are split train/cal by rotated blocks ("T", "C"; the "X"
# blocks of seen traces are simply unused)
_TR, _CA = "T", "C"


def leave_one_attack_type_out(traces, held_out, length=25, stride=5):
    """Zero-day test: the held-out attack folder (its normal and attack runs) is never seen."""
    seen = lambda t: t.attack_type != held_out
    n = lambda t: seen(t) and t.label == 0
    return _build(traces, {"train": (n, _TR), "cal": (n, _CA), "ref": (n, _TR),
                           "sup_train": (seen, _TR),
                           "test": (lambda t: not seen(t), FULL)}, length, stride)


def gaussian_holdout(traces, length=25, stride=5):
    """Smart-attacker / benign-surge test: fit only on Gaussian_Off runs, test on Gaussian_On runs."""
    off = lambda t: t.gaussian == "Gaussian_Off"
    n = lambda t: off(t) and t.label == 0
    return _build(traces, {"train": (n, _TR), "cal": (n, _CA), "ref": (n, _TR),
                           "sup_train": (off, _TR),
                           "test": (lambda t: not off(t), FULL)}, length, stride)


def leave_one_host_out(traces, held_out, length=25, stride=5):
    """New-host onboarding: models never see the held-out host, except its first 20 % of normal
    data as a reference profile and the next 20 % for calibration; tested on [0.4, 1)."""
    other = lambda t: t.host != held_out
    n_other = lambda t: other(t) and t.label == 0
    n_new = lambda t: (not other(t)) and t.label == 0
    out = _build(traces, {"train": (n_other, _TR), "sup_train": (other, _TR),
                          "test": (lambda t: not other(t), (0.4, 1.0))}, length, stride)
    cal_o = make_windows(traces, length, stride, _ranges_any(traces, n_other, _CA))
    ref_n = make_windows(traces, length, stride, _ranges(traces, n_new, (0.0, 0.2)))
    cal_n = make_windows(traces, length, stride, _ranges(traces, n_new, (0.2, 0.4)))
    out["cal"] = _cat(cal_o, cal_n)
    out["ref"] = _cat(make_windows(traces, length, stride, _ranges_any(traces, n_other, _TR)), ref_n)
    return out


ATTACK_TYPES = ("Correct_ID", "Wrong_ID", "Wrong_EV_TS", "Wrong_CS_TS")

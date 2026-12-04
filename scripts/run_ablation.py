"""Ablations and robustness studies (Phases 3 and 5).

    python scripts/run_ablation.py context        # pooled vs per-host-type vs per-host scaling
    python scripts/run_ablation.py groups         # leave-one-feature-group-out
    python scripts/run_ablation.py contamination  # 0-5 % attack windows in the training set
    python scripts/run_ablation.py onboarding     # new host with / without its own reference profile
    python scripts/run_ablation.py timediff       # traffic-side detector on authentication inter-arrivals
    python scripts/run_ablation.py hutchinson     # contractive weight sweep
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from amtead.data.cicev2023 import load_traces                            # noqa: E402
from amtead.data.splits import ATTACK_TYPES, blocked_all, chrono_all, leave_one_attack_type_out, leave_one_host_out  # noqa: E402
from amtead.eval.metrics import summary                                   # noqa: E402
from amtead.features.window_features import GROUPS                                     # noqa: E402
from amtead.models import neural as N                                     # noqa: E402
from amtead.pipeline import prepare, run_method                           # noqa: E402
from amtead.scoring import ConformalThreshold, fuse                       # noqa: E402

FUSED = ["LOF", "SeqAE"]          # AMTEAD: LOF + two-sided SeqAE
TWO_SIDED = {"SeqAE"}


def score_methods(P, methods, seed):
    sp = P["split"]
    out, raw = {}, {}
    for m in methods:
        r = run_method(m, P, seed)
        raw[m] = r
        out[m] = (r["cal"], r["test"])
    if all(c in raw for c in FUSED):
        fc, ft, _ = fuse({c: raw[c]["cal"] for c in FUSED}, {c: raw[c]["test"] for c in FUSED}, two_sided=TWO_SIDED)
        out["AMTEAD"] = (fc, ft)
    rows = []
    for m, (c, t) in out.items():
        thr = ConformalThreshold(0.01).fit(c, sp["cal"].host)(sp["test"].host)
        rows.append({"method": m, **summary(sp["test"].y, t, thr, sp["test"].rate_hz)})
    return rows


def splits_for(traces, protocols):
    for p in protocols:
        if p == "chrono_all":
            yield p, "all", chrono_all(traces)
        elif p == "blocked_all":
            yield p, "all", blocked_all(traces)
        elif p == "loato":
            for a in ATTACK_TYPES:
                yield p, a, leave_one_attack_type_out(traces, a)


def exp_context(traces, seeds, methods):
    rows = []
    for proto, fold, sp in splits_for(traces, ["blocked_all", "loato"]):
        for ctx in ("pooled", "per_host_type", "per_host"):
            P = prepare(sp, ctx)
            for s in seeds:
                for r in score_methods(P, methods, s):
                    rows.append({"protocol": proto, "fold": fold, "context": ctx, "seed": s, **r})
                    print(proto, fold, ctx, s, r["method"], round(r["auroc"], 3), flush=True)
    return rows


def exp_groups(traces, seeds, methods):
    rows = []
    variants = {"all": GROUPS, **{f"-{g}": tuple(x for x in GROUPS if x != g) for g in GROUPS},
                "ratio+shape+dynamics": ("ratio", "shape", "dynamics")}
    for proto, fold, sp in splits_for(traces, ["blocked_all", "loato"]):
        for name, groups in variants.items():
            P = prepare(sp, "per_host", groups=groups)
            for s in seeds:
                for r in score_methods(P, methods, s):
                    rows.append({"protocol": proto, "fold": fold, "variant": name, "seed": s, **r})
                    print(proto, fold, name, s, r["method"], round(r["auroc"], 3), flush=True)
    return rows


def exp_contamination(traces, seeds, methods):
    rows = []
    sp = blocked_all(traces)
    P0 = prepare(sp, "per_host")
    att = np.flatnonzero(sp["sup_train"].y == 1)
    for rate in (0.0, 0.01, 0.02, 0.05):
        for s in seeds:
            P = dict(P0)
            P["F"], P["W"] = dict(P0["F"]), dict(P0["W"])
            if rate > 0:
                rng = np.random.default_rng(100 + s)
                k = int(rate / (1 - rate) * len(P0["F"]["train"]))
                idx = rng.choice(att, k, replace=False)
                P["F"]["train"] = np.concatenate([P0["F"]["train"], P0["F"]["sup_train"][idx]])
                from amtead.features.window_features import raw_window_scale
                from amtead.pipeline import context_groups
                Wa = raw_window_scale(sp["sup_train"].X[idx], context_groups(sp["sup_train"], "per_host")[idx],
                                      P0["raw_stats"])
                P["W"]["train"] = np.concatenate([P0["W"]["train"], Wa])
            for r in score_methods(P, methods, s):
                rows.append({"contamination": rate, "seed": s, **r})
                print("contam", rate, s, r["method"], round(r["auroc"], 3), flush=True)
    return rows


def exp_onboarding(traces, seeds, methods):
    """Leave-one-host-out with the new host's 20 % reference (per_host) vs no onboarding (pooled)."""
    rows = []
    for h in sorted({t.host for t in traces}):
        sp = leave_one_host_out(traces, h)
        for ctx in ("pooled", "per_host"):
            P = prepare(sp, ctx)
            for s in seeds:
                for r in score_methods(P, methods, s):
                    rows.append({"held_out_host": h, "context": ctx, "seed": s, **r})
                    print("loho", h, ctx, s, r["method"], round(r["auroc"], 3), flush=True)
    return rows


def exp_hutchinson(traces, seeds, _methods):
    rows = []
    for proto, fold, sp in splits_for(traces, ["blocked_all", "loato"]):
        P = prepare(sp, "per_host")
        for lam in (0.0, 1e-3, 1e-2, 1e-1, 1.0):
            for s in seeds:
                m = N.ContractiveAE(lam=lam, seed=s).fit(P["F"]["train"])
                t = m.score(P["F"]["test"])
                rows.append({"protocol": proto, "fold": fold, "lam": lam, "seed": s,
                             **summary(sp["test"].y, t)})
                print(proto, fold, lam, s, round(rows[-1]["auroc"], 3), flush=True)
    return rows


def exp_timediff(traces, seeds, _methods):
    """One-class detector on windows of 25 authentication inter-arrival times (CS hosts only)."""
    from amtead.models.baselines import IForest
    L, S = 25, 5

    def win(td, lo, hi):
        n = len(td)
        a, b = int(lo * n), int(hi * n)
        st = np.arange(a, b - L + 1, S)
        if len(st) == 0:
            return np.empty((0, 6))
        W = td[st[:, None] + np.arange(L)]
        lw = np.log(W + 1e-6)
        return np.column_stack([lw.mean(1), lw.std(1), np.median(lw, 1), lw.min(1), lw.max(1),
                                np.abs(np.diff(lw, axis=1)).mean(1)])

    rows = []
    for proto in ("chrono_all", "loato"):
        folds = [("all", None)] if proto == "chrono_all" else [(a, a) for a in ATTACK_TYPES]
        for fold, held in folds:
            tr_, te_, ye_ = [], [], []
            for t in traces:
                if t.time_diff is None or len(t.time_diff) < 2 * L:
                    continue
                seen = held is None or t.attack_type != held
                if held is None:
                    if t.label == 0:
                        tr_.append(win(t.time_diff, 0, 0.6))
                    X = win(t.time_diff, 0.8, 1.0)
                else:
                    if seen and t.label == 0:
                        tr_.append(win(t.time_diff, 0, 0.6))
                    X = win(t.time_diff, 0, 1) if not seen else np.empty((0, 6))
                if len(X):
                    te_.append(X)
                    ye_.append(np.full(len(X), t.label))
            Xtr, Xte, yte = np.concatenate(tr_), np.concatenate(te_), np.concatenate(ye_)
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
            for s in seeds:
                m = IForest(s).fit((Xtr - mu) / sd)
                r = summary(yte, m.score((Xte - mu) / sd))
                rows.append({"protocol": proto, "fold": fold, "seed": s, "method": "IForest(time_diff)", **r})
                print("timediff", proto, fold, s, round(r["auroc"], 3), flush=True)
    return rows


EXPS = {"context": exp_context, "groups": exp_groups, "contamination": exp_contamination,
        "onboarding": exp_onboarding, "timediff": exp_timediff, "hutchinson": exp_hutchinson}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(EXPS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["IsolationForest", *FUSED])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    traces, _ = load_traces()
    rows = EXPS[a.exp](traces, a.seeds, a.methods)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"ablation_{a.exp}.json"), "w") as f:
        json.dump(rows, f, indent=1, default=float)
    df = pd.DataFrame(rows)
    keys = [k for k in ("protocol", "context", "variant", "contamination", "held_out_host", "lam", "method")
            if k in df.columns]
    print(df.groupby(keys)["auroc"].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()

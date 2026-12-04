"""Benchmark: methods x protocols x seeds on CICEV2023.

Saves raw calibration/test scores (so fusion, thresholds and sequential rules can be studied later
without retraining) and a JSON of metrics.

    python scripts/run_benchmark.py --seeds 0 1 2 --context per_host
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from amtead.data.cicev2023 import load_traces                       # noqa: E402
from amtead.data.splits import (ATTACK_TYPES, blocked_all, chrono_all, gaussian_holdout,  # noqa: E402
                                leave_one_attack_type_out, leave_one_host_out)
from amtead.eval.metrics import summary                              # noqa: E402
from amtead.pipeline import prepare, run_method                      # noqa: E402
from amtead.scoring import ConformalThreshold, fuse                  # noqa: E402

DETERMINISTIC = {"SumSqZ", "Mahalanobis", "PCA-recon", "ECOD", "OC-SVM", "LOF"}
DEFAULT_METHODS = ["SumSqZ", "Mahalanobis", "PCA-recon", "IsolationForest", "ECOD", "OC-SVM", "LOF",
                   "CAE", "DeepSVDD", "SeqAE", "DeepSAD", "RandomForest (sup.)", "XGBoost (sup.)"]
# Fusions were fixed on the development (blocked_all, seed 0) run only; "|" marks a two-sided component.
FUSIONS = {"AMTEAD": ["LOF", "|SeqAE"],
           "AMTEAD+DeepSAD (semi-sup.)": ["LOF", "|SeqAE", "DeepSAD"],
           "CAE+DeepSVDD": ["CAE", "DeepSVDD"],
           "CAE+DeepSVDD+SeqAE": ["CAE", "DeepSVDD", "SeqAE"]}
ALPHA = 0.01


def folds(traces, protocols):
    hosts = sorted({t.host for t in traces})
    for p in protocols:
        if p == "chrono_all":
            yield p, "all", chrono_all(traces)
        elif p == "blocked_all":
            yield p, "all", blocked_all(traces)
        elif p == "loato":
            for a in ATTACK_TYPES:
                yield p, a, leave_one_attack_type_out(traces, a)
        elif p == "gaussian_holdout":
            yield p, "on", gaussian_holdout(traces)
        elif p == "loho":
            for h in hosts:
                yield p, h, leave_one_host_out(traces, h)


def evaluate(sp, cal, test):
    ct = ConformalThreshold(ALPHA, per_group=True).fit(cal, sp["cal"].host)
    thr = ct(sp["test"].host)
    s = summary(sp["test"].y, test, thr, sp["test"].rate_hz)
    # FPR on the calibration-free part of the test set's normals is the honest conformal check
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", nargs="+", default=["loato", "blocked_all", "gaussian_holdout", "loho", "chrono_all"])
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--context", default="per_host")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, "scores"), exist_ok=True)
    traces, rep = load_traces()
    print(f"{len(traces)} traces; excluded {len(rep['excluded'])} conflicting", flush=True)
    rows = []
    for proto, fold, sp in folds(traces, args.protocols):
        P = prepare(sp, args.context)
        store = {"test_y": sp["test"].y, "test_host": sp["test"].host.astype(str),
                 "test_trace": sp["test"].trace_idx, "test_start": sp["test"].start,
                 "test_rate": sp["test"].rate_hz, "test_config": sp["test"].config.astype(str),
                 "cal_host": sp["cal"].host.astype(str), "cal_trace": sp["cal"].trace_idx,
                 "cal_start": sp["cal"].start, "cal_rate": sp["cal"].rate_hz}
        sc0 = {}
        for seed in args.seeds:
            sc = {}
            for m in args.methods:
                if m in DETERMINISTIC and seed != args.seeds[0]:
                    continue
                r = run_method(m, P, seed)
                sc[m] = r
                if seed == args.seeds[0]:
                    sc0[m] = r
                store[f"{m}|{seed}|cal"], store[f"{m}|{seed}|test"] = r["cal"], r["test"]
                s = evaluate(sp, r["cal"], r["test"])
                rows.append({"protocol": proto, "fold": fold, "method": m, "seed": seed,
                             "context": args.context, "fit_s": r["fit_s"], "n_params": r["n_params"], **s})
                print(f"{proto:16s} {fold:12s} s{seed} {m:20s} auc={s['auroc']:.3f} "
                      f"tpr@1%={s['tpr@1fpr']:.3f} opTPR={s['op_tpr']:.3f} opFPR={s['op_fpr']:.4f} "
                      f"({r['fit_s']:.0f}s)", flush=True)
            for fname, comp0 in FUSIONS.items():
                comp = [c.lstrip("|") for c in comp0]
                two = {c.lstrip("|") for c in comp0 if c.startswith("|")}
                if not all(c in sc or (c in DETERMINISTIC and c in sc0) for c in comp):
                    continue
                get = lambda c: sc[c] if c in sc else sc0[c]
                fc, ft, _ = fuse({c: get(c)["cal"] for c in comp}, {c: get(c)["test"] for c in comp},
                                 two_sided=two)
                store[f"{fname}|{seed}|cal"], store[f"{fname}|{seed}|test"] = fc, ft
                s = evaluate(sp, fc, ft)
                rows.append({"protocol": proto, "fold": fold, "method": fname, "seed": seed,
                             "context": args.context, "fit_s": sum(get(c)["fit_s"] for c in comp),
                             "n_params": sum(get(c)["n_params"] or 0 for c in comp), **s})
                print(f"{proto:16s} {fold:12s} s{seed} {fname:20s} auc={s['auroc']:.3f} "
                      f"tpr@1%={s['tpr@1fpr']:.3f} opTPR={s['op_tpr']:.3f} opFPR={s['op_fpr']:.4f}", flush=True)
        np.savez_compressed(os.path.join(args.out, "scores", f"{proto}__{fold}__{args.context}.npz"), **store)
        with open(os.path.join(args.out, f"benchmark_{args.context}.json"), "w") as f:
            json.dump(rows, f, indent=1, default=float)
    print("done", time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main()

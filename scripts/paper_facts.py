"""Recompute the dataset and log statistics that the paper quotes in its text (not in tables).

    python scripts/paper_facts.py

Prints: request rates of the authentication logs per regime, charger identities, authentication
outcome of attack requests, the end-of-run load ratio, per-fold LOATO false-positive rates of AMTEAD,
TPR at 1 % FPR of the label-free detectors, and the per-window latency of the released detector.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from amtead.data.cicev2023 import load_traces  # noqa: E402
from run_sequential import raw_root            # noqa: E402

LABEL_FREE = ["SumSqZ", "Mahalanobis", "PCA-recon", "OC-SVM", "LOF", "IsolationForest", "CAE", "DeepSVDD",
              "SeqAE", "CAE+DeepSVDD", "CAE+DeepSVDD+SeqAE", "AMTEAD"]


def log_stats():
    rows, legit_ids, attack_ids, attack_auth = [], set(), set(), []
    for p in glob.glob(os.path.join(raw_root(), "**", "authentication_results.csv"), recursive=True):
        d = pd.read_csv(p)
        t = pd.to_datetime(d["Date_Time"])
        dur = (t.max() - t.min()).total_seconds()
        att = (d["Type"] == "attack").to_numpy()
        legit_ids |= set(d.loc[~att, "CS ID"])
        attack_ids |= set(d.loc[att, "CS ID"])
        attack_auth.append(d.loc[att, "Authentication"])
        rel = os.path.relpath(p, raw_root())
        rows.append({"gaussian": "on" if "Gaussian_On" in rel else "off",
                     "run": "attack" if os.sep + "Attack" + os.sep in os.sep + rel else "normal",
                     "legit_req_s": (~att).sum() / dur, "attack_req_s": att.sum() / dur})
    R = pd.DataFrame(rows)
    print("Request rates per run (min / median / max, req/s):")
    print(R.groupby(["gaussian", "run"])[["legit_req_s", "attack_req_s"]]
          .agg(["min", "median", "max"]).round(1).to_string())
    print(f"charger identities: legitimate {len(legit_ids)}, attack {len(attack_ids)}, "
          f"attack identities all legitimate: {attack_ids <= legit_ids}")
    print("authentication result of attack requests:", pd.concat(attack_auth).value_counts().to_dict())


def end_of_run_load():
    traces, _ = load_traces()
    q = np.linspace(0, 1, 11)
    groups = {}
    for t in traces:
        x = t.data[:, 0]
        n = len(x)
        med = np.array([np.median(x[int(a * n):int(b * n)]) for a, b in zip(q[:-1], q[1:])])
        groups.setdefault((t.gaussian, "attack" if t.label else "normal"), []).append(med / np.median(x))
    print("Median cycles of the last tenth of a run / run median:")
    for k, v in sorted(groups.items()):
        print(f"  {k[0]:13s} {k[1]:7s} {np.median(np.array(v), 0)[-1]:.2f}")


def benchmark_facts():
    rows = []
    for p in ("benchmark_per_host.json", os.path.join("part2", "benchmark_per_host.json")):
        with open(os.path.join(ROOT, "results", p)) as f:
            rows += json.load(f)
    B = pd.DataFrame(rows)
    fold = B[(B.protocol == "loato") & (B.method == "AMTEAD")].groupby("fold").op_fpr.mean() * 100
    print("AMTEAD achieved FPR per held-out attack type (%):", fold.round(2).to_dict())
    T = B[B.method.isin(LABEL_FREE)].groupby(["protocol", "method"])["tpr@1fpr"].mean()
    for p in ("blocked_all", "loato"):
        v = T.loc[p]
        print(f"TPR at 1 % FPR, label-free detectors except ECOD, {p}: {v.min():.3f}-{v.max():.3f}")
    with open(os.path.join(ROOT, "model", "report.json")) as f:
        lat = json.load(f).get("latency", {})
    print("released detector latency (ms, from model/report.json):", lat)


if __name__ == "__main__":
    log_stats()
    end_of_run_load()
    benchmark_facts()

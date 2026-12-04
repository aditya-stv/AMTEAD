"""Train the deployable AMTEAD detector and save it with frozen constants.

Uses the rotated-blocked split over all scenarios: train blocks fit the models, calibration blocks fix
the standardisers, per-host conformal thresholds and the CUSUM limit; test blocks are reported.

    python scripts/train_detector.py --out model
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from amtead.data.cicev2023 import load_traces          # noqa: E402
from amtead.data.splits import blocked_all            # noqa: E402
from amtead.eval.metrics import summary               # noqa: E402
from amtead.inference import Detector, latency_benchmark  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="model")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    traces, _ = load_traces()
    sp = blocked_all(traces)
    det = Detector().fit(sp, seed=a.seed)
    det.save(a.out)

    te = sp["test"]
    s = det.score(te.X, te.host)
    thr = det.thr(te.host)
    rep = {"protocol": "blocked_all (rotated blocks), all scenarios",
           **summary(te.y, s, thr, te.rate_hz), "cusum_h": det.cusum_h}

    det2 = Detector.load(a.out)
    s2 = det2.score(te.X, te.host)
    rep["reload_max_abs_diff"] = float(np.max(np.abs(s - s2)))
    rep["latency"] = latency_benchmark(det2, str(te.host[0]))

    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()

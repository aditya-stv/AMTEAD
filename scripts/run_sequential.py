"""Phase 4: sequential detection and mitigation, on zero-day (leave-one-attack-type-out) scores.

For every held-out attack type, the normal and attack traces of that type were never seen in
training, so their whole length is out-of-sample. For each (configuration, host) we splice the
normal trace in front of the attack trace and measure:

* detection delay (seconds from attack onset to first alarm) and detection rate,
* false alarms per hour on normal segments, split into quiet (Gaussian_Off) and benign-surge
  (Gaussian_On) operation,

for three decision rules (single window, k-of-n, CUSUM). Then the matching authentication logs are
replayed through the admission policies of amtead.mitigation.

    python scripts/run_sequential.py --method AMTEAD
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

from amtead.data.cicev2023 import DEFAULT_ROOT, load_traces              # noqa: E402
from amtead.data.splits import ATTACK_TYPES                             # noqa: E402
from amtead import mitigation as MIT                                    # noqa: E402
from amtead.scoring import ConformalThreshold                           # noqa: E402
from amtead.sequential import calibrate_cusum_h, cusum, cusum_alarms, k_of_n, sequences  # noqa: E402

STRIDE = 5


def raw_root():
    # DEFAULT_ROOT points at .../ddos-attacks-profiling/Processed_Data or its parent
    base = DEFAULT_ROOT
    for _ in range(3):
        cand = os.path.join(base, "Raw_Data")
        if os.path.isdir(cand):
            return cand
        cand = os.path.join(base, "ddos-attacks-profiling", "Raw_Data")
        if os.path.isdir(cand):
            return cand
        base = os.path.dirname(base)
    raise FileNotFoundError("Raw_Data not found near " + DEFAULT_ROOT)


def provision(req, target=0.99, max_wait=2.0):
    """Smallest service rate that serves ``target`` of the normal run's legitimate requests."""
    tl = MIT.Timeline(np.array([0.0]), np.array([0]), np.array([False]))
    lo, hi = 0.1, 5000.0
    for _ in range(30):
        mid = (lo * hi) ** 0.5
        served, _, _ = MIT.simulate(req, tl, "none", mid, max_wait=max_wait)
        if served.mean() >= target:
            hi = mid
        else:
            lo = mid
    return hi


def per_trace(npz, part, scores, thr):
    tr, st, rate = npz[f"{part}_trace"], npz[f"{part}_start"], npz[f"{part}_rate"]
    out = {}
    for t, s, z, th, r in sequences(tr, st, st, scores, thr, rate):
        out[int(t)] = {"start": s, "z": z, "thr": th, "rate": float(r[0])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="AMTEAD")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context", default="per_host")
    ap.add_argument("--scores", default="results/scores")
    ap.add_argument("--target_fa", type=float, default=1.0, help="CUSUM calibration: alarms/hour")
    ap.add_argument("--k_of_n", type=int, nargs=2, default=[3, 5])
    ap.add_argument("--headroom", type=float, default=1.25,
                    help="server capacity = headroom x the rate needed to serve 99%% of normal legitimate traffic")
    ap.add_argument("--out", default="results/sequential.json")
    args = ap.parse_args()

    traces, _ = load_traces()
    raw = raw_root()
    det_rows, mit_rows = [], []
    for a in ATTACK_TYPES:
        npz = np.load(os.path.join(args.scores, f"loato__{a}__{args.context}.npz"), allow_pickle=True)
        cal = npz[f"{args.method}|{args.seed}|cal"]
        test = npz[f"{args.method}|{args.seed}|test"]
        ct = ConformalThreshold(0.01, per_group=True).fit(cal, npz["cal_host"])
        thr_cal, thr_test = ct(npz["cal_host"]), ct(npz["test_host"])
        # CUSUM on exceedance over the per-host threshold (scale-free across hosts)
        cal_seq = per_trace(npz, "cal", cal - thr_cal, thr_cal)
        k = 0.0
        z_cal = [np.clip(v["z"], -5, 5) for v in cal_seq.values()]
        spw = [STRIDE / v["rate"] for v in cal_seq.values()]
        h = calibrate_cusum_h(z_cal, k, spw, args.target_fa)
        seqs = per_trace(npz, "test", test - thr_test, thr_test)

        by_key = {}
        for ti, v in seqs.items():
            t = traces[ti]
            by_key.setdefault((t.config, t.host), {})[t.label] = (t, v)
        for (config, host), d in sorted(by_key.items()):
            if 0 not in d or 1 not in d:
                continue
            (tn, vn), (ta, va) = d[0], d[1]
            zn, za = np.clip(vn["z"], -5, 5), np.clip(va["z"], -5, 5)
            z = np.concatenate([zn, za])
            spw_n, spw_a = STRIDE / vn["rate"], STRIDE / va["rate"]
            n0 = len(zn)
            rules = {"single": z > 0,
                     "k_of_n": k_of_n(z > 0, *args.k_of_n),
                     "cusum": cusum_alarms(z, k, h)}
            for rule, al in rules.items():
                fa = int(al[:n0].sum())
                hours = n0 * spw_n / 3600
                idx = np.flatnonzero(al[n0:])
                det_rows.append({"held_out": a, "config": config, "host": host, "gaussian": tn.gaussian,
                                 "rule": rule, "fa_per_hour": fa / hours, "normal_hours": hours, "n_fa": fa,
                                 "detected": bool(len(idx)),
                                 "delay_s": float(idx[0] * spw_a) if len(idx) else None,
                                 "attack_window_recall": float(al[n0:].mean()), "h": h})

            # ---- mitigation replay on the matching logs (one host's view of the server) ----
            parts = config.split("/")
            ln = os.path.join(raw, *parts, "Normal", "authentication_results.csv")
            la = os.path.join(raw, *parts, "Attack", "authentication_results.csv")
            if not (os.path.exists(ln) and os.path.exists(la)):
                continue
            rn, idmap = MIT.load_log(ln)
            ra, _ = MIT.load_log(la, t_offset=rn.duration + 1.0, id_map=idmap)
            req = MIT.concat(rn, ra)
            # map window times onto log time, per segment
            tn_s = vn["start"] / vn["rate"]
            ta_s = va["start"] / va["rate"]
            tn_s = tn_s / max(tn_s.max(), 1e-9) * rn.duration
            ta_s = ta_s / max(ta_s.max(), 1e-9) * (ra.duration - ra.t.min()) + ra.t.min()
            times = np.concatenate([tn_s, ta_s])
            tier = MIT.tiers_from_exceed(z > 0)
            alarm = cusum(z, k) > h
            C = args.headroom * provision(rn)
            for pol in ("none", "block", "tiered", "tiered_hyst", "id_bucket", "gated_bucket"):
                tl = MIT.Timeline(times, MIT.hysteresis(times, tier) if pol == "tiered_hyst" else tier, alarm)
                served, delay, _ = MIT.simulate(req, tl, pol, C)
                seg_n = np.arange(len(req.t)) < len(rn.t)
                mn = MIT.metrics(req, served, delay, seg_n)
                ma = MIT.metrics(req, served, delay, ~seg_n)
                mit_rows.append({"held_out": a, "config": config, "host": host, "gaussian": tn.gaussian,
                                 "policy": pol, "C": C,
                                 "normal_legit_served": mn["legit_served"],
                                 "attack_legit_served": ma["legit_served"],
                                 "attack_admitted": ma["attack_admitted"],
                                 "attack_legit_p95_s": ma["legit_p95_delay_s"]})
        print(f"{a}: CUSUM h={h:.1f}", flush=True)

    with open(args.out, "w") as f:
        json.dump({"method": args.method, "detection": det_rows, "mitigation": mit_rows}, f, indent=1, default=float)

    import pandas as pd
    D = pd.DataFrame(det_rows)
    print("\nDetection (zero-day, spliced normal->attack):")
    G = D.groupby(["rule", "gaussian"]).agg(n_fa=("n_fa", "sum"), hours=("normal_hours", "sum"),
                                            det_rate=("detected", "mean"), median_delay_s=("delay_s", "median"),
                                            recall=("attack_window_recall", "mean"))
    G["fa_per_hour_pooled"] = G.n_fa / G.hours
    print(G.round(3).to_string())
    M = pd.DataFrame(mit_rows)
    print("\nMitigation (request replay):")
    print(M.groupby(["policy", "gaussian"])[["normal_legit_served", "attack_legit_served", "attack_admitted",
                                             "attack_legit_p95_s"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()

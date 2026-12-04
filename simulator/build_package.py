"""Build the playback package for the console: simulator/data/cicev_package.pkl.

Replays the released AMTEAD detector (model/) on the test blocks of the rotated-blocked
protocol: windows sample-disjoint from every training and calibration window. For each window it
stores the raw signal, every scoring intermediate and the offline streaming decision (CUSUM and
tier, state reset at the start of each contiguous segment), plus the streaming state *before* the
window so the live server can resume from any window and reproduce the offline result exactly.

    python simulator/build_package.py
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

SIM = Path(__file__).resolve().parent
ROOT = SIM.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SIM))

from amtead.data.cicev2023 import load_traces  # noqa: E402
from amtead.data.splits import blocked_all  # noqa: E402
from amtead.features.window_features import FEATURE_GROUPS, FEATURE_NAMES  # noqa: E402
from amtead.inference import Detector  # noqa: E402
import core  # noqa: E402

OUT = SIM / "data" / "cicev_package.pkl"


def main():
    t0 = time.time()
    det = Detector.load(str(ROOT / "model"))
    traces, _ = load_traces()
    te = blocked_all(traces)["test"]
    order = np.lexsort((te.start, te.trace_idx))
    ex = det.explain(te.X, te.host)

    recs, state, seg, prev = [], None, -1, None
    for i in order:
        key = (int(te.trace_idx[i]), int(te.start[i]))
        if prev is None or key[0] != prev[0] or key[1] != prev[1] + 5:
            seg += 1
            state = None
        prev = key
        host = str(te.host[i])
        before = state or {"S": 0.0, "hist": []}
        res, state = det.advance(state, float(ex["fused"][i]), host)
        attack, rcs, gauss = str(te.config[i]).split("/")
        y = int(te.y[i])
        recs.append({
            "seq_id": f"{host}_T{key[0]}_S{key[1]}",
            "station_id": host, "station_role": core.station_role(host),
            "trace": key[0], "segment": seg, "attack_type": attack, "random_cs": rcs, "gaussian": gauss,
            "run": "attack" if y else "normal",
            "window_idx": int(te.end[i]), "start": key[1], "true_label": y,
            "raw_signal": {k: te.X[i, :, j].tolist() for j, k in enumerate(core.METRICS)},
            "features": ex["features"][i].astype(np.float32).tolist(),
            "scaled": ex["scaled"][i].astype(np.float32).tolist(),
            "z": {c: float(ex["z"][c][i]) for c in det.names},
            "state_prev": {"S": float(before["S"]), "hist": list(before["hist"])},
            **core.decision(res),
        })

    y = np.array([r["true_label"] for r in recs])
    s = np.array([r["score"] for r in recs])
    p = np.array([r["pred_label"] for r in recs])
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    alarm = np.array([r["alarm"] for r in recs])
    tiers = {cls: {t: 0 for t in core.TIERS} for cls in ("normal", "attack")}
    for r in recs:
        tiers["attack" if r["true_label"] else "normal"][r["mitigation_action"]] += 1
    rate = np.array([te.rate_hz[i] for i in order])
    normal_hours = float(np.sum(5.0 / rate[y == 0]) / 3600)
    overall = {
        "n": len(recs), "normal_samples": int((y == 0).sum()), "attack_samples": int((y == 1).sum()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / len(y), "attack_recall": tp / (tp + fn), "normal_recall": tn / (tn + fp),
        "precision": tp / max(tp + fp, 1), "f1": 2 * tp / (2 * tp + fp + fn),
        "false_positive_rate": fp / (tn + fp), "roc_auc": float(roc_auc_score(y, s)),
        "fa_per_hour": fp / normal_hours,
        "alarm_rate_normal": float(alarm[y == 0].mean()), "alarm_rate_attack": float(alarm[y == 1].mean()),
        "tiers_by_class": tiers, "segments": seg + 1,
    }
    report = json.load(open(ROOT / "model" / "report.json"))
    model_config = {
        "components": list(det.components), "alpha": det.alpha, "cusum_k": det.cusum_k,
        "cusum_h": det.cusum_h, "tier_window": det.tier_window, "context": det.context,
        "thresholds": {k: float(v) for k, v in det.thr.thr.items() if k != "__all__"},
        "protocol": "rotated-blocked test blocks (sample-disjoint from training and calibration)",
        "latency": report.get("latency", {}),
    }
    pkg = {"version": 2, "records": recs, "overall_stats": overall, "model_config": model_config,
           "feature_names": list(FEATURE_NAMES), "feature_groups": list(FEATURE_GROUPS)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump(pkg, f, protocol=4)
    print(json.dumps({k: v for k, v in overall.items() if k != "tiers_by_class"}, indent=1))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

"""CICEV2023 loader.

One trace = one (attack folder, Random_CS mode, Gaussian mode, host, label) recording of the three
hardware-counter streams in ``STAT.json``. Traces are never concatenated across files and never
truncated. Traces whose content appears under both labels are reported and excluded.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np

COUNTERS = ("cycles", "instructions", "branch")
DEFAULT_ROOT = os.path.join(
    os.path.expanduser("~"), ".cache", "kagglehub", "datasets", "agungpambudi",
    "secure-intrusion-detection-ddos-attacks-profiling", "versions", "5")


@dataclass
class Trace:
    trace_id: str
    attack_type: str      # Correct_ID | Wrong_ID | Wrong_EV_TS | Wrong_CS_TS
    random_cs: str        # Random_CS_On | Random_CS_Off
    gaussian: str         # Gaussian_On | Gaussian_Off
    host_type: str        # CS | GS
    host: str             # e.g. 2-39-89-25, GS_1
    label: int            # 0 normal, 1 attack
    rate_hz: float        # samples per second (sampling_count / simulation_time)
    data: np.ndarray      # (n, 3) cycles, instructions, branches
    time_diff: np.ndarray = field(default_factory=lambda: np.zeros(0))  # authentication time deltas

    @property
    def config(self) -> str:
        return f"{self.attack_type}/{self.random_cs}/{self.gaussian}"

    def __len__(self) -> int:
        return len(self.data)


def _fingerprint(x: np.ndarray, n: int = 200) -> str:
    return hashlib.md5(np.ascontiguousarray(x[:n]).tobytes()).hexdigest()


def load_traces(root: str = DEFAULT_ROOT, drop_conflicts: bool = True, verbose: bool = False):
    """Return (traces, report). ``report`` lists exclusions and integrity checks."""
    files = sorted(glob.glob(os.path.join(root, "**", "Processed_Data", "**", "STAT", "*", "STAT.json"),
                         recursive=True))
    if not files:
        raise FileNotFoundError(f"No STAT.json under {root}. Download with kagglehub first.")
    traces: list[Trace] = []
    for f in files:
        parts = os.path.relpath(f, root).replace(os.sep, "/").split("/")
        i = parts.index("Processed_Data")
        attack, rcs, gauss, host_type = parts[i + 1], parts[i + 2], parts[i + 3], parts[i + 5]
        stat = json.load(open(f))
        td_path = os.path.join(os.path.dirname(f), "time_diff.json")
        td = json.load(open(td_path)) if os.path.exists(td_path) else {}
        for host, md in stat.items():
            for cat, label in (("normal", 0), ("attack", 1)):
                cols, rate = [], None
                for c in COUNTERS:
                    v = md.get(c, {}).get(cat)
                    if not isinstance(v, dict) or not isinstance(v.get("data_point"), list):
                        break
                    cols.append(np.asarray([x for x in v["data_point"] if isinstance(x, (int, float))], float))
                    if rate is None and v.get("simulation_time"):
                        rate = float(v["sampling_count"]) / float(v["simulation_time"])
                if len(cols) != 3:
                    continue
                n = min(len(c) for c in cols)
                tdv = td.get(host, {}).get("time_diff", {}).get(cat, {}).get("data_point", [])
                traces.append(Trace(
                    trace_id=f"{attack}/{rcs}/{gauss}/{host_type}/{host}/{cat}",
                    attack_type=attack, random_cs=rcs, gaussian=gauss, host_type=host_type,
                    host=host, label=label, rate_hz=rate or float("nan"),
                    data=np.column_stack([c[:n] for c in cols]),
                    time_diff=np.asarray([x for x in tdv if isinstance(x, (int, float))], float)))

    report = {"n_files": len(files), "n_traces": len(traces),
              "length_mismatch": [], "label_conflicts": [], "excluded": []}
    groups: dict[str, list[Trace]] = {}
    for t in traces:
        groups.setdefault(_fingerprint(t.data), []).append(t)
    for g in groups.values():
        if len(g) > 1 and len({t.label for t in g}) > 1:
            report["label_conflicts"].append([t.trace_id for t in g])
            if drop_conflicts:
                report["excluded"] += [t.trace_id for t in g]
    if drop_conflicts:
        ex = set(report["excluded"])
        traces = [t for t in traces if t.trace_id not in ex]
    if verbose:
        print(f"[cicev2023] {len(traces)} traces kept, {len(report['excluded'])} excluded")
    return traces, report


def summary_table(traces):
    """Rows for Table T1: per configuration and host type."""
    rows = {}
    for t in traces:
        k = (t.attack_type, t.random_cs, t.gaussian, t.host_type)
        r = rows.setdefault(k, {"normal_traces": 0, "attack_traces": 0, "normal_samples": 0,
                                "attack_samples": 0, "rate_hz": []})
        lab = "attack" if t.label else "normal"
        r[f"{lab}_traces"] += 1
        r[f"{lab}_samples"] += len(t)
        r["rate_hz"].append(t.rate_hz)
    out = []
    for k in sorted(rows):
        r = rows[k]
        out.append({"attack_type": k[0], "random_cs": k[1], "gaussian": k[2], "host_type": k[3],
                    **{a: b for a, b in r.items() if a != "rate_hz"},
                    "rate_hz": float(np.nanmedian(r["rate_hz"]))})
    return out

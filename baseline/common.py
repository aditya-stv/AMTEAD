"""Shared loaders for the audit experiments (read-only on the dataset and repo)."""
import glob
import json
import os
import pickle
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

METRICS = ("cycles", "instructions", "branch")


def add_repo(repo_dir):
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)


def load_traces(root):
    """Return list of traces: dict(scenario, host_type, sid, label, data[n,3])."""
    files = sorted(glob.glob(os.path.join(root, "**", "STAT.json"), recursive=True))
    traces = []
    for f in files:
        rel = os.path.relpath(f, root).replace(os.sep, "/")
        parts = rel.split("/")
        # .../Processed_Data/<attack>/<random_cs>/<gaussian>/STAT/<CS|GS>/STAT.json
        i = parts.index("Processed_Data")
        attack, random_cs, gaussian, host = parts[i + 1], parts[i + 2], parts[i + 3], parts[i + 5]
        d = json.load(open(f))
        for sid, md in d.items():
            for cat in ("normal", "attack"):
                cols = []
                for m in METRICS:
                    v = md.get(m, {}).get(cat, {})
                    dp = v.get("data_point") if isinstance(v, dict) else None
                    if isinstance(dp, list):
                        cols.append([float(x) for x in dp if isinstance(x, (int, float))])
                if len(cols) == 3:
                    n = min(len(c) for c in cols)
                    traces.append({
                        "file": rel, "attack": attack, "random_cs": random_cs, "gaussian": gaussian,
                        "host": host, "sid": sid, "label": 1 if cat == "attack" else 0,
                        "lens": [len(c) for c in cols],
                        "data": np.column_stack([c[:n] for c in cols]),
                        "res": md[METRICS[1]][cat].get("sampling_resolution"),
                    })
    return traces


def paper_sequences(root):
    """Exact replica of main_final_ensemble.py / build_real_dataset.py sequence construction."""
    files = sorted(glob.glob(os.path.join(root, "**", "STAT.json"), recursive=True))
    pivots = {}  # (sid,label) -> metric -> list ; insertion order = file order
    src = {}     # (sid,label) -> metric -> list of file index per sample
    for fi, f in enumerate(files):
        d = json.load(open(f))
        for sid, md in d.items():
            if not isinstance(md, dict):
                continue
            for metric, cd in md.items():
                if not isinstance(cd, dict):
                    continue
                for cat, vd in cd.items():
                    if isinstance(vd, dict) and isinstance(vd.get("data_point"), list):
                        label = 1 if "attack" in cat.lower() else 0
                        vals = [float(x) for x in vd["data_point"] if isinstance(x, (int, float))]
                        pivots.setdefault((sid, label), {}).setdefault(metric, []).extend(vals)
                        src.setdefault((sid, label), {}).setdefault(metric, []).extend([fi] * len(vals))
    seqs = []
    # pandas groupby sorts keys
    for key in sorted(pivots.keys()):
        sid, label = key
        pivot = pivots[key]
        # pandas groupby preserves row order within group; the first metric seen in the
        # original DataFrame is the first metric key of the first file -> dict order here.
        first_metric = next(iter(pivot.keys()))
        max_len = min(len(pivot[first_metric]), 2500)
        for i in range(25, max_len, 5):
            cols = [pivot[m][i - 25:i] for m in METRICS if m in pivot]
            if len(cols) == 3 and all(len(c) == 25 for c in cols):
                seqs.append({"data": np.column_stack(cols), "label": label, "sid": sid, "i": i,
                             "files": sorted(set(src[key]["cycles"][i - 25:i]))})
    return seqs, files


def cached(path, fn):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    obj = fn()
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return obj

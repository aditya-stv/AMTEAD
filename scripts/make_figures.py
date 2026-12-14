"""Paper figures (PDF + PNG) from results/ and the dataset. Run after the benchmark and Phase 4."""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "latex", "figures")
os.makedirs(FIG, exist_ok=True)

# Categorical slots in fixed order (validated reference palette, light mode)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    # Multi-pane figures carry a letter per pane (A, B, ...), as journals require.
    if len(fig.axes) > 1:
        for ax, letter in zip(fig.axes, "ABCDEF"):
            ax.text(-0.13, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
                    va="bottom", ha="left", color=INK)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    # PNG copies are at least 1,600 px wide (journal web submission systems ask for raster figures).
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=max(300, int(2000 / fig.get_figwidth())))
    plt.close(fig)
    print("wrote", name)


def fig_drift():
    from amtead.data.cicev2023 import load_traces
    traces, _ = load_traces()
    q = np.linspace(0, 1, 11)
    groups = {}
    for t in traces:
        x = t.data[:, 0]
        n = len(x)
        med = np.array([np.median(x[int(a * n):int(b * n)]) for a, b in zip(q[:-1], q[1:])])
        groups.setdefault((t.gaussian, t.label), []).append(med / np.median(x))
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    labels = {("Gaussian_Off", 0): "Normal, Gaussian off", ("Gaussian_On", 0): "Normal, Gaussian on",
              ("Gaussian_Off", 1): "Attack, Gaussian off", ("Gaussian_On", 1): "Attack, Gaussian on"}
    for i, k in enumerate(labels):
        m = np.median(np.array(groups[k]), 0)
        ax.plot((q[:-1] + q[1:]) / 2 * 100, m, lw=2, color=C[i], marker="o", ms=3, label=labels[k])
    ax.set_xlabel("Position in trace (%)")
    ax.set_ylabel("Median cycles / trace median")
    ax.legend(fontsize=6.5, loc="upper left")
    save(fig, "drift")


def fig_protocols():
    rows = json.load(open(os.path.join(RES, "benchmark_per_host.json")))
    p2 = os.path.join(RES, "part2", "benchmark_per_host.json")
    if os.path.exists(p2):
        rows += json.load(open(p2))
    D = pd.DataFrame(rows)
    methods = ["IsolationForest", "LOF", "CAE+DeepSVDD", "AMTEAD",
               "AMTEAD+DeepSAD (semi-sup.)", "XGBoost (sup.)"]
    names = ["Isolation Forest", "LOF", "CAE+Deep SVDD", "AMTEAD", "AMTEAD + 200 labels", "XGBoost (sup.)"]
    protos = ["blocked_all", "loato", "gaussian_holdout", "loho", "chrono_all"]
    pn = ["Blocked", "LOATO\n(zero-day)", "Gaussian\nhold-out", "LOHO\n(new host)", "Chrono."]
    A = D.groupby(["protocol", "method", "seed"])["auroc"].mean().reset_index() \
         .groupby(["protocol", "method"])["auroc"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    w = 0.13
    for i, (m, nm) in enumerate(zip(methods, names)):
        mu = [A.loc[(p, m), "mean"] if (p, m) in A.index else np.nan for p in protos]
        sd = [A.loc[(p, m), "std"] if (p, m) in A.index else 0 for p in protos]
        x = np.arange(len(protos)) + (i - (len(methods) - 1) / 2) * w
        ax.bar(x, mu, w * 0.9, yerr=sd, color=C[i], label=nm, error_kw={"lw": 0.6, "ecolor": INK2})
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(protos)), pn)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("AUROC")
    ax.legend(ncol=3, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    save(fig, "protocols")


def fig_scenarios():
    p = os.path.join(RES, "scores", "blocked_all__all__per_host.npz")
    z = np.load(p, allow_pickle=True)
    y, cfg, host = z["test_y"], z["test_config"], z["test_host"]
    g = np.array([c.split("/")[2] for c in cfg])
    ht = np.where(host == "GS_1", "GS", "CS")
    cells = [("CS", "Gaussian_Off"), ("CS", "Gaussian_On"), ("GS", "Gaussian_Off"), ("GS", "Gaussian_On")]
    cn = ["CS, off", "CS, on", "GS, off", "GS, on"]
    methods = [("LOF", "LOF"), ("SeqAE", "SeqAE (one-sided)"), ("AMTEAD", "AMTEAD"),
               ("XGBoost (sup.)", "XGBoost (sup.)")]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    w = 0.2
    for i, (m, nm) in enumerate(methods):
        s = z[f"{m}|0|test"]
        v = []
        for h, gg in cells:
            mk = (ht == h) & (g == gg)
            v.append(roc_auc_score(y[mk], s[mk]) if len(np.unique(y[mk])) == 2 else np.nan)
        ax.bar(np.arange(4) + (i - 1.5) * w, v, w * 0.9, color=C[[1, 0, 3, 5][i]], label=nm)
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(range(4), cn)
    ax.set_ylabel("AUROC (blocked, seed 0)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "scenarios")


def fig_sequential():
    S = json.load(open(os.path.join(RES, "sequential.json")))
    D, M = pd.DataFrame(S["detection"]), pd.DataFrame(S["mitigation"])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    rules = ["single", "k_of_n", "cusum"]
    rn = ["Single window", "3-of-5", "CUSUM"]
    D = D[D.gaussian == "Gaussian_Off"]  # same scenario as the first rows of Table V
    for i, (r, nm) in enumerate(zip(rules, rn)):
        Dr = D[D.rule == r]
        x = np.sort(Dr[Dr.detected].delay_s.values)
        axs[0].step(np.r_[0, x], np.r_[0, np.arange(1, len(x) + 1) / len(Dr)], where="post", lw=2, color=C[i],
                    label=f"{nm} ({Dr.n_fa.sum() / Dr.normal_hours.sum():.0f} FA/h)")
    axs[0].set_xscale("symlog", linthresh=1)
    axs[0].set_xlabel("Detection delay (s)")
    axs[0].set_ylabel("Attacks detected (Gaussian off)")
    axs[0].set_ylim(0, 1)
    axs[0].legend(fontsize=6.5, loc="upper left")
    pols = ["none", "block", "tiered", "tiered_hyst", "id_bucket", "gated_bucket"]
    pn = ["None", "Block", "Tiered", "Tiered+hyst.", "ID bucket", "Gated bucket"]
    G = M.groupby(["policy", "gaussian"])[["normal_legit_served", "attack_legit_served"]].mean()
    x = np.arange(len(pols))
    w = 0.27
    series = [(("Gaussian_Off", "attack_legit_served"), "Under flood, quiet system"),
              (("Gaussian_On", "attack_legit_served"), "Under attack, busy system"),
              (("Gaussian_On", "normal_legit_served"), "Benign surge, no attack")]
    for j, ((g, col), nm) in enumerate(series):
        axs[1].bar(x + (j - 1) * w, [G.loc[(p, g), col] * 100 for p in pols], w * 0.9, color=C[j], label=nm)
    axs[1].set_xticks(x, pn, rotation=20)
    axs[1].set_ylabel("Legitimate requests served (%)")
    axs[1].set_ylim(0, 105)
    axs[1].legend(fontsize=6.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "sequential_mitigation")


def fig_traces():
    """Raw cycle counts of one normal and one attack run, charging station vs grid server."""
    from amtead.data.cicev2023 import load_traces
    traces, _ = load_traces()
    key = lambda t: ("/".join(t.trace_id.split("/")[:3]), t.host)  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.0))
    for ax, (ht, ttl) in zip(axs, [("CS", "Charging station"), ("GS", "Grid server")]):
        cand = [t for t in traces if t.host_type == ht and "Gaussian_Off" in t.trace_id]
        pair = next(k for k in dict.fromkeys(map(key, cand))
                    if {t.label for t in cand if key(t) == k} == {0, 1})
        ttl = f"{ttl} ({pair[0].split('/')[0].replace('_', ' ')}, Gaussian off)"
        for lab, col, nm in [(0, C[0], "Normal run"), (1, C[1], "Attack run")]:
            t = next(t for t in cand if key(t) == pair and t.label == lab)
            x = pd.Series(t.data[:, 0]).rolling(25, center=True, min_periods=5).median().to_numpy()
            ax.plot(np.arange(len(x)) / t.rate_hz, x, lw=1.4, color=col, label=nm)
        ax.set_title(ttl, fontsize=8, color=INK)
        ax.set_xlabel("Time (s)")
        ax.set_yscale("log")
    axs[0].set_ylabel("Cycles counter (25-sample median)")
    axs[0].legend(fontsize=6.5, loc="upper left")
    save(fig, "traces")


ROC_METHODS = [("IsolationForest", "Isolation Forest"), ("LOF", "LOF"),
               ("CAE+DeepSVDD", "CAE+Deep SVDD"), ("AMTEAD", "AMTEAD"),
               ("AMTEAD+DeepSAD (semi-sup.)", "AMTEAD + 200 labels"), ("XGBoost (sup.)", "XGBoost (sup.)")]


def _pooled(paths, m, seed=0):
    ys, ss = [], []
    for p in paths:
        z = np.load(p, allow_pickle=True)
        ys.append(z["test_y"])
        s = z[f"{m}|{seed}|test"]
        ss.append((s - np.median(s)) / (np.subtract(*np.percentile(s, [75, 25])) + 1e-12))
    return np.concatenate(ys), np.concatenate(ss)


def fig_roc():
    from sklearn.metrics import roc_curve
    S = os.path.join(RES, "scores")
    panels = [("Blocked (known regimes)", [os.path.join(S, "blocked_all__all__per_host.npz")]),
              ("LOATO (unseen attack type)", [os.path.join(S, f"loato__{a}__per_host.npz")
                                              for a in ("Correct_ID", "Wrong_ID", "Wrong_EV_TS", "Wrong_CS_TS")])]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, (ttl, paths) in zip(axs, panels):
        for i, (m, nm) in enumerate(ROC_METHODS):
            y, s = _pooled(paths, m)
            f, t, _ = roc_curve(y, s)
            ax.plot(f, t, lw=1.6, color=C[i], label=f"{nm} ({roc_auc_score(y, s):.3f})")
        g = np.geomspace(1e-3, 1, 50)
        ax.plot(g, g, color=INK2, lw=0.8, ls="--")
        ax.axvline(0.01, color=INK2, lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1)
        ax.set_ylim(0, 1.01)
        ax.set_title(ttl, fontsize=8, color=INK)
        ax.set_xlabel("False-positive rate (log)")
        ax.legend(fontsize=5.6, loc="upper left")
    axs[0].set_ylabel("True-positive rate")
    save(fig, "roc")


def fig_score_dist():
    from amtead.scoring import ConformalThreshold
    z = np.load(os.path.join(RES, "scores", "blocked_all__all__per_host.npz"), allow_pickle=True)
    cal, te = z["AMTEAD|0|cal"], z["AMTEAD|0|test"]
    thr = ConformalThreshold(0.01, per_group=True).fit(cal, z["cal_host"])
    ex = te - thr(z["test_host"])
    y = z["test_y"]
    ht = np.where(z["test_host"] == "GS_1", "GS", "CS")
    bins = np.linspace(-6, 14, 61)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=False)
    for ax, (h, ttl) in zip(axs, [("CS", "Charging stations"), ("GS", "Grid server")]):
        for lab, col, nm in [(0, C[0], "Normal"), (1, C[1], "Attack")]:
            v = np.clip(ex[(ht == h) & (y == lab)], bins[0], bins[-1])
            ax.hist(v, bins=bins, color=col, alpha=0.65, label=f"{nm} (n={len(v)})", density=True,
                    edgecolor="white", linewidth=0.3)
        ax.axvline(0, color=INK, lw=1.2, label="Per-host threshold")
        ax.set_title(ttl, fontsize=8, color=INK)
        ax.set_xlabel("Fused score minus threshold (clipped at 14)")
        ax.legend(fontsize=6, loc="upper right")
    axs[0].set_ylabel("Density")
    save(fig, "score_dist")


def fig_loato_folds():
    D = pd.DataFrame(json.load(open(os.path.join(RES, "benchmark_per_host.json"))))
    D = D[D.protocol == "loato"]
    folds = ["Correct_ID", "Wrong_ID", "Wrong_EV_TS", "Wrong_CS_TS"]
    methods = [("IsolationForest", "Isolation Forest"), ("LOF", "LOF"), ("AMTEAD", "AMTEAD"),
               ("AMTEAD+DeepSAD (semi-sup.)", "AMTEAD + 200 labels")]
    G = D.groupby(["fold", "method"])[["auroc", "op_fpr"]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1))
    w = 0.2
    for i, (m, nm) in enumerate(methods):
        x = np.arange(len(folds)) + (i - 1.5) * w
        axs[0].bar(x, [G.loc[(f, m), "auroc"] for f in folds], w * 0.9, color=C[[0, 1, 3, 4][i]], label=nm)
        axs[1].bar(x, [100 * G.loc[(f, m), "op_fpr"] for f in folds], w * 0.9, color=C[[0, 1, 3, 4][i]])
    for ax in axs:
        ax.set_xticks(range(len(folds)), [f.replace("_", "\n", 1).replace("_", " ") for f in folds])
    axs[0].set_ylim(0.5, 1.0)
    axs[0].set_ylabel("AUROC")
    axs[1].axhline(1.0, color=INK, lw=1, ls="--")
    axs[1].text(-0.45, 1.4, "1 % target", fontsize=6, ha="left", color=INK)
    axs[1].set_ylabel("Achieved FPR (%)")
    axs[0].legend(fontsize=5.6, ncol=4, loc="lower left", bbox_to_anchor=(0.02, 1.0), columnspacing=0.7,
                  handlelength=1.1, handletextpad=0.4)
    save(fig, "loato_folds")


def fig_robustness():
    """Left: AUROC vs share of attack windows in training data. Right: feature-group ablation (LOATO)."""
    Cn = pd.DataFrame(json.load(open(os.path.join(RES, "ablation_contamination.json"))))
    Gr = pd.DataFrame(json.load(open(os.path.join(RES, "ablation_groups.json"))))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for i, (m, nm) in enumerate([("IsolationForest", "Isolation Forest"), ("LOF", "LOF"),
                                 ("SeqAE", "SeqAE"), ("AMTEAD", "AMTEAD")]):
        g = Cn[Cn.method == m].groupby("contamination").auroc.agg(["mean", "std"])
        axs[0].errorbar(100 * g.index, g["mean"], yerr=g["std"], lw=1.8, marker="o", ms=4, capsize=2,
                        color=C[[0, 1, 2, 3][i]], label=nm)
    axs[0].set_xlabel("Attack windows in training data (%)")
    axs[0].set_ylabel("AUROC (blocked)")
    axs[0].set_ylim(0.3, 1.0)
    axs[0].legend(fontsize=6.5, loc="lower left")
    order = ["all", "-level", "-spread", "-shape", "-dynamics", "-spectral", "-ratio", "ratio+shape+dynamics"]
    lab = ["All 46", "- level", "- spread", "- shape", "- dynamics", "- spectral", "- ratio", "ratio+shape\n+dynamics"]
    G = Gr[Gr.protocol == "loato"].groupby(["variant", "method"]).auroc.mean()
    x = np.arange(len(order))
    for i, (m, nm) in enumerate([("IsolationForest", "Isolation Forest"), ("LOF", "LOF")]):
        axs[1].bar(x + (i - 0.5) * 0.38, [G.loc[(v, m)] for v in order], 0.36, color=C[i], label=nm)
    axs[1].set_xticks(x, lab, rotation=35, ha="right", fontsize=6.5)
    axs[1].set_ylim(0.7, 0.93)
    axs[1].set_ylabel("AUROC (LOATO)")
    axs[1].legend(fontsize=6.5, loc="upper center", ncol=2)
    save(fig, "robustness")


if __name__ == "__main__":
    for f in (fig_drift, fig_protocols, fig_scenarios, fig_sequential, fig_traces, fig_roc, fig_score_dist,
              fig_loato_folds, fig_robustness):
        try:
            f()
        except FileNotFoundError as e:
            print("skip", f.__name__, e)

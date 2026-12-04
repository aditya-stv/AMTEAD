"""Turn results/*.json into LaTeX tables (latex/tables/*.tex) and a Markdown summary (results/SUMMARY.md).

Every number in the paper comes from here; nothing is typed by hand.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "latex", "tables")
os.makedirs(TAB, exist_ok=True)

PROTO_ORDER = ["blocked_all", "loato", "gaussian_holdout", "loho", "chrono_all"]
PROTO_TEX = {"blocked_all": "Blocked", "loato": "LOATO", "gaussian_holdout": "Gauss.\\ hold-out",
             "loho": "LOHO", "chrono_all": "Chrono."}
METHOD_ORDER = ["SumSqZ", "Mahalanobis", "PCA-recon", "ECOD", "OC-SVM", "LOF", "IsolationForest",
                "CAE", "DeepSVDD", "SeqAE", "CAE+DeepSVDD", "CAE+DeepSVDD+SeqAE",
                "AMTEAD", "DeepSAD", "AMTEAD+DeepSAD (semi-sup.)", "RandomForest (sup.)", "XGBoost (sup.)"]
GROUP = {"SumSqZ": "Classical one-class", "Mahalanobis": "Classical one-class", "PCA-recon": "Classical one-class",
         "ECOD": "Classical one-class", "OC-SVM": "Classical one-class", "LOF": "Classical one-class",
         "IsolationForest": "Classical one-class", "CAE": "Neural one-class", "DeepSVDD": "Neural one-class",
         "SeqAE": "Neural one-class", "CAE+DeepSVDD": "Neural one-class",
         "CAE+DeepSVDD+SeqAE": "Neural one-class", "AMTEAD": "Proposed (one-class)",
         "DeepSAD": "Semi-supervised", "AMTEAD+DeepSAD (semi-sup.)": "Semi-supervised",
         "RandomForest (sup.)": "Supervised (upper bound)", "XGBoost (sup.)": "Supervised (upper bound)"}


def md_table(df, index=True):
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def tex_escape(s):
    return s.replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")


# Names printed in the paper (result files keep their internal method keys).
DISPLAY = {"AMTEAD": "AMTEAD", "AMTEAD+DeepSAD (semi-sup.)": "AMTEAD+DeepSAD (semi-sup.)",
           "CAE+DeepSVDD": "CAE+DeepSVDD", "per_host": "Per host",
           "per_host_type": "Per host type", "pooled": "Pooled"}


def disp(m):
    return tex_escape(DISPLAY.get(str(m), str(m)))


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def agg_protocol(df, metric):
    """Mean over folds per seed, then mean +- std over seeds."""
    per_seed = df.groupby(["protocol", "method", "seed"])[metric].mean().reset_index()
    return per_seed.groupby(["protocol", "method"])[metric].agg(["mean", "std", "count"]).reset_index()


def fmt(m, s, bold=False, digits=3):
    if np.isnan(m):
        return "--"
    txt = f"{m:.{digits}f}" + (f"\\,$\\pm$\\,{s:.{digits}f}" if not np.isnan(s) and s > 0 else "")
    return f"\\textbf{{{txt}}}" if bold else txt


def main_table(df, metric, fname, caption, label):
    A = agg_protocol(df, metric)
    protos = [p for p in PROTO_ORDER if p in set(A.protocol)]
    methods = [m for m in METHOD_ORDER if m in set(A.method)]
    best = {}
    for p in protos:
        sub = A[(A.protocol == p) & A.method.map(lambda m: GROUP.get(m, "").endswith("one-class") or "Proposed" in GROUP.get(m, ""))]
        if len(sub):
            best[p] = sub["mean"].max()
    lines = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\small", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{ll" + "c" * len(protos) + "}", "\\toprule",
             "Family & Method & " + " & ".join(PROTO_TEX[p] for p in protos) + " \\\\", "\\midrule"]
    last = None
    for m in methods:
        g = GROUP.get(m, "")
        if last is not None and g != last:
            lines.append("\\midrule")
        cells = []
        for p in protos:
            r = A[(A.protocol == p) & (A.method == m)]
            if not len(r):
                cells.append("--")
                continue
            mu, sd = float(r["mean"].iloc[0]), float(r["std"].fillna(0).iloc[0])
            cells.append(fmt(mu, sd, bold=(p in best and abs(mu - best[p]) < 1e-9)))
        lines.append(f"{g if g != last else ''} & {disp(m)} & " + " & ".join(cells) + " \\\\")
        last = g
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    with open(os.path.join(TAB, fname), "w") as f:
        f.write("\n".join(lines) + "\n")
    return A


def operating_table(df):
    keep = ["IsolationForest", "LOF", "CAE+DeepSVDD", "AMTEAD", "AMTEAD+DeepSAD (semi-sup.)",
            "XGBoost (sup.)"]
    rows = []
    for p in PROTO_ORDER:
        for m in keep:
            sub = df[(df.protocol == p) & (df.method == m)]
            if not len(sub):
                continue
            ps = sub.groupby("seed")[["op_tpr", "op_fpr", "op_fa_per_hour", "tpr@1fpr"]].mean()
            rows.append({"protocol": p, "method": m, **{k: ps[k].mean() for k in ps}})
    T = pd.DataFrame(rows)
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Label-free operating point: per-host split-conformal threshold at $\\alpha=1\\%$ "
             "fitted on held-out normal calibration windows. Achieved FPR should be close to 1\\,\\%. "
             "FA/h: false alarms per hour of normal operation per host (one decision per window).}",
             "\\label{tab:operating}", "\\small", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{llccc}", "\\toprule",
             "Protocol & Method & TPR & FPR & FA/h \\\\", "\\midrule"]
    last = None
    for _, r in T.iterrows():
        if last is not None and r.protocol != last:
            lines.append("\\midrule")
        lines.append(f"{PROTO_TEX[r.protocol] if r.protocol != last else ''} & {disp(r.method)} & "
                     f"{r.op_tpr:.3f} & {100 * r.op_fpr:.2f}\\,\\% & {r.op_fa_per_hour:.0f} \\\\")
        last = r.protocol
    lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    with open(os.path.join(TAB, "operating.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return T


def ablation_tables():
    out = {}
    for name, key in (("context", "context"), ("groups", "variant"), ("hutchinson", "lam"),
                      ("contamination", "contamination"), ("onboarding", "context")):
        rows = load(f"ablation_{name}.json")
        if not rows:
            continue
        D = pd.DataFrame(rows)
        if "method" not in D.columns:
            D["method"] = "CAE"
        idx = [c for c in ("protocol", key, "method") if c in D.columns]
        G = D.groupby(idx + ["seed"])["auroc"].mean().reset_index() \
             .groupby(idx)["auroc"].agg(["mean", "std"]).reset_index()
        out[name] = G
        piv_index = [c for c in ("protocol", "method") if c in G.columns]
        P = G.pivot_table(index=piv_index, columns=key, values="mean")
        cols = list(P.columns)
        lines = ["\\begin{tabular}{" + "l" * len(piv_index) + "c" * len(cols) + "}", "\\toprule",
                 " & ".join(c.capitalize() for c in piv_index) + " & " + " & ".join(disp(c) for c in cols)
                 + " \\\\", "\\midrule"]
        for ix, r in P.iterrows():
            ix = ix if isinstance(ix, tuple) else (ix,)
            lab = [PROTO_TEX.get(str(v), disp(v)) for v in ix]
            lines.append(" & ".join(lab) + " & " + " & ".join("--" if np.isnan(v) else f"{v:.3f}" for v in r.values)
                         + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        with open(os.path.join(TAB, f"ablation_{name}.tex"), "w") as f:
            f.write("\n".join(lines) + "\n")
    td = load("ablation_timediff.json")
    if td:
        out["timediff"] = pd.DataFrame(td).groupby(["protocol", "seed"])["auroc"].mean().reset_index() \
            .groupby("protocol")["auroc"].agg(["mean", "std"]).reset_index()
    return out


def sequential_tables():
    S = load("sequential.json")
    if not S:
        return None, None
    D, M = pd.DataFrame(S["detection"]), pd.DataFrame(S["mitigation"])
    Dg = D.groupby(["rule", "gaussian"]).agg(n_fa=("n_fa", "sum"), hours=("normal_hours", "sum"),
                                             det_rate=("detected", "mean"), median_delay_s=("delay_s", "median"),
                                             recall=("attack_window_recall", "mean")).reset_index()
    Dg["fa_per_hour"] = Dg.n_fa / Dg.hours      # pooled over all normal segments
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Rule & Scenario & FA/h & Detected & Median delay (s) & Window recall \\\\", "\\midrule"]
    for _, r in Dg.iterrows():
        lines.append(f"{r.rule.replace('_', '-')} & {r.gaussian.replace('_', ' ')} & {r.fa_per_hour:.1f} & "
                     f"{100 * r.det_rate:.0f}\\,\\% & {r.median_delay_s:.1f} & {r.recall:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(TAB, "sequential.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    Mg = M.groupby(["policy", "gaussian"])[["normal_legit_served", "attack_legit_served", "attack_admitted",
                                            "attack_legit_p95_s"]].mean().reset_index()
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Policy & Scenario & Legit served (normal) & Legit served (attack) & Attack admitted & Legit p95 (s) \\\\",
             "\\midrule"]
    for _, r in Mg.iterrows():
        lines.append(f"{r.policy.replace('_', '-')} & {r.gaussian.replace('_', ' ')} & {100 * r.normal_legit_served:.1f}\\,\\% & "
                     f"{100 * r.attack_legit_served:.1f}\\,\\% & {100 * r.attack_admitted:.1f}\\,\\% & {r.attack_legit_p95_s:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(TAB, "mitigation.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return Dg, Mg


def dataset_table():
    from amtead.data.cicev2023 import load_traces
    traces, rep = load_traces()
    D = pd.DataFrame([{"gaussian": t.gaussian, "host_type": t.host_type, "label": t.label, "n": len(t),
                       "rate": t.rate_hz} for t in traces])
    G = D.groupby(["gaussian", "host_type", "label"]).agg(traces=("n", "size"), samples=("n", "sum"),
                                                          rate=("rate", "median")).reset_index()
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Gaussian & Host & Label & Traces & Samples & Median rate (Hz) \\\\", "\\midrule"]
    for _, r in G.iterrows():
        lines.append(f"{r.gaussian.split('_')[1]} & {r.host_type} & {'attack' if r.label else 'normal'} & "
                     f"{r.traces} & {r.samples:,} & {r.rate:.1f} \\\\")
    lines += ["\\midrule", f"\\multicolumn{{3}}{{l}}{{Total (after removing {len(rep['excluded'])} duplicated traces)}} & "
              f"{len(D)} & {D.n.sum():,} & \\\\", "\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(TAB, "dataset.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return G, rep


ALIAS = {"AMTEAD": "amtead", "AMTEAD+DeepSAD (semi-sup.)": "sad", "CAE+DeepSVDD": "caesvdd",
         "IsolationForest": "iforest", "LOF": "lof", "XGBoost (sup.)": "xgb", "RandomForest (sup.)": "rf",
         "CAE": "cae", "SeqAE": "seqae", "DeepSVDD": "svdd", "DeepSAD": "deepsad", "Mahalanobis": "maha",
         "CAE+DeepSVDD+SeqAE": "neural3", "OC-SVM": "ocsvm", "ECOD": "ecod", "PCA-recon": "pca", "SumSqZ": "sumsqz"}
PALIAS = {"blocked_all": "blocked", "loato": "loato", "gaussian_holdout": "gauss", "loho": "loho",
          "chrono_all": "chrono"}
NUM = {}


def num(key, val, fmt="{:.3f}"):
    NUM[key] = fmt.format(val) if not isinstance(val, str) else val


def write_numbers():
    lines = ["% generated by scripts/make_tables.py -- do not edit",
             r"\providecommand{\res}[1]{\ifcsname res@#1\endcsname\csname res@#1\endcsname\else\textbf{??#1}\fi}"]
    for k, v in sorted(NUM.items()):
        lines.append(r"\expandafter\def\csname res@" + k + r"\endcsname{" + v + "}")
    with open(os.path.join(TAB, "numbers.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    md = ["# Results summary (generated by scripts/make_tables.py)", ""]
    G, rep = dataset_table()
    md += [f"Traces kept: {int(G.traces.sum())}; excluded duplicates: {len(rep['excluded'])}", ""]
    num("ntraces", str(int(G.traces.sum())))
    num("nexcluded", str(len(rep["excluded"])))
    rows = (load("benchmark_per_host.json") or []) + (load(os.path.join("part2", "benchmark_per_host.json")) or [])
    if rows:
        df = pd.DataFrame(rows)
        A = main_table(df, "auroc", "main_auroc.tex",
                       "AUROC (mean $\\pm$ std over 3 seeds; fold protocols averaged over folds first). "
                       "Bold: best label-free (one-class) method per protocol.", "tab:main")
        main_table(df, "tpr@1fpr", "main_tpr1.tex", "TPR at 1\\,\\% FPR (oracle threshold on the test set; "
                   "threshold-free comparison of the low-FPR region).", "tab:tpr1")
        main_table(df, "auprc", "main_auprc.tex", "AUPRC.", "tab:auprc")
        T = operating_table(df)
        for _, r in A.iterrows():
            if r.method in ALIAS and r.protocol in PALIAS:
                num(f"auc@{PALIAS[r.protocol]}@{ALIAS[r.method]}", r["mean"])
                num(f"aucsd@{PALIAS[r.protocol]}@{ALIAS[r.method]}", 0.0 if np.isnan(r["std"]) else r["std"])
        for _, r in T.iterrows():
            if r.method in ALIAS:
                k = f"{PALIAS[r.protocol]}@{ALIAS[r.method]}"
                num(f"optpr@{k}", r.op_tpr)
                num(f"opfpr@{k}", 100 * r.op_fpr, "{:.2f}")
                num(f"opfah@{k}", r.op_fa_per_hour, "{:.0f}")
        # loato per fold per method
        F = df[df.protocol == "loato"].groupby(["fold", "method"])["auroc"].mean()
        for (fold, m), v in F.items():
            if m in ALIAS:
                num(f"aucfold@{fold.replace('_', '')}@{ALIAS[m]}", v)
        P = A.pivot_table(index="method", columns="protocol", values="mean")
        P = P.reindex([m for m in METHOD_ORDER if m in P.index])[[p for p in PROTO_ORDER if p in P.columns]]
        md += ["## AUROC", "", md_table(P.round(3)), "", "## Operating point (alpha = 1 %)", "",
               md_table(T.round(4), index=False), ""]
    for name, G in ablation_tables().items():
        md += [f"## Ablation: {name}", "", md_table(G.round(3), index=False), ""]
        key = {"context": "context", "groups": "variant", "hutchinson": "lam", "contamination": "contamination",
               "onboarding": "context"}.get(name)
        for _, r in G.iterrows():
            parts = [name]
            if "protocol" in G.columns:
                parts.append(PALIAS.get(r.protocol, str(r.protocol)))
            if key:
                parts.append(str(r[key]).replace("_", "").replace("+", "").replace("-", "minus"))
            if "method" in G.columns:
                parts.append(ALIAS.get(r.method, str(r.method).replace(" ", "")))
            num("abl@" + "@".join(parts), r["mean"])
    ob = load("ablation_onboarding.json")
    if ob:
        O = pd.DataFrame(ob)
        O["kind"] = np.where(O.held_out_host == "GS_1", "gs", "cs")
        for (ctx, kind, m), v in O.groupby(["context", "kind", "method"]).auroc.mean().items():
            num(f"onb@{ctx.replace('_', '')}@{kind}@{ALIAS.get(m, m)}", v)
    Dg, Mg = sequential_tables()
    if Dg is not None:
        for _, r in Dg.iterrows():
            k = f"{r.rule.replace('_', '')}@{r.gaussian.split('_')[1].lower()}"
            num(f"seqfa@{k}", r.fa_per_hour, "{:.1f}")
            num(f"seqdet@{k}", 100 * r.det_rate, "{:.0f}")
            num(f"seqdelay@{k}", r.median_delay_s, "{:.1f}")
        for _, r in Mg.iterrows():
            k = f"{r.policy.replace('_', '')}@{r.gaussian.split('_')[1].lower()}"
            num(f"mitn@{k}", 100 * r.normal_legit_served, "{:.1f}")
            num(f"mita@{k}", 100 * r.attack_legit_served, "{:.1f}")
            num(f"mitadm@{k}", 100 * r.attack_admitted, "{:.1f}")
        md += ["## Sequential detection (zero-day)", "", md_table(Dg.round(3), index=False), "",
               "## Mitigation replay", "", md_table(Mg.round(3), index=False), ""]
    write_numbers()
    with open(os.path.join(RES, "SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

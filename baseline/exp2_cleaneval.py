"""Exp 2: leak-free re-evaluation, seed variance, baselines, cross-scenario generalisation.

usage: python exp2_cleaneval.py <dataset_root> <repo_dir> <models_pkl> <cache_dir>
"""
import json
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from common import add_repo, cached, load_traces, paper_sequences

root, repo, model_pkl, cache = sys.argv[1:5]
os.makedirs(cache, exist_ok=True)
add_repo(repo)
import io
import contextlib
from advanced_features import AdvancedFeatureExtractor  # noqa
from deep_svdd_advanced import DeepSVDD  # noqa
from contractive_ae import ContractiveAE  # noqa

RESULTS = {}


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def mm(a, lo, hi):
    return (a - lo) / (hi - lo + 1e-10)


def cm_stats(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(acc=(tp + tn) / len(y) * 100, tpr=tp / max(tp + fn, 1) * 100, fpr=fp / max(tn + fp, 1) * 100)


def train_amtead(Xn, seed, epochs=100):
    torch.manual_seed(seed)
    np.random.seed(seed)
    svdd = DeepSVDD(input_dim=Xn.shape[1], latent_dim=16, nu=0.1)
    svdd.fit(Xn, epochs=epochs, batch_size=64, verbose=False)
    cae = ContractiveAE(input_dim=Xn.shape[1], latent_dim=16, lambda_contractive=0.0001)
    cae.fit(Xn, epochs=epochs, batch_size=64, verbose=False)
    return svdd, cae


def paper_grid(s_val, c_val, y_val):
    """The paper's own weight/threshold search (objective copied from main_final_ensemble.py)."""
    lo_s, hi_s, lo_c, hi_c = s_val.min(), s_val.max(), c_val.min(), c_val.max()
    sv, cv = mm(s_val, lo_s, hi_s), mm(c_val, lo_c, hi_c)
    best = None
    for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        ens = w * sv + (1 - w) * cv
        for p in range(60, 90, 2):
            thr = np.percentile(ens, p)
            tn, fp, fn, tp = confusion_matrix(y_val, (ens > thr).astype(int), labels=[0, 1]).ravel()
            nr, ar = tn / (tn + fp) * 100, tp / (tp + fn) * 100
            ap = tp / (tp + fp) * 100 if tp + fp else 0
            score = 0.3 * nr + 0.3 * ar + 0.2 * ap + 0.2 * nr
            if best is None or score > best[0]:
                best = (score, w, thr, p)
    return dict(w=best[1], thr=best[2], pct=best[3], bounds=(lo_s, hi_s, lo_c, hi_c))


def eval_amtead(svdd, cae, Xva, yva, Xte, yte):
    s_va, c_va = svdd.decision_function(Xva), cae.decision_function(Xva)
    s_te, c_te = svdd.decision_function(Xte), cae.decision_function(Xte)
    g = paper_grid(s_va, c_va, yva)
    w = g["w"]
    lo_s, hi_s, lo_c, hi_c = g["bounds"]
    ens_frozen = w * mm(s_te, lo_s, hi_s) + (1 - w) * mm(c_te, lo_c, hi_c)
    ens_batch = w * mm(s_te, s_te.min(), s_te.max()) + (1 - w) * mm(c_te, c_te.min(), c_te.max())
    out = dict(
        auc_ens=roc_auc_score(yte, ens_frozen), auc_svdd=roc_auc_score(yte, s_te), auc_cae=roc_auc_score(yte, c_te),
        frozen=cm_stats(yte, (ens_frozen > g["thr"]).astype(int)),
        testbatch=cm_stats(yte, (ens_batch > g["thr"]).astype(int)),
        w_svdd=w, pct=g["pct"],
    )
    return out


def baselines(Xtr_n, Xtr_all, ytr_all, Xte, yte):
    res = {}
    iso = IsolationForest(n_estimators=300, random_state=0).fit(Xtr_n)
    res["IsolationForest"] = roc_auc_score(yte, -iso.score_samples(Xte))
    sub = Xtr_n if len(Xtr_n) <= 6000 else Xtr_n[np.random.default_rng(0).choice(len(Xtr_n), 6000, replace=False)]
    oc = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(sub)
    res["OC-SVM (RBF)"] = roc_auc_score(yte, -oc.score_samples(Xte))
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(sub)
    res["LOF"] = roc_auc_score(yte, -lof.score_samples(Xte))
    pca = PCA(n_components=0.95, random_state=0).fit(Xtr_n)
    rec = pca.inverse_transform(pca.transform(Xte))
    res["PCA reconstruction"] = roc_auc_score(yte, ((Xte - rec) ** 2).sum(1))
    lw = LedoitWolf().fit(Xtr_n)
    res["Mahalanobis (Ledoit-Wolf)"] = roc_auc_score(yte, lw.mahalanobis(Xte))
    res["Sum of squared z-scores"] = roc_auc_score(yte, (Xte ** 2).sum(1))
    rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(Xtr_all, ytr_all)
    res["[supervised] RandomForest"] = roc_auc_score(yte, rf.predict_proba(Xte)[:, 1])
    return res


def ms(vals):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.4f} ± {v.std():.4f} (min {v.min():.4f}, max {v.max():.4f})"


def msp(vals):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.2f} ± {v.std():.2f} (min {v.min():.2f}, max {v.max():.2f})"


# ----------------------------------------------------------------------------------------
print("=" * 90)
print("PART 1 - paper data (first 2,500 samples of one scenario), paper's RANDOM overlapping split")
print("=" * 90)
seqs, files = cached(os.path.join(cache, "paper_seqs.pkl"), lambda: paper_sequences(root))
sp = np.load(os.path.join(cache, "paper_split.npz"))
Xp, yp, i_tr, i_va, i_te = sp["X"], sp["y"], sp["i_train"], sp["i_val"], sp["i_test"]
scaler = StandardScaler().fit(Xp[i_tr])  # as in the paper: fit on normal+attack train rows
Xtr, Xva, Xte = scaler.transform(Xp[i_tr]), scaler.transform(Xp[i_va]), scaler.transform(Xp[i_te])
ytr, yva, yte = yp[i_tr], yp[i_va], yp[i_te]
runs = []
t0 = time.time()
for seed in range(8):
    svdd, cae = train_amtead(Xtr[ytr == 0], seed)
    runs.append(eval_amtead(svdd, cae, Xva, yva, Xte, yte))
print(f"  8 seeds trained in {time.time()-t0:.0f}s (the paper reports ONE unseeded run: 93.94% / AUC 0.991)")
print("  AUC ensemble :", ms([r["auc_ens"] for r in runs]))
print("  AUC SVDD only:", ms([r["auc_svdd"] for r in runs]))
print("  AUC CAE only :", ms([r["auc_cae"] for r in runs]))
print("  accuracy, paper protocol (test-batch min-max):", msp([r["testbatch"]["acc"] for r in runs]))
print("  accuracy, frozen validation constants         :", msp([r["frozen"]["acc"] for r in runs]))
print("  TPR frozen:", msp([r["frozen"]["tpr"] for r in runs]), "| FPR frozen:", msp([r["frozen"]["fpr"] for r in runs]))
print("  selected w_svdd per seed:", [r["w_svdd"] for r in runs], "percentile:", [r["pct"] for r in runs])
RESULTS["random_split_seeds"] = runs
b = baselines(Xtr[ytr == 0], Xtr, ytr, Xte, yte)
RESULTS["random_split_baselines"] = b
print("  Baselines (same features, same split) test AUC:")
for k, v in b.items():
    print(f"     {k:30s} {v:.4f}")

# ----------------------------------------------------------------------------------------
print()
print("=" * 90)
print("PART 2 - same paper data, BLOCKED chronological split (train = first 60% of each trace, val = next 20%, test = last 20%, no shared samples)")
print("=" * 90)
I = np.array([s["i"] for s in seqs])
tr_m = I <= 1500
va_m = (I - 25 >= 1500) & (I <= 2000)
te_m = (I - 25 >= 2000)
print(f"  windows: train={tr_m.sum()} (normal {int((tr_m & (yp == 0)).sum())}), val={va_m.sum()}, test={te_m.sum()}")
fe = AdvancedFeatureExtractor(window_size=20)
train_normal_raw = np.vstack([s["data"][-20:] for s, m in zip(seqs, tr_m) if m and s["label"] == 0])
quiet(fe.fit, train_normal_raw)  # KL baseline from TRAIN normals only
Xb = np.array([fe.extract_features(s["data"]) for s in seqs])
sc = StandardScaler().fit(Xb[tr_m & (yp == 0)])  # scaler from train normals only
Xtr, Xva, Xte = sc.transform(Xb[tr_m]), sc.transform(Xb[va_m]), sc.transform(Xb[te_m])
ytr, yva, yte = yp[tr_m], yp[va_m], yp[te_m]
runs = []
for seed in range(8):
    svdd, cae = train_amtead(Xtr[ytr == 0], seed)
    runs.append(eval_amtead(svdd, cae, Xva, yva, Xte, yte))
print("  AUC ensemble :", ms([r["auc_ens"] for r in runs]))
print("  AUC SVDD only:", ms([r["auc_svdd"] for r in runs]))
print("  AUC CAE only :", ms([r["auc_cae"] for r in runs]))
print("  accuracy (frozen val constants):", msp([r["frozen"]["acc"] for r in runs]))
print("  TPR:", msp([r["frozen"]["tpr"] for r in runs]), "| FPR:", msp([r["frozen"]["fpr"] for r in runs]))
RESULTS["blocked_split_seeds"] = runs
b = baselines(Xtr[ytr == 0], Xtr, ytr, Xte, yte)
RESULTS["blocked_split_baselines"] = b
print("  Baselines test AUC:")
for k, v in b.items():
    print(f"     {k:30s} {v:.4f}")
sid_te = np.array([s["sid"] for s in seqs])[te_m]
svdd, cae = train_amtead(Xtr[ytr == 0], 0)
c_te = cae.decision_function(Xte)
print("  per-host AUC (CAE, seed 0):", {h: round(roc_auc_score(yte[sid_te == h], c_te[sid_te == h]), 4) for h in sorted(set(sid_te))})

# ----------------------------------------------------------------------------------------
print()
print("=" * 90)
print("PART 3 - the PUBLISHED model on every scenario of CICEV2023 (per-trace windows, frozen val constants)")
print("=" * 90)
traces = cached(os.path.join(cache, "traces.pkl"), lambda: load_traces(root))
print("  traces:", len(traces), "| total samples per metric:", sum(len(t["data"]) for t in traces),
      "| paper used:", 8 * 2500, f"({8*2500/sum(len(t['data']) for t in traces)*100:.1f}%)")
mism = sum(1 for t in traces if len(set(t["lens"])) > 1)
print("  traces whose 3 counter streams have different lengths (index-aligned in the paper):", mism, "of", len(traces))
res = [t["res"] for t in traces if t["res"]]
print("  sampling resolution (samples/s as recorded in STAT.json): min=%.2f median=%.2f max=%.2f -> a 25-sample window spans ~%.1f s at the median rate" % (min(res), np.median(res), max(res), 25 / np.median(res)))

with open(model_pkl, "rb") as f:
    pkg = pickle.load(f)
P_svdd, P_cae, P_scaler, P_fe, P_cfg = pkg["deep_svdd"], pkg["cae"], pkg["scaler"], pkg["feature_extractor"], pkg["best_config"]


def windows(t):
    d = t["data"]
    return [d[i - 25:i] for i in range(25, len(d), 5)]


def feats(fe_, t):
    return np.array([fe_.extract_features(w) for w in windows(t)])


def build_all():
    out = []
    for t in traces:
        if len(t["data"]) < 30:
            continue
        out.append(feats(P_fe, t))
    return out


F_pub = cached(os.path.join(cache, "feats_pub.pkl"), build_all)
tr_ok = [t for t in traces if len(t["data"]) >= 30]
# frozen constants from the paper's validation split
Zv = P_scaler.transform(Xp[i_va])
sv, cv_ = P_svdd.decision_function(Zv), P_cae.decision_function(Zv)
w1, w2, tau = float(P_cfg["w_svdd"]), float(P_cfg["w_cae"]), float(P_cfg["threshold"])
by = defaultdict(lambda: {"y": [], "s": []})
for t, F in zip(tr_ok, F_pub):
    Z = P_scaler.transform(F)
    ens = w1 * mm(P_svdd.decision_function(Z), sv.min(), sv.max()) + w2 * mm(P_cae.decision_function(Z), cv_.min(), cv_.max())
    for key in ((t["attack"], t["random_cs"], t["gaussian"], t["host"]), ("ALL",), ("attack=" + t["attack"],), ("gaussian=" + t["gaussian"],), ("random_cs=" + t["random_cs"],), ("host=" + t["host"],)):
        by[key]["y"] += [t["label"]] * len(ens)
        by[key]["s"] += list(ens)
pub = {}
print(f"  {'slice':58s} {'n':>6s} {'AUC':>7s} {'acc@tau':>8s} {'TPR':>7s} {'FPR':>7s}")
for key in sorted(by.keys(), key=lambda k: (len(k), k)):
    y_, s_ = np.array(by[key]["y"]), np.array(by[key]["s"])
    if len(set(y_)) < 2:
        continue
    st = cm_stats(y_, (s_ > tau).astype(int))
    auc = roc_auc_score(y_, s_)
    pub["/".join(key)] = dict(n=len(y_), auc=auc, **st)
    print(f"  {'/'.join(key):58s} {len(y_):6d} {auc:7.4f} {st['acc']:7.2f}% {st['tpr']:6.2f}% {st['fpr']:6.2f}%")
RESULTS["published_model_by_scenario"] = pub

# ----------------------------------------------------------------------------------------
print()
print("=" * 90)
print("PART 4 - what an honest benchmark looks like: train on normal from ALL scenarios (first 60% of each trace), test on last 20% of every trace")
print("=" * 90)
fe2 = AdvancedFeatureExtractor(window_size=20)
tn_raw = np.vstack([t["data"][: int(0.6 * len(t["data"]))] for t in tr_ok if t["label"] == 0])
quiet(fe2.fit, tn_raw[:: max(1, len(tn_raw) // 40000)])


def build_all2():
    return [feats(fe2, t) for t in tr_ok]


F2 = cached(os.path.join(cache, "feats_all_cleanfit.pkl"), build_all2)
Xtr_l, ytr_l, Xva_l, yva_l, Xte_l, yte_l, meta_te = [], [], [], [], [], [], []
for t, F in zip(tr_ok, F2):
    n = len(t["data"])
    ends = np.arange(25, n, 5)
    a, b_ = int(0.6 * n), int(0.8 * n)
    m_tr = ends <= a
    m_va = (ends - 25 >= a) & (ends <= b_)
    m_te = ends - 25 >= b_
    Xtr_l.append(F[m_tr]); ytr_l += [t["label"]] * int(m_tr.sum())
    Xva_l.append(F[m_va]); yva_l += [t["label"]] * int(m_va.sum())
    Xte_l.append(F[m_te]); yte_l += [t["label"]] * int(m_te.sum())
    meta_te += [(t["attack"], t["gaussian"], t["random_cs"], t["host"])] * int(m_te.sum())
Xtr_r, Xva_r, Xte_r = np.vstack(Xtr_l), np.vstack(Xva_l), np.vstack(Xte_l)
ytr, yva, yte = np.array(ytr_l), np.array(yva_l), np.array(yte_l)
sc2 = StandardScaler().fit(Xtr_r[ytr == 0])
Xtr, Xva, Xte = sc2.transform(Xtr_r), sc2.transform(Xva_r), sc2.transform(Xte_r)
print(f"  windows: train={len(ytr)} (normal {int((ytr==0).sum())}), val={len(yva)}, test={len(yte)} (attack share {yte.mean()*100:.1f}%)")
runs = []
t0 = time.time()
keep_scores = None
for seed in range(3):
    svdd, cae = train_amtead(Xtr[ytr == 0], seed, epochs=100)
    r = eval_amtead(svdd, cae, Xva, yva, Xte, yte)
    runs.append(r)
    if seed == 0:
        keep_scores = cae.decision_function(Xte)
print(f"  3 seeds in {time.time()-t0:.0f}s")
print("  AMTEAD AUC ensemble :", ms([r["auc_ens"] for r in runs]))
print("  AMTEAD AUC SVDD only:", ms([r["auc_svdd"] for r in runs]))
print("  AMTEAD AUC CAE only :", ms([r["auc_cae"] for r in runs]))
print("  AMTEAD accuracy (frozen val constants):", msp([r["frozen"]["acc"] for r in runs]), "| TPR:", msp([r["frozen"]["tpr"] for r in runs]), "| FPR:", msp([r["frozen"]["fpr"] for r in runs]))
RESULTS["all_scenarios_seeds"] = runs
b = baselines(Xtr[ytr == 0], Xtr, ytr, Xte, yte)
RESULTS["all_scenarios_baselines"] = b
print("  Baselines test AUC:")
for k, v in b.items():
    print(f"     {k:30s} {v:.4f}")
meta = np.array(["|".join(m) for m in meta_te])
print("  CAE (seed 0) AUC by slice:")
sl = {}
for dim, name in ((0, "attack"), (1, "gaussian"), (3, "host")):
    vals = np.array([m[dim] for m in meta_te])
    for v in sorted(set(vals)):
        m = vals == v
        if len(set(yte[m])) == 2:
            sl[f"{name}={v}"] = roc_auc_score(yte[m], keep_scores[m])
            print(f"     {name}={v:22s} n={int(m.sum()):5d}  AUC={sl[f'{name}={v}']:.4f}")
RESULTS["all_scenarios_cae_slices"] = sl

with open(os.path.join(cache, "exp2_results.json"), "w") as f:
    json.dump(RESULTS, f, indent=1, default=float)
print("\nsaved exp2_results.json")

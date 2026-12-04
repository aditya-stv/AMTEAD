"""Exp 1: reproduce the paper's numbers with the saved model and dissect them.

usage: python exp1_reproduce.py <dataset_root> <repo_dir> <models_pkl> <cache_dir>
"""
import os
import pickle
import sys

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from common import add_repo, cached, paper_sequences

root, repo, model_pkl, cache = sys.argv[1:5]
os.makedirs(cache, exist_ok=True)
add_repo(repo)
from advanced_features import AdvancedFeatureExtractor  # noqa
from deep_svdd_advanced import DeepSVDD  # noqa
from contractive_ae import ContractiveAE  # noqa

seqs, files = cached(os.path.join(cache, "paper_seqs.pkl"), lambda: paper_sequences(root))
print("n sequences:", len(seqs))
from collections import Counter
print("groups (sid,label)->n:", Counter((s["sid"], s["label"]) for s in seqs))
used_files = Counter()
for s in seqs:
    for fi in s["files"]:
        used_files[os.path.relpath(files[fi], root).replace(os.sep, "/").split("Processed_Data/")[1]] += 1
print("source scenario files actually feeding the paper's 3,960 windows:")
for k, v in used_files.items():
    print("   ", v, k)
print("windows straddling two scenario files:", sum(1 for s in seqs if len(s["files"]) > 1))

with open(model_pkl, "rb") as f:
    pkg = pickle.load(f)
svdd, cae, scaler, fe, cfg = pkg["deep_svdd"], pkg["cae"], pkg["scaler"], pkg["feature_extractor"], pkg["best_config"]
print("\nsaved best_config:", {k: (round(float(v), 6) if isinstance(v, (int, float, np.floating)) else v) for k, v in cfg.items()})
print("saved metrics:", pkg.get("metrics"))
print("baseline 'distribution' rows stored in feature extractor:", fe.baseline_stats["distribution"].shape,
      "(= 20 x number of normal sequences used to fit; 1980 normal seqs in total dataset)")

X = np.array([fe.extract_features(s["data"]) for s in seqs])
y = np.array([s["label"] for s in seqs])
idx = np.arange(len(seqs))
X_temp, X_test, y_temp, y_test, i_temp, i_test = train_test_split(X, y, idx, test_size=0.3, random_state=42, stratify=y)
X_train, X_val, y_train, y_val, i_train, i_val = train_test_split(X_temp, y_temp, i_temp, test_size=0.3, random_state=42, stratify=y_temp)
print("split sizes train/val/test:", len(X_train), len(X_val), len(X_test), "train normal:", int((y_train == 0).sum()))


def scores(Xs):
    Z = scaler.transform(Xs)
    return svdd.decision_function(Z), cae.decision_function(Z)


def mm(a, lo=None, hi=None):
    lo = a.min() if lo is None else lo
    hi = a.max() if hi is None else hi
    return (a - lo) / (hi - lo + 1e-10)


def report(name, yt, pred):
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    print(f"  {name:55s} TN={tn:4d} FP={fp:4d} FN={fn:4d} TP={tp:4d}  acc={(tp+tn)/len(yt)*100:6.2f}%  TPR={tp/(tp+fn)*100:6.2f}%  FPR={fp/(tn+fp)*100:6.2f}%")


w1, w2, tau = float(cfg["w_svdd"]), float(cfg["w_cae"]), float(cfg["threshold"])
s_te, c_te = scores(X_test)
s_va, c_va = scores(X_val)
s_tr, c_tr = scores(X_train[y_train == 0])

print("\n[A] Paper protocol: min-max over the TEST batch, threshold tau from validation")
ens_te = w1 * mm(s_te) + w2 * mm(c_te)
report("paper protocol (test-batch min-max)", y_test, (ens_te > tau).astype(int))
print("  AUC ensemble=%.4f  SVDD alone=%.4f  CAE alone=%.4f" % (roc_auc_score(y_test, ens_te), roc_auc_score(y_test, s_te), roc_auc_score(y_test, c_te)))

print("\n[B] Same model, same tau, but normalisation constants frozen from VALIDATION (what a deployable system must do)")
ens_te_valnorm = w1 * mm(s_te, s_va.min(), s_va.max()) + w2 * mm(c_te, c_va.min(), c_va.max())
report("frozen val min-max", y_test, (ens_te_valnorm > tau).astype(int))
ens_va = w1 * mm(s_va) + w2 * mm(c_va)
report("validation set itself (val min-max)", y_val, (ens_va > tau).astype(int))
print("  fraction of val flagged at tau: %.1f%% | fraction of test flagged at tau (test-batch norm): %.1f%%" % ((ens_va > tau).mean() * 100, (ens_te > tau).mean() * 100))
print("  raw score maxima  SVDD: val=%.3g test=%.3g train-normal=%.3g | CAE: val=%.3g test=%.3g train-normal=%.3g" % (s_va.max(), s_te.max(), s_tr.max(), c_va.max(), c_te.max(), c_tr.max()))
print("  raw score medians SVDD: normal-test=%.3g attack-test=%.3g | CAE: normal-test=%.3g attack-test=%.3g" % (np.median(s_te[y_test == 0]), np.median(s_te[y_test == 1]), np.median(c_te[y_test == 0]), np.median(c_te[y_test == 1])))

print("\n[C] Sensitivity of the paper protocol to the test batch (same model, same tau): bootstrap test subsets")
rng = np.random.default_rng(0)
accs = []
for _ in range(500):
    b = rng.choice(len(y_test), size=len(y_test) // 2, replace=False)
    e = w1 * mm(s_te[b]) + w2 * mm(c_te[b])
    accs.append(((e > tau).astype(int) == y_test[b]).mean() * 100)
print("  accuracy on random halves of the test set: min=%.2f  p5=%.2f  median=%.2f  p95=%.2f  max=%.2f" % (min(accs), np.percentile(accs, 5), np.median(accs), np.percentile(accs, 95), max(accs)))
# single-sample streaming: min-max is undefined -> use frozen val constants (variant B)

print("\n[D] Individual models at their own best accuracy threshold on TEST (oracle upper bound) vs paper claim 89.2% / 87.8% / 93.94%")
for nm, sc in (("SVDD alone", s_te), ("CAE alone", c_te), ("Ensemble", ens_te)):
    fpr, tpr, thr = roc_curve(y_test, sc)
    acc = (tpr * (y_test == 1).sum() + (1 - fpr) * (y_test == 0).sum()) / len(y_test)
    print(f"  {nm:12s} best-possible accuracy on test = {acc.max()*100:.2f}%   TPR@FPR<=1% = {tpr[fpr <= 0.01].max()*100:.1f}%  TPR@FPR<=0.1% = {tpr[fpr <= 0.001].max()*100:.1f}%")

print("\n[E] Leakage: raw-sample overlap between test windows and training windows (same trace, |i_test - i_train| < 25)")
tr_by_group = {}
for j in i_train:
    s = seqs[j]
    tr_by_group.setdefault((s["sid"], s["label"]), []).append(s["i"])
ov_any = ov80 = 0
for j in i_test:
    s = seqs[j]
    arr = np.array(tr_by_group.get((s["sid"], s["label"]), [10**9]))
    dmin = np.abs(arr - s["i"]).min()
    ov_any += dmin < 25
    ov80 += dmin <= 5
print(f"  test windows sharing raw samples with >=1 training window: {ov_any}/{len(i_test)} ({ov_any/len(i_test)*100:.1f}%)")
print(f"  test windows with >=80% identical samples to a training window (neighbour at stride 5): {ov80}/{len(i_test)} ({ov80/len(i_test)*100:.1f}%)")

print("\n[F] Per-host error breakdown on test (paper protocol)")
pred = (ens_te > tau).astype(int)
for sid in sorted(set(s["sid"] for s in seqs)):
    m = np.array([seqs[j]["sid"] == sid for j in i_test])
    report(f"host {sid}", y_test[m], pred[m])

print("\n[G] Feature redundancy / scale (train split, raw features)")
C = np.corrcoef(X_train, rowvar=False)
iu = np.triu_indices_from(C, k=1)
r = np.abs(C[iu])
r = r[np.isfinite(r)]
print("  |r|<0.3: %.1f%% of pairs | |r|>0.7: %.1f%% | |r|>0.9: %.1f%% | |r|>0.99: %d pairs" % ((r < 0.3).mean() * 100, (r > 0.7).mean() * 100, (r > 0.9).mean() * 100, int((r > 0.99).sum())))
Z = scaler.transform(X_train)
print("  standardised train features: max |z| = %.1f ; features with max|z|>10: %d of 48" % (np.abs(Z).max(), int((np.abs(Z).max(axis=0) > 10).sum())))
print("  scaler was fit on n_samples_seen =", getattr(scaler, "n_samples_seen_", "?"), "(970 would be normal-only; 1940 = normal+attack)")

print("\n[H] Single-feature and trivial baselines on the paper's test split (no model at all)")
import amtead_core_names as nm  # noqa
aucs = []
for k in range(X_test.shape[1]):
    a = roc_auc_score(y_test, X_test[:, k])
    aucs.append((max(a, 1 - a), nm.FEATURE_NAMES[k], a))
aucs.sort(reverse=True)
for a, n, raw in aucs[:8]:
    print(f"  {n:28s} AUC={a:.4f} ({'higher=attack' if raw >= 0.5 else 'lower=attack'})")
mu, sd = X_train[y_train == 0].mean(0), X_train[y_train == 0].std(0) + 1e-12
zdist = (((X_test - mu) / sd) ** 2).sum(1)
print("  sum of squared z-scores vs train-normal mean (no learning): AUC=%.4f" % roc_auc_score(y_test, zdist))

np.savez(os.path.join(cache, "paper_split.npz"), X=X, y=y, i_train=i_train, i_val=i_val, i_test=i_test)
print("\nlatency/other stats are in the simulator package; done.")

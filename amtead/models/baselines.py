"""Classical baselines behind one interface: fit(X_normal) / score(X) (higher = more anomalous)."""
from __future__ import annotations

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


def _sub(X, n=6000, seed=0):
    if len(X) <= n:
        return X
    return X[np.random.default_rng(seed).choice(len(X), n, replace=False)]


class SumSqZ:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        return self

    def score(self, X):
        return (((X - self.mu) / self.sd) ** 2).sum(1)


class Mahalanobis:
    def fit(self, X):
        self.m = LedoitWolf().fit(X)
        return self

    def score(self, X):
        return self.m.mahalanobis(X)


class PCARecon:
    def fit(self, X):
        self.p = PCA(n_components=0.95, random_state=0).fit(X)
        return self

    def score(self, X):
        return ((X - self.p.inverse_transform(self.p.transform(X))) ** 2).sum(1)


class IForest:
    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X):
        self.m = IsolationForest(n_estimators=300, random_state=self.seed, n_jobs=-1).fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class OCSVM:
    def fit(self, X):
        self.m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(_sub(X))
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class LOF:
    def fit(self, X):
        self.m = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(_sub(X))
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class ECOD:
    def fit(self, X):
        from pyod.models.ecod import ECOD as _E
        self.m = _E().fit(X)
        return self

    def score(self, X):
        return self.m.decision_function(X)


class SupervisedRF:
    """Upper bound: sees attack labels."""

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        self.m = RandomForestClassifier(n_estimators=300, random_state=self.seed, n_jobs=-1,
                                        min_samples_leaf=2).fit(X, y)
        return self

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


class SupervisedXGB:
    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        from xgboost import XGBClassifier
        self.m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                               colsample_bytree=0.8, random_state=self.seed, n_jobs=-1,
                               eval_metric="logloss").fit(X, y)
        return self

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


UNSUPERVISED = {"IsolationForest": IForest, "OC-SVM": OCSVM, "LOF": LOF, "PCA-recon": PCARecon,
                "Mahalanobis": Mahalanobis, "SumSqZ": SumSqZ, "ECOD": ECOD}
SUPERVISED = {"RandomForest (sup.)": SupervisedRF, "XGBoost (sup.)": SupervisedXGB}

import numpy as np

from amtead.eval.metrics import block_bootstrap, summary
from amtead.mitigation import Requests, Timeline, simulate, tiers_from_exceed
from amtead.scoring import ConformalThreshold, conformal_threshold, fuse
from amtead.sequential import cusum_alarms, k_of_n


def test_conformal_fpr_guarantee():
    rng = np.random.default_rng(0)
    cal, new = rng.normal(size=2000), rng.normal(size=200000)
    for a in (0.01, 0.05):
        assert (new > conformal_threshold(cal, a)).mean() <= a + 0.01


def test_per_group_threshold():
    rng = np.random.default_rng(1)
    s = np.concatenate([rng.normal(0, 1, 1000), rng.normal(5, 1, 1000)])
    g = np.array(["a"] * 1000 + ["b"] * 1000)
    ct = ConformalThreshold(0.01).fit(s, g)
    assert ct.thr["b"] > ct.thr["a"] + 3


def test_fuse_standardises():
    rng = np.random.default_rng(2)
    cal = {"x": rng.normal(0, 1, 500), "y": rng.normal(100, 50, 500)}
    fc, ft, _ = fuse(cal, cal)
    assert abs(np.median(fc)) < 0.2


def test_summary_perfect():
    y = np.r_[np.zeros(100), np.ones(100)]
    s = np.r_[np.zeros(100), np.ones(100)]
    r = summary(y, s, thr=0.5, rate_hz=np.full(200, 10.0))
    assert r["auroc"] == 1.0 and r["op_fpr"] == 0 and r["op_tpr"] == 1
    p, lo, hi = block_bootstrap(y, s + np.random.default_rng(0).normal(0, .1, 200), np.arange(200) // 20, n=50)
    assert lo <= p <= hi


def test_sequential_rules():
    z = np.r_[np.full(50, -1.0), np.full(20, 2.0)]
    assert not cusum_alarms(z, 0.0, 5.0)[:50].any() and cusum_alarms(z, 0.0, 5.0)[50:].any()
    assert k_of_n(z > 0, 3, 5)[52] and not k_of_n(z > 0, 3, 5)[51]


def test_mitigation_block_drops_during_alarm():
    t = np.linspace(0, 10, 1000)
    req = Requests(t, np.zeros(1000, int), t > 5)
    tl = Timeline(np.array([0.0, 5.0]), np.array([0, 4]), np.array([False, True]))
    served, _, _ = simulate(req, tl, "block", C=1000)
    assert served[t < 4.9].all() and not served[t > 5.1].any()
    assert tiers_from_exceed(np.ones(20, bool))[-1] == 4

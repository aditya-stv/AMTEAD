"""Save/load round trip of the deployable detector on synthetic data (fast, no dataset needed)."""
import numpy as np

from amtead.data.windows import WindowSet
from amtead.inference import Detector


def _ws(n, host, seed, label=0, shift=0.0):
    rng = np.random.default_rng(seed)
    X = rng.lognormal(10 + shift, 0.2, size=(n, 25, 3))
    return WindowSet(X, np.full(n, label), np.repeat(np.arange(n // 20), 20)[:n], np.arange(n) * 5 % 100,
                     np.arange(n) * 5 % 100 + 25, np.full(n, host, dtype=object), np.full(n, "CS", dtype=object),
                     np.full(n, "c", dtype=object), np.full(n, 9.0))


def test_roundtrip(tmp_path):
    tr = _ws(400, "h1", 0)
    sp = {"train": tr, "ref": tr, "cal": _ws(200, "h1", 1), "sup_train": tr, "test": _ws(100, "h1", 2)}
    import amtead.models.neural as N
    old = N._Base.__init__.__defaults__
    N._Base.__init__.__defaults__ = (3, 256, 2e-3, 1e-5, 2, 0)   # tiny training for the test
    try:
        det = Detector().fit(sp)
    finally:
        N._Base.__init__.__defaults__ = old
    det.save(tmp_path)
    det2 = Detector.load(tmp_path)
    W = _ws(50, "h1", 3, shift=1.0).X
    np.testing.assert_allclose(det.score(W, ["h1"] * 50), det2.score(W, ["h1"] * 50), rtol=1e-5, atol=1e-6)
    d = det2.step(W[0], "h1")
    assert set(d) >= {"score", "threshold", "alarm", "tier", "cusum"}

    # explain() is the same path as score(); step() is advance() with per-host state
    ex = det2.explain(W, ["h1"] * 50)
    np.testing.assert_array_equal(ex["fused"], det2.score(W, ["h1"] * 50))
    assert ex["features"].shape == (50, 46) and set(ex["z"]) == set(det2.names)
    det3 = Detector.load(tmp_path)
    st = None
    for w in W[:15]:
        s = det3.step(w, "h1")
        a, st = det3.advance(st, s["score"], "h1")
        assert a == s

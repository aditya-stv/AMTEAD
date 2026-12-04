"""
AMTEAD simulation engine
===========================
Runs the released detector (model/, amtead.inference.Detector) live on one 25-sample HPC window:

  window (25x3) -> 46 features -> per-host robust scaler -> LOF z   -+
                -> per-host raw scaling -> SeqAE |z| (two-sided) ----+-> mean fusion z
  -> per-host conformal threshold -> CUSUM alarm + admission tier (share of last 10 windows over threshold)

Every constant is loaded from model/config.json; nothing is computed from the data being replayed.
"""

import sys
import time
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parent
ROOT = SIM_DIR.parent
for p in (str(ROOT), str(SIM_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from amtead.inference import Detector  # noqa: E402
import core  # noqa: E402


class AMTEADEngine:
    def __init__(self, model_dir: Path = None):
        model_dir = Path(model_dir or ROOT / "model")
        self.det = Detector.load(str(model_dir))
        self.names = list(self.det.names)
        print(f"[AMTEAD Engine] Loaded {model_dir.name}: components={self.det.components}, "
              f"alpha={self.det.alpha}, cusum_h={self.det.cusum_h}")

    def infer(self, window: np.ndarray, host: str, state_prev: dict) -> tuple[dict, dict]:
        """Full inference on one (25, 3) window [cycles, instructions, branches] of ``host``.

        ``state_prev`` is the streaming state (CUSUM statistic, recent exceedances) before this window.
        Returns (result, new_state).
        """
        timings = {}
        t0 = time.perf_counter()
        ex = self.det.explain(window[None], [host], timings)
        t1 = time.perf_counter()
        res, state = self.det.advance(state_prev, float(ex["fused"][0]), host)
        timings["decision"] = (time.perf_counter() - t1) * 1e3
        out = {
            "features": [float(v) for v in ex["features"][0]],
            "scaled": [float(v) for v in ex["scaled"][0]],
            "z": {c: float(ex["z"][c][0]) for c in self.names},
            **core.decision(res),
            "latency_ms": (time.perf_counter() - t0) * 1e3,
            "stage_latency_ms": timings,
        }
        return out, state

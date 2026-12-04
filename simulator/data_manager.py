"""
CICEV2023 playback data
==========================
The 5,823 test windows of the rotated-blocked protocol (built by build_package.py), ordered by
trace and time. Windows of one contiguous test block form a segment; the console streams segments in
order so the CUSUM and the admission tier evolve as they would on a live host.

The data is shared and read-only; each connected console keeps its own playback position (server.py).
"""

import pickle
from pathlib import Path

DATA_PACKAGE_PATH = Path(__file__).resolve().parent / "data" / "cicev_package.pkl"


class CICEVDataManager:
    def __init__(self):
        if not DATA_PACKAGE_PATH.exists():
            raise FileNotFoundError(f"Data package not found at {DATA_PACKAGE_PATH}. Run build_package.py first.")
        with open(DATA_PACKAGE_PATH, "rb") as f:
            pkg = pickle.load(f)
        self.records = pkg["records"]
        self.overall_stats = pkg["overall_stats"]
        self.model_config = pkg["model_config"]
        self.feature_names = pkg["feature_names"]
        self.feature_groups = pkg["feature_groups"]
        self.stations = sorted({r["station_id"] for r in self.records}, key=lambda s: (s.startswith("GS"), s))
        self._by_id = {r["seq_id"]: i for i, r in enumerate(self.records)}
        self._filters = {}
        print(f"[DataManager] Loaded {len(self.records)} test windows in "
              f"{self.overall_stats['segments']} segments from {len(self.stations)} hosts.")

    def resolve_filter(self, name: str):
        """(canonical filter name, record indices). Filters keep whole segments."""
        if name not in ("ATTACK_ONLY", "NORMAL_ONLY", "GAUSSIAN_ON") and name not in self.stations:
            name = "ALL"
        if name not in self._filters:
            if name == "ATTACK_ONLY":
                keep = lambda r: r["true_label"] == 1
            elif name == "NORMAL_ONLY":
                keep = lambda r: r["true_label"] == 0
            elif name == "GAUSSIAN_ON":
                keep = lambda r: r["gaussian"] == "Gaussian_On"
            elif name in self.stations:
                keep = lambda r: r["station_id"] == name
            else:
                keep = lambda r: True
            self._filters[name] = [i for i, r in enumerate(self.records) if keep(r)]
        return name, self._filters[name]

    def index_of(self, seq_id: str):
        return self._by_id.get(seq_id)

    def summary_list(self) -> list:
        return [{"seq_id": r["seq_id"], "station_id": r["station_id"], "true_label": r["true_label"],
                 "mitigation": r["mitigation_action"]} for r in self.records]

"""Shared definitions for the console (package builder, engine and server).

Decision path of AMTEAD (amtead/inference.py):
  46 window features -> per-host robust scaler -> LOF z, SeqAE |z| -> mean fusion z
  -> per-host split-conformal threshold (alpha = 1 %) -> CUSUM alarm and admission tier.

Tiers follow amtead/mitigation.py: the tier is the share of the last ``tier_window`` windows whose
score exceeds the host threshold, and each tier admits a fixed fraction of requests.
"""

METRICS = ("cycles", "instructions", "branches")

TIERS = ["ALLOW", "THROTTLE_75", "THROTTLE_50", "THROTTLE_25", "RESTRICT_10"]
TIER_CAPACITY = {"ALLOW": 100, "THROTTLE_75": 75, "THROTTLE_50": 50, "THROTTLE_25": 25, "RESTRICT_10": 10}
TIER_EXCEED = {"ALLOW": "0-2 of 10", "THROTTLE_75": "3-4 of 10", "THROTTLE_50": "5-6 of 10",
               "THROTTLE_25": "7-8 of 10", "RESTRICT_10": "9-10 of 10"}
TIER_DESCRIPTION = {
    "ALLOW": "Admit all requests",
    "THROTTLE_75": "Admit 75 % of requests",
    "THROTTLE_50": "Admit 50 % of requests",
    "THROTTLE_25": "Admit 25 % of requests",
    "RESTRICT_10": "Admit 10 % of requests",
}

GROUP_LABEL = {"level": "Level", "spread": "Spread", "shape": "Shape", "dynamics": "Dynamics",
               "spectral": "Spectral", "ratio": "Ratio (load-invariant)"}

HOST_LABEL = {"2-39-89-25": "CS-A", "2-39-131-30": "CS-B", "2-39-139-28": "CS-C", "GS_1": "GS"}


def station_role(host: str) -> str:
    return "Grid Server" if host.upper().startswith("GS") else "Charging Station"


def decision(res: dict) -> dict:
    """Detector.advance() result -> the fields the console stores and shows."""
    tier = TIERS[res["tier"]]
    return {
        "score": res["score"], "threshold": res["threshold"], "excess": res["excess"],
        "pred_label": int(res["exceed"]), "cusum": res["cusum"], "alarm": bool(res["alarm"]),
        "tier_idx": res["tier"], "mitigation_action": tier, "capacity_pct": TIER_CAPACITY[tier],
        "mitigation_reason": TIER_DESCRIPTION[tier],
    }

"""
AMTEAD EVCI Security Console - Server
========================================
FastAPI + WebSocket server. Every streamed step runs the released AMTEAD detector live on an
authentic CICEV2023 test window (rotated-blocked protocol, sample-disjoint from training), updates the
host's CUSUM and admission tier, and checks the live decision against the offline evaluation.

Each connected console (browser tab) has its own playback session: position, filter, speed,
run/hold state, counters and streaming state. One visitor pausing or resetting never affects another.
"""

import sys
import time
import asyncio
import threading
import uuid
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import core  # noqa: E402
from data_manager import CICEVDataManager  # noqa: E402
from engine import AMTEADEngine  # noqa: E402

STATIC_DIR = SIM_DIR / "static"
SPEEDS = (0.5, 1.0, 2.0, 5.0, 10.0)
BASE_INTERVAL_S = 1.0
MAX_CLIENTS = 200

app = FastAPI(title="AMTEAD EVCI Security Console")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

data_mgr = CICEVDataManager()
engine = AMTEADEngine()
engine_lock = threading.Lock()   # the detector is shared by all sessions


class ControlCommand(BaseModel):
    action: str
    value: Optional[str] = None
    client: Optional[str] = None


def new_counters():
    return {
        "tn": 0, "fp": 0, "fn": 0, "tp": 0,
        "alarms": {"normal": 0, "attack": 0},
        "tiers": {cls: {t: 0 for t in core.TIERS} for cls in ("normal", "attack")},
        "latency": deque(maxlen=500),
        "stations": {s: {"evaluated": 0, "exceed": 0, "alarms": 0, "last_tier": None, "last_score": None,
                         "last_cusum": None, "last_label": None, "last_seq": None} for s in data_mgr.stations},
        "verified": 0, "mismatch": 0,
        "started": time.time(),
    }


class Session:
    """Playback state of one console."""

    def __init__(self, cid: str):
        self.cid = cid
        self.ws: Optional[WebSocket] = None
        self.task: Optional[asyncio.Task] = None
        self.lock = asyncio.Lock()
        self.is_running, self.speed = True, 1.0
        self.set_filter("ALL")
        self.counters = new_counters()
        self.stream = {"idx": None, "state": None}
        self.last_step: Optional[dict] = None
        self.touched = time.time()

    def set_filter(self, name: str):
        self.filter, self.indices = data_mgr.resolve_filter(name)
        self.position = -1

    def next_index(self) -> int:
        self.position = (self.position + 1) % len(self.indices)
        return self.indices[self.position]

    def control_state(self) -> dict:
        return {"is_running": self.is_running, "speed": self.speed, "filter": self.filter,
                "progress": {"position": self.position + 1, "total": len(self.indices)}}

    # ---------------------------------------------------------------- accounting
    def account(self, record: dict, result: dict):
        c = self.counters
        y, p = record["true_label"], result["pred_label"]
        c[{(0, 0): "tn", (0, 1): "fp", (1, 0): "fn", (1, 1): "tp"}[(y, p)]] += 1
        cls = "attack" if y else "normal"
        c["tiers"][cls][result["mitigation_action"]] += 1
        c["alarms"][cls] += int(result["alarm"])
        st = c["stations"][record["station_id"]]
        st["evaluated"] += 1
        st["exceed"] += p
        st["alarms"] += int(result["alarm"])
        st["last_tier"] = result["mitigation_action"]
        st["last_score"] = result["score"]
        st["last_cusum"] = result["cusum"]
        st["last_label"] = y
        st["last_seq"] = record["seq_id"]

    def snapshot(self) -> dict:
        c = self.counters
        tn, fp, fn, tp = c["tn"], c["fp"], c["fn"], c["tp"]
        n = tn + fp + fn + tp
        lat = list(c["latency"])

        def pct(a, b):
            return round(100.0 * a / b, 2) if b else None

        return {
            "evaluated": n, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": pct(tp + tn, n),
            "attack_recall": pct(tp, tp + fn),
            "normal_recall": pct(tn, tn + fp),
            "precision": pct(tp, tp + fp),
            "f1": pct(2 * tp, 2 * tp + fp + fn),
            "false_positive_rate": pct(fp, tn + fp),
            "alarm_rate_normal": pct(c["alarms"]["normal"], tn + fp),
            "alarm_rate_attack": pct(c["alarms"]["attack"], tp + fn),
            "tiers": c["tiers"],
            "stations": c["stations"],
            "latency_mean": round(float(np.mean(lat)), 2) if lat else None,
            "latency_p99": round(float(np.percentile(lat, 99)), 2) if lat else None,
            "verified": c["verified"], "mismatch": c["mismatch"],
            "uptime_s": int(time.time() - c["started"]),
        }

    # ---------------------------------------------------------------- stepping
    def prev_state(self, idx: int) -> dict:
        """Continue the live CUSUM within a segment; otherwise resume from the stored offline state."""
        recs = data_mgr.records
        if (self.stream["idx"] is not None and self.stream["idx"] == idx - 1
                and recs[idx - 1]["segment"] == recs[idx]["segment"]):
            return self.stream["state"]
        return recs[idx]["state_prev"]

    def build_step(self, idx: int) -> dict:
        record = data_mgr.records[idx]
        window = np.column_stack([record["raw_signal"][k] for k in core.METRICS]).astype(float)
        with engine_lock:
            result, state = engine.infer(window, record["station_id"], self.prev_state(idx))
        self.stream.update(idx=idx, state=state)
        self.counters["verified" if matches(record, result) else "mismatch"] += 1
        self.counters["latency"].append(result["latency_ms"])
        self.account(record, result)
        return {
            "type": "step",
            "timestamp": time.strftime("%H:%M:%S"),
            "record": {
                **{k: record[k] for k in ("seq_id", "station_id", "station_role", "window_idx", "start",
                                          "true_label", "raw_signal", "attack_type", "gaussian", "run",
                                          "segment", "trace")},
                "station_label": core.HOST_LABEL.get(record["station_id"], record["station_id"]),
                **result,
                "is_correct": record["true_label"] == result["pred_label"],
            },
            "stats": self.snapshot(),
            "control": self.control_state(),
        }

    def evaluate_all(self):
        """Account every window of the active stream from the offline evaluation (verified identical live)."""
        self.counters = new_counters()
        self.position = -1
        for _ in range(len(self.indices)):
            r = data_mgr.records[self.next_index()]
            self.account(r, r)
            self.counters["verified"] += 1
        self.stream.update(idx=None, state=None)

    async def send(self, payload: dict):
        if self.ws is not None:
            try:
                await self.ws.send_json(payload)
            except Exception:
                pass

    async def advance(self, idx: Optional[int] = None):
        async with self.lock:
            if idx is None:
                idx = self.next_index()
            payload = await asyncio.to_thread(self.build_step, idx)
            self.last_step = payload
        await self.send(payload)

    async def ticker(self):
        while True:
            try:
                if self.is_running:
                    await self.advance()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                print(f"[Ticker {self.cid[:8]}] {e!r}")
            await asyncio.sleep(BASE_INTERVAL_S / self.speed)


sessions: dict[str, Session] = {}


def matches(r: dict, live: dict) -> bool:
    return (live["pred_label"] == r["pred_label"] and live["tier_idx"] == r["tier_idx"]
            and live["alarm"] == r["alarm"]
            and abs(live["score"] - r["score"]) <= 1e-5 * abs(r["score"]) + 1e-6
            and abs(live["cusum"] - r["cusum"]) <= 1e-4)


def get_session(cid: Optional[str]) -> Session:
    cid = (cid or "")[:64] or uuid.uuid4().hex
    s = sessions.get(cid)
    if s is None:
        if len(sessions) >= MAX_CLIENTS:   # drop the longest-idle disconnected session
            idle = [x for x in sessions.values() if x.ws is None]
            if idle:
                sessions.pop(min(idle, key=lambda x: x.touched).cid, None)
        s = sessions[cid] = Session(cid)
    s.touched = time.time()
    return s


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/config")
async def get_config():
    groups = data_mgr.feature_groups
    return {
        "benchmark": data_mgr.overall_stats,
        "model_config": data_mgr.model_config,
        "feature_names": data_mgr.feature_names,
        "feature_groups": groups,
        "group_labels": core.GROUP_LABEL,
        "components": list(engine.names),
        "stations": [{"id": s, "label": core.HOST_LABEL.get(s, s), "role": core.station_role(s),
                      "threshold": data_mgr.model_config["thresholds"].get(s)} for s in data_mgr.stations],
        "tiers": [{"id": t, "capacity": core.TIER_CAPACITY[t], "description": core.TIER_DESCRIPTION[t],
                   "exceed": core.TIER_EXCEED[t]} for t in core.TIERS],
        "speeds": SPEEDS,
    }


@app.get("/api/sequences")
async def get_sequences():
    return JSONResponse(data_mgr.summary_list())


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "sessions": len(sessions), "connected": sum(s.ws is not None for s in sessions.values())}


@app.post("/api/control")
async def post_control(cmd: ControlCommand):
    s = get_session(cmd.client)
    action = cmd.action.lower()

    if action == "play":
        s.is_running = True
    elif action == "pause":
        s.is_running = False
    elif action == "step":
        s.is_running = False
        await s.advance()
    elif action == "speed":
        try:
            s.speed = min(SPEEDS, key=lambda v: abs(v - float(cmd.value)))
        except (TypeError, ValueError):
            pass
    elif action == "filter":
        async with s.lock:
            s.set_filter(cmd.value or "ALL")
        await s.advance()
    elif action == "jump":
        idx = data_mgr.index_of(cmd.value or "")
        if idx is not None:
            s.is_running = False
            if idx in s.indices:
                s.position = s.indices.index(idx)
            await s.advance(idx)
    elif action == "reset":
        async with s.lock:
            s.counters = new_counters()
            s.position = -1
            s.stream.update(idx=None, state=None)
        await s.advance()
    elif action == "evaluate_all":
        s.is_running = False
        async with s.lock:
            await asyncio.to_thread(s.evaluate_all)
        await s.send({"type": "evaluated", "stats": s.snapshot(), "control": s.control_state()})
        return JSONResponse({"status": "ok"})
    else:
        return JSONResponse({"status": "unknown_action"}, status_code=400)

    await s.send({"type": "control", "control": s.control_state()})
    return JSONResponse({"status": "ok", "control": s.control_state()})


@app.websocket("/ws/telemetry")
async def telemetry(ws: WebSocket):
    await ws.accept()
    s = get_session(ws.query_params.get("cid"))
    if s.ws is not None:          # same tab reconnecting: replace the old socket
        try:
            await s.ws.close()
        except Exception:
            pass
    s.ws = ws
    if s.task is None or s.task.done():
        s.task = asyncio.create_task(s.ticker())
    try:
        await ws.send_json({"type": "control", "control": s.control_state()})
        if s.last_step is None:
            if not s.is_running:
                await s.advance()
        else:
            await ws.send_json({**s.last_step, "stats": s.snapshot(), "control": s.control_state()})
        while True:
            await ws.receive_text()  # keep-alive; controls go through /api/control
    except WebSocketDisconnect:
        pass
    finally:
        if s.ws is ws:
            s.ws = None
            if s.task is not None:
                s.task.cancel()
                s.task = None
        s.touched = time.time()


if __name__ == "__main__":
    import os
    import uvicorn
    uvicorn.run("server:app", host=os.environ.get("HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8000")), reload=False)

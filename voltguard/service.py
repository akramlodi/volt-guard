"""Runs replays in background threads and keeps the latest status per vehicle."""
import threading
import time
import traceback

import numpy as np

from . import replay
from .config import load
from .dataset import IDX, N_BASE, load_vehicle, split, vehicle_labels
from .engine import CanListener, DiagnosticEngine
from .metrics import EdgeMetrics, TimedScorer
from .models import MODELS


def playlist() -> list:
    labels, test = vehicle_labels(), split()["test"]
    return [{**p, "vin": [v for v in test if labels[v] == p["class"]][p["index"]]}
            for p in load("server")["playlist"]]


class VehicleMonitor:
    def __init__(self, item, scorer, store, speedup, metrics):
        self.item, self.vin, self.store = item, item["vin"], store
        self.metrics = metrics
        self.engine = DiagnosticEngine(TimedScorer(scorer, metrics.inference), lambda e: store.add_event(self.vin, e, self.anomaly_score()),
                                       lambda w: store.add_window(self.vin, w), models=MODELS)
        self.speedup, self.time, self.progress, self.phase = speedup, 0.0, 0.0, "waiting"
        self.period = load("dataset")["sample_period_s"] / speedup   # wall time until the next snapshot is due
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name=self.vin, daemon=True)

    def anomaly_score(self):
        """Lowest gate-model score in the latest window: every gate model must be high to confirm one."""
        w = self.engine.last_window
        return min(w["scores"][m] for m in self.engine.gate) if w else None

    def _fault(self, session, i, frames):
        d = self.item.get("dropout")
        return [] if d and session == d["session"] and d["from"] <= i < d["to"] else frames

    def _run(self):
        channel = f"voltguard-{id(self)}"
        bus, rep = replay.open_bus(channel), replay.Replayer(channel, self.speedup, self._fault)
        try:
            vehicle = load_vehicle(self.vin)
            total, done = sum(len(x) for _, x in vehicle.sessions), 0
            listener, self.phase = CanListener(bus, self.engine), "replaying"
            for t in rep.run(vehicle.sessions, self.stop.is_set):
                started = time.perf_counter()
                listener.drain()
                self.engine.tick(t)          # notices a completely silent bus
                self.metrics.snapshot_done(time.perf_counter() - started, self.period)
                done += 1
                self.time, self.progress = t, min(1.0, done / total)
            self.phase = "stopped" if self.stop.is_set() else "finished"
        except Exception:
            self.phase = "error"
            traceback.print_exc()
        finally:
            rep.close()
            bus.shutdown()

    def summary(self) -> dict:
        sm = self.engine.sm
        cell, count = sm.top_cell()
        seen = self.store.fault_seen().get(self.vin)
        return {"vin": self.vin, "dataset_label": self.item["class"], "state": sm.state, "data_ok": sm.data_ok,
                "fault_seen": seen is not None, "fault_seen_detail": seen,
                "phase": self.phase, "t": self.time, "progress": round(self.progress, 4),
                "suspect_cell": cell + 1 if count else None, "confirmed_windows": count}

    def detail(self) -> dict:
        e, x, out = self.engine, self.engine.latest, self.summary()
        out |= {"session": e.session, "samples": e.samples, "rejected": e.rejected,
                "last_window": e.last_window, "telemetry": None,
                "service_windows": e.cfg["state_machine"]["service_windows"],
                "thresholds": {m: round(v, 4) for m, v in e.scorer.thresholds.items()}}
        if x is not None:
            cells = x[N_BASE:]
            out["telemetry"] = {k: round(float(x[i]), 1) for k, i in IDX.items()}
            out["cells_mv"] = np.round(cells * 1000).astype(int).tolist()
            out["cell_deviation_mv"] = np.round((cells - np.median(cells)) * 1000, 1).tolist()
        return out


class MonitorService:
    def __init__(self, scorer, store, items=None, speedup=None):
        speedup = speedup or load("server")["speedup"]
        self.scorer, self.store, self.metrics = scorer, store, EdgeMetrics()
        self.monitors = {i["vin"]: VehicleMonitor(i, scorer, store, speedup, self.metrics) for i in items or playlist()}

    def start(self):
        for m in self.monitors.values():
            m.thread.start()

    def stop(self):
        for m in self.monitors.values():
            m.stop.set()
        for m in self.monitors.values():
            if m.thread.is_alive():
                m.thread.join(timeout=5)

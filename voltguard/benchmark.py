"""Latency and throughput benchmark. Numbers are indicative only."""
import os
import platform
import time

import numpy as np
import psutil

from . import can_codec as codec, replay
from .config import path
from .dataset import load_vehicle, split, write_result
from .engine import CanListener, DiagnosticEngine
from .features import channels, features, make_windows
from .models import MODELS, Scorer, onnx_session


def _latency(fn, items) -> dict:
    for x in items[:20]:
        fn(x)
    t = []
    for x in items:
        a = time.perf_counter_ns()
        fn(x)
        t.append((time.perf_counter_ns() - a) / 1e3)
    return {f"p{q}_us": round(float(np.percentile(t, q)), 1) for q in (50, 95, 99)}


def benchmark(n=1000) -> dict:
    proc, scorer = psutil.Process(), Scorer()
    vehicle = load_vehicle(split()["test"][0])
    w = np.concatenate([make_windows(x) for _, x in vehicle.sessions])
    w = w[np.linspace(0, len(w) - 1, n).astype(int)]
    one = [w[i:i + 1] for i in range(n)]
    X, C = [features(a) for a in one], [channels(a) for a in one]
    fp32 = onnx_session(path("artifacts_dir") / "cnn_fp32.onnx")
    samples = vehicle.sessions[1][1]

    def codec_round_trip(x):
        asm = codec.SnapshotAssembler()
        for f in codec.encode_sample(x, 0, 0.0):
            asm.push(f)
    stages = {
        "features": _latency(features, one), "cnn_channels": _latency(channels, one),
        "xgboost": _latency(scorer.xgboost, X), "isolation_forest": _latency(scorer.isolation_forest, X[:300]),
        "cnn_int8": _latency(scorer.cnn_int8, C),
        "cnn_fp32": _latency(lambda c: fp32.run(None, {"x": c}), C),
        "can_snapshot_encode_decode": _latency(codec_round_trip, list(samples[:500])),
    }
    bus, rep = replay.open_bus("bench"), replay.Replayer("bench")
    listener = CanListener(bus, DiagnosticEngine(scorer, models=MODELS))
    a, cpu = time.perf_counter(), time.process_time()
    try:
        for _ in rep.run(vehicle.sessions[:6]):
            listener.drain()
    finally:
        rep.close()
        bus.shutdown()
    wall, cpu, count = time.perf_counter() - a, time.process_time() - cpu, listener.engine.samples
    out = {"note": "Indicative only: one laptop, no thermal control, python-can virtual bus.",
           "machine": {"platform": platform.platform(), "arch": platform.machine(), "cpus": os.cpu_count(),
                       "python": platform.python_version()},
           "single_window_latency": stages,
           "end_to_end_replay": {"samples": count, "wall_s": round(wall, 2), "samples_per_s": round(count / wall),
                                 "times_real_time": round(count * 10 / wall), "cpu_s": round(cpu, 2)},
           "resident_memory_mb": round(proc.memory_info().rss / 1e6)}
    write_result("benchmark.json", out)
    return out

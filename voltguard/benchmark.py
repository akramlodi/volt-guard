"""Latency and throughput benchmark. Numbers are indicative only."""
import os
import platform
import time

import numpy as np
import psutil

from . import can_codec as codec, replay
from .config import load, path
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


def window_inference(scorer, X, C) -> dict:
    """Score one window with all three models, as the service does, in its histogram's buckets."""
    for x, c in zip(X[:20], C[:20]):
        scorer.score(x, c)
    t = []
    for x, c in zip(X, C):
        a = time.perf_counter()
        scorer.score(x, c)
        t.append(time.perf_counter() - a)
    t, edges = np.array(t), load("metrics")["inference_buckets_s"]
    return {"windows": len(t)} | {f"p{q}_us": round(float(np.percentile(t, q)) * 1e6, 1) for q in (50, 95, 99)} | {
        "windows_at_or_below_s": {str(b): int((t <= b).sum()) for b in edges}}


def compare_cnn(C, rounds=8) -> dict:
    """INT8 against float32, one window at a time.

    Calls alternate so that background load hits both models equally. Timing one
    model after the other gave contradictory tails from run to run.
    """
    a = path("artifacts_dir")
    sessions = {k: onnx_session(a / f"cnn_{k}.onnx") for k in ("fp32", "int8")}
    for s in sessions.values():
        for c in C[:50]:
            s.run(None, {"x": c})
    times = {k: np.empty((rounds, len(C))) for k in sessions}
    for r in range(rounds):
        for i, c in enumerate(C):
            for k in (("fp32", "int8") if (i + r) % 2 else ("int8", "fp32")):
                t = time.perf_counter_ns()
                sessions[k].run(None, {"x": c})
                times[k][r, i] = (time.perf_counter_ns() - t) / 1e3
    out = {"rounds": rounds, "windows_per_round": len(C)}
    per_round = {k: np.percentile(v, (50, 95, 99), axis=1) for k, v in times.items()}
    for k, v in times.items():
        out[k] = {f"p{q}_us": round(float(x), 1) for q, x in zip((50, 95, 99), np.percentile(v, (50, 95, 99)))}
        out[k]["bytes"] = (a / f"cnn_{k}.onnx").stat().st_size
    out["rounds_int8_faster"] = {f"p{q}": int((per_round["int8"][i] < per_round["fp32"][i]).sum())
                                 for i, q in enumerate((50, 95, 99))}
    return out


def benchmark(n=1000) -> dict:
    proc, scorer = psutil.Process(), Scorer()
    vehicle = load_vehicle(split()["test"][0])
    w = np.concatenate([make_windows(x) for _, x in vehicle.sessions])
    w = w[np.linspace(0, len(w) - 1, n).astype(int)]
    one = [w[i:i + 1] for i in range(n)]
    X, C = [features(a) for a in one], [channels(a) for a in one]
    samples = vehicle.sessions[1][1]

    def codec_round_trip(x):
        asm = codec.SnapshotAssembler()
        for f in codec.encode_sample(x, 0, 0.0):
            asm.push(f)
    stages = {
        "features": _latency(features, one), "cnn_channels": _latency(channels, one),
        "xgboost": _latency(scorer.xgboost, X), "isolation_forest": _latency(scorer.isolation_forest, X[:300]),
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
           "single_window_latency": stages, "all_models_one_window": window_inference(scorer, X[:300], C[:300]), "cnn_int8_vs_fp32": compare_cnn(C),
           "end_to_end_replay": {"samples": count, "wall_s": round(wall, 2), "samples_per_s": round(count / wall),
                                 "times_real_time": round(count * 10 / wall), "cpu_s": round(cpu, 2)},
           "resident_memory_mb": round(proc.memory_info().rss / 1e6)}
    write_result("benchmark.json", out)
    return out

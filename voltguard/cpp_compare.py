"""Compares the C++ inference service with Python: same numbers, same alerts, and speed."""
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .config import load, path
from .cpp_runtime import BUILD, CppScorer, available
from .dataset import N_BASE, load_vehicle, split, write_result
from .engine import DiagnosticEngine
from .features import FEATURES, channels, features, make_windows
from .models import Scorer

GATE = ("xgboost", "cnn_int8")
TOLERANCE = {"features": 1e-6, "cnn_inputs": 1e-6, "xgboost": 1e-6, "cnn_int8": 1e-6}


def engine_run(vehicle, scorer) -> tuple:
    """Events and windows of the real engine, without the scores, which are compared separately."""
    events, windows = [], []
    e, t = DiagnosticEngine(scorer, events.append, windows.append, models=GATE), 0.0
    for sid, (_, x) in enumerate(vehicle.sessions):
        e.session_start(t, sid)
        for row in x:
            e.sample(t, row)
            t += e.dt
        e.session_end(t)
    for ev in events:
        ev["detail"].pop("scores", None)
    return events, [{k: v for k, v in w.items() if k != "scores"} for w in windows]


def _vehicle_parity(vin) -> dict:
    v, py = load_vehicle(vin), Scorer()
    w = np.concatenate([make_windows(x) for _, x in v.sessions])
    X, C = features(w), channels(w)
    expected = {m: np.ravel(s) for m, s in py.score(X, C, GATE).items()}
    with CppScorer(emit_inputs=True) as cpp:
        got = [cpp.request(x) for x in w]
    scores = {m: np.array([g["scores"][m] for g in got]) for m in GATE}
    with CppScorer() as cpp:
        (events_py, windows_py), (events_cpp, windows_cpp) = engine_run(v, py), engine_run(v, cpp)
    differ = [{"vehicle": vin, "window": int(i), "model": m, "python": float(expected[m][i]), "cpp": float(scores[m][i]),
               "threshold": py.thresholds[m]}
              for m in GATE for i in np.flatnonzero((expected[m] > py.thresholds[m]) != (scores[m] > py.thresholds[m]))]
    return {"windows": len(w),
            "difference": {"features": np.abs(np.stack([g["features"] for g in got]) - X).max(0),
                           "cnn_inputs": float(np.abs(np.stack([g["channels"] for g in got]) - C).max()),
                           **{m: float(np.abs(scores[m] - expected[m]).max()) for m in GATE}},
            "decisions_differ": differ, "above_threshold": {m: int((expected[m] > py.thresholds[m]).sum()) for m in GATE},
            "alerts": sum(e["kind"] == "state_change" for e in events_py),
            "events": len(events_py), "same_events": events_py == events_cpp, "same_windows": windows_py == windows_cpp, "vin": vin}


def parity() -> dict:
    """Every window of every test vehicle, then the full engine over the same vehicles."""
    vins = split()["test"]
    with ProcessPoolExecutor(5) as ex:
        rows = list(ex.map(_vehicle_parity, vins))
    per_feature = np.max([r["difference"]["features"] for r in rows], axis=0)
    largest = {"features": float(per_feature.max()), **{k: max(r["difference"][k] for r in rows) for k in TOLERANCE if k != "features"}}
    differ = [d for r in rows for d in r["decisions_differ"]]
    out = {"note": "All windows of the test split. C++ scores against Python: native XGBoost, and ONNX Runtime for the INT8 CNN.",
           "vehicles": len(vins), "windows": sum(r["windows"] for r in rows), "tolerance": TOLERANCE, "largest_difference": largest,
           "largest_difference_by_feature": {f: float(d) for f, d in zip(FEATURES, per_feature)},
           "windows_above_threshold": {m: sum(r["above_threshold"][m] for r in rows) for m in GATE},
           "decision_disagreements": differ,
           "engine": {"state_changes": sum(r["alerts"] for r in rows), "events": sum(r["events"] for r in rows),
                      "vehicles_with_different_events": [r["vin"] for r in rows if not r["same_events"]],
                      "vehicles_with_different_windows": [r["vin"] for r in rows if not r["same_windows"]]}}
    e = out["engine"]
    out["passed"] = (all(largest[k] <= v for k, v in TOLERANCE.items()) and not differ
                     and not e["vehicles_with_different_events"] and not e["vehicles_with_different_windows"])
    write_result("cpp_parity.json", out)
    return out


def python_path(scorer, window) -> dict:
    """What C++ does for one window, in Python: both feature sets, then both models."""
    w = window[None]
    return {k: float(v[0]) for k, v in scorer.score(features(w), channels(w), GATE).items()}


def _worker(artifacts) -> None:
    """Python path as a process of its own, to measure its memory. Windows on stdin, scores on stdout."""
    scorer, shape = Scorer(Path(artifacts)), _window_shape()
    while data := sys.stdin.buffer.read(4 * shape[0] * shape[1]):
        s = python_path(scorer, np.frombuffer(data, "<f4").reshape(shape))
        sys.stdout.buffer.write(np.array([s[m] for m in GATE], "<f4").tobytes())
        sys.stdout.buffer.flush()


def _window_shape() -> tuple:
    return load("features")["window"]["length"], N_BASE + load("dataset")["n_cells"]


def _peak_mb(process) -> float:
    """Peak resident memory of a child that stops when its stdin closes."""
    process.stdin.close()
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    process.stdout.close()
    if process.returncode:
        raise RuntimeError(f"a benchmark process failed (exit code {process.returncode})")
    return round(usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 1e6, 1)


def _peak_memory(windows) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("xgboost.json", "cnn_int8.onnx", "thresholds.json"):      # without the Isolation Forest, which C++ does not run
            shutil.copy(path("artifacts_dir") / f, tmp)
        py = subprocess.Popen([sys.executable, "-c", "import sys; from voltguard.cpp_compare import _worker; _worker(sys.argv[1])", tmp],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=Path(__file__).parents[1])
        for w in windows:
            py.stdin.write(w.tobytes())
            py.stdin.flush()
            py.stdout.read(4 * len(GATE))
        python = _peak_mb(py)
    cpp = CppScorer()
    for w in windows:
        cpp.score_window(w)
    return {"python": python, "cpp": _peak_mb(cpp.process)}


def benchmark(n=2000, rounds=10) -> dict:
    """Time both paths on the same windows. Calls alternate, so background load hits both equally."""
    vins = split()["test"]
    w = np.concatenate([make_windows(x) for v in vins[::4] for _, x in load_vehicle(v).sessions])
    w = w[np.linspace(0, len(w) - 1, n).astype(int)]
    py, times = Scorer(), {k: np.empty((rounds, n)) for k in ("python", "cpp", "cpp_inside")}
    with CppScorer() as cpp:
        def run_python(x):
            t = time.perf_counter_ns()
            python_path(py, x)
            return time.perf_counter_ns() - t

        def run_cpp(x):
            t = time.perf_counter_ns()
            inside = cpp.request(x)["compute_ns"]
            return time.perf_counter_ns() - t, inside
        for x in w[:100]:
            run_python(x), run_cpp(x)
        for r in range(rounds):
            for i, x in enumerate(w):
                if (i + r) % 2:
                    times["python"][r, i] = run_python(x)
                    times["cpp"][r, i], times["cpp_inside"][r, i] = run_cpp(x)
                else:
                    times["cpp"][r, i], times["cpp_inside"][r, i] = run_cpp(x)
                    times["python"][r, i] = run_python(x)
    qs = (50, 95, 99)
    per_round = {k: np.percentile(v, qs, axis=1) for k, v in times.items()}
    r = load("runtime")
    out = {"note": "Indicative only: one laptop, no thermal control, one window at a time with nothing else running.",
           "machine": {"platform": platform.platform(), "arch": platform.machine(), "cpus": os.cpu_count(), "python": platform.python_version()},
           "threads": {k: r[k] for k in ("intra_op_threads", "inter_op_threads")}, "windows_per_round": n, "rounds": rounds,
           "latency": {k: {f"p{q}_us": round(float(v) / 1e3, 1) for q, v in zip(qs, np.percentile(t, qs))} for k, t in times.items()},
           "rounds_cpp_faster": {f"p{q}": int((per_round["cpp"][i] < per_round["python"][i]).sum()) for i, q in enumerate(qs)},
           "peak_memory_mb": _peak_memory(w)}
    write_result("cpp_benchmark.json", out)
    return out


def main(name: str) -> None:
    import json
    if not available():
        raise SystemExit(f"the C++ service is not built; run: {BUILD}")
    r = {"cpp-parity": parity, "cpp-benchmark": benchmark}[name]()
    print(json.dumps(r, indent=2))
    from .report import render
    render()
    if not r.get("passed", True):
        raise SystemExit("C++ and Python do not match")

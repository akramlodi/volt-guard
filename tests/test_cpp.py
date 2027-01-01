"""C++ inference service. Tests marked `cpp` are skipped when it is not built."""
import re
import shutil
import subprocess
import threading
import time

import make_golden
import numpy as np
import pytest
from conftest import needs_data

from voltguard import cpp_runtime, models
from voltguard.config import ROOT, load, path
from voltguard.cpp_compare import GATE, TOLERANCE, python_path
from voltguard.features import FEATURES, channels, features
from voltguard.metrics import EdgeMetrics, TimedScorer
from voltguard.service import MonitorService
from voltguard.store import EventStore

needs_models = pytest.mark.skipif(not (path("artifacts_dir") / "thresholds.json").exists(), reason="run `python -m voltguard train` first")


def cpp(f):
    f = pytest.mark.skipif(not cpp_runtime.available(), reason=f"run: {cpp_runtime.BUILD}")(f)
    return pytest.mark.cpp(needs_models(f))


@pytest.fixture
def service():
    with cpp_runtime.CppScorer(emit_inputs=True) as s:
        yield s


def test_golden_file_is_current():
    assert make_golden.FILE.read_bytes() == make_golden.content(), "rerun tests/make_golden.py"


def test_cpp_and_python_pin_the_same_onnx_runtime():
    version = re.search(r"^onnxruntime==(.+)$", (ROOT / "requirements.txt").read_text(), re.M)[1]
    cmake = (ROOT / "cpp" / "CMakeLists.txt").read_text()
    assert f"/v{version}/onnxruntime-osx-arm64-{version}.tgz" in cmake and re.search(r"SHA256=[0-9a-f]{64}", cmake)


@needs_models
def test_python_uses_the_configured_threads():
    r, o = load("runtime"), models.onnx_session(path("artifacts_dir") / "cnn_int8.onnx").get_session_options()
    assert (o.intra_op_num_threads, o.inter_op_num_threads) == (r["intra_op_threads"], r["inter_op_threads"])


@needs_models
def test_xgboost_as_onnx_matches_xgboost_even_on_split_values(tmp_path):
    import json
    source = path("artifacts_dir") / "xgboost.json"
    cpp_runtime.xgboost_to_onnx(source, tmp_path / "x.onnx")
    rng, rows = np.random.default_rng(0), make_golden.windows()
    X = np.repeat(features(rows), 300, axis=0) * rng.uniform(-2, 2, (300 * len(rows), len(FEATURES))).astype(np.float32)
    for t in json.loads(source.read_text())["learner"]["gradient_booster"]["model"]["trees"]:
        for i, (left, f, v) in enumerate(zip(t["left_children"], t["split_indices"], t["split_conditions"])):
            if left != -1:                   # exactly on a split, where < and <= differ
                X[rng.integers(len(X), size=20), f] = np.float32(v)
    got = models.onnx_session(tmp_path / "x.onnx").run(None, {"x": X})[0][:, 0]
    want = models.Scorer().xgboost(X)
    assert np.abs(got - want).max() <= TOLERANCE["xgboost"] and want.max() - want.min() > 0.3


ARCHIVE = "_deps/onnxruntime-subbuild/onnxruntime-populate-prefix/src/onnxruntime-osx-arm64-1.32.0.tgz"


@pytest.mark.cpp
@pytest.mark.skipif(not (cpp_runtime.binary().parent / ARCHIVE).exists() or not shutil.which("cmake"), reason=f"run: {cpp_runtime.BUILD}")
def test_configure_unpacks_onnx_runtime_again_if_it_is_removed(tmp_path):
    """In a build folder of its own, starting from the archive already downloaded."""
    (tmp_path / ARCHIVE).parent.mkdir(parents=True)
    shutil.copy(cpp_runtime.binary().parent / ARCHIVE, tmp_path / ARCHIVE)
    folder = tmp_path / "_deps" / "onnxruntime-src"
    header, library = folder / "include" / "onnxruntime_cxx_api.h", folder / "lib" / "libonnxruntime.dylib"

    def configure():
        r = subprocess.run(["cmake", "-S", ROOT / "cpp", "-B", tmp_path], capture_output=True, text=True)
        assert r.returncode == 0 and header.exists() and library.exists(), r.stdout + r.stderr
        return "unpacking it again" in r.stdout
    assert not configure() and not configure()      # a complete folder is left alone
    shutil.rmtree(folder)
    assert configure()
    shutil.rmtree(folder / "lib")                   # partly removed
    assert configure() and not configure()


@cpp
def test_scores_and_inputs_match_python(service):
    py = models.Scorer()
    for w in make_golden.windows():
        r = service.request(w)
        assert np.abs(r["features"] - features(w[None])[0]).max() <= TOLERANCE["features"]
        assert np.abs(r["channels"] - channels(w[None])[0]).max() <= TOLERANCE["cnn_inputs"]
        want = python_path(py, w)
        assert all(abs(r["scores"][m] - want[m]) <= TOLERANCE[m] for m in GATE)


@cpp
def test_bad_windows_are_refused_and_the_service_carries_on(service):
    w = make_golden.windows()[0]
    before = service.score_window(w)
    for bad in (np.nan, np.inf):
        x = w.copy()
        x[3, 10] = bad
        with pytest.raises(ValueError, match="not finite"):
            service.score_window(x)
    with pytest.raises(ValueError, match="shape"):
        service.score_window(w[1:])
    assert service.score_window(w) == before


@cpp
def test_service_ends_with_its_input_and_a_crash_is_reported():
    s = cpp_runtime.CppScorer()
    assert s.close() == 0
    s = cpp_runtime.CppScorer()
    s.process.kill()
    s.process.wait()
    with pytest.raises(RuntimeError, match="stopped"):
        s.score_window(make_golden.windows()[0])
    s.close()


@cpp
def test_threads_get_their_own_answers(service):
    windows = make_golden.windows()
    want, wrong = [service.score_window(w) for w in windows], []

    def work(i):
        for _ in range(200):
            if service.score_window(windows[i]) != want[i]:
                wrong.append(i)
    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(windows))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not wrong and len({tuple(w.values()) for w in want}) > 1


@cpp
def test_latency_metric_counts_cpp_windows(service):
    m = EdgeMetrics()
    timed = TimedScorer(service, m.inference)
    assert timed.score_window(make_golden.windows()[0]) == service.score_window(make_golden.windows()[0])
    assert m.registry.get_sample_value("voltguard_inference_latency_seconds_count") == 1


@cpp
@needs_data
def test_replay_raises_the_same_alerts_in_cpp_and_python(tmp_path):
    """The whole path: replay, virtual CAN bus, engine, event store."""
    items = [{"vin": "vin_41", "class": "high_resistance"},
             {"vin": "vin_111", "class": "normal", "dropout": {"session": 0, "from": 20, "to": 60}}]
    results = {}
    for name, scorer in (("python", models.Scorer()), ("cpp", cpp_runtime.CppScorer())):
        store = EventStore(tmp_path / f"{name}.db")
        svc = MonitorService(scorer, store, items, speedup=1e9)
        svc.start()
        end = time.monotonic() + 60
        while any(m.phase not in ("finished", "error") for m in svc.monitors.values()) and time.monotonic() < end:
            time.sleep(0.05)
        assert {m.phase for m in svc.monitors.values()} == {"finished"}
        events, windows = [], []
        for item in items:
            for e in store.events(item["vin"], 1000)[::-1]:
                e["detail"].pop("scores", None)
                events.append((item["vin"], e["t"], e["kind"], e["state"], e["detail"]))
            windows += [(item["vin"], w["t"], w["confirmed"], w["cell"], w["evidence"], w["scores"])
                        for w in store.windows(item["vin"], 2000)[::-1]]
        results[name] = events, windows
        svc.stop()
        store.close()
        if name == "cpp":
            assert scorer.close() == 0
    (py_events, py_windows), (cpp_events, cpp_windows) = results["python"], results["cpp"]
    assert cpp_events == py_events and any(e[2] == "state_change" for e in py_events)
    assert [w[:-1] for w in cpp_windows] == [w[:-1] for w in py_windows] and len(py_windows) > 100
    assert all(abs(a[-1][m] - b[-1][m]) <= TOLERANCE[m] for a, b in zip(cpp_windows, py_windows) for m in GATE)

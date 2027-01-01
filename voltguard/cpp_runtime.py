"""Runs the C++ inference service and talks to it. See docs/cpp-runtime.md.

The service is a child process: windows go to its stdin, scores come back on its stdout.
It ends when its stdin closes, so it cannot outlive this process.
"""
import json
import math
import os
import struct
import subprocess
import threading
from pathlib import Path

import numpy as np

from .config import ROOT, load, path
from .dataset import N_BASE
from .features import FEATURES, N_CHANNELS

HELLO, REQUEST, RESPONSE = struct.Struct("<4s6I"), struct.Struct("<4sI"), struct.Struct("<4s3I2f")
VERSION = 1
BUILD = "cd cpp && cmake --workflow --preset release"


def binary() -> Path:
    return ROOT / load("runtime")["cpp_binary"]


def available() -> bool:
    return binary().exists()


def xgboost_to_onnx(booster_file: Path, out: Path) -> None:
    """Rewrite the trained trees as an ONNX model, so that the C++ service needs only ONNX Runtime.

    XGBoost goes left when value < threshold and adds up the leaves. The sigmoid is
    XGBoost's own objective.
    """
    import onnx
    from onnx import TensorProto, helper
    learner = json.loads(booster_file.read_text())["learner"]
    if learner["objective"]["name"] != "binary:logistic":
        raise ValueError("only binary:logistic is supported")
    base = json.loads(learner["learner_model_param"]["base_score"])
    base = base[0] if isinstance(base, list) else base
    nodes = {k: [] for k in ("treeids", "nodeids", "featureids", "modes", "values", "truenodeids", "falsenodeids",
                             "missing_value_tracks_true")}
    leaves = {k: [] for k in ("treeids", "nodeids", "ids", "weights")}
    for i, t in enumerate(learner["gradient_booster"]["model"]["trees"]):
        if t["categories_nodes"]:
            raise ValueError("categorical splits are not supported")
        for n, (left, right) in enumerate(zip(t["left_children"], t["right_children"])):
            leaf = left == -1
            row = (i, n, 0 if leaf else t["split_indices"][n], "LEAF" if leaf else "BRANCH_LT", 0.0 if leaf else t["split_conditions"][n],
                   0 if leaf else left, 0 if leaf else right, 0 if leaf else int(t["default_left"][n]))
            for k, v in zip(nodes, row):
                nodes[k].append(v)
            if leaf:                         # XGBoost keeps a leaf's value in split_conditions
                for k, v in zip(leaves, (i, n, 0, t["split_conditions"][n])):
                    leaves[k].append(v)
    trees = helper.make_node("TreeEnsembleRegressor", ["x"], ["margin"], domain="ai.onnx.ml", n_targets=1, aggregate_function="SUM",
                             post_transform="NONE", base_values=[math.log(base / (1 - base))],
                             **{f"nodes_{k}": v for k, v in nodes.items()}, **{f"target_{k}": v for k, v in leaves.items()})
    graph = helper.make_graph([trees, helper.make_node("Sigmoid", ["margin"], ["score"])], "xgboost",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, len(FEATURES)])],
                              [helper.make_tensor_value_info("score", TensorProto.FLOAT, [None, 1])])
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3)])
    onnx.checker.check_model(model)
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(model.SerializeToString())
    os.replace(tmp, out)                     # another process may be reading the old one


class CppScorer:
    """The two gate models in C++. Safe to share between threads: one window is in flight at a time."""

    def __init__(self, artifacts=None, emit_inputs=False):
        if not available():
            raise FileNotFoundError(f"the C++ service is not built; run: {BUILD}")
        a = Path(artifacts or path("artifacts_dir"))
        self.thresholds = json.loads((a / "thresholds.json").read_text())
        xgboost_to_onnx(a / "xgboost.json", a / "xgboost.onnx")
        configs = ROOT / "configs"
        self.process = subprocess.Popen(
            [binary(), "--features", configs / "features.yaml", "--runtime", configs / "runtime.yaml",
             "--xgboost", a / "xgboost.onnx", "--cnn", a / "cnn_int8.onnx", *(["--emit-inputs"] if emit_inputs else [])],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.lock, self.id = threading.Lock(), 0
        length = load("features")["window"]["length"]
        self.shape, self.emit_inputs = (length, N_BASE + load("dataset")["n_cells"]), emit_inputs
        want = (b"VGWH", VERSION, *self.shape, len(FEATURES), N_CHANNELS, int(emit_inputs))
        try:
            got = HELLO.unpack(self._read(HELLO.size))
            if got != want:
                raise RuntimeError(f"the C++ service was built for another layout ({got}, expected {want}); run: {BUILD}")
        except BaseException:
            self.close()
            raise

    def _read(self, n) -> bytes:
        data = self.process.stdout.read(n)
        if len(data) != n:
            raise RuntimeError(f"the C++ service stopped (exit code {self.process.wait(5)})")
        return data

    def request(self, window: np.ndarray) -> dict:
        """Score one (length, signals) window. With `emit_inputs`, also return the model inputs C++ computed."""
        w = np.ascontiguousarray(window, "<f4")
        if w.shape != self.shape:
            raise ValueError(f"window has shape {w.shape}, expected {self.shape}")
        with self.lock:
            self.id = (self.id + 1) & 0xFFFFFFFF
            try:
                self.process.stdin.write(REQUEST.pack(b"VGWQ", self.id) + w.tobytes())
                self.process.stdin.flush()
            except BrokenPipeError:
                raise RuntimeError(f"the C++ service stopped (exit code {self.process.wait(5)})") from None
            magic, answered, status, ns, xgb, cnn = RESPONSE.unpack(self._read(RESPONSE.size))
            inputs = np.frombuffer(self._read(4 * (len(FEATURES) + N_CHANNELS * self.shape[0])), "<f4") if self.emit_inputs else None
        if magic != b"VGWR" or answered != self.id:
            raise RuntimeError("the C++ service answered out of step")
        if status:
            raise ValueError("the window contains a value that is not finite")
        out = {"scores": {"xgboost": xgb, "cnn_int8": cnn}, "compute_ns": ns}
        if inputs is not None:
            out |= {"features": inputs[:len(FEATURES)], "channels": inputs[len(FEATURES):].reshape(N_CHANNELS, -1)}
        return out

    def score_window(self, window: np.ndarray) -> dict:
        return self.request(window)["scores"]

    def close(self):
        """End the service and return its exit code."""
        with self.lock:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                code = self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                code = self.process.wait()
            self.process.stdout.close()
        return code

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

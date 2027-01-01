"""Train, export and load the three anomaly models."""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np

from .config import load, path
from .dataset import CLASSES, load_vehicle, split, write_result
from .features import CONTEXT, FEATURES, HEALTH, N_CHANNELS, channels, features, make_windows

MODELS = ("xgboost", "isolation_forest", "cnn_int8")
_HEALTH_IDX = [FEATURES.index(f) for f in HEALTH]
CONTEXT_IDX = [FEATURES.index(f) for f in CONTEXT]


def _vehicle_windows(vin):
    v = load_vehicle(vin)
    w = [make_windows(x) for _, x in v.sessions]
    return (np.concatenate([features(a) for a in w]), np.concatenate([channels(a) for a in w]),
            CLASSES.index(v.label))


def build(vins) -> dict:
    with ProcessPoolExecutor(6) as ex:
        parts = list(ex.map(_vehicle_windows, vins))
    n = [len(p[0]) for p in parts]
    return {"X": np.concatenate([p[0] for p in parts]), "C": np.concatenate([p[1] for p in parts]),
            "cls": np.repeat([p[2] for p in parts], n), "vin": np.repeat(vins, n)}


def take(d, vins) -> dict:
    """Rows of a built window set that belong to the given vehicles."""
    m = np.isin(d["vin"], vins)
    return {k: v[m] for k, v in d.items()}


def _weights(d) -> np.ndarray:
    """Equal total weight per vehicle, then per binary class."""
    _, inv, cnt = np.unique(d["vin"], return_inverse=True, return_counts=True)
    w, y = 1.0 / cnt[inv], d["cls"] > 0
    w[y] /= w[y].sum()
    w[~y] /= w[~y].sum()
    return (w * len(w) / 2).astype(np.float32)


def train_xgboost(tr, va, cols=None, seed=None):
    import xgboost as xgb
    cols = cols or list(range(len(FEATURES)))
    m = xgb.XGBClassifier(**load("models")["xgboost"], eval_metric="aucpr", n_jobs=6,
                          random_state=load("models")["seed"] if seed is None else seed)
    m.fit(tr["X"][:, cols], tr["cls"] > 0, sample_weight=_weights(tr),
          eval_set=[(va["X"][:, cols], va["cls"] > 0)], sample_weight_eval_set=[_weights(va)], verbose=False)
    return m


def train_isolation_forest(tr):
    from sklearn.ensemble import IsolationForest
    cfg = load("models")
    return IsolationForest(**cfg["isolation_forest"], random_state=cfg["seed"], n_jobs=1).fit(
        tr["X"][tr["cls"] == 0][:, _HEALTH_IDX])


def build_cnn():
    from torch import nn
    a, b, c = load("models")["cnn"]["channels"]

    def block(i, o, k):
        return [nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU()]
    return nn.Sequential(*block(N_CHANNELS, a, 5), nn.MaxPool1d(2), *block(a, b, 5), nn.MaxPool1d(2),
                         *block(b, c, 3), nn.AvgPool1d(load("features")["window"]["length"] // 4),
                         nn.Flatten(), nn.Linear(c, 1))


def train_cnn(tr, va, seed):
    import copy

    import torch
    from sklearn.metrics import average_precision_score
    cfg = load("models")["cnn"]
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    net = build_cnn()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    X, y, w = (torch.from_numpy(a) for a in (tr["C"], (tr["cls"] > 0).astype(np.float32), _weights(tr)))
    Xv, yv, wv = torch.from_numpy(va["C"]), va["cls"] > 0, _weights(va)
    steps = -(-len(X) // cfg["batch_size"]) * cfg["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["learning_rate"] * 2, total_steps=steps)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    best, state, wait, history = -1, None, 0, []
    for epoch in range(cfg["epochs"]):
        net.train()
        for idx in torch.randperm(len(X)).split(cfg["batch_size"]):
            opt.zero_grad()
            (lossf(net(X[idx])[:, 0], y[idx]) * w[idx]).mean().backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            score = average_precision_score(yv, torch.cat([net(b)[:, 0] for b in Xv.split(8192)]), sample_weight=wv)
        history.append(round(float(score), 4))
        print(f"  cnn epoch {epoch + 1}: val PR-AUC {score:.4f}")
        if score > best:
            best, state, wait = score, copy.deepcopy(net.state_dict()), 0
        elif (wait := wait + 1) >= cfg["patience"]:
            break
    net.load_state_dict(state)
    return net.eval(), history


def export_cnn(net, calib: np.ndarray, out) -> None:
    import logging

    import torch
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    logging.getLogger().setLevel(logging.ERROR)
    fp32 = str(out / "cnn_fp32.onnx")
    full = torch.nn.Sequential(net, torch.nn.Sigmoid()).eval()
    torch.onnx.export(full, (torch.zeros(1, *calib.shape[1:]),), fp32, dynamo=False, opset_version=17,
                      input_names=["x"], output_names=["score"],
                      dynamic_axes={"x": {0: "n"}, "score": {0: "n"}})

    class Reader(CalibrationDataReader):
        batches = iter([{"x": b} for b in np.array_split(calib, 16)])

        def get_next(self):
            return next(self.batches, None)
    pre = str(out / "cnn_pre.onnx")
    quant_pre_process(fp32, pre)
    quantize_static(pre, str(out / "cnn_int8.onnx"), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    os.remove(pre)


def onnx_session(p, threads=None):
    import onnxruntime as ort
    o, r = ort.SessionOptions(), load("runtime")
    o.intra_op_num_threads, o.inter_op_num_threads = threads or r["intra_op_threads"], threads or r["inter_op_threads"]
    return ort.InferenceSession(str(p), o, providers=["CPUExecutionProvider"])


class Scorer:
    """Loads trained artifacts and scores windows. Higher means more anomalous."""

    def __init__(self, artifacts=None):
        import xgboost as xgb
        a = artifacts or path("artifacts_dir")
        self.xgb = xgb.Booster(model_file=str(a / "xgboost.json"))
        self.xgb.set_param({"nthread": load("runtime")["intra_op_threads"]})
        forest = a / "isolation_forest.joblib"      # advisory, so cross-validation folds omit it
        self.iforest = joblib.load(forest) if forest.exists() else None
        self.cnn = onnx_session(a / "cnn_int8.onnx")
        meta = a / "thresholds.json"
        self.thresholds = json.loads(meta.read_text()) if meta.exists() else {}

    def xgboost(self, X):
        return self.xgb.inplace_predict(X)

    def isolation_forest(self, X):
        return -self.iforest.score_samples(X[:, _HEALTH_IDX])

    def cnn_int8(self, C):
        return np.concatenate([self.cnn.run(None, {"x": C[i:i + 4096]})[0][:, 0] for i in range(0, len(C), 4096)])

    def score(self, X, C, names=MODELS) -> dict:
        return {m: getattr(self, m)(C if m == "cnn_int8" else X) for m in names}


def window_metrics(score, threshold, d) -> dict:
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
    y, pred = d["cls"] > 0, score > threshold
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    out = {"precision": p, "recall": r, "f1": f, "pr_auc": average_precision_score(y, score),
           "roc_auc": roc_auc_score(y, score), "false_positive_rate": pred[~y].mean()}
    out |= {f"recall_{c}": pred[d["cls"] == i].mean() for i, c in enumerate(CLASSES) if i}
    return {k: round(float(v), 4) for k, v in out.items()}


def fit_gate_models(tr, va, out, seed):
    """Train, export and calibrate the two models that gate alerts."""
    out.mkdir(parents=True, exist_ok=True)
    xgbm = train_xgboost(tr, va, seed=seed)
    xgbm.get_booster().save_model(out / "xgboost.json")
    net, history = train_cnn(tr, va, seed)
    rng = np.random.default_rng(seed)
    export_cnn(net, tr["C"][rng.choice(len(tr["C"]), load("models")["cnn"]["calibration_windows"], replace=False)], out)
    calibrate_thresholds(out, va, ("xgboost", "cnn_int8"))
    return xgbm, net, history


def calibrate_thresholds(out, va, names) -> tuple:
    (out / "thresholds.json").unlink(missing_ok=True)
    val, q = Scorer(out).score(va["X"], va["C"], names), 1 - load("models")["target_window_fpr"]
    thr = {m: float(np.quantile(v[va["cls"] == 0], q)) for m, v in val.items()}
    (out / "thresholds.json").write_text(json.dumps(thr, indent=2))
    return val, thr


def train() -> dict:
    cfg, out, sp = load("models"), path("artifacts_dir"), split()
    out.mkdir(parents=True, exist_ok=True)
    print("building windows ...")
    tr, va, te = (build(sp[k]) for k in ("train", "val", "test"))
    print(f"  train {len(tr['X'])}, val {len(va['X'])}, test {len(te['X'])}")
    joblib.dump(train_isolation_forest(tr), out / "isolation_forest.joblib")
    xgbm, net, history = fit_gate_models(tr, va, out, cfg["seed"])
    val, thr = calibrate_thresholds(out, va, MODELS)
    test = Scorer(out).score(te["X"], te["C"])

    fp32 = onnx_session(out / "cnn_fp32.onnx", 4).run(None, {"x": te["C"]})[0][:, 0]
    result = {
        "note": "Window-level, model-only scores. The system never alerts on these alone.",
        "windows": {"train": len(tr["X"]), "val": len(va["X"]), "test": len(te["X"])},
        "thresholds": {k: round(v, 5) for k, v in thr.items()},
        "val": {m: window_metrics(val[m], thr[m], va) for m in MODELS},
        "test": {m: window_metrics(test[m], thr[m], te) for m in MODELS},
        "xgboost_feature_gain": {k: round(float(v), 4) for k, v in sorted(
            zip(FEATURES, xgbm.feature_importances_), key=lambda t: -t[1])[:10]},
        "cnn": {"parameters": sum(p.numel() for p in net.parameters()), "val_pr_auc_by_epoch": history,
                "fp32_bytes": (out / "cnn_fp32.onnx").stat().st_size,
                "int8_bytes": (out / "cnn_int8.onnx").stat().st_size,
                "fp32_test": window_metrics(fp32, thr["cnn_int8"], te),
                "int8_vs_fp32_decision_agreement": round(float(
                    ((fp32 > thr["cnn_int8"]) == (test["cnn_int8"] > thr["cnn_int8"])).mean()), 4)},
    }
    write_result("model_metrics.json", result)
    return result

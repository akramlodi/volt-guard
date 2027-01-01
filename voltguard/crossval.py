"""Cross-validation over vehicle IDs, plus the leakage and split checks."""
import hashlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import load, path
from .dataset import CLASSES, fault_details, load_vehicle, make_folds, split, vehicle_labels, write_result
from .evaluate import run_vehicles, system_metrics
from .models import CONTEXT_IDX, build, fit_gate_models, take, train_xgboost


def folds() -> list:
    """[{train, val, test}], one per fold. Validation is the next fold round."""
    cfg = load("evaluation")["cross_validation"]
    parts = make_folds(vehicle_labels(), cfg["folds"], cfg["seed"])
    k = len(parts)
    return [{"test": parts[i], "val": parts[(i + 1) % k],
             "train": [v for j in range(k) if j not in (i, (i + 1) % k) for v in parts[j]]} for i in range(k)]


def _session_hashes(vin):
    return vin, [hashlib.sha256(x.tobytes()).hexdigest() for _, x in load_vehicle(vin).sessions]


def check_split(parts: dict, labels: dict, hashes: dict | None = None) -> list:
    """Problems with one train/val/test split by vehicle ID; empty if sound."""
    bad, names = [], list(parts)
    for i, a in enumerate(names):
        if len(set(parts[a])) != len(parts[a]):
            bad.append(f"duplicate vehicle inside {a}")
        for b in names[i + 1:]:
            if shared := set(parts[a]) & set(parts[b]):
                bad.append(f"{a} and {b} share vehicles {sorted(shared)}")
            if hashes:
                ha, hb = ({h for v in parts[p] for h in hashes.get(v, ())} for p in (a, b))
                if same := ha & hb:
                    bad.append(f"{a} and {b} share {len(same)} identical sessions under different vehicle IDs")
    if set().union(*map(set, parts.values())) != set(labels):
        bad.append("split does not cover exactly the configured vehicles")
    bad += [f"{a} has no {c} vehicle" for a in names for c in CLASSES if c not in {labels.get(v) for v in parts[a]}]
    return bad


def split_check(hashes=None) -> dict:
    labels = vehicle_labels()
    if hashes is None:
        with ProcessPoolExecutor(6) as ex:
            hashes = dict(ex.map(_session_hashes, labels))
    fs = folds()
    out = {"primary": check_split(split(), labels, hashes)}
    out |= {f"fold_{i}": check_split(f, labels, hashes) for i, f in enumerate(fs)}
    tested = sorted(v for f in fs for v in f["test"])
    out["every_vehicle_tested_once"] = [] if tested == sorted(labels) else ["a vehicle is tested zero or several times"]
    return {"passed": not any(out.values()), "sessions_compared": sum(map(len, hashes.values())), "problems": out}


def leak_probe(data) -> dict:
    """Retrain on operating context only (current, pack voltage). 0.5 = no leakage."""
    from sklearn.metrics import roc_auc_score

    def auc(parts):
        tr, va, te = (take(data, parts[k]) for k in ("train", "val", "test"))
        m = train_xgboost(tr, va, CONTEXT_IDX)
        return round(float(roc_auc_score(te["cls"] > 0, m.predict_proba(te["X"][:, CONTEXT_IDX])[:, 1])), 4)
    f = [auc(x) for x in folds()]
    limit = load("evaluation")["leak_probe_max_auc"]
    return {"description": "XGBoost on operating-context features only; 0.5 means no leakage.",
            "primary_test_roc_auc": auc(split()), "fold_roc_auc": f, "mean_fold_roc_auc": round(float(np.mean(f)), 4),
            "limit": limit, "passed": bool(np.mean(f) <= limit)}


def checks(data=None) -> dict:
    """Rerun by every report. Raises if either check fails."""
    s = split_check()
    out = {"split_check": s, "leak_probe": leak_probe(data or build(list(vehicle_labels())))}
    write_result("checks.json", out)
    failed = [k for k in out if not out[k]["passed"]]
    if failed:
        raise RuntimeError(f"failed checks: {failed}; see docs/results/checks.json")
    return out


def bootstrap_ci(runs, key) -> dict:
    """95% intervals for the rate and the delay, resampling whole vehicles."""
    cfg = load("evaluation")["bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    normal = np.array([(len(r[key]), r["hours"]) for r in runs if r["label"] == "normal"])
    delay = np.array([r[key][0] for r in runs if r["label"] != "normal" and r[key]])
    pick = rng.integers(len(normal), size=(cfg["samples"], len(normal)))
    rate = 100 * normal[pick, 0].sum(1) / normal[pick, 1].sum(1)
    med = np.median(delay[rng.integers(len(delay), size=(cfg["samples"], len(delay)))], axis=1)
    return {k: [round(float(q), 3) for q in np.quantile(v, (.025, .975))]
            for k, v in (("false_alarms_per_100h_95ci", rate), ("median_delay_h_95ci", med))}


_DATA = {}


def _run_fold(i):
    """Train and test one fold. Each worker process builds the windows once."""
    if not _DATA:
        _DATA.update(build(list(vehicle_labels())))
    f, out = folds()[i], path("artifacts_dir") / "cv" / f"fold_{i}"
    fit_gate_models(take(_DATA, f["train"]), take(_DATA, f["val"]), out, load("models")["seed"] + i)
    return run_vehicles(f["test"], out)


def cross_validate() -> dict:
    severity = {v: d["severity"] for v, d in fault_details().items()}
    runs, fold_rows = [], []
    with ProcessPoolExecutor(2) as ex:       # two at a time keeps memory and CPU use modest
        results = list(ex.map(_run_fold, range(len(folds()))))
    for i, r in enumerate(results):
        runs += r
        fold_rows.append({k: system_metrics(r, key, severity) for k, key in LEVELS.items()})
        m = fold_rows[-1]["service_recommended"]
        print(f"  fold {i}: recall {m['recall']}, precision {m['precision']}, false alarms/100h {m['false_alarms_per_100h']}", flush=True)
    untouched = set(split()["test"])
    result = {"note": "Each vehicle is tested once by models that never saw it. Rule and state machine settings are fixed "
                      "and were chosen earlier on the primary train and validation vehicles.",
              "folds": len(fold_rows)}
    for level, key in LEVELS.items():
        ms = [x[level] for x in fold_rows]
        cols = {"precision": [m["precision"] for m in ms], "recall": [m["recall"] for m in ms],
                "f1": [m["f1"] for m in ms],
                "false_alarms_per_100h": [m["false_alarms_per_100h"] for m in ms],
                "median_delay_h": [m["detection_delay"]["median_delay_h"] for m in ms]}
        result[level] = {
            "across_folds": {k: {"mean": round(float(np.mean(v)), 4), "min": min(v), "max": max(v), "by_fold": v}
                             for k, v in cols.items()},
            "pooled": system_metrics(runs, key, severity) | bootstrap_ci(runs, key),
            "pooled_primary_test_vehicles_only": system_metrics([r for r in runs if r["vin"] in untouched], key, severity)}
    write_result("cross_validation.json", result)
    return result


LEVELS = {"service_recommended": "service", "monitor_or_higher": "any"}

"""Rule calibration (train split) and end-to-end evaluation (val and test)."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import load
from .dataset import CLASSES, fault_details, load_vehicle, split, write_result
from .engine import DiagnosticEngine
from .features import FEATURES, features, make_windows
from .rules import MONITOR, NORMAL, SERVICE, HardLimits
from .models import Scorer


def _calibrate_vehicle(vin):
    v, limits, trips = load_vehicle(vin), HardLimits(), {}
    for _, x in v.sessions:
        limits.reset()
        for row in x:
            for t in limits.update(row):
                trips[t["rule"]] = trips.get(t["rule"], 0) + 1
    return v.label, v.hours, trips, np.concatenate([features(make_windows(x)) for _, x in v.sessions])


def calibrate() -> dict:
    cfg = load("rules")
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(_calibrate_vehicle, split()["train"]))
    normal = np.concatenate([r[3] for r in rows if r[0] == "normal"])
    qs = (0.5, 0.9, 0.95, 0.99)
    out = {"split": "train", "evidence": {}, "hard_limit_vehicles_tripped": {}}
    for name, r in cfg["evidence"].items():
        col = normal[:, FEATURES.index(r["feature"])]
        out["evidence"][name] = {"feature": r["feature"], "configured": r["above"],
                                 "normal_quantiles": {str(q): round(float(np.quantile(col, q)), 3) for q in qs},
                                 "normal_windows_above": round(float((col > r["above"]).mean()), 4)}
    for name in cfg["hard_limits"]:
        out["hard_limit_vehicles_tripped"][name] = {
            c: f"{sum(name in r[2] for r in rows if r[0] == c)}/{sum(r[0] == c for r in rows)}" for c in CLASSES}
    write_result("rule_calibration.json", out)
    return out


def _run_vehicle(vin, artifacts=None):
    """Run the real online engine over every session of a vehicle."""
    v, events, windows = load_vehicle(vin), [], []
    e = DiagnosticEngine(Scorer(artifacts), events.append, windows.append)
    dt, t = e.dt, 0.0            # no key-off gap, so t is cumulative operating time
    for sid, (_, x) in enumerate(v.sessions):
        e.session_start(t, sid)
        for row in x:
            e.sample(t, row)
            t += dt
        e.session_end(t)
    def entries(states):
        return [ev["t"] / 3600 for ev in events if ev["kind"] == "state_change"
                and ev["detail"]["to"] in states and ev["detail"]["from"] not in states]
    thr = e.scorer.thresholds
    pos = np.array([w["scores"]["xgboost"] > thr["xgboost"] for w in windows])
    named = [ev["detail"]["cell"] for ev in events
             if ev["kind"] == "state_change" and ev["detail"]["to"] == SERVICE and "cell" in ev["detail"]]
    cleared = any(ev["kind"] == "state_change" and ev["detail"]["from"] == SERVICE
                  and ev["detail"]["to"] == NORMAL for ev in events)
    return {"vin": vin, "label": v.label, "cleared": cleared, "final": e.sm.state, "cell": named[0] if named else None, "hours": v.hours, "service": entries({SERVICE}),
            "any": entries({SERVICE, MONITOR}), "hard": sum(ev["kind"] == "hard_limit" for ev in events),
            "model_only": int(pos[0]) + int((pos[1:] & ~pos[:-1]).sum())}


def run_vehicles(vins, artifacts=None) -> list:
    with ProcessPoolExecutor(6) as ex:
        return list(ex.map(_run_vehicle, vins, [artifacts] * len(vins)))


def _wilson(k, n, z=1.96):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


def system_metrics(runs, key, severity) -> dict:
    normal, faulty = [r for r in runs if r["label"] == "normal"], [r for r in runs if r["label"] != "normal"]
    tp, fp = sum(bool(r[key]) for r in faulty), sum(bool(r[key]) for r in normal)
    p, rec = tp / (tp + fp) if tp + fp else 0.0, tp / len(faulty)
    hours, alarms = sum(r["hours"] for r in normal), sum(len(r[key]) for r in normal)

    def group(rs):
        d = [r[key][0] for r in rs if r[key]]
        return {"detected": len(d), "vehicles": len(rs),
                "median_delay_h": round(float(np.median(d)), 2) if d else None,
                "max_delay_h": round(float(max(d)), 2) if d else None}
    return {
        "precision": round(p, 4), "precision_95ci": _wilson(tp, tp + fp), "recall": round(rec, 4), "f1": round(2 * p * rec / (p + rec), 4) if p + rec else 0.0,
        "recall_95ci": _wilson(tp, len(faulty)),
        "false_alarm_vehicles": fp, "normal_vehicles": len(normal), "false_alarm_vehicle_rate_95ci": _wilson(fp, len(normal)),
        "false_alarms": alarms, "normal_hours": round(hours, 1),
        "false_alarms_per_100h": round(100 * alarms / hours, 3),
        "detection_delay": group(faulty),
        "by_class": {c: group([r for r in faulty if r["label"] == c]) for c in CLASSES[1:]},
        "by_severity": {s: group([r for r in faulty if severity[r["vin"]] == s]) for s in ("Mild", "Moderate", "Severe")},
    }


def localisation(runs, details) -> dict:
    """Does the alert name the cell the dataset lists as faulty? Cell IDs in the
    release are zero-based; they are never used for training or tuning."""
    out = {}
    for c in CLASSES[1:]:
        hit = [r["cell"] == details[r["vin"]]["cell_id"] + 1 for r in runs if r["label"] == c and r["cell"]]
        out[c] = {"correct_cell": sum(hit), "alerts_naming_a_cell": len(hit)}
    return out


def evaluate(splits=("val", "test")) -> dict:
    details = fault_details()
    severity = {v: d["severity"] for v, d in details.items()}
    out = {"note": "Vehicle-level results from the online engine. Delay is operating hours from the start of a "
                   "faulty vehicle's recording to its first alert, because the dataset has no fault onset time."}
    for s in splits:
        runs = run_vehicles(split()[s])
        normal = [r for r in runs if r["label"] == "normal"]
        h = sum(r["hours"] for r in normal)
        out[s] = {"service_recommended": system_metrics(runs, "service", severity),
                  "monitor_or_higher": system_metrics(runs, "any", severity),
                  "alert_persistence": {c: {
                      "alerted": sum(bool(r["service"]) for r in runs if r["label"] == c),
                      "returned_to_normal_at_least_once": sum(r["cleared"] for r in runs if r["label"] == c),
                      "service_recommended_at_end": sum(r["final"] == SERVICE for r in runs if r["label"] == c)}
                      for c in CLASSES[1:]},
                  "faulty_cell_localisation": localisation(runs, details),
                  "hard_limit_trips": {c: sum(r["hard"] for r in runs if r["label"] == c) for c in CLASSES},
                  "model_only_false_alarms_per_100h": round(100 * sum(r["model_only"] for r in normal) / h, 2)}
    write_result("system_metrics.json", out)
    return out

"""Render the docs from docs/results/*.json. No measured number in the docs is typed by hand.

`render` rewrites docs/results/summary.md and the marked blocks in the files listed in TARGETS. `python -m voltguard report` reruns every
result first. Without Docker it keeps the last outage and broker-kill results, which carry their date.
"""
import json
import re

from .config import ROOT, load as load_config, path

NAMES = {"xgboost": "XGBoost", "isolation_forest": "Isolation Forest", "cnn_int8": "1D CNN INT8"}
LEVELS = (("service_recommended", "Service recommended"), ("monitor_or_higher", "Monitor or higher"))


def _table(head, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def _pct(v):
    return f"{100 * v:.1f}%"


def _ci(pair, pct=True):
    a, b = (_pct(x) if pct else f"{x:.2f}" for x in pair)
    return f"{a} to {b}"


def _system(s):
    rows = []
    for key, name in LEVELS:
        m = s[key]
        d = m["detection_delay"]
        rows.append([name, f"{_pct(m['precision'])} ({_ci(m['precision_95ci'])})", f"{_pct(m['recall'])} ({_ci(m['recall_95ci'])})",
                     _pct(m["f1"]), f"{m['false_alarms_per_100h']:.2f}", f"{d['median_delay_h']} h", f"{d['max_delay_h']} h"])
    return _table(["Alert level", "Precision (95% CI)", "Recall (95% CI)", "F1", "False alarms per 100 h", "Median delay", "Worst delay"], rows)


def _folds(cv):
    """Mean and range over folds, then pooled 95% intervals, per alert level."""
    spec = (("precision", "Precision", _pct), ("recall", "Recall", _pct),
            ("false_alarms_per_100h", "False alarms per 100 h", lambda v: f"{v:.2f}"),
            ("median_delay_h", "Median delay (h)", lambda v: f"{v:.2f}"))
    out = []
    for key, name in LEVELS:
        a, p = cv[key]["across_folds"], cv[key]["pooled"]
        pooled = {"precision": (p["precision"], _ci(p["precision_95ci"])), "recall": (p["recall"], _ci(p["recall_95ci"])),
                  "false_alarms_per_100h": (p["false_alarms_per_100h"], _ci(p["false_alarms_per_100h_95ci"], False)),
                  "median_delay_h": (p["detection_delay"]["median_delay_h"], _ci(p["median_delay_h_95ci"], False))}
        out.append(f"**{name}**\n\n" + _table(
            ["Measure", "Mean over folds", "Range over folds", "All vehicles pooled", "95% CI, pooled"],
            [[label, f(a[k]["mean"]), f"{f(a[k]['min'])} to {f(a[k]['max'])}", f(pooled[k][0]), pooled[k][1]] for k, label, f in spec]))
    return "\n\n".join(out)


def _by_class(m, extra=None):
    return _table(["Fault", "Detected", "Median delay", "Worst delay", *(extra[0] if extra else [])],
                  [[c.replace("_", " "), f"{g['detected']}/{g['vehicles']}", f"{g['median_delay_h']} h", f"{g['max_delay_h']} h",
                    *(extra[1](c) if extra else [])] for c, g in m["by_class"].items()])


def _by_severity(m):
    return _table(["Severity", "Detected", "Median delay"],
                  [[k, f"{g['detected']}/{g['vehicles']}", f"{g['median_delay_h']} h"] for k, g in m["by_severity"].items()])


def int8_text(c) -> str:
    """Describe INT8 as measured. The wording follows the data."""
    q, a, b = ("p50", "p95", "p99"), c["fp32"], c["int8"]
    wins, n = c["rounds_int8_faster"], c["rounds"]
    table = _table(["CNN, one window", "Size", *(f"{x} (us)" for x in q)],
                   [[name, f"{m['bytes'] / 1024:.1f} KiB", *(m[f"{x}_us"] for x in q)] for name, m in (("float32", a), ("INT8", b))])
    size = f"INT8 quantization reduced the model file by {_pct(1 - b['bytes'] / a['bytes'])}."
    faster = all(wins[x] > n / 2 and b[f"{x}_us"] < a[f"{x}_us"] for x in q)
    counts = f"{n} test rounds: " + ", ".join(f"{wins[x]} at {x}" for x in q)
    if faster:
        lat = (f"On this machine it was also slightly faster (rounds won out of {counts}), but by only {a['p50_us'] - b['p50_us']:.1f} us at p50. "
               "One window arrives every 5 minutes per vehicle, so the difference has no practical effect here.")
    else:
        lat = f"It did not consistently reduce latency on this machine (rounds won by INT8 out of {counts})."
    return f"{size} {lat}\n\n{table}\n\nIndicative only: one laptop, with calls to the two models alternated."


def outage_text(o) -> str:
    s, r = o["steps"], o["result"]
    rows = [
        ["Broker up", f"{s['online']['stored_by_consumer']} events stored"],
        [f"Broker stopped for {s['outage']['seconds']} s, publisher killed and restarted",
         f"{s['outage']['queued']} events queued, {s['outage']['delivered_during_outage']} delivered, "
         f"{s['outage']['attempts_on_oldest_message']} attempts on the oldest"],
        ["Broker started again", f"all stored {s['recovery']['seconds_from_broker_ready_to_all_stored']} s after the broker was ready"],
        ["Consumer killed", f"{s['consumer_killed']['events_held_by_broker']} events held by the broker, then stored"],
        ["PostgreSQL stopped", f"{s['database_stopped']['events_sent_meanwhile']} events held by the broker, then stored"],
        ["Acknowledgements lost", f"{s['lost_acknowledgement']['messages_sent_twice']} messages sent twice"]]
    return f"{_counts(o)}\n\n{_table(['Step', 'Outcome'], rows)}\n\n{_footer(o)}"


def metrics_text(o) -> str:
    m, c = o["metrics"], o["metrics"]["outbox_depth"]
    mem, e = m["prometheus_memory"], m["edge"]
    out = [f"Result: **{'Prometheus matches' if m['matches'] else 'MISMATCH'}**.",
           _table(["Metric", "Prometheus", "Expected", "Expected figure from"],
                  [["`voltguard_outbox_depth`, peak", c["peak"], c["queued_in_outbox"], "outbox: events queued when the broker was down"],
                   ["`voltguard_outbox_depth`, after recovery", c["after_recovery"], 0, "outbox: empty"],
                   *([f"`{x['metric']}`", x["recorded"], x["expected"], x["expected_from"]] for x in m["counters"])]),
           f"Outbox depth at each scrape while the broker was down: {', '.join(map(str, c['during_outage']))}. The publisher was killed and restarted "
           f"halfway. By the end, the last successful publish was {m['seconds_since_last_publish_during_outage']} s ago.",
           f"Publish latency was about {m['publish_latency_p50_ms']} ms at p50 and {m['publish_latency_p95_ms']} ms at p95."]
    if e:
        out.append(f"The diagnostics service replayed {e['vehicles']} vehicles at {e['replay_speedup']} times real time throughout, with a database of its own. "
                   f"It scored {e['windows_scored']} windows, at about {e['inference_p50_ms']} ms at p50 and {e['inference_p95_ms']} ms at p95, and missed "
                   f"{e['missed_deadlines']} deadlines of {e['deadline_ms']} ms.")
    out.append(f"Resident memory: {', '.join(f'{k} {v} MB' for k, v in m['resident_memory_mb'].items())}. Prometheus {m['prometheus']} was using {mem['in_use']} "
               f"(container limit {mem['container_limit']}, Docker VM {mem['docker_vm_total_mib']} MiB).")
    out.append(f"Measured {o['measured_at']}. Latencies are estimated from histogram buckets and are indicative only.")
    return "\n\n".join(out)


def caveat_text(o) -> str:
    """How to read the service's figures. Shared by README.md and docs/metrics.md."""
    e = o["metrics"]["edge"]
    if not e:
        return "The last outage test ran without the diagnostics service, so it has no deadline or inference figures."
    return (f"- **The missed-deadline counter only means something at real-time replay.** The outage test replays at {e['replay_speedup']:,} times real "
            f"time, which leaves {e['deadline_ms']} ms per snapshot instead of {load_config('dataset')['sample_period_s']} s. Its {e['missed_deadlines']} missed "
            "deadlines are an artefact of the test speed, not a failure of the service.\n"
            f"- **Inference latency in the running service is not directly comparable with the benchmark.** The service's figure (about "
            f"{e['inference_p50_ms']:.1f} ms at p50) includes overhead that the benchmark does not, because {e['vehicles']} vehicles are replayed and "
            "scored by threads of one Python process. The benchmark scores one window at a time with nothing else running.")


def parity_text(o) -> str:
    d, t, e, bad = o["largest_difference"], o["tolerance"], o["engine"], o["decision_disagreements"]
    exact = sum(v == 0 for v in o["largest_difference_by_feature"].values())
    names = {"features": "Features", "cnn_inputs": "CNN input channels", "xgboost": "XGBoost score", "cnn_int8": "CNN score"}
    different = sorted({*e["vehicles_with_different_events"], *e["vehicles_with_different_windows"]})
    out = [f"Result: **{'passed' if o['passed'] else 'FAILED'}** on {o['windows']:,} windows from {o['vehicles']} test vehicles.",
           _table(["Compared", "Largest difference", "Tolerance"], [[n, f"{d[k]:.2g}", f"{t[k]:g}"] for k, n in names.items()]),
           f"{exact} of the {len(o['largest_difference_by_feature'])} features are identical in every window.",
           f"Decisions (score above the model's threshold) that differ: {len(bad)}. Python put {o['windows_above_threshold']['xgboost']:,} windows above the "
           f"XGBoost threshold and {o['windows_above_threshold']['cnn_int8']:,} above the CNN threshold.",
           f"The full engine, run over the same vehicles with each runtime, produced {e['events']} events including {e['state_changes']} state changes. "
           + (f"Vehicles where they differ: {', '.join(different)}." if different else "They are the same for every vehicle.")]
    if bad:
        out.insert(4, _table(["Vehicle", "Window", "Model", "Python", "C++", "Threshold"], [list(b.values()) for b in bad]))
    return "\n\n".join(out)


def cpp_benchmark_text(o) -> str:
    l, m, q, wins, n = o["latency"], o["peak_memory_mb"], ("p50", "p95", "p99"), o["rounds_cpp_faster"], o["rounds"]
    row = lambda name, k, mem: [name, *(l[k][f"{x}_us"] for x in q), mem]
    return "\n\n".join([
        _table(["Path, one window", "p50 (us)", "p95 (us)", "p99 (us)", "Peak memory (MB)"],
               [row("Python, in process", "python", m["python"]), row("C++, seen from Python through the pipe", "cpp", m["cpp"]),
                row("C++, inside the service only", "cpp_inside", "same process")]),
        f"{o['windows_per_round']:,} windows, {n} rounds, calls alternated. C++ through the pipe was faster in {wins['p50']} of {n} rounds at p50, "
        f"{wins['p95']} at p95 and {wins['p99']} at p99. At p50 it took {l['python']['p50_us'] - l['cpp']['p50_us']:.0f} us less per window.",
        "Both paths start from the same raw window and do the same work: features, CNN inputs, XGBoost and the INT8 CNN, without the Isolation Forest. "
        f"Threads: intra-op {o['threads']['intra_op_threads']}, inter-op {o['threads']['inter_op_threads']}. Each memory figure is the peak of a separate process. "
        "The Python one includes the interpreter and its libraries. The C++ one still needs a Python process to feed it, so it adds to the total.",
        f"{o['note']} These are not real-time or production figures, and they are not comparable with the latency of the running service, which includes other "
        "work. One window arrives every 5 minutes per vehicle, so either path is far faster than needed."])


def _counts(o) -> str:
    r = o["result"]
    return (f"Result: **{'passed' if o['passed'] else 'FAILED'}**.\n\n" + _table(
        ["Sent", "Stored", "Duplicates ignored", "Missing", "Stored twice", "Altered", "Sequence gaps", "Out-of-order arrivals"],
        [[r[k] for k in ("events_sent", "events_stored", "duplicates_ignored", "missing", "stored_more_than_once", "altered",
                         "sequence_gaps", "out_of_order_arrivals")]]))


def _footer(o) -> str:
    m = o["postgres_memory"]
    return (f"{o['note']} Measured {o['measured_at']} with {o['broker']} and PostgreSQL {o['postgres']}. PostgreSQL was using "
            f"{m['in_use']} of memory (container limit {m['container_limit']}, Docker VM {m['docker_vm_total_mib']} MiB).")


def kill_text(o) -> str:
    s = o["steps"]
    return (f"The broker was killed with SIGKILL {s['broker_kills']} times, {s['kills_mid_burst']} of them in the middle of a burst and the rest "
            f"right after the last acknowledgement. The consumer had never run, so the events existed only in the broker. Of "
            f"{s['acknowledged_before_a_kill']} acknowledged events, **{s['acknowledged_but_lost']} were lost**.\n\n{_counts(o)}\n\n{_footer(o)}")


def sequence_text(o) -> str:
    if not o["database_reachable"]:
        return "PostgreSQL was not running at the last report, so its contents were not checked. Each failure test above checks its own database."
    if not o["vehicles"]:
        return "PostgreSQL was running at the last report and held no events."
    return (f"Result: **{'passed' if o['ok'] else 'PROBLEMS FOUND'}**.\n\n" + _table(
        ["Vehicle", "Events", "Last sequence", "Gaps", "Missing events", "Out of order"], [list(v.values()) for v in o["vehicles"]]))


def blocks() -> dict:
    """{name: markdown} for every generated block."""
    load = lambda n: json.loads((path("results_dir") / f"{n}.json").read_text())
    data, model, system, cv, chk, bench = (load(n) for n in (
        "dataset_summary", "model_metrics", "system_metrics", "cross_validation", "checks", "benchmark"))
    t, v, p = system["test"], system["val"], cv["service_recommended"]["pooled"]
    sr = t["service_recommended"]
    n_fault, n_normal = p["detection_delay"]["vehicles"], p["normal_vehicles"]
    cv_intro = (f"{cv['folds']}-fold cross-validation over vehicle IDs: {n_normal} normal vehicles ({p['normal_hours']:,} h) and "
                f"{n_fault} faulty. Each vehicle is tested once, by models that never saw it. Delay is counted from the start of a "
                "faulty vehicle's recording, because the dataset has no fault onset time.")
    persist = (["Alert named the true cell", "Alert later cleared", "Still alerting at end"], lambda c: [
        "{correct_cell}/{alerts_naming_a_cell}".format(**t["faulty_cell_localisation"][c]),
        *(f"{t['alert_persistence'][c][k]}/{t['alert_persistence'][c]['alerted']}"
          for k in ("returned_to_normal_at_least_once", "service_recommended_at_end"))])
    mod = _table(["Model", "Precision", "Recall", "F1", "PR-AUC", "False positive rate", "Self-discharge recall", "High-resistance recall", "Low-capacity recall"],
                 [[NAMES[k], *(m[f] for f in ("precision", "recall", "f1", "pr_auc", "false_positive_rate", "recall_self_discharge",
                                              "recall_high_resistance", "recall_low_capacity"))] for k, m in model["test"].items()])
    cnn, s, lp, e = model["cnn"], chk["split_check"], chk["leak_probe"], bench["end_to_end_replay"]
    checks_text = (f"- Vehicle-ID split check: {'passed' if s['passed'] else 'FAILED'}. No vehicle ID is shared between train, validation and test in the "
                   f"primary split or any fold, and none of the {s['sessions_compared']:,} recorded sessions appears on both sides under different IDs.\n"
                   f"- Leakage probe: {'passed' if lp['passed'] else 'FAILED'}. A model given only current and pack voltage reaches a mean ROC AUC of "
                   f"{lp['mean_fold_roc_auc']} over the folds ({min(lp['fold_roc_auc'])} to {max(lp['fold_roc_auc'])}; primary test split {lp['primary_test_roc_auc']}). "
                   f"0.5 means no leakage and the limit is {lp['limit']}.")
    int8 = int8_text(bench["cnn_int8_vs_fp32"])
    mon = cv["monitor_or_higher"]["pooled"]
    unt = cv["service_recommended"]["pooled_primary_test_vehicles_only"]
    windows = bench["all_models_one_window"]
    outage, metrics, kill, seqs = (outage_text(load("mqtt_outage")), metrics_text(load("mqtt_outage")), kill_text(load("mqtt_broker_kill")), sequence_text(load("sequence_report")))
    cpp, cpp_speed = parity_text(load("cpp_parity")), cpp_benchmark_text(load("cpp_benchmark"))
    caveats = caveat_text(load("mqtt_outage"))
    summary = "\n\n".join([
        "# Results", "Generated by `python -m voltguard report`. Do not edit.",
        "## System, cross-validated", cv_intro, _folds(cv),
        "Service recommended, all vehicles pooled:", _by_class(p), _by_severity(p),
        "The intervals for precision and recall are Wilson intervals over vehicles. Those for false alarms and delay resample whole vehicles. "
        "Rule settings were fixed beforehand using the primary train and validation vehicles, which also appear here, so these figures may be "
        f"slightly optimistic. On the {unt['detection_delay']['vehicles']} faulty and {unt['normal_vehicles']} normal vehicles that played no part in "
        f"those settings, recall is {_pct(unt['recall'])} ({_ci(unt['recall_95ci'])}) and there are {unt['false_alarms']} false alarms.",
        "## Checks", checks_text,
        "## System, primary test split",
        f"{sr['normal_vehicles']} normal vehicles ({sr['normal_hours']} h) and {sr['detection_delay']['vehicles']} faulty.",
        _system(t), _by_class(sr, persist), _by_severity(sr),
        f"XGBoost alone, without rules, would raise {t['model_only_false_alarms_per_100h']} false alarms per 100 h.",
        "## System, primary validation split", "Settings were chosen on this split, so these figures are optimistic.", _system(v),
        "## Models alone, per window, primary test split", mod,
        f"CNN: {cnn['parameters']} parameters. Float and INT8 decisions agree on {_pct(cnn['int8_vs_fp32_decision_agreement'])} of test windows; "
        f"PR-AUC {cnn['fp32_test']['pr_auc']} and {model['test']['cnn_int8']['pr_auc']}.",
        "## INT8 and float32", int8,
        "## C++ inference service: parity with Python", cpp, "## C++ inference service: benchmark", cpp_speed,
        "## MQTT and PostgreSQL: outage test", outage, "## Prometheus: recorded during the outage test", metrics, caveats, "## MQTT and PostgreSQL: broker-kill test", kill,
        "## Sequence check of the local PostgreSQL database", seqs,
        "## Dataset", f"{data['vehicles']} vehicles, {data['samples']:,} samples, {data['hours']:,} hours.",
        _table(["Split", "Class", "Vehicles", "Hours"], [[r["split"], r["label"].replace("_", " "), r["vehicles"], r["hours"]] for r in data["by_split"]]),
        "## Benchmark (indicative only)", f"{bench['machine']['platform']}, Python {bench['machine']['python']}. {bench['note']}",
        _table(["Stage, one window", "p50 (us)", "p95 (us)", "p99 (us)"],
               [[k.replace("_", " "), x["p50_us"], x["p95_us"], x["p99_us"]] for k, x in bench["single_window_latency"].items()]
               + [["all three models", windows["p50_us"], windows["p95_us"], windows["p99_us"]]]),
        f"All three models on one window, {windows['windows']} windows, in the buckets of the `voltguard_inference_latency_seconds` metric:",
        _table(["Seconds, at most", *windows["windows_at_or_below_s"]], [["Windows", *windows["windows_at_or_below_s"].values()]]),
        f"Full replay over the virtual CAN bus with all three models: {e['samples_per_s']:,} samples/s, {e['times_real_time']:,} times real time. "
        f"Resident memory {bench['resident_memory_mb']} MB."]) + "\n"
    limits = "\n".join([
        f"- The sample is small. Over all {n_fault} faulty vehicles, the 95% interval for recall is {_ci(p['recall_95ci'])}. On the primary test split "
        f"alone, with {sr['detection_delay']['vehicles']} faulty vehicles, it is {_ci(sr['recall_95ci'])}.",
        f"- The primary test split shows {sr['false_alarms']} Service recommended false alarms, but cross-validation shows {p['false_alarms']} in "
        f"{p['normal_hours']:,} h: {p['false_alarms_per_100h']:.2f} per 100 h, 95% interval {_ci(p['false_alarms_per_100h_95ci'], False)}. Use the cross-validated figure.",
        f"- Results vary between folds: recall from {_pct(cv['service_recommended']['across_folds']['recall']['min'])} to "
        f"{_pct(cv['service_recommended']['across_folds']['recall']['max'])}, median delay from {cv['service_recommended']['across_folds']['median_delay_h']['min']} h to "
        f"{cv['service_recommended']['across_folds']['median_delay_h']['max']} h.",
        f"- Detection delay is measured from the start of a faulty vehicle's recording, not from fault onset, which the dataset does not give. "
        f"The worst cross-validated delay is {p['detection_delay']['max_delay_h']} h.",
        f"- The fault-seen flag is permanent, so a false alarm also leaves it set. In cross-validation {mon['false_alarm_vehicles']} of "
        f"{mon['normal_vehicles']} normal vehicles would end up flagged."])
    return {"summary": summary, "readme-results": f"{cv_intro}\n\n{_folds(cv)}\n\nService recommended, by fault:\n\n{_by_class(p)}\n\n{checks_text}",
            "readme-int8": int8, "mqtt-outage": outage, "cpp-parity": cpp, "cpp-benchmark": cpp_speed, "metrics-outage": metrics, "metrics-caveats": caveats, "readme-metrics": caveats, "mqtt-kill": kill, "cloud-sequences": seqs, "limitations-evaluation": limits}


TARGETS = {"readme-results": "README.md", "readme-int8": "README.md", "limitations-evaluation": "docs/limitations.md",
           "mqtt-outage": "docs/mqtt.md", "metrics-outage": "docs/metrics.md", "metrics-caveats": "docs/metrics.md", "readme-metrics": "README.md",
           "mqtt-kill": "docs/mqtt.md", "cloud-sequences": "docs/cloud-db.md", "cpp-parity": "docs/cpp-runtime.md", "cpp-benchmark": "docs/cpp-runtime.md"}


def inject(text: str, name: str, body: str) -> str:
    """Replace the block between `generated:<name>` and its end marker."""
    pattern = re.compile(rf"(<!-- generated:{name} -->\n).*?(<!-- end:{name} -->)", re.S)
    new, n = pattern.subn(lambda m: f"{m[1]}{body}\n{m[2]}", text)
    if n != 1:
        raise ValueError(f"expected exactly one '{name}' block, found {n}")
    return new


def render() -> None:
    b = blocks()
    (path("results_dir") / "summary.md").write_text(b["summary"])
    for name, file in TARGETS.items():
        f = ROOT / file
        f.write_text(inject(f.read_text(), name, b[name]))

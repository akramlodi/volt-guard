"""Metrics tests. None of these needs Docker."""
import json
import math
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
from sqlite_store import SqliteStore

import voltguard
from voltguard import consumer, metrics, outage, payload, prometheus, publisher
from voltguard.api import create_app
from voltguard.config import load
from voltguard.outbox import Outbox, enqueue
from voltguard.rules import MONITOR
from voltguard.service import MonitorService

ROOT = Path(voltguard.__file__).parents[1]
MEMORY = {"voltguard_process_resident_memory_bytes": "gauge"}
EXPECTED = {
    "edge": MEMORY | {"voltguard_inference_latency_seconds": "histogram", "voltguard_missed_deadlines": "counter"},
    "publisher": MEMORY | {"voltguard_outbox_depth": "gauge", "voltguard_seconds_since_last_publish": "gauge",
                           "voltguard_publish_latency_seconds": "histogram", "voltguard_publish_retries": "counter",
                           "voltguard_publish_failures": "counter"},
    "consumer": MEMORY | {"voltguard_events_stored": "counter", "voltguard_duplicates_ignored": "counter"}}


def families(m):
    return {f.name: f for f in text_string_to_metric_families(m.text().decode())}


def read(m, name, **labels):
    return m.registry.get_sample_value(f"voltguard_{name}", labels)


def message(n=1):
    return dict(state=MONITOR, sim_time_s=10.0 * n, anomaly_score=0.9, fault_seen=True, suspected_cell=6)


@pytest.fixture
def box(tmp_path):
    b = Outbox(tmp_path / "edge.db")
    yield b
    b.close()


class Transport:
    def __init__(self, script=()):
        self.script = list(script)

    def deliver(self, topic, body):
        if self.script and not self.script.pop(0):
            raise publisher.SendError("down")

    def close(self):
        pass


def all_roles(box):
    return {"edge": metrics.EdgeMetrics(), "publisher": metrics.PublisherMetrics(box), "consumer": metrics.ConsumerMetrics()}


def test_names_and_types(box):
    for role, m in all_roles(box).items():
        assert {n: f.type for n, f in families(m).items()} == EXPECTED[role]


def test_no_labels_except_histogram_buckets(box):
    for m in all_roles(box).values():
        assert {k for f in families(m).values() for s in f.samples for k in s.labels} <= {"le"}


def test_every_metric_is_documented():
    doc = (ROOT / "docs" / "metrics.md").read_text()
    for role in EXPECTED.values():
        for name, kind in role.items():
            full = name + "_total" * (kind == "counter")
            row = next(x for x in doc.splitlines() if x.startswith(f"| `{full}` |"))
            assert f"| {kind} |" in row and row.count("voltguard_") >= 2, row      # type, and an example query


def test_publisher_counts_depth_retries_failures_and_latency(box):
    with box.db:
        for n in (1, 2, 3):
            enqueue(box.db, "vin_1", "state_change", **message(n))
    p = publisher.Publisher(box, Transport([False, False, True, True, False, True]))
    m = p.metrics
    assert read(m, "outbox_depth") == 3 and math.isnan(read(m, "seconds_since_last_publish"))
    seen = []
    for _ in range(6):
        p.step()
        seen.append(tuple(read(m, x) for x in ("outbox_depth", "publish_failures_total", "publish_retries_total",
                                               "publish_latency_seconds_count")))
    assert seen == [(3, 1, 0, 0), (3, 2, 1, 0), (2, 2, 2, 1), (1, 2, 2, 2), (1, 3, 2, 2), (0, 3, 3, 3)]
    assert 0 <= read(m, "seconds_since_last_publish") < 5
    p.step()                                 # an empty outbox is not an attempt
    assert read(m, "publish_latency_seconds_count") == 3


def test_time_since_last_publish_survives_a_restart(box):
    with box.db:
        enqueue(box.db, "vin_1", "state_change", **message())
    box.db.execute("UPDATE outbox SET sent_at=strftime('%Y-%m-%dT%H:%M:%fZ','now','-100 seconds')")
    assert 99 < read(metrics.PublisherMetrics(box), "seconds_since_last_publish") < 110


def test_consumer_counts_stored_and_duplicates(tmp_path):
    c = consumer.Consumer(("x", 1), log=lambda s: None)
    c.store = SqliteStore(tmp_path / "cloud.db")
    client, bodies = SimpleNamespace(ack=lambda *a: None), [payload.build("vin_1", n, "state_change", **message(n)) for n in (1, 2)]
    for p in (bodies[0], bodies[1], bodies[0], bodies[0]):
        c._on_message(client, None, SimpleNamespace(topic=payload.topic("vin_1"), payload=json.dumps(p).encode(), mid=1, qos=1))
    c._on_message(client, None, SimpleNamespace(topic=payload.topic("vin_1"), payload=b"{", mid=1, qos=1))   # rejected: neither
    assert read(c.metrics, "events_stored_total") == 2 and read(c.metrics, "duplicates_ignored_total") == 2


def test_inference_is_timed_once_per_window_and_scores_are_unchanged():
    m, calls = metrics.EdgeMetrics(), []
    scorer = SimpleNamespace(thresholds={"a": 1}, score=lambda *a: calls.append(a) or {"a": [0.5]})
    timed = metrics.TimedScorer(scorer, m.inference)
    assert timed.score(1, 2, ("a",)) == {"a": [0.5]} and timed.thresholds is scorer.thresholds
    timed.score(3, 4, ("a",))
    assert calls == [(1, 2, ("a",)), (3, 4, ("a",))] and read(m, "inference_latency_seconds_count") == 2
    buckets = [s.labels["le"] for s in families(m)["voltguard_inference_latency_seconds"].samples if "le" in s.labels]
    assert [float(b) for b in buckets] == [*load("metrics")["inference_buckets_s"], math.inf]


def test_missed_deadline_counts_only_late_snapshots():
    m = metrics.EdgeMetrics()
    for seconds in (0.001, 0.01, 0.0101, 5):
        m.snapshot_done(seconds, 0.01)
    assert read(m, "missed_deadlines_total") == 2


def test_memory_is_this_process(box):
    for m in all_roles(box).values():
        assert 10e6 < read(m, "process_resident_memory_bytes") < 10e9


def test_service_endpoint():
    store = SimpleNamespace(close=lambda: None)
    svc = MonitorService(SimpleNamespace(thresholds={}), store, items=[])
    with TestClient(create_app(svc)) as c:
        r = c.get("/metrics")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
        assert "voltguard_missed_deadlines_total 0.0" in r.text and "_created" not in r.text
        assert c.post("/metrics").status_code == 405


def test_process_endpoint_serves_and_refuses_a_used_port():
    [port] = outage._free_ports(1)
    m = metrics.ConsumerMetrics()
    stop = m.serve(port)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
            assert b"voltguard_events_stored_total 0.0" in r.read()
        with pytest.raises(SystemExit, match="--metrics-port"):
            metrics.ConsumerMetrics().serve(port)
    finally:
        stop()
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2)


def test_prometheus_scrapes_the_configured_ports():
    cfg = yaml.safe_load(prometheus.CONFIG_FILE.read_text())
    ports = {j["job_name"]: int(j["static_configs"][0]["targets"][0].split(":")[1]) for j in cfg["scrape_configs"]}
    assert ports == {"edge": load("server")["port"], **load("metrics")["ports"]}
    other = yaml.safe_load(prometheus.config_for({"edge": 1, "publisher": 2, "consumer": 3}, "1s"))
    assert [j["static_configs"][0]["targets"] for j in other["scrape_configs"]] == [[f"host.docker.internal:{i}"] for i in (1, 2, 3)]
    assert other["global"]["scrape_interval"] == "1s" and other["storage"] == cfg["storage"]


@pytest.mark.parametrize("values,total", [([], 0), ([0, 3, 3, 5], 5), ([2, 4, 0, 1], 5), ([5, 2, 1], 8)])
def test_counter_total_handles_restarts(values, total):
    assert prometheus.counter_total(values) == total

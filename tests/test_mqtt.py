"""MQTT unit tests. None of these needs Docker or a broker."""
import ast
import json
import re
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
import yaml
from hypothesis import given, strategies as st
from sqlite_store import SqliteStore

import voltguard
from voltguard import cloud, consumer, outage, payload, publisher
from voltguard.config import load
from voltguard.outbox import Outbox
from voltguard.rules import MONITOR, NORMAL, SERVICE, UNAVAILABLE
from voltguard.store import EventStore


def event(state, kind="state_change", t=10.0, **detail):
    return {"t": t, "session": 0, "kind": kind, "state": state, "detail": {"to": state, **detail}}


def good(**changes):
    return payload.build("vin_1", 1, "state_change", state=MONITOR, sim_time_s=10.0, anomaly_score=0.91,
                         fault_seen=True, suspected_cell=6) | changes


@pytest.fixture
def edge(tmp_path):
    store, box = EventStore(tmp_path / "edge.db"), Outbox(tmp_path / "edge.db")
    yield store, box
    store.close()
    box.close()


def rows(box):
    return [json.loads(r["payload"]) for r in box.db.execute("SELECT payload FROM outbox ORDER BY id")]


# ---- payload -------------------------------------------------------------

def test_payload_round_trip_and_required_fields():
    p = good()
    assert payload.parse(json.dumps(p).encode()) == p
    assert {"schema_version", "event_id", "vehicle_id", "timestamp", "state", "anomaly_score", "fault_seen",
            "suspected_cell"} <= set(p)
    assert good()["event_id"] != p["event_id"]


@pytest.mark.parametrize("change", [
    {"schema_version": 2}, {"schema_version": True}, {"event_id": "abc"}, {"event_id": None}, {"event_type": "window"},
    {"vehicle_id": "a/b"}, {"vehicle_id": "+"}, {"vehicle_id": ""}, {"sequence": 0}, {"sequence": True},
    {"timestamp": "2027-01-01T00:00:00"}, {"timestamp": "yesterday Z"}, {"state": "Broken"}, {"anomaly_score": 1.5},
    {"anomaly_score": float("nan")}, {"fault_seen": 1}, {"suspected_cell": 0}, {"extra": 1}])
def test_invalid_payloads_are_rejected(change):
    with pytest.raises(payload.PayloadError):
        payload.validate(good(**change))


@pytest.mark.parametrize("field", payload.FIELDS)
def test_every_field_is_required(field):
    p = good()
    del p[field]
    with pytest.raises(payload.PayloadError):
        payload.validate(p)


@given(st.binary(max_size=200))
def test_garbage_never_crashes_the_parser(raw):
    with pytest.raises(payload.PayloadError):
        payload.parse(raw)


def test_schema_document_lists_every_field():
    doc = (Path(voltguard.__file__).parents[1] / "docs" / "mqtt.md").read_text()
    assert all(f"| `{f}` |" in doc for f in payload.FIELDS)
    assert f"`schema_version` {payload.SCHEMA_VERSION}" in doc


# ---- outbox --------------------------------------------------------------

def test_state_and_flag_changes_are_queued_but_repeat_flags_are_not(edge):
    store, box = edge
    store.add_event("vin_1", event(UNAVAILABLE), score=0.4)
    store.add_event("vin_1", event(MONITOR, cell=6), score=0.9)
    store.add_event("vin_1", event(SERVICE, cell=6), score=0.95)
    store.add_event("vin_1", event(NORMAL), score=0.1)
    got = [(p["event_type"], p["state"], p["fault_seen"], p["anomaly_score"], p["suspected_cell"]) for p in rows(box)]
    assert got == [("state_change", UNAVAILABLE, False, None, None), ("state_change", MONITOR, True, 0.9, 6),
                   ("fault_seen_change", MONITOR, True, 0.9, 6), ("state_change", SERVICE, True, 0.95, 6),
                   ("state_change", NORMAL, True, 0.1, None)]


def test_hard_limit_publishes_only_the_flag_change(edge):
    store, box = edge
    store.add_event("vin_1", event(SERVICE, kind="hard_limit"))
    store.add_event("vin_1", event(SERVICE, kind="hard_limit"))
    assert [p["event_type"] for p in rows(box)] == ["fault_seen_change"]


def test_windows_are_never_queued(edge):
    store, box = edge
    store.add_window("vin_1", {"t": 1.0, "session": 0, "scores": {}, "evidence": [], "confirmed": True, "cell": 2})
    assert box.counts()["total"] == 0


def test_event_flag_and_message_are_stored_together_or_not_at_all(edge, monkeypatch):
    store, box = edge
    monkeypatch.setattr("voltguard.outbox.payload.build", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        store.add_event("vin_1", event(SERVICE))
    assert store.events() == [] and store.fault_seen() == {} and box.counts()["total"] == 0


def test_sequence_continues_after_a_restart(tmp_path):
    for _ in range(2):
        s = EventStore(tmp_path / "a.db")
        s.add_event("vin_1", event(NORMAL))
        s.add_event("vin_2", event(NORMAL))
        s.close()
    seqs = [(p["vehicle_id"], p["sequence"]) for p in rows(Outbox(tmp_path / "a.db"))]
    assert seqs == [("vin_1", 1), ("vin_2", 1), ("vin_1", 2), ("vin_2", 2)]


# ---- publisher -----------------------------------------------------------

class FakeTransport:
    """`script` holds one entry per call: True = acknowledged, False = failure."""

    def __init__(self, script=()):
        self.script, self.delivered, self.closed = list(script), [], 0

    def deliver(self, topic, body):
        if self.script and not self.script.pop(0):
            raise publisher.SendError("down")
        self.delivered.append((topic, json.loads(body)))

    def close(self):
        self.closed += 1


@given(script=st.lists(st.booleans(), max_size=40), vehicles=st.lists(st.sampled_from("abc"), min_size=1, max_size=15))
def test_order_is_kept_whatever_fails(script, vehicles):
    box = Outbox(":memory:")
    from voltguard.outbox import enqueue
    for v in vehicles:
        enqueue(box.db, v, "state_change", state=NORMAL, sim_time_s=0, anomaly_score=None, fault_seen=False, suspected_cell=None)
    t = FakeTransport(script)
    p = publisher.Publisher(box, t)
    for _ in range(len(script) + len(vehicles)):
        p.step()
    assert [x[1] for x in t.delivered] == rows(box) and box.counts()["pending"] == 0
    for topic, body in t.delivered:
        assert topic == f"voltguard/v1/vehicles/{body['vehicle_id']}/events"


def test_row_is_marked_sent_only_after_acknowledgement(edge):
    store, box = edge
    store.add_event("vin_1", event(NORMAL))
    t = FakeTransport([False, True])
    p = publisher.Publisher(box, t)
    assert p.step() == 1 and box.counts() == {"total": 1, "sent": 0, "pending": 1, "max_attempts": 1} and t.closed == 1
    assert p.step() == 0 and box.counts() == {"total": 1, "sent": 1, "pending": 0, "max_attempts": 2}


def test_backoff_doubles_is_capped_at_30_s_and_resets(edge):
    store, box = edge
    store.add_event("vin_1", event(NORMAL))
    p = publisher.Publisher(box, FakeTransport([False] * 8 + [True] + [False]))
    assert [p.step() for _ in range(8)] == [1, 2, 4, 8, 16, 30, 30, 30]
    store.add_event("vin_1", event(MONITOR))     # still accepts events while failing
    assert p.step() == 0 and p.step() == 1
    assert load("mqtt")["backoff"]["max_s"] == 30 and publisher.backoff_delay(10_000) == 30


def test_unreachable_broker_is_reported_as_a_failure():
    t = publisher.MqttTransport("127.0.0.1", outage._free_ports(1)[0])
    with pytest.raises(OSError):
        t.deliver("x", "y")
    t.close()


@pytest.mark.parametrize("answers", [True, False])
def test_puback_alone_is_not_enough(answers):
    """The broker must also answer a later request, which proves it saved the message."""
    t = publisher.MqttTransport("x", 1)
    t.cfg = t.cfg | {"ack_timeout_s": 0.2}
    t.answered = threading.Event()
    t.client = SimpleNamespace(publish=lambda *a, **k: SimpleNamespace(is_published=lambda: True, wait_for_publish=None),
                               unsubscribe=lambda topic: t.answered.set() if answers else None)
    if answers:
        t.deliver("x", "y")
    else:
        with pytest.raises(publisher.SendError, match="commit confirmation"):
            t.deliver("x", "y")


def test_second_publisher_is_refused(tmp_path):
    import fcntl
    with open(tmp_path / "a.db.publisher.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="already running"):
            publisher.main(tmp_path / "a.db")


def test_edge_never_subscribes():
    for f in Path(voltguard.__file__).parent.glob("*.py"):
        used = {n.attr for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.Attribute)}
        assert "subscribe" not in used or f.name == "consumer.py", f.name


# ---- consumer and cloud store (on a SQLite stand-in) ----------------------

def deliver(store, p, topic=None):
    return consumer.handle(store, topic or payload.topic(p["vehicle_id"]), json.dumps(p).encode())[0]


def test_duplicates_are_ignored_even_after_a_restart(tmp_path):
    p = good()
    assert [deliver(SqliteStore(tmp_path / "c.db"), p) for _ in range(3)] == ["stored", "duplicate", "duplicate"]
    (row,) = SqliteStore(tmp_path / "c.db").rows()
    assert (row["event_id"], row["event_time"], row["score"], row["suspected_cell"], row["sim_time_s"]) == (
        p["event_id"], p["timestamp"], 0.91, 6, 10.0)


@given(st.lists(st.integers(1, 8), max_size=40))
def test_any_pattern_of_repeats_stores_each_event_once(order):
    events = {n: good(sequence=n, event_id=str(uuid.UUID(int=n))) for n in range(1, 9)}
    s = SqliteStore()
    outcomes = [deliver(s, events[n]) for n in order]
    assert outcomes.count("stored") == len(set(order)) == len(s.rows())
    assert outcomes.count("duplicate") == len(order) - len(set(order))


def test_bad_messages_are_logged_and_not_stored():
    s = SqliteStore()
    assert consumer.handle(s, payload.topic("vin_1"), b"{")[1].startswith("rejected ")
    assert deliver(s, good(), topic=payload.topic("vin_2")) == "rejected"
    assert deliver(s, good(schema_version=2)) == "rejected"
    assert s.rows() == []


def test_reused_sequence_number_is_a_conflict_with_the_event_in_the_log():
    s, clash = SqliteStore(), good()
    deliver(s, good())
    outcome, text = consumer.handle(s, payload.topic("vin_1"), json.dumps(clash).encode())
    assert outcome == "conflict" and clash["event_id"] in text and len(s.rows()) == 1


class FakeClient:
    def __init__(self):
        self.acked, self.disconnected = [], False

    def ack(self, mid, qos):
        self.acked.append(mid)

    def disconnect(self):
        self.disconnected = True


def test_message_is_not_acknowledged_when_the_database_fails():
    class Broken:
        def insert(self, p):
            raise psycopg.OperationalError("gone")
    c, client = consumer.Consumer(("x", 1), log=lambda s: None), FakeClient()
    m = SimpleNamespace(topic=payload.topic("vin_1"), payload=json.dumps(good()).encode(), mid=1, qos=1)
    c.store = Broken()
    c._on_message(client, None, m)
    c._on_message(client, None, m)           # already buffered by the client
    assert client.acked == [] and client.disconnected and c.store is None
    c.store = SqliteStore()
    c._on_message(client, None, m)
    assert client.acked == [1] and len(c.store.rows()) == 1


# ---- sequence report -----------------------------------------------------

def sequences(*arrivals, vehicle="vin_1", store=None):
    s = store or SqliteStore()
    for n in arrivals:
        deliver(s, good(vehicle_id=vehicle, sequence=n))
    return s


@pytest.mark.parametrize("arrivals, gaps, missing, late", [
    ((1, 2, 3), 0, 0, 0), ((1,), 0, 0, 0), ((1, 2, 5), 1, 2, 0), ((3, 4), 1, 2, 0), ((1, 3, 5, 6), 2, 2, 0),
    ((1, 3, 2), 0, 0, 1), ((3, 1, 2), 0, 0, 2), ((2, 1, 5), 1, 2, 1)])
def test_sequence_report(arrivals, gaps, missing, late):
    (r,) = sequences(*arrivals).sequence_report()
    assert (r["gaps"], r["missing_events"], r["out_of_order"]) == (gaps, missing, late)
    assert (r["events"], r["last_sequence"]) == (len(arrivals), max(arrivals))
    assert cloud.sequences_ok([r]) == (not gaps and not late)


def test_sequence_report_keeps_vehicles_apart():
    s = sequences(1, 2)
    sequences(1, 3, vehicle="vin_2", store=s)
    assert [(r["vehicle_id"], r["gaps"]) for r in s.sequence_report()] == [("vin_1", 0), ("vin_2", 1)]


@given(st.permutations(range(1, 9)), st.integers(1, 8))
def test_sequence_report_matches_a_plain_count(order, keep):
    arrivals = order[:keep]
    (r,) = sequences(*arrivals).sequence_report()
    assert r["missing_events"] == max(arrivals) - len(arrivals)
    assert r["out_of_order"] == sum(n < max(arrivals[:i], default=0) for i, n in enumerate(arrivals))


def test_migration_defines_the_columns_the_consumer_writes():
    sql = "\n".join(f.read_text() for f in sorted(cloud.MIGRATIONS.glob("*.sql")))
    doc = (Path(voltguard.__file__).parents[1] / "docs" / "cloud-db.md").read_text()
    for c in (*cloud.COLUMNS, "received_at"):
        assert re.search(rf"(^    |ADD COLUMN ){c} ", sql, re.M) and f"| `{c}` |" in doc
    assert set(cloud.COLUMNS.values()) == set(payload.FIELDS)      # nothing in the payload is dropped


def test_container_images_are_pinned_to_version_and_digest():
    compose = yaml.safe_load((Path(voltguard.__file__).parents[1] / "deploy" / "docker-compose.yml").read_text())
    for s in compose["services"].values():
        assert re.fullmatch(r"[\w/-]+:v?\d+\.\d+(\.\d+)?[\w.-]*@sha256:[0-9a-f]{64}", s["image"]), s["image"]
    assert compose["services"]["mosquitto"]["image"].startswith("eclipse-mosquitto:2.1.4@")


# ---- the outage checker itself ------------------------------------------

def test_outage_check_detects_loss_duplicates_and_disorder():
    sent = [good(sequence=i, event_id=good()["event_id"]) for i in (1, 2, 3)]
    assert outage.passed(outage.check(sent, sent))
    assert outage.check(sent, sent[:2])["missing"] == 1
    assert outage.check(sent, sent + sent[:1])["stored_more_than_once"] == 1
    assert outage.check(sent, [sent[1], sent[0], sent[2]])["vehicles_out_of_order"] == 1
    assert outage.check(sent, [sent[0] | {"state": NORMAL}, *sent[1:]])["altered"] == 1
    assert not outage.passed(outage.check([], []))

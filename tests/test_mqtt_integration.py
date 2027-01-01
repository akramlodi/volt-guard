"""These need Docker. Skipped when it is absent; deselect with `-m "not docker"`."""
import psycopg
import pytest

from voltguard import cloud, outage, payload, stack
from voltguard.config import load

pytestmark = pytest.mark.docker


@pytest.fixture(autouse=True)
def docker():
    if not stack.available():
        pytest.skip("Docker is not running or Compose is missing")


def assert_exactly_once(r, sent):
    bad = {k: v for k, v in r["result"].items() if k not in ("events_sent", "events_stored", "duplicates_ignored")}
    assert not any(bad.values()), r
    assert r["result"]["events_sent"] == r["result"]["events_stored"] == sent and r["passed"], r


def test_migration_adds_sim_time_without_touching_old_rows():
    [port] = outage._free_ports(1)
    s = stack.Stack(f"voltguard-migrate-{port}", pg_port=port)
    try:
        s.up("postgres")
        db = psycopg.connect(cloud.dsn(port), autocommit=True)
        assert cloud.migrate(db, last="001_create_events.sql") == ["001_create_events.sql"]
        db.execute("INSERT INTO events (event_id, vehicle_id, sequence, event_time, event_type, state, fault_seen, schema_version) "
                   "VALUES (gen_random_uuid(), 'old', 1, now(), 'state_change', 'Normal', false, 1)")
        store = cloud.PostgresStore(cloud.dsn(port))             # applies the rest, as the consumer does
        assert cloud.migrate(db) == []
        new = payload.build("new", 1, "state_change", state="Normal", sim_time_s=1234.5, anomaly_score=None,
                            fault_seen=False, suspected_cell=None)
        assert store.insert(new) and not store.insert(new)
        rows = {p["vehicle_id"]: p for p in store.events()}
        assert rows["old"]["sim_time_s"] is None and rows["new"] == new
        store.close()
        db.close()
    finally:
        s.destroy()


def test_outage_stores_every_event_exactly_once_and_in_order():
    r, c = outage.run_outage(), load("mqtt")["outage_test"]
    flags = c["vehicles"]                    # one fault_seen_change per vehicle
    assert_exactly_once(r, c["events_online"] + c["events_during_outage"] + 2 * c["events_after"] + flags)
    assert r["steps"]["outage"]["queued"] == c["events_during_outage"]
    assert r["steps"]["outage"]["delivered_during_outage"] == 0
    assert r["result"]["duplicates_ignored"] == r["steps"]["lost_acknowledgement"]["messages_sent_twice"] == 20

    m = r["metrics"]                         # what Prometheus recorded meanwhile
    depth = m["outbox_depth"]
    assert depth["during_outage"] == sorted(depth["during_outage"]) and len(set(depth["during_outage"])) >= 4, depth
    assert depth["peak"] == depth["during_outage"][-1] == depth["queued_in_outbox"] == c["events_during_outage"]
    assert depth["after_recovery"] == 0
    assert all(x["recorded"] == x["expected"] for x in m["counters"]), m["counters"]
    got = {x["metric"]: x["recorded"] for x in m["counters"]}
    assert got["voltguard_events_stored_total"] == r["result"]["events_stored"]
    assert got["voltguard_duplicates_ignored_total"] == 20
    assert got["voltguard_publish_failures_total"] >= 2 and got["voltguard_publish_retries_total"] >= 20
    assert m["seconds_since_last_publish_during_outage"] >= c["outage_s"] - 1
    assert m["matches"]


def test_broker_kill_loses_no_acknowledged_event():
    r, c = outage.run_broker_kill(), load("mqtt")["broker_kill_test"]
    assert r["steps"]["acknowledged_but_lost"] == 0, r
    assert_exactly_once(r, c["rounds"] * c["events_per_round"] + c["vehicles"])
    assert r["steps"]["kills_confirmed_by_exit_code_137"] == c["rounds"]
    assert r["steps"]["consumer_running_during_kills"] is False

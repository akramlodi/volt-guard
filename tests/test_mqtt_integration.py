"""These need Docker. Skipped when it is absent; deselect with `-m "not docker"`."""
import pytest

from voltguard import outage, stack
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


def test_outage_stores_every_event_exactly_once_and_in_order():
    r, c = outage.run_outage(), load("mqtt")["outage_test"]
    flags = c["vehicles"]                    # one fault_seen_change per vehicle
    assert_exactly_once(r, c["events_online"] + c["events_during_outage"] + 2 * c["events_after"] + flags)
    assert r["steps"]["outage"]["queued"] == c["events_during_outage"]
    assert r["steps"]["outage"]["delivered_during_outage"] == 0
    assert r["result"]["duplicates_ignored"] == r["steps"]["lost_acknowledgement"]["messages_sent_twice"] == 20


def test_broker_kill_loses_no_acknowledged_event():
    r, c = outage.run_broker_kill(), load("mqtt")["broker_kill_test"]
    assert r["steps"]["acknowledged_but_lost"] == 0, r
    assert_exactly_once(r, c["rounds"] * c["events_per_round"] + c["vehicles"])
    assert r["steps"]["kills_confirmed_by_exit_code_137"] == c["rounds"]
    assert r["steps"]["consumer_running_during_kills"] is False

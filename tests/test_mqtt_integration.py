"""Needs Docker. Skipped when it is absent; deselect with `-m "not docker"`."""
import pytest

from voltguard import broker, outage


@pytest.mark.docker
def test_events_survive_a_broker_outage_exactly_once_and_in_order():
    if not broker.available():
        pytest.skip("Docker is not running or Compose is missing")
    r = outage.run()
    assert r["passed"], r
    assert r["steps"]["outage"]["delivered_during_outage"] == 0
    assert r["steps"]["outage"]["queued"] >= 300 and r["steps"]["outage"]["attempts_on_oldest_message"] >= 2
    assert r["steps"]["lost_acknowledgement"]["duplicates_ignored"] >= 20

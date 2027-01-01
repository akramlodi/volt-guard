import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import make_samples
from hypothesis import given, settings, strategies as st

import voltguard
from voltguard import replay
from voltguard.config import load
from voltguard.engine import CanListener, DiagnosticEngine
from voltguard.rules import MONITOR, NORMAL, SERVICE, UNAVAILABLE, StateMachine
from voltguard.store import EventStore

SM = load("rules")["state_machine"]


class FakeScorer:
    """Models that always return the same score."""
    thresholds = {"xgboost": 0.5, "cnn_int8": 0.5}

    def __init__(self, score):
        self.value = score

    def score(self, X, C, names):
        return {n: np.array([self.value]) for n in names}


def drive(samples, score=0.0, events=None):
    e = DiagnosticEngine(FakeScorer(score), (events if events is not None else []).append)
    e.session_start(0.0, 0)
    for i, x in enumerate(samples):
        e.sample(i * 10.0, x)
    return e


def uniform_pack(n):
    x = make_samples(n)
    x[:, 6:] = 3.3                   # no cell stands out, so no evidence rule can fire
    return x


def test_model_alone_never_alerts():
    events = []
    e = drive(uniform_pack(6000), score=1.0, events=events)
    assert e.last_window["models_agree"] and not e.last_window["confirmed"]
    assert e.sm.state == NORMAL and events == []


def test_evidence_plus_models_escalates_then_clears():
    events = []
    e = drive(make_samples(1200, bad_cell=7, resistance=0.0015), score=1.0, events=events)
    assert [x["detail"]["to"] for x in events] == [MONITOR, SERVICE]
    assert events[0]["detail"]["cell"] == 8
    for i, x in enumerate(uniform_pack((SM["clear_windows"] + 3) * 30)):
        e.sample(12000 + i * 10.0, x)
    assert e.sm.state == NORMAL


def test_hard_limit_overrides_models_that_say_normal():
    x = uniform_pack(30)
    x[10:13, 9] = 4.2
    events = []
    assert drive(x, score=0.0, events=events).sm.state == SERVICE
    assert events[0]["kind"] == "hard_limit" and events[0]["detail"]["rule"] == "cell_overvoltage"


def test_short_spike_does_not_trip_hard_limit():
    x = uniform_pack(30)
    x[10:12, 9] = 4.2
    assert drive(x).sm.state == NORMAL


def test_silence_and_recovery():
    e = drive(uniform_pack(20))
    e.tick(190 + 61)
    assert e.sm.state == UNAVAILABLE
    for i in range(6):
        e.sample(300 + i * 10.0, uniform_pack(1)[0])
    assert e.sm.state == NORMAL


def test_key_off_silence_is_not_a_fault():
    e = drive(uniform_pack(20))
    e.session_end(200)
    e.tick(1e6)
    assert e.sm.state == NORMAL


def test_out_of_range_values_become_data_unavailable_not_a_fault():
    x = uniform_pack(30)
    x[10:, 9] = 0.0
    e = drive(x)
    assert e.sm.state == UNAVAILABLE and e.rejected == 20


def test_hard_limit_stays_visible_when_data_is_lost():
    x = uniform_pack(20)
    x[10:13, 9] = 4.2
    e = drive(x)
    e.tick(1000)
    assert not e.sm.data_ok and e.sm.state == SERVICE


@settings(max_examples=200)
@given(st.lists(st.tuples(st.booleans(), st.integers(0, 3)), max_size=200))
def test_state_machine_invariants(steps):
    sm = StateMachine()
    for confirmed, cell in steps:
        before = sm.state
        sm.window(confirmed, cell)
        assert sm.state in (NORMAL, MONITOR, SERVICE)
        if not confirmed:            # an unconfirmed window can never escalate
            order = [NORMAL, MONITOR, SERVICE]
            assert order.index(sm.state) <= order.index(before)
    if sum(c for c, _ in steps) < SM["monitor_windows"]:
        assert sm.state == NORMAL


def test_can_path_matches_direct_path_and_survives_loss():
    x = make_samples(900, bad_cell=3, resistance=0.0015)
    direct = []
    drive(x, 1.0, direct)

    def over_can(channel, fault=None):
        events = []
        e = DiagnosticEngine(FakeScorer(1.0), events.append)
        bus, rep = replay.open_bus(channel), replay.Replayer(channel, fault=fault)
        listener = CanListener(bus, e)
        try:
            for _ in rep.run([("discharge", x)]):
                listener.drain()
        finally:
            rep.close(); bus.shutdown()
        return events, e
    events, _ = over_can("t-same")
    assert [(a["t"], a["detail"]["to"]) for a in events] == [(a["t"], a["detail"]["to"]) for a in direct]
    lossy, e = over_can("t-loss", lambda s, i, f: f[1:] if i % 50 == 0 else f)
    assert lossy[-1]["state"] == SERVICE and e.sm.data_ok
    blackout, _ = over_can("t-dark", lambda s, i, f: [] if 100 <= i < 200 else f)
    assert UNAVAILABLE in [b["detail"].get("to") for b in blackout]


def test_only_the_replayer_can_transmit():
    for f in Path(voltguard.__file__).parent.glob("*.py"):
        sends = [n for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.Attribute)
                 and n.attr in ("send", "send_periodic")]
        assert not sends or f.name == "replay.py", f.name


def event(state, t=1.0, kind="state_change"):
    return {"t": t, "session": 0, "kind": kind, "state": state, "detail": {"to": state}}


def test_fault_seen_persists_after_the_live_alert_clears(tmp_path):
    store = EventStore(tmp_path / "a.db")
    e = DiagnosticEngine(FakeScorer(1.0), lambda ev: store.add_event("vin_1", ev))
    e.session_start(0.0, 0)
    x = np.vstack([make_samples(1200, bad_cell=7, resistance=0.0015), uniform_pack((SM["clear_windows"] + 3) * 30)])
    for i, row in enumerate(x):
        e.sample(i * 10.0, row)
    assert e.sm.state == NORMAL and store.events("vin_1")[0]["state"] == NORMAL
    f = store.fault_seen()["vin_1"]
    assert (f["first_state"], f["worst_state"], f["first_detail"]["cell"]) == (MONITOR, SERVICE, 8)


def test_fault_seen_survives_a_killed_process(tmp_path):
    db = tmp_path / "a.db"
    code = f"""
import os, signal
from voltguard.store import EventStore
s = EventStore({str(db)!r})
s.add_event("vin_1", {event(SERVICE)!r})
s.add_event("vin_1", {event(NORMAL, 2.0)!r})
os.kill(os.getpid(), signal.SIGKILL)
"""
    p = subprocess.run([sys.executable, "-c", code], cwd=Path(voltguard.__file__).parents[1])
    assert p.returncode == -9
    s = EventStore(db)
    assert s.fault_seen()["vin_1"]["worst_state"] == SERVICE and not s.fault_seen()["vin_1"]["this_run"]
    assert s.events("vin_1") == [] and len(s.events("vin_1", all_runs=True)) == 2


def test_fault_seen_is_never_set_without_an_alert(tmp_path):
    s = EventStore(tmp_path / "a.db")
    s.add_event("vin_2", event(UNAVAILABLE))
    s.add_event("vin_2", event(NORMAL))
    s.add_event("vin_3", event(MONITOR))
    assert set(s.fault_seen()) == {"vin_3"}      # nothing for vin_2 or the silent vin_1


def test_fault_seen_keeps_the_first_event_and_the_worst_state(tmp_path):
    s = EventStore(tmp_path / "a.db")
    for state, t in ((MONITOR, 1.0), (SERVICE, 2.0), (NORMAL, 3.0), (MONITOR, 4.0)):
        s.add_event("vin_1", event(state, t))
    f = s.fault_seen()["vin_1"]
    assert (f["first_t"], f["first_state"], f["worst_state"]) == (1.0, MONITOR, SERVICE)


def test_hard_limit_sets_fault_seen(tmp_path):
    s = EventStore(tmp_path / "a.db")
    s.add_event("vin_1", event(SERVICE, kind="hard_limit"))
    assert s.fault_seen()["vin_1"]["first_state"] == SERVICE


def test_store_round_trip(tmp_path):
    s = EventStore(tmp_path / "a.db")
    e = {"t": 1.0, "session": 0, "kind": "state_change", "state": MONITOR, "detail": {"to": MONITOR}}
    s.add_event("vin_1", e)
    s.add_window("vin_1", {"t": 1.0, "session": 0, "scores": {"xgboost": .5}, "evidence": [], "confirmed": False, "cell": 2})
    assert s.windows()[0]["scores"] == {"xgboost": .5}
    s.close()
    s = EventStore(tmp_path / "a.db")
    assert s.events("vin_1", all_runs=True)[0]["detail"] == {"to": MONITOR} and s.events("vin_2", all_runs=True) == []

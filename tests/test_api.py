import time

import pytest
from conftest import needs_data
from fastapi.testclient import TestClient

from voltguard.api import create_app
from voltguard.config import path
from voltguard.models import Scorer
from voltguard.rules import NORMAL, SERVICE, UNAVAILABLE
from voltguard.service import MonitorService
from voltguard.store import EventStore

pytestmark = [needs_data, pytest.mark.skipif(not (path("artifacts_dir") / "thresholds.json").exists(),
                                             reason="run `python -m voltguard train` first")]


def wait(cond, seconds=30):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_replay_reaches_the_api(tmp_path):
    items = [{"vin": "vin_41", "class": "high_resistance"},
             {"vin": "vin_111", "class": "normal", "dropout": {"session": 0, "from": 20, "to": 60}}]
    svc = MonitorService(Scorer(), EventStore(tmp_path / "e.db"), items, speedup=1e9)
    with TestClient(create_app(svc)) as c:
        assert wait(lambda: c.get("/api/vehicles/vin_41").json()["state"] == SERVICE)
        assert wait(lambda: len(c.get("/api/events?vin=vin_111").json()) >= 2)
        first = c.get("/api/events?vin=vin_111").json()[::-1][:2]
        assert [e["detail"]["to"] for e in first] == [UNAVAILABLE, NORMAL]
        d = c.get("/api/vehicles/vin_41").json()
        assert len(d["cells_mv"]) == 28 and set(d["last_window"]["scores"]) == {"xgboost", "isolation_forest", "cnn_int8"}
        assert d["fault_seen"] is True and d["fault_seen_detail"]["worst_state"] == SERVICE
        flags = {v["vin"]: v["fault_seen"] for v in c.get("/api/vehicles").json()}
        assert flags["vin_41"] is True and flags["vin_111"] is False
        assert set(c.get("/api/fault-seen").json()) == {"vin_41"}
        assert c.get("/api/windows?vin=vin_41&limit=5").json()[0]["scores"]
        assert c.get("/api/vehicles/nope").status_code == 404
        assert c.get("/api/events?limit=0").status_code == 422
        assert "VoltGuard" in c.get("/").text and "model_metrics" in c.get("/api/results").json()


def test_api_reports_fault_seen_after_restart_while_live_state_is_normal(tmp_path):
    db = tmp_path / "e.db"
    s = EventStore(db)
    s.add_event("vin_111", {"t": 9.0, "session": 0, "kind": "state_change", "state": SERVICE, "detail": {"to": SERVICE}})
    s.close()
    svc = MonitorService(Scorer(), EventStore(db), [{"vin": "vin_111", "class": "normal"}], speedup=10)
    with TestClient(create_app(svc)) as c:
        d = c.get("/api/vehicles/vin_111").json()
        assert d["state"] == NORMAL and d["fault_seen"] is True and d["fault_seen_detail"]["this_run"] is False
        assert c.get("/api/events?vin=vin_111").json() == []
        assert len(c.get("/api/events?vin=vin_111&all_runs=true").json()) == 1


def test_api_is_read_only(tmp_path):
    app = create_app(MonitorService(Scorer(), EventStore(tmp_path / "e.db"), [{"vin": "vin_41", "class": "x"}]))
    for methods in app.openapi()["paths"].values():
        assert set(methods) == {"get"}

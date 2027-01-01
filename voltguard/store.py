"""Local SQLite event store.

One database is kept across restarts. Each start of the program is a new run, so
replays of the same vehicle do not mix. Fault-seen flags are per vehicle and span
all runs. They are written in the same transaction as the event that causes them,
and nothing in this codebase clears them.

State changes and newly set flags are also queued for MQTT in that transaction, so
an event is never stored without its message or the other way round.
"""
import json
import sqlite3
import threading
from pathlib import Path

from . import outbox
from .rules import MONITOR, SERVICE, UNAVAILABLE

_SEVERITY = {MONITOR: 1, SERVICE: 2}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS fault_seen (
  vehicle TEXT PRIMARY KEY, first_run INTEGER NOT NULL, first_t REAL NOT NULL, first_state TEXT NOT NULL,
  worst_state TEXT NOT NULL, first_detail TEXT NOT NULL, recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY, run INTEGER NOT NULL, vehicle TEXT NOT NULL, t REAL NOT NULL, session INTEGER,
  kind TEXT NOT NULL, state TEXT NOT NULL, detail TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS windows (
  id INTEGER PRIMARY KEY, run INTEGER NOT NULL, vehicle TEXT NOT NULL, t REAL NOT NULL, session INTEGER,
  scores TEXT NOT NULL, evidence TEXT NOT NULL, confirmed INTEGER NOT NULL, cell INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS events_vehicle ON events(run, vehicle, id);
CREATE INDEX IF NOT EXISTS windows_vehicle ON windows(run, vehicle, id);
"""


class EventStore:
    def __init__(self, file):
        if str(file) != ":memory:":
            Path(file).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(file), check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(_SCHEMA + outbox.SCHEMA)
        self.run = self.db.execute("INSERT INTO runs DEFAULT VALUES").lastrowid

    def add_event(self, vehicle, e, score=None):
        """`score` is the latest anomaly score, if any. It is only used in the MQTT payload."""
        detail = json.dumps(e["detail"])
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self.db.execute("INSERT INTO events(run,vehicle,t,session,kind,state,detail) VALUES(?,?,?,?,?,?,?)",
                                (self.run, vehicle, e["t"], e["session"], e["kind"], e["state"], detail))
                newly_flagged = e["state"] in _SEVERITY and self._flag(vehicle, e, detail)
                kinds = ["state_change"] if e["kind"] == "state_change" else []
                kinds += ["fault_seen_change"] if newly_flagged else []
                if kinds:
                    seen = self.db.execute("SELECT 1 FROM fault_seen WHERE vehicle=?", (vehicle,)).fetchone()
                    for kind in kinds:
                        outbox.enqueue(self.db, vehicle, kind, state=e["state"], sim_time_s=e["t"],
                                       anomaly_score=None if e["state"] == UNAVAILABLE else score,
                                       fault_seen=seen is not None, suspected_cell=e["detail"].get("cell"))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def _flag(self, vehicle, e, detail) -> bool:
        """Set the flag once; afterwards only worst_state can rise. True if newly set."""
        old = self.db.execute("SELECT worst_state FROM fault_seen WHERE vehicle=?", (vehicle,)).fetchone()
        if old is None:
            self.db.execute("INSERT INTO fault_seen(vehicle,first_run,first_t,first_state,worst_state,first_detail) "
                            "VALUES(?,?,?,?,?,?)", (vehicle, self.run, e["t"], e["state"], e["state"], detail))
        elif _SEVERITY[e["state"]] > _SEVERITY[old["worst_state"]]:
            self.db.execute("UPDATE fault_seen SET worst_state=? WHERE vehicle=?", (e["state"], vehicle))
        return old is None

    def fault_seen(self) -> dict:
        """{vehicle: details} for every vehicle that has ever had a Monitor or Service event."""
        with self.lock:
            rows = self.db.execute("SELECT * FROM fault_seen ORDER BY vehicle").fetchall()
        return {r["vehicle"]: {**{k: r[k] for k in r.keys() if k not in ("vehicle", "first_detail")},
                               "first_detail": json.loads(r["first_detail"]),
                               "this_run": r["first_run"] == self.run} for r in rows}

    def add_window(self, vehicle, w):
        with self.lock:
            self.db.execute(
                "INSERT INTO windows(run,vehicle,t,session,scores,evidence,confirmed,cell) VALUES(?,?,?,?,?,?,?,?)",
                (self.run, vehicle, w["t"], w["session"], json.dumps(w["scores"]), json.dumps(w["evidence"]),
                 w["confirmed"], w["cell"]))

    def _latest(self, table, vehicle, limit, json_cols, all_runs=False):
        cond = {} if all_runs else {"run": self.run}
        cond |= {"vehicle": vehicle} if vehicle else {}
        where = "WHERE " + " AND ".join(f"{k}=?" for k in cond) if cond else ""
        with self.lock:
            rows = self.db.execute(f"SELECT * FROM {table} {where} ORDER BY id DESC LIMIT ?",
                                   (*cond.values(), limit)).fetchall()
        return [{k: json.loads(r[k]) if k in json_cols else r[k] for k in r.keys()} for r in rows]

    def events(self, vehicle=None, limit=100, all_runs=False):
        return self._latest("events", vehicle, limit, {"detail"}, all_runs)

    def windows(self, vehicle=None, limit=300):
        return self._latest("windows", vehicle, limit, {"scores", "evidence"})

    def close(self):
        with self.lock:
            self.db.close()

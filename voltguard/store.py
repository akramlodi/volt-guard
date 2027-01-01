"""Local SQLite event store."""
import json
import sqlite3
import threading
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY, vehicle TEXT NOT NULL, t REAL NOT NULL, session INTEGER,
  kind TEXT NOT NULL, state TEXT NOT NULL, detail TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS windows (
  id INTEGER PRIMARY KEY, vehicle TEXT NOT NULL, t REAL NOT NULL, session INTEGER,
  scores TEXT NOT NULL, evidence TEXT NOT NULL, confirmed INTEGER NOT NULL, cell INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS events_vehicle ON events(vehicle, id);
CREATE INDEX IF NOT EXISTS windows_vehicle ON windows(vehicle, id);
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
        self.db.executescript(_SCHEMA)

    def add_event(self, vehicle, e):
        with self.lock:
            self.db.execute("INSERT INTO events(vehicle,t,session,kind,state,detail) VALUES(?,?,?,?,?,?)",
                            (vehicle, e["t"], e["session"], e["kind"], e["state"], json.dumps(e["detail"])))

    def add_window(self, vehicle, w):
        with self.lock:
            self.db.execute(
                "INSERT INTO windows(vehicle,t,session,scores,evidence,confirmed,cell) VALUES(?,?,?,?,?,?,?)",
                (vehicle, w["t"], w["session"], json.dumps(w["scores"]), json.dumps(w["evidence"]),
                 w["confirmed"], w["cell"]))

    def _latest(self, table, vehicle, limit, json_cols):
        where, args = ("WHERE vehicle=?", [vehicle]) if vehicle else ("", [])
        with self.lock:
            rows = self.db.execute(f"SELECT * FROM {table} {where} ORDER BY id DESC LIMIT ?",
                                   (*args, limit)).fetchall()
        return [{k: json.loads(r[k]) if k in json_cols else r[k] for k in r.keys()} for r in rows]

    def events(self, vehicle=None, limit=100):
        return self._latest("events", vehicle, limit, {"detail"})

    def windows(self, vehicle=None, limit=300):
        return self._latest("windows", vehicle, limit, {"scores", "evidence"})

    def close(self):
        with self.lock:
            self.db.close()

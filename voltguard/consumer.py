"""Minimal cloud consumer: stores each event once in its own SQLite database."""
import signal
import sqlite3
from pathlib import Path

from . import payload
from .config import ROOT, load

_COLUMNS = tuple(payload.FIELDS)
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS events (
  arrival INTEGER PRIMARY KEY AUTOINCREMENT, {', '.join(c + (' TEXT NOT NULL UNIQUE' if c == 'event_id' else '') for c in _COLUMNS)},
  received_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
CREATE TABLE IF NOT EXISTS rejected (
  id INTEGER PRIMARY KEY, topic TEXT NOT NULL, body BLOB NOT NULL, reason TEXT NOT NULL,
  received_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL);
INSERT OR IGNORE INTO counters VALUES ('duplicates', 0);
"""


class CloudStore:
    def __init__(self, file):
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(file), timeout=10, isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")      # we acknowledge after this commit
        self.db.executescript(_SCHEMA)

    def handle(self, topic: str, body: bytes) -> str:
        """Store one message. Returns 'stored', 'duplicate' or 'rejected'."""
        try:
            p = payload.parse(body)
            if topic != payload.topic(p["vehicle_id"]):
                raise payload.PayloadError("vehicle_id does not match the topic")
        except payload.PayloadError as e:
            self.db.execute("INSERT INTO rejected(topic,body,reason) VALUES(?,?,?)", (topic, body, str(e)))
            return "rejected"
        n = self.db.execute(
            f"INSERT INTO events({','.join(_COLUMNS)}) VALUES({','.join('?' * len(_COLUMNS))}) "
            "ON CONFLICT(event_id) DO NOTHING", [p[c] for c in _COLUMNS]).rowcount
        if n:
            return "stored"
        self.db.execute("UPDATE counters SET value=value+1 WHERE name='duplicates'")
        return "duplicate"

    def events(self) -> list:
        """All events in order of arrival."""
        return [dict(r) for r in self.db.execute("SELECT * FROM events ORDER BY arrival")]

    def counts(self) -> dict:
        q = lambda s: self.db.execute(s).fetchone()[0]
        return {"stored": q("SELECT COUNT(*) FROM events"), "rejected": q("SELECT COUNT(*) FROM rejected"),
                "duplicates": q("SELECT value FROM counters WHERE name='duplicates'")}

    def close(self):
        self.db.close()


def main(db=None, port=None) -> None:
    import paho.mqtt.client as mqtt
    cfg = load("mqtt")
    store = CloudStore(db or ROOT / cfg["consumer"]["database"])
    # A persistent session: the broker keeps queueing QoS 1 messages while we are away.
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cfg["consumer"]["client_id"], clean_session=False,
                    protocol=mqtt.MQTTv311, manual_ack=True)
    c.reconnect_delay_set(cfg["backoff"]["initial_s"], cfg["backoff"]["max_s"])

    def on_connect(client, userdata, flags, reason, props):
        if not reason.is_failure:
            client.subscribe(payload.topic("+"), qos=1)

    def on_message(client, userdata, m):
        result = store.handle(m.topic, m.payload)
        client.ack(m.mid, m.qos)             # only after the commit
        if result == "rejected":
            print(f"rejected a message on {m.topic}", flush=True)
    c.on_connect, c.on_message = on_connect, on_message
    c.on_subscribe = lambda *a: print("subscribed", flush=True)
    c.on_disconnect = lambda *a: print("disconnected", flush=True)
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: c.disconnect())
    c.connect_async(cfg["host"], port or cfg["port"], keepalive=cfg["keepalive_s"])
    c.loop_forever(retry_first_connection=True)
    store.close()

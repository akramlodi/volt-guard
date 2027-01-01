"""SQLite outbox: messages wait here until the broker acknowledges them."""
import json
import sqlite3

from . import payload

SCHEMA = """
CREATE TABLE IF NOT EXISTS outbox (
  id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL UNIQUE, vehicle TEXT NOT NULL,
  sequence INTEGER NOT NULL, payload TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, sent_at TEXT,
  UNIQUE(vehicle, sequence));
CREATE INDEX IF NOT EXISTS outbox_pending ON outbox(id) WHERE sent_at IS NULL;
"""


def enqueue(db, vehicle, event_type, **fields) -> dict:
    """Queue one message. Call inside the transaction that stores the event."""
    seq = db.execute("SELECT COALESCE(MAX(sequence), 0) + 1 FROM outbox WHERE vehicle=?", (vehicle,)).fetchone()[0]
    p = payload.build(vehicle, seq, event_type, **fields)
    db.execute("INSERT INTO outbox(event_id,vehicle,sequence,payload) VALUES(?,?,?,?)",
               (p["event_id"], vehicle, seq, json.dumps(p)))
    return p


class Outbox:
    """The publisher's view of the queue. Opened from its own process."""

    def __init__(self, file):
        self.db = sqlite3.connect(str(file), timeout=10, isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def next(self):
        """Oldest unsent message, or None."""
        return self.db.execute("SELECT * FROM outbox WHERE sent_at IS NULL ORDER BY id LIMIT 1").fetchone()

    def attempt(self, row_id):
        self.db.execute("UPDATE outbox SET attempts=attempts+1 WHERE id=?", (row_id,))

    def mark_sent(self, row_id):
        self.db.execute("UPDATE outbox SET sent_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?", (row_id,))

    def depth(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM outbox WHERE sent_at IS NULL").fetchone()[0]

    def last_sent(self):
        """UTC time of the newest acknowledged message, or None."""
        return self.db.execute("SELECT MAX(sent_at) FROM outbox").fetchone()[0]

    def counts(self) -> dict:
        total, sent, most = self.db.execute(
            "SELECT COUNT(*), COUNT(sent_at), COALESCE(MAX(attempts), 0) FROM outbox").fetchone()
        return {"total": total, "sent": sent, "pending": total - sent, "max_attempts": most}

    def close(self):
        self.db.close()

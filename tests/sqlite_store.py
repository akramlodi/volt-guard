"""SQLite stand-in for PostgresStore, so consumer logic can be tested without Docker.

It runs the real INSERT and the real sequence report text. Only the placeholders and
the column types differ.
"""
import sqlite3

from voltguard import cloud


class SqliteStore:
    def __init__(self, file=":memory:"):
        self.db = sqlite3.connect(str(file), isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute(f"CREATE TABLE IF NOT EXISTS events ({', '.join(cloud.COLUMNS)}, "
                        "received_at INTEGER DEFAULT NULL, PRIMARY KEY (event_id), UNIQUE (vehicle_id, sequence))")

    def insert(self, p):
        try:
            n = self.db.execute(cloud.INSERT.replace("%s", "?"), [p[f] for f in cloud.COLUMNS.values()]).rowcount
        except sqlite3.IntegrityError as e:
            raise cloud.SequenceConflict(str(e)) from e
        self.db.execute("UPDATE events SET received_at=rowid WHERE received_at IS NULL")
        return n == 1

    def sequence_report(self):
        return [dict(r) for r in self.db.execute(cloud.SEQUENCE_REPORT)]

    def rows(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM events ORDER BY received_at")]

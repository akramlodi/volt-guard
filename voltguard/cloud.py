"""PostgreSQL event store for the cloud side, with plain SQL migrations."""
import os
from datetime import timezone

import psycopg

from .config import ROOT, load

MIGRATIONS = ROOT / "migrations"
SEQUENCE_REPORT = (ROOT / "queries" / "sequence_report.sql").read_text()
# Table column -> payload field.
COLUMNS = {"event_id": "event_id", "vehicle_id": "vehicle_id", "sequence": "sequence", "event_time": "timestamp",
           "event_type": "event_type", "state": "state", "score": "anomaly_score", "fault_seen": "fault_seen",
           "suspected_cell": "suspected_cell", "schema_version": "schema_version", "sim_time_s": "sim_time_s"}
INSERT = (f"INSERT INTO events ({', '.join(COLUMNS)}) VALUES ({', '.join(['%s'] * len(COLUMNS))}) "
          "ON CONFLICT (event_id) DO NOTHING")


class SequenceConflict(Exception):
    """A different event already holds this vehicle's sequence number."""


def dsn(port=None) -> str:
    c = load("cloud")
    if port is None and (env := os.environ.get("VOLTGUARD_PG_DSN")):
        return env
    return psycopg.conninfo.make_conninfo(
        host=c["host"], port=port or c["port"], dbname=c["dbname"], user=c["user"], password=c["password"],
        connect_timeout=c["connect_timeout"], options=f"-c statement_timeout={c['statement_timeout_s'] * 1000}")


def migrate(db, last=None) -> list:
    """Apply new migrations/NNN_*.sql files in order, each in its own transaction.

    `last` stops after that file. Only tests of a later migration use it.
    """
    done = []
    with db.transaction():
        db.execute("SELECT pg_advisory_xact_lock(7355608)")      # one migrator at a time
        db.execute("CREATE TABLE IF NOT EXISTS schema_migrations "
                   "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())")
        applied = {r[0] for r in db.execute("SELECT name FROM schema_migrations")}
        for f in sorted(MIGRATIONS.glob("[0-9]*.sql")):
            if last and f.name > last:
                break
            if f.name not in applied:
                with db.transaction():
                    db.execute(f.read_text())
                    db.execute("INSERT INTO schema_migrations(name) VALUES (%s)", (f.name,))
                done.append(f.name)
    return done


class PostgresStore:
    def __init__(self, conninfo=None):
        self.db = psycopg.connect(conninfo or dsn(), autocommit=True)
        migrate(self.db)

    def insert(self, p: dict) -> bool:
        """Commit one event. False if this event_id is already stored."""
        try:
            return self.db.execute(INSERT, [p[f] for f in COLUMNS.values()]).rowcount == 1
        except psycopg.errors.UniqueViolation as e:
            raise SequenceConflict(f"{p['vehicle_id']} sequence {p['sequence']}") from e

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def events(self) -> list:
        """All events as payload fields, in order of arrival."""
        rows = self.db.execute(f"SELECT {', '.join(COLUMNS)} FROM events ORDER BY received_at, vehicle_id, sequence").fetchall()
        out = [dict(zip(COLUMNS.values(), r)) for r in rows]
        for p in out:
            p["event_id"] = str(p["event_id"])
            p["timestamp"] = p["timestamp"].astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return out

    def sequence_report(self) -> list:
        cur = self.db.execute(SEQUENCE_REPORT)
        return [dict(zip([c.name for c in cur.description], r)) for r in cur]

    def close(self):
        self.db.close()


def sequences_ok(rows: list) -> bool:
    return not any(r["gaps"] or r["out_of_order"] for r in rows)


def report_sequences() -> dict:
    """Run the sequence report on the configured database and record the outcome."""
    from .dataset import write_result
    try:
        store = PostgresStore()
    except psycopg.OperationalError:
        out = {"database_reachable": False}
    else:
        rows = store.sequence_report()
        store.close()
        out = {"database_reachable": True, "ok": sequences_ok(rows), "vehicles": rows}
    write_result("sequence_report.json", out)
    return out

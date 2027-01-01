"""Broker outage test, shared by the integration test and `python -m voltguard outage`.

Uses the real publisher and consumer processes, a real Mosquitto container (its own
Compose project, volume and port) and the real event store. The events themselves
are synthetic state sequences, so no trained model is needed.
"""
import json
import signal
import socket
import subprocess
import sys
import tempfile
import time
from itertools import cycle
from pathlib import Path

from .broker import Broker, available
from .config import ROOT, load
from .consumer import CloudStore
from .dataset import write_result
from .outbox import Outbox
from .rules import MONITOR, NORMAL, SERVICE
from .store import EventStore


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(what, condition, timeout=60):
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > end:
            raise TimeoutError(f"timed out waiting for {what}")
        time.sleep(0.05)


class _Process:
    """One `python -m voltguard` command with its output in a file."""

    def __init__(self, folder, name, *args):
        self.args, self.log, self.p = args, Path(folder) / f"{name}.log", None

    def start(self):
        self.offset = self.log.stat().st_size if self.log.exists() else 0
        with open(self.log, "a") as f:
            self.p = subprocess.Popen([sys.executable, "-m", "voltguard", *self.args], cwd=ROOT, stdout=f, stderr=f)

    def says(self, text):
        """True if the current process has printed `text`."""
        if self.p.poll() is not None:
            raise RuntimeError(f"{self.args[0]} exited:\n{self.log.read_text()}")
        return text in self.log.read_text()[self.offset:]

    def end(self, sig=signal.SIGTERM):
        if self.p and self.p.poll() is None:
            self.p.send_signal(sig)
            self.p.wait(10)


def _emitter(store, vehicles):
    """emit() stores the next synthetic state change, vehicles taking turns."""
    names = [f"test_{i + 1}" for i in range(vehicles)]
    state, moves = dict.fromkeys(names, NORMAL), {NORMAL: MONITOR, MONITOR: SERVICE, SERVICE: NORMAL}
    order, clock = cycle(names), iter(range(10, 10 ** 9, 10))

    def emit():
        v = next(order)
        old, state[v] = state[v], moves[state[v]]
        detail = {"from": old, "to": state[v], "cause": "synthetic"} | ({"cell": 7} if state[v] != NORMAL else {})
        store.add_event(v, {"t": float(next(clock)), "session": 0, "kind": "state_change", "state": state[v],
                            "detail": detail}, score=0.9)
    return emit


def check(sent: list, received: list) -> dict:
    """Compare outbox payloads with what the consumer stored."""
    ids, by_vehicle = [r["event_id"] for r in received], {}
    for r in received:
        by_vehicle.setdefault(r["vehicle_id"], []).append(r["sequence"])
    want = {p["event_id"]: p for p in sent}
    return {"events_sent": len(sent), "events_stored": len(received),
            "missing": len(set(want) - set(ids)), "unexpected": len(set(ids) - set(want)),
            "stored_more_than_once": len(ids) - len(set(ids)),
            "altered": sum(any(r[k] != v for k, v in want[r["event_id"]].items()) for r in received if r["event_id"] in want),
            "vehicles_out_of_order": sum(s != list(range(1, len(s) + 1)) for s in by_vehicle.values())}


def passed(c: dict) -> bool:
    return c["events_sent"] == c["events_stored"] > 0 and not any(
        v for k, v in c.items() if k not in ("events_sent", "events_stored"))


def run() -> dict:
    cfg = load("mqtt")["outage_test"]
    port, steps = _free_port(), {}
    broker = Broker(project=f"voltguard-outage-{port}", port=port)
    with tempfile.TemporaryDirectory() as tmp:
        edge_db, cloud_db = Path(tmp) / "edge.db", Path(tmp) / "cloud.db"
        store, outbox, cloud = EventStore(edge_db), Outbox(edge_db), CloudStore(cloud_db)
        emit = _emitter(store, cfg["vehicles"])
        pub = _Process(tmp, "publish", "publish", "--db", str(edge_db), "--port", str(port))
        con = _Process(tmp, "consume", "consume", "--db", str(cloud_db), "--port", str(port))
        sent_all = lambda: outbox.counts()["pending"] == 0
        arrived = lambda: cloud.counts()["stored"] == outbox.counts()["total"]
        try:
            broker.up()
            con.start()
            _wait("the consumer to subscribe", lambda: con.says("subscribed"))
            pub.start()
            for _ in range(cfg["events_online"]):
                emit()
            _wait("online events", arrived)
            steps["online"] = {"stored_by_consumer": cloud.counts()["stored"]}

            broker.stop()
            down, n = time.monotonic(), cfg["events_during_outage"]
            for i in range(n):
                emit()
                if i == n // 2:              # the edge process also dies, hard, mid-outage
                    _wait("a failed attempt", lambda: pub.says("send failed"))
                    pub.end(signal.SIGKILL)
                    pub.start()
                time.sleep(max(0.0, down + cfg["outage_s"] * (i + 1) / n - time.monotonic()))
            _wait("the restarted publisher to fail", lambda: pub.says("send failed"))
            c = outbox.counts()
            steps["outage"] = {"seconds": round(time.monotonic() - down, 1), "queued": c["pending"],
                               "attempts_on_oldest_message": c["max_attempts"], "publisher_killed_and_restarted": True,
                               "delivered_during_outage": cloud.counts()["stored"] - steps["online"]["stored_by_consumer"]}
            broker.up()
            up = time.monotonic()
            _wait("the backlog to drain", lambda: sent_all() and arrived())
            steps["recovery"] = {"seconds_from_broker_ready_to_all_stored": round(time.monotonic() - up, 2)}

            con.end(signal.SIGKILL)
            for _ in range(cfg["events_after"]):
                emit()
            _wait("the broker to accept events without a consumer", sent_all)
            waiting = outbox.counts()["total"] - cloud.counts()["stored"]
            con.start()
            _wait("events queued for the consumer", arrived)
            steps["consumer_killed"] = {"events_held_by_broker": waiting}

            # As if the publisher died after PUBACK but before marking rows as sent.
            before = cloud.counts()["duplicates"]
            again = outbox.db.execute("UPDATE outbox SET sent_at=NULL WHERE id > (SELECT MAX(id) - 20 FROM outbox)").rowcount
            _wait("resent duplicates", lambda: sent_all() and cloud.counts()["duplicates"] >= before + again)
            steps["lost_acknowledgement"] = {"messages_sent_twice": again, "duplicates_ignored": cloud.counts()["duplicates"]}

            sent = [json.loads(r["payload"]) for r in outbox.db.execute("SELECT payload FROM outbox ORDER BY id")]
            received = [r | {"fault_seen": bool(r["fault_seen"])} for r in cloud.events()]
            result = check(sent, received) | {"rejected": cloud.counts()["rejected"]}
            return {"note": "Synthetic events through the real event store, publisher, broker and consumer. "
                            "Timings are indicative only: the broker runs in a local Linux VM.",
                    "broker": broker.version(), "vehicles": cfg["vehicles"], "steps": steps,
                    "result": result, "passed": passed(result)}
        finally:
            pub.end()
            con.end()
            for db in (store, outbox, cloud):
                db.close()
            broker.down(delete_data=True)    # only this test's own project


def main() -> None:
    if not available():
        raise SystemExit("Docker is not running or Compose is missing. See docs/mqtt.md.")
    r = run()
    write_result("mqtt_outage.json", r)
    print(json.dumps(r, indent=2))
    from .report import render
    render()
    if not r["passed"]:
        raise SystemExit("outage test FAILED")

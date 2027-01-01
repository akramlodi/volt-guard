"""Failure tests, shared by the integration tests and `python -m voltguard outage|broker-kill`.

They use the real edge store, publisher and consumer with real Mosquitto and PostgreSQL
containers, in a Compose project of their own with its own volumes and ports. The
events are synthetic state sequences, so no trained model is needed.
"""
import json
import random
import signal
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from itertools import cycle
from pathlib import Path

from . import cloud
from .config import ROOT, load
from .dataset import write_result
from .outbox import Outbox
from .publisher import MqttTransport, Publisher
from .rules import MONITOR, NORMAL, SERVICE
from .stack import Stack, available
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

    def count(self, text) -> int:
        """Lines starting with `text`, over every start of this process."""
        return sum(x.startswith(text) for x in self.log.read_text().splitlines()) if self.log.exists() else 0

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
    """Compare outbox payloads with what the consumer stored, in order of arrival."""
    ids, by_vehicle = [r["event_id"] for r in received], {}
    for r in received:
        by_vehicle.setdefault(r["vehicle_id"], []).append(r["sequence"])
    want = {p["event_id"]: p for p in sent}
    return {"events_sent": len(sent), "events_stored": len(received),
            "missing": len(set(want) - set(ids)), "unexpected": len(set(ids) - set(want)),
            "stored_more_than_once": len(ids) - len(set(ids)),
            "altered": sum(any(want[r["event_id"]][k] != v for k, v in r.items()) for r in received if r["event_id"] in want),
            "vehicles_out_of_order": sum(s != list(range(1, len(s) + 1)) for s in by_vehicle.values())}


def passed(c: dict) -> bool:
    """`duplicates_ignored` is informative; every other count except the totals must be zero."""
    return c["events_sent"] == c["events_stored"] > 0 and not any(
        v for k, v in c.items() if k not in ("events_sent", "events_stored", "duplicates_ignored"))


class _Scenario:
    """Containers, databases and processes for one test, removed afterwards."""

    def __init__(self, name, vehicles):
        self.mqtt_port, pg_port = _free_port(), _free_port()
        self.stack = Stack(f"voltguard-{name}-{self.mqtt_port}", self.mqtt_port, pg_port)
        self.conninfo, self.tmp = cloud.dsn(pg_port), tempfile.TemporaryDirectory()
        edge = Path(self.tmp.name) / "edge.db"
        self.store, self.outbox = EventStore(edge), Outbox(edge)
        self.emit = _emitter(self.store, vehicles)
        self.pub = _Process(self.tmp.name, "publish", "publish", "--db", str(edge), "--port", str(self.mqtt_port))
        self.con = _Process(self.tmp.name, "consume", "consume", "--db", self.conninfo, "--port", str(self.mqtt_port))
        self.cloud = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pub.end()
        self.con.end()
        for db in (self.store, self.outbox, self.cloud):
            if db:
                db.close()
        self.stack.destroy()                 # only this test's own project
        self.tmp.cleanup()

    def start(self):
        self.stack.up("mosquitto", "postgres")
        self.cloud = cloud.PostgresStore(self.conninfo)

    def sent_all(self):
        return self.outbox.counts()["pending"] == 0

    def arrived(self):
        return self.cloud.count() == self.outbox.counts()["total"]

    def result(self, steps) -> dict:
        sent = [json.loads(r["payload"]) for r in self.outbox.db.execute("SELECT payload FROM outbox ORDER BY id")]
        seq = self.cloud.sequence_report()
        r = check(sent, self.cloud.events()) | {
            "rejected": self.con.count("rejected "), "sequence_conflicts": self.con.count("conflict "),
            "sequence_gaps": sum(x["gaps"] for x in seq), "out_of_order_arrivals": sum(x["out_of_order"] for x in seq),
            "duplicates_ignored": self.con.count("duplicate ")}
        return {"note": "Synthetic events through the real edge store, publisher, broker, consumer and PostgreSQL. "
                        "Timings are indicative only: the containers run in a local Linux VM.",
                "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "broker": self.stack.broker_version(), "postgres": self.cloud.db.execute("SHOW server_version").fetchone()[0],
                "postgres_memory": self.stack.postgres_usage(), "steps": steps, "result": r,
                "sequence_report": seq, "passed": passed(r)}


def run_outage() -> dict:
    """Stop each part in turn while events keep coming."""
    cfg, steps = load("mqtt")["outage_test"], {}
    with _Scenario("outage", cfg["vehicles"]) as s:
        s.start()
        s.con.start()
        _wait("the consumer to subscribe", lambda: s.con.says("subscribed"))
        s.pub.start()
        for _ in range(cfg["events_online"]):
            s.emit()
        _wait("online events", s.arrived)
        steps["online"] = {"stored_by_consumer": s.cloud.count()}

        s.stack.stop("mosquitto")
        down, n = time.monotonic(), cfg["events_during_outage"]
        for i in range(n):
            s.emit()
            if i == n // 2:                  # the edge process also dies, hard, mid-outage
                _wait("a failed attempt", lambda: s.pub.says("send failed"))
                s.pub.end(signal.SIGKILL)
                s.pub.start()
            time.sleep(max(0.0, down + cfg["outage_s"] * (i + 1) / n - time.monotonic()))
        _wait("the restarted publisher to fail", lambda: s.pub.says("send failed"))
        c = s.outbox.counts()
        steps["outage"] = {"seconds": round(time.monotonic() - down, 1), "queued": c["pending"],
                           "attempts_on_oldest_message": c["max_attempts"], "publisher_killed_and_restarted": True,
                           "delivered_during_outage": s.cloud.count() - steps["online"]["stored_by_consumer"]}
        s.stack.up("mosquitto")
        up = time.monotonic()
        _wait("the backlog to drain", lambda: s.sent_all() and s.arrived())
        steps["recovery"] = {"seconds_from_broker_ready_to_all_stored": round(time.monotonic() - up, 2)}

        s.con.end(signal.SIGKILL)
        for _ in range(cfg["events_after"]):
            s.emit()
        _wait("the broker to accept events without a consumer", s.sent_all)
        waiting = s.outbox.counts()["total"] - s.cloud.count()
        s.con.start()
        _wait("events queued for the consumer", s.arrived)
        steps["consumer_killed"] = {"events_held_by_broker": waiting}

        before = s.cloud.count()
        s.cloud.close()
        s.stack.stop("postgres")
        for _ in range(cfg["events_after"]):
            s.emit()
        _wait("the broker to accept events without a database", s.sent_all)
        _wait("the consumer to notice", lambda: s.con.says("database unreachable"))
        s.stack.up("postgres")
        s.cloud = cloud.PostgresStore(s.conninfo)
        _wait("events held while the database was down", s.arrived)
        steps["database_stopped"] = {"events_sent_meanwhile": s.cloud.count() - before}

        # As if the publisher died after PUBACK but before marking rows as sent.
        duplicates = s.con.count("duplicate ")
        again = s.outbox.db.execute("UPDATE outbox SET sent_at=NULL WHERE id > (SELECT MAX(id) - 20 FROM outbox)").rowcount
        _wait("resent duplicates", lambda: s.sent_all() and s.con.count("duplicate ") >= duplicates + again)
        steps["lost_acknowledgement"] = {"messages_sent_twice": again}
        return s.result(steps)


class _Killer:
    """Sends SIGKILL to the broker from a waiting container, with almost no delay."""

    def __init__(self, stack, container):
        self.stack, self.id = stack, container
        pid = stack.docker("inspect", "-f", "{{.State.Pid}}", self.id)
        image = stack.docker("inspect", "-f", "{{.Config.Image}}", self.id)
        self.p = subprocess.Popen(["docker", "run", "--rm", "-i", "--pid=host", "--network=none", "--user=0", "--entrypoint=sh",
                                   image, "-c", f"echo ready; read x; kill -9 {pid}"],
                                  env=stack.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        if self.p.stdout.readline().strip() != "ready":
            raise RuntimeError("the kill helper did not start")

    def fire(self):
        self.p.stdin.write("\n")
        self.p.stdin.flush()

    def restart(self) -> int:
        """Wait for the broker to die, start it again and return its exit code."""
        self.p.communicate(timeout=30)
        code = int(self.stack.docker("wait", self.id))
        self.stack.docker("start", self.id)
        return code


def run_broker_kill() -> dict:
    """SIGKILL the broker as soon as it has confirmed events the consumer has not seen.

    The consumer does not run until the end, so each acknowledged event exists only
    in the broker (the outbox has already marked it as sent).
    """
    cfg = load("mqtt")["broker_kill_test"]
    rng, acked, codes, unacked = random.Random(cfg["seed"]), set(), [], 0
    with _Scenario("kill", cfg["vehicles"]) as s:
        s.start()
        broker = s.stack.container("mosquitto")
        transport = MqttTransport(load("mqtt")["host"], s.mqtt_port)
        p = Publisher(s.outbox, transport)

        def drain(killer=None, after=None):
            """Publish until the queue is empty or the broker is gone."""
            n = 0
            while not s.sent_all():
                if p.step():
                    return
                n += 1
                if killer and n == after:
                    killer.fire()
        for i in range(cfg["rounds"]):
            for _ in range(cfg["events_per_round"]):
                s.emit()
            killer, pending = _Killer(s.stack, broker), s.outbox.counts()["pending"]
            drain(killer, pending if i % 2 else rng.randint(1, pending - 1))
            codes.append(killer.restart())
            acked |= {r[0] for r in s.outbox.db.execute("SELECT event_id FROM outbox WHERE sent_at IS NOT NULL")}
            unacked += s.outbox.counts()["pending"] > 0
            transport.close()
            _wait("the restarted broker", lambda: _accepts(s.mqtt_port))
        _wait("the rest to be sent", lambda: drain() or s.sent_all())
        transport.close()
        s.con.start()
        try:
            _wait("the consumer to store everything", s.arrived, timeout=30)
        except TimeoutError:
            pass                             # loss is a result here, not a crash
        stored = {r["event_id"] for r in s.cloud.events()}
        steps = {"broker_kills": len(codes), "kills_confirmed_by_exit_code_137": codes.count(137),
                 "kills_mid_burst": unacked, "consumer_running_during_kills": False,
                 "acknowledged_before_a_kill": len(acked), "acknowledged_but_lost": len(acked - stored)}
        return s.result(steps)


def _accepts(port) -> bool:
    """True once the broker answers an MQTT connection."""
    t = MqttTransport(load("mqtt")["host"], port)
    try:
        t._connect()
        return True
    except OSError:
        return False
    finally:
        t.close()


def main(name: str) -> None:
    if not available():
        raise SystemExit("Docker is not running or Compose is missing. See docs/mqtt.md.")
    run, file = {"outage": (run_outage, "mqtt_outage.json"), "broker-kill": (run_broker_kill, "mqtt_broker_kill.json")}[name]
    r = run()
    write_result(file, r)
    print(json.dumps(r, indent=2))
    from .report import render
    render()
    if not r["passed"]:
        raise SystemExit(f"{name} test FAILED")

"""Failure tests, shared by the integration tests and `python -m voltguard outage|broker-kill`.

They use the real edge store, publisher and consumer with real Mosquitto and PostgreSQL
containers, in a Compose project of their own with its own volumes and ports. The
events are synthetic state sequences, so no trained model is needed. The outage test also
runs Prometheus and compares what it recorded with the databases and logs.
"""
import json
import random
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from itertools import cycle
from pathlib import Path

from . import cloud
from .config import ROOT, load, path
from .dataset import write_result
from .outbox import Outbox
from .prometheus import Prometheus, config_for
from .publisher import MqttTransport, Publisher
from .rules import MONITOR, NORMAL, SERVICE
from .stack import Stack, available
from .store import EventStore


def _free_ports(n) -> list:
    """n different free ports."""
    sockets = [socket.socket() for _ in range(n)]
    for s in sockets:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in sockets]
    for s in sockets:
        s.close()
    return ports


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
        self.mqtt_port, pg_port, prom_port, pub, con, self.edge_port = _free_ports(6)
        folder = path("artifacts_dir")       # inside the home folder, which the Docker VM can mount
        folder.mkdir(parents=True, exist_ok=True)
        self.conninfo, self.tmp = cloud.dsn(pg_port), tempfile.TemporaryDirectory(prefix="test-", dir=folder)
        config = Path(self.tmp.name) / "prometheus.yml"
        config.write_text(config_for({"edge": self.edge_port, "publisher": pub, "consumer": con},
                                     load("metrics")["outage_test"]["scrape_interval"]))
        self.stack = Stack(f"voltguard-{name}-{self.mqtt_port}", self.mqtt_port, pg_port, prom_port, config)
        self.prom = Prometheus(prom_port)
        edge = Path(self.tmp.name) / "edge.db"
        self.store, self.outbox = EventStore(edge), Outbox(edge)
        self.emit = _emitter(self.store, vehicles)
        self.pub = _Process(self.tmp.name, "publish", "publish", "--db", str(edge), "--port", str(self.mqtt_port), "--metrics-port", str(pub))
        self.con = _Process(self.tmp.name, "consume", "consume", "--db", self.conninfo, "--port", str(self.mqtt_port), "--metrics-port", str(con))
        # The real diagnostics service, with a database of its own so that the event counts stay known.
        self.serve = _Process(self.tmp.name, "serve", "serve", "--db", str(Path(self.tmp.name) / "serve.db"), "--port", str(self.edge_port))
        self.cloud = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pub.end()
        self.con.end()
        self.serve.end()
        for db in (self.store, self.outbox, self.cloud):
            if db:
                db.close()
        self.stack.destroy()                 # only this test's own project
        self.tmp.cleanup()

    def start(self, *extra):
        self.stack.up("mosquitto", "postgres", *extra)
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
                "postgres_memory": self.stack.memory("postgres"), "steps": steps, "result": r,
                "sequence_report": seq, "passed": passed(r)}


DEPTH = 'voltguard_outbox_depth{job="publisher"}'


class _Recorded:
    """Compares Prometheus with the outbox, the cloud database and the logs."""

    def __init__(self, s):
        self.s, self.resent = s, 0
        self.metrics = {                     # metric: (job, where the expected figure comes from, how to read it)
            "voltguard_publish_latency_seconds_count": ("publisher", "outbox: events sent, plus those sent twice",
                                                        lambda: s.outbox.counts()["sent"] + self.resent),
            "voltguard_publish_retries_total": ("publisher", "outbox: attempts after the first", lambda: s.outbox.db.execute(
                "SELECT COALESCE(SUM(attempts - 1), 0) FROM outbox WHERE attempts > 0").fetchone()[0]),
            "voltguard_publish_failures_total": ("publisher", "publisher log", lambda: s.pub.count("send failed")),
            "voltguard_events_stored_total": ("consumer", "PostgreSQL: rows", lambda: s.cloud.count()),
            "voltguard_duplicates_ignored_total": ("consumer", "consumer log", lambda: s.con.count("duplicate "))}

    def compare(self) -> list:
        return [{"metric": m, "recorded": int(self.s.prom.total(f'{m}{{job="{job}"}}')), "expected": read(), "expected_from": source}
                for m, (job, source, read) in self.metrics.items()]

    def caught_up(self) -> bool:
        return all(c["recorded"] == c["expected"] for c in self.compare())

    def settle(self, what):
        """A process's last counts are lost if it is killed before they are scraped."""
        _wait(f"Prometheus to record {what}", self.caught_up, timeout=20)

    def depth(self, n) -> bool:
        return self.s.prom.value(DEPTH) == n == self.s.outbox.depth()


def _edge_snapshot(s) -> dict:
    """What Prometheus recorded about the diagnostics service."""
    q, h = s.prom.value, "voltguard_inference_latency_seconds"
    with urllib.request.urlopen(f"http://127.0.0.1:{s.edge_port}/api/vehicles", timeout=5) as r:
        vehicles = json.load(r)
    return {"vehicles": len(vehicles), "replay_speedup": load("server")["speedup"],
            "deadline_ms": round(1000 * load("dataset")["sample_period_s"] / load("server")["speedup"], 2),
            "windows_scored": int(q(f'{h}_count{{job="edge"}}')),
            **{f"inference_p{p}_ms": round(1000 * q(f'histogram_quantile(0.{p}, {h}_bucket{{job="edge"}})'), 2) for p in (50, 95)},
            "missed_deadlines": int(q('voltguard_missed_deadlines_total{job="edge"}'))}


def run_outage() -> dict:
    """Stop each part in turn while events keep coming."""
    cfg, steps = load("mqtt")["outage_test"], {}
    with_edge = (path("artifacts_dir") / "thresholds.json").exists()      # the service needs trained models and data
    with _Scenario("outage", cfg["vehicles"]) as s:
        s.start("prometheus")
        rec = _Recorded(s)
        if with_edge:
            s.serve.start()
        s.con.start()
        _wait("the consumer to subscribe", lambda: s.con.says("subscribed"))
        s.pub.start()
        for _ in range(cfg["events_online"]):
            s.emit()
        _wait("online events", s.arrived)
        steps["online"] = {"stored_by_consumer": s.cloud.count()}

        rec.settle("the online events")
        _wait("Prometheus to record an empty outbox", lambda: rec.depth(0))

        s.stack.stop("mosquitto")
        down, down_at, n = time.monotonic(), s.prom.now(), cfg["events_during_outage"]
        for i in range(n):
            s.emit()
            if i == n // 2:                  # the edge process also dies, hard, mid-outage
                _wait("a failed attempt", lambda: s.pub.says("send failed"))
                rec.settle("the failures so far")
                s.pub.end(signal.SIGKILL)
                s.pub.start()
            time.sleep(max(0.0, down + cfg["outage_s"] * (i + 1) / n - time.monotonic()))
        _wait("the restarted publisher to fail", lambda: s.pub.says("send failed"))
        _wait("Prometheus to record the full outbox", lambda: rec.depth(n))
        since, c = s.prom.value('voltguard_seconds_since_last_publish{job="publisher"}'), s.outbox.counts()
        rising = [int(v) for t, v in s.prom.samples(DEPTH) if t >= down_at]
        steps["outage"] = {"seconds": round(time.monotonic() - down, 1), "queued": c["pending"],
                           "attempts_on_oldest_message": c["max_attempts"], "publisher_killed_and_restarted": True,
                           "delivered_during_outage": s.cloud.count() - steps["online"]["stored_by_consumer"]}
        s.stack.up("mosquitto")
        up = time.monotonic()
        _wait("the backlog to drain", lambda: s.sent_all() and s.arrived())
        steps["recovery"] = {"seconds_from_broker_ready_to_all_stored": round(time.monotonic() - up, 2)}
        _wait("Prometheus to record the empty outbox", lambda: rec.depth(0))
        recovered = int(s.prom.value(DEPTH))
        rec.settle("the recovery")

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
        rec.resent = again
        try:
            rec.settle("the final counts")
        except TimeoutError:
            pass                             # a mismatch is a result here, not a crash
        counters, q = rec.compare(), s.prom.value
        peak = int(max(v for _, v in s.prom.samples(DEPTH)))
        out = s.result(steps)
        out["metrics"] = {
            "prometheus": s.prom.version(), "prometheus_memory": s.stack.memory("prometheus"),
            "scrape_interval": load("metrics")["outage_test"]["scrape_interval"],
            "outbox_depth": {"during_outage": rising, "peak": peak, "queued_in_outbox": c["pending"], "after_recovery": recovered},
            "seconds_since_last_publish_during_outage": round(since, 1),
            "counters": counters,
            **{f"publish_latency_p{p}_ms": round(1000 * q(f'histogram_quantile(0.{p}, sum by (le) (voltguard_publish_latency_seconds_bucket{{job="publisher"}}))'), 1) for p in (50, 95)},
            "resident_memory_mb": {j: round(q(f'voltguard_process_resident_memory_bytes{{job="{j}"}}') / 1e6)
                                   for j in ("edge", "publisher", "consumer") if j != "edge" or with_edge},
            "edge": _edge_snapshot(s) if with_edge else None}
        out["metrics"]["matches"] = (all(x["recorded"] == x["expected"] for x in counters) and peak == c["pending"] == rising[-1]
                                     and rising == sorted(rising) and recovered == 0)
        out["passed"] = out["passed"] and out["metrics"]["matches"]
        return out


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

"""Edge publisher: sends outbox messages to the broker in order.

It only publishes. It never subscribes, so nothing on the broker can reach the edge.
One message is in flight at a time. That keeps per-vehicle order even when a
message has to be resent, and event volume is far too low for it to matter.
"""
import fcntl
import signal
import threading
import time
from pathlib import Path

from . import payload
from .config import ROOT, load
from .metrics import PublisherMetrics
from .outbox import Outbox


class SendError(ConnectionError):
    """The broker did not acknowledge the message."""


def backoff_delay(failures: int, cfg=None) -> float:
    """Delay after the nth consecutive failure (1-based), capped."""
    c = cfg or load("mqtt")["backoff"]
    return min(c["max_s"], c["initial_s"] * c["factor"] ** min(failures - 1, 63))


class MqttTransport:
    """One connection. Dropped after any failure, so only the outbox resends."""

    def __init__(self, host, port):
        self.address, self.cfg, self.client = (host, port), load("mqtt"), None
        self.up = threading.Event()
        self.down = threading.Event()

    def _connect(self):
        import paho.mqtt.client as mqtt
        self.up.clear()
        self.down.clear()
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, protocol=mqtt.MQTTv311, reconnect_on_failure=False)
        c.connect_timeout = self.cfg["connect_timeout_s"]
        c.on_connect = lambda cl, u, flags, reason, props: (self.down if reason.is_failure else self.up).set()
        c.on_disconnect = lambda *a: self.down.set()
        self.answered = threading.Event()
        c.on_unsubscribe = lambda *a: self.answered.set()
        self.client = c
        c.connect(*self.address, keepalive=self.cfg["keepalive_s"])
        c.loop_start()
        if not self.up.wait(self.cfg["connect_timeout_s"]):
            raise SendError("no CONNACK")

    def deliver(self, topic: str, body: str) -> None:
        """Return only once the broker has acknowledged and saved the message; raise OSError otherwise.

        Mosquitto sends PUBACK just before it commits the message, so PUBACK alone does
        not survive a kill at that moment. It commits before it reads its next packet,
        so the answer to any later request proves the commit. The request used here is
        an UNSUBSCRIBE from a topic we never subscribed to, which changes nothing.
        """
        if self.client is None or self.down.is_set():
            self.close()
            self._connect()
        deadline = time.monotonic() + self.cfg["ack_timeout_s"]

        def until(done, wait, what):
            while not done():
                if self.down.is_set():
                    raise SendError(f"connection lost before {what}")
                if time.monotonic() > deadline:
                    raise SendError(f"no {what}")
                wait(0.05)
        try:
            info = self.client.publish(topic, body, qos=1)
            until(info.is_published, info.wait_for_publish, "PUBACK")
            self.answered.clear()
            self.client.unsubscribe("voltguard/commit-check")
            until(self.answered.is_set, self.answered.wait, "commit confirmation")
        except (RuntimeError, ValueError) as e:
            raise SendError(str(e)) from None

    def close(self):
        if self.client is not None:
            self.client.disconnect()
            self.client.loop_stop()
            self.client = None


class Publisher:
    def __init__(self, outbox, transport, log=lambda s: None, metrics=None):
        self.outbox, self.transport, self.log = outbox, transport, log
        self.metrics = metrics or PublisherMetrics(outbox)
        self.stop = threading.Event()
        self.wait = self.stop.wait           # replaced in tests
        self.failures = 0

    def step(self) -> float:
        """Try the oldest message. Return how long to wait before the next step."""
        row = self.outbox.next()
        if row is None:
            return load("mqtt")["poll_interval_s"]
        self.outbox.attempt(row["id"])
        if row["attempts"]:
            self.metrics.retries.inc()
        started = time.perf_counter()
        try:
            self.transport.deliver(payload.topic(row["vehicle"]), row["payload"])
        except OSError as e:
            self.transport.close()
            self.failures += 1
            self.metrics.failures.inc()
            delay = backoff_delay(self.failures)
            self.log(f"send failed ({e}); {self.outbox.counts()['pending']} queued, next try in {delay:g} s")
            return delay
        seconds = time.perf_counter() - started
        self.outbox.mark_sent(row["id"])
        self.metrics.published(seconds)
        if self.failures:
            self.log(f"broker reachable again after {self.failures} failed attempts")
        self.failures = 0                    # only an acknowledged message resets the backoff
        return 0

    def run(self):
        while not self.stop.is_set():
            if delay := self.step():
                self.wait(delay)
        self.transport.close()


def main(db=None, port=None, metrics_port=None) -> None:
    cfg, metrics_port = load("mqtt"), metrics_port or load("metrics")["ports"]["publisher"]
    file = Path(db or ROOT / load("server")["database"])
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{file}.publisher.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:              # two publishers could break the order
            raise SystemExit(f"another publisher is already running for {file}") from None
        outbox, scraped = Outbox(file), Outbox(file)     # scrapes come from other threads, so they get their own connection
        metrics = PublisherMetrics(scraped)
        p = Publisher(outbox, MqttTransport(cfg["host"], port or cfg["port"]), lambda s: print(s, flush=True), metrics)
        stop_metrics = metrics.serve(metrics_port)
        for s in (signal.SIGINT, signal.SIGTERM):
            signal.signal(s, lambda *_: p.stop.set())
        print(f"publishing from {file} to {cfg['host']}:{port or cfg['port']}; {outbox.counts()['pending']} queued", flush=True)
        p.run()
        stop_metrics()
        scraped.close()
        outbox.close()

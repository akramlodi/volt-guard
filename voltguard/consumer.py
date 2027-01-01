"""Cloud consumer: stores each event once in PostgreSQL."""
import json
import signal
import threading

import paho.mqtt.client as mqtt
import psycopg

from . import payload
from .cloud import PostgresStore, SequenceConflict
from .config import load
from .metrics import ConsumerMetrics
from .publisher import backoff_delay


def handle(store, topic: str, body: bytes) -> tuple:
    """Store one message. Returns (outcome, text to log or None).

    Outcomes: stored, duplicate, rejected (not our schema) and conflict (another
    event already has this vehicle's sequence number). A database failure raises,
    and then the message must not be acknowledged.
    """
    try:
        p = payload.parse(body)
        if topic != payload.topic(p["vehicle_id"]):
            raise payload.PayloadError("vehicle_id does not match the topic")
    except payload.PayloadError as e:
        return "rejected", f"rejected {topic}: {e}: {body!r}"
    try:
        if store.insert(p):
            return "stored", None
    except SequenceConflict as e:
        return "conflict", f"conflict {e}: {json.dumps(p)}"
    return "duplicate", f"duplicate {p['event_id']}"


def _client() -> mqtt.Client:
    """A persistent session: the broker queues QoS 1 messages for it while it is away."""
    return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=load("mqtt")["consumer"]["client_id"],
                       clean_session=False, protocol=mqtt.MQTTv311, manual_ack=True)


def register(port=None) -> None:
    """Create the consumer's session on the broker without consuming anything.

    `broker up` calls this, so events are queued even if the consumer has never
    run. Anything delivered here is not acknowledged and will be sent again.
    """
    cfg, done, c = load("mqtt"), threading.Event(), _client()
    c.on_connect = lambda cl, *a: cl.subscribe(payload.topic("+"), qos=1)
    c.on_subscribe = lambda *a: done.set()
    c.connect(cfg["host"], port or cfg["port"], keepalive=cfg["keepalive_s"])
    c.loop_start()
    ok = done.wait(cfg["connect_timeout_s"])
    c.disconnect()
    c.loop_stop()
    if not ok:
        raise ConnectionError("the broker did not confirm the consumer's subscription")


class Consumer:
    def __init__(self, address, conninfo=None, log=lambda s: print(s, flush=True), metrics=None):
        self.address, self.conninfo, self.log = address, conninfo, log
        self.stop, self.client, self.store = threading.Event(), None, None
        self.metrics = metrics or ConsumerMetrics()

    def _on_message(self, client, userdata, m):
        if self.store is None:               # the database failed; leave the rest unacknowledged
            return
        try:
            outcome, text = handle(self.store, m.topic, m.payload)
        except psycopg.Error as e:
            if not isinstance(e, (psycopg.OperationalError, psycopg.InterfaceError)):
                raise                        # a bug, not an outage: stop loudly, message kept
            self.log(f"database lost: {str(e).strip()}")
            self.store = None
            client.disconnect()
            return
        self.metrics.handled(outcome)
        if text:
            self.log(text)
        client.ack(m.mid, m.qos)             # only after the commit

    def _open_store(self) -> bool:
        failures = 0
        while not self.stop.is_set():
            try:
                self.store = PostgresStore(self.conninfo)
                return True
            except psycopg.OperationalError as e:
                failures += 1
                delay = backoff_delay(failures)
                self.log(f"database unreachable ({str(e).strip().splitlines()[0]}), next try in {delay:g} s")
                self.stop.wait(delay)
        return False

    def run(self):
        """Connect to the database first, then to the broker, so nothing is taken that cannot be stored."""
        cfg = load("mqtt")
        while self._open_store():
            c = self.client = _client()
            c.reconnect_delay_set(cfg["backoff"]["initial_s"], cfg["backoff"]["max_s"])
            c.on_connect = lambda cl, u, f, reason, p: None if reason.is_failure else cl.subscribe(payload.topic("+"), qos=1)
            c.on_subscribe = lambda *a: self.log("subscribed")
            c.on_message = self._on_message
            c.connect_async(*self.address, keepalive=cfg["keepalive_s"])
            if not self.stop.is_set():
                c.loop_forever(retry_first_connection=True)
            if self.store:
                self.store.close()
                self.store = None

    def shutdown(self, *_):
        self.stop.set()
        if self.client:
            self.client.disconnect()


def main(conninfo=None, port=None, metrics_port=None) -> None:
    cfg = load("mqtt")
    c = Consumer((cfg["host"], port or cfg["port"]), conninfo)
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, c.shutdown)
    stop_metrics = c.metrics.serve(metrics_port or load("metrics")["ports"]["consumer"])
    c.run()
    stop_metrics()

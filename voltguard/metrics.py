"""Prometheus metrics. Each process has its own registry and /metrics endpoint.

No metric has a vehicle label, so the number of series does not grow with the fleet.
docs/metrics.md describes every metric.
"""
import math
import time
from datetime import datetime

import prometheus_client as prom
import psutil

from .config import load

CONTENT_TYPE = prom.CONTENT_TYPE_LATEST
prom.disable_created_metrics()               # one extra series per counter that nothing here uses


class _Metrics:
    def __init__(self):
        self.registry, process = prom.CollectorRegistry(), psutil.Process()
        self._gauge("process_resident_memory_bytes", "Resident memory of this process", lambda: process.memory_info().rss)

    def _gauge(self, name, text, read):
        prom.Gauge(f"voltguard_{name}", text, registry=self.registry).set_function(read)

    def _counter(self, name, text):
        return prom.Counter(f"voltguard_{name}", text, registry=self.registry)

    def _histogram(self, name, text, buckets):
        return prom.Histogram(f"voltguard_{name}", text, registry=self.registry, buckets=load("metrics")[buckets])

    def text(self) -> bytes:
        return prom.generate_latest(self.registry)

    def serve(self, port):
        """Serve /metrics from a background thread. Returns a function that stops it."""
        host = load("metrics")["host"]
        try:
            server, thread = prom.start_http_server(port, host, self.registry)
        except OSError as e:
            raise SystemExit(f"cannot serve metrics on {host}:{port} ({e.strerror}); choose another --metrics-port") from None

        def stop():
            server.shutdown()
            server.server_close()
            thread.join()
        return stop


class EdgeMetrics(_Metrics):
    """Diagnostics process (`serve`)."""

    def __init__(self):
        super().__init__()
        self.inference = self._histogram("inference_latency_seconds", "Time to score one window with all models", "inference_buckets_s")
        self.missed_deadlines = self._counter("missed_deadlines_total", "Snapshots not processed before the next one was due")

    def snapshot_done(self, seconds, period):
        if seconds > period:
            self.missed_deadlines.inc()


class TimedScorer:
    """A scorer that records how long each window takes."""

    def __init__(self, scorer, histogram):
        self.scorer, self.histogram, self.thresholds = scorer, histogram, scorer.thresholds
        if hasattr(scorer, "score_window"):
            self.score_window = self._score_window

    def score(self, *args):
        with self.histogram.time():
            return self.scorer.score(*args)

    def _score_window(self, window):
        with self.histogram.time():
            return self.scorer.score_window(window)


class PublisherMetrics(_Metrics):
    """Publisher process. `outbox` is read on every scrape, so depth is right even between attempts."""

    def __init__(self, outbox):
        super().__init__()
        last = outbox.last_sent()            # survives a restart of the publisher
        self.last_success = datetime.fromisoformat(last).timestamp() if last else math.nan
        self._gauge("outbox_depth", "Events waiting in the outbox", outbox.depth)
        self._gauge("seconds_since_last_publish", "Time since the last successful publish, NaN if there was none",
                    lambda: max(0.0, time.time() - self.last_success) if self.last_success == self.last_success else math.nan)
        self.latency = self._histogram("publish_latency_seconds", "Time to send one event and have the broker confirm it is saved",
                                       "publish_buckets_s")
        self.retries = self._counter("publish_retries_total", "Attempts to send an event that had been tried before")
        self.failures = self._counter("publish_failures_total", "Attempts that the broker did not confirm")

    def published(self, seconds):
        self.latency.observe(seconds)
        self.last_success = time.time()


class ConsumerMetrics(_Metrics):
    def __init__(self):
        super().__init__()
        self.stored = self._counter("events_stored_total", "Events committed to PostgreSQL")
        self.duplicates = self._counter("duplicates_ignored_total", "Events received again and dropped")

    def handled(self, outcome):
        if outcome == "stored":
            self.stored.inc()
        elif outcome == "duplicate":
            self.duplicates.inc()

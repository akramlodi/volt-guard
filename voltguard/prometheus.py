"""Reads the local Prometheus server. Used by the outage test."""
import json
import urllib.parse
import urllib.request

import yaml

from .stack import COMPOSE_FILE

CONFIG_FILE = COMPOSE_FILE.parent / "prometheus.yml"


def config_for(ports: dict, interval: str) -> str:
    """deploy/prometheus.yml with other ports, as {job: port}, and another scrape interval."""
    cfg = yaml.safe_load(CONFIG_FILE.read_text())
    cfg["global"]["scrape_interval"] = interval
    for job in cfg["scrape_configs"]:
        job["static_configs"] = [{"targets": [f"host.docker.internal:{ports[job['job_name']]}"]}]
    return yaml.safe_dump(cfg)


def counter_total(values: list) -> float:
    """Total of a counter's raw samples, where a drop means that the process restarted from zero.

    PromQL's increase() extrapolates, so it does not give exact counts.
    """
    total = last = 0.0
    for v in values:
        total += v - last if v >= last else v
        last = v
    return total


class Prometheus:
    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}/api/v1"

    def _get(self, path, **params):
        with urllib.request.urlopen(f"{self.url}/{path}?{urllib.parse.urlencode(params)}", timeout=5) as r:
            return json.load(r)["data"]

    def version(self) -> str:
        return self._get("status/buildinfo")["version"]

    def now(self) -> float:
        """The server's clock, which can differ from ours in a virtual machine."""
        return float(self._get("query", query="time()")["result"][1])

    def value(self, query):
        """Current value of a query that returns one series, or None."""
        r = self._get("query", query=query)["result"]
        if len(r) > 1:
            raise ValueError(f"{query} returned {len(r)} series")
        return float(r[0]["value"][1]) if r else None

    def samples(self, metric, window="1h") -> list:
        """Stored [time, value] samples of one series, oldest first."""
        r = self._get("query", query=f"{metric}[{window}]")["result"]
        if len(r) > 1:
            raise ValueError(f"{metric} returned {len(r)} series")
        return [(float(t), float(v)) for t, v in r[0]["values"]] if r else []

    def total(self, metric) -> float:
        return counter_total([v for _, v in self.samples(metric)])

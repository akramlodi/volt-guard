"""Rule engine and diagnostic state machine."""
from collections import Counter, deque

import numpy as np

from .config import load
from .dataset import BASE_COLUMNS, IDX, N_BASE
from .features import FEATURES

NORMAL, MONITOR, SERVICE, UNAVAILABLE = "Normal", "Monitor", "Service recommended", "Data unavailable"


def signal_values(x: np.ndarray) -> dict:
    """Signals available to hard limits, for one sample or a (n, signals) array."""
    cells = x[..., N_BASE:]
    hi, lo = cells.max(-1), cells.min(-1)
    tmax, tmin = x[..., IDX["max_temp"]], x[..., IDX["min_temp"]]
    return {"cell_max": hi, "cell_min": lo, "cell_spread": hi - lo,
            "max_temp": tmax, "temp_spread": tmax - tmin}


def breach(rule: dict, value):
    return value > rule["above"] if "above" in rule else value < rule["below"]


class HardLimits:
    """Consecutive-sample debounce over the configured limits."""

    def __init__(self, rules=None):
        self.rules = rules or load("rules")["hard_limits"]
        self.reset()

    def reset(self):
        self.count = dict.fromkeys(self.rules, 0)

    def update(self, x) -> list:
        """Return the limits that trip on this sample (once per excursion)."""
        values, tripped = signal_values(x), []
        for name, r in self.rules.items():
            self.count[name] = self.count[name] + 1 if breach(r, values[r["signal"]]) else 0
            if self.count[name] == r["samples"]:
                tripped.append({"rule": name, "value": round(float(values[r["signal"]]), 3),
                                "limit": r.get("above", r.get("below"))})
        return tripped


def evidence(feature_row: np.ndarray) -> list:
    """Soft rules that fire for one feature window."""
    out = []
    for name, r in load("rules")["evidence"].items():
        v = float(feature_row[FEATURES.index(r["feature"])])
        if breach(r, v):
            out.append({"rule": name, "value": round(v, 3), "limit": r["above"], "unit": r["unit"]})
    return out


def valid_sample(x: np.ndarray) -> bool:
    """Range check against the plausible sensor ranges in schema.yaml."""
    s = load("schema")["signals"]
    lo, hi = s["cell_voltage"]["valid"]
    return bool(np.isfinite(x).all() and x[N_BASE:].min() >= lo and x[N_BASE:].max() <= hi and all(
        s[c]["valid"][0] <= x[IDX[c]] <= s[c]["valid"][1] for c in BASE_COLUMNS))


class StateMachine:
    """Turns confirmed windows, hard limits and data health into a state.

    Model output only reaches this class through `confirmed`, which already
    requires rule evidence, so a model alone can never raise a state.
    """

    def __init__(self, cfg=None):
        self.cfg = cfg or load("rules")["state_machine"]
        self.history = deque(maxlen=self.cfg["history_windows"])
        self.health, self.data_ok, self.hard = NORMAL, True, False
        self.quiet = 0

    @property
    def state(self) -> str:
        if self.hard:                # a tripped hard limit stays visible even if data is lost
            return SERVICE
        return self.health if self.data_ok else UNAVAILABLE

    def hard_limit(self):
        self.hard, self.health, self.quiet = True, SERVICE, 0

    def window(self, confirmed: bool, cell: int):
        self.history.append(cell if confirmed else None)
        self.quiet = 0 if confirmed else self.quiet + 1
        if self.quiet >= self.cfg["clear_windows"]:
            self.health, self.hard = NORMAL, False
            return
        count = self.top_cell()[1]
        if count >= self.cfg["service_windows"]:
            self.health = SERVICE
        elif count >= self.cfg["monitor_windows"] and self.health == NORMAL:
            self.health = MONITOR

    def top_cell(self):
        """(cell, confirmed windows) for the most frequently confirmed cell."""
        c = Counter(x for x in self.history if x is not None)
        return c.most_common(1)[0] if c else (None, 0)

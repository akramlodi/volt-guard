"""Online diagnostic engine: samples in, states and events out. Read-only."""
import numpy as np

from . import can_codec as codec
from .config import load
from .dataset import N_BASE
from .features import channels, features, suspect_cell
from .rules import HardLimits, StateMachine, evidence, valid_sample


class DiagnosticEngine:
    """Processes one vehicle's telemetry.

    `on_event(dict)` receives state changes, hard-limit trips and data-quality
    events; `on_window(dict)` receives every scored window.
    """

    def __init__(self, scorer, on_event=lambda e: None, on_window=lambda w: None, models=None):
        self.cfg = load("rules")
        self.scorer, self.on_event, self.on_window = scorer, on_event, on_window
        self.gate = self.cfg["gate_models"]
        self.models = models or self.gate
        self.dt = load("dataset")["sample_period_s"]
        w = load("features")["window"]
        self.length, self.stride = w["length"], w["stride"]
        self.buf = np.zeros((self.length, N_BASE + load("dataset")["n_cells"]), np.float32)
        self.sm, self.limits = StateMachine(), HardLimits()
        self.session, self.active = None, False
        self.last_valid = None
        self.filled = self.good_run = self.samples = self.rejected = 0
        self.latest, self.last_window = None, None
        self._state = self.sm.state

    # ---- inputs ----------------------------------------------------------
    def session_start(self, t, session):
        self._reset_buffer()
        self.limits.reset()
        self.session, self.active, self.last_valid = session, True, t

    def session_end(self, t):
        self.active = False          # key off: silence is expected from here on

    def tick(self, t):
        """Advance time without a sample, so that silence is noticed."""
        if self.active and self.sm.data_ok and t - self.last_valid > self.cfg["data_quality"]["timeout_s"]:
            self.sm.data_ok, self.good_run = False, 0
            self._reset_buffer()
            self._sync(t, {"cause": "no valid telemetry", "silent_s": round(t - self.last_valid, 1)})

    def sample(self, t, x):
        if not self.active:          # joined mid-session
            self.session_start(t, self.session)
        self.tick(t)
        if not valid_sample(x):
            self.rejected += 1
            self.good_run = 0
            return
        missed = round((t - self.last_valid) / self.dt) - 1 if self.filled else 0
        if missed > self.cfg["data_quality"]["max_fill_samples"]:
            self._reset_buffer()
        elif missed > 0:
            for _ in range(missed):
                self._push(t, self.latest)
        if missed > 0:
            self.limits.reset()      # consecutive means consecutive
        self.last_valid, self.latest = t, x
        self.samples += 1
        self.good_run += 1
        if not self.sm.data_ok and self.good_run >= self.cfg["data_quality"]["recover_samples"]:
            self.sm.data_ok = True
            self._sync(t, {"cause": "telemetry restored"})
        for trip in self.limits.update(x):
            self.sm.hard_limit()
            self._emit(t, "hard_limit", trip)
            self._sync(t, {"cause": "hard limit", **trip})
        self._push(t, x)

    # ---- internals -------------------------------------------------------
    def _reset_buffer(self):
        self.filled = 0

    def _push(self, t, x):
        self.buf[self.filled % self.length] = x
        self.filled += 1
        if self.filled >= self.length and (self.filled - self.length) % self.stride == 0:
            self._window(t, np.roll(self.buf, -(self.filled % self.length), axis=0)[None])

    def _window(self, t, w):
        row = features(w)
        if hasattr(self.scorer, "score_window"):     # the C++ service does its own feature extraction
            scores = self.scorer.score_window(w[0])
        else:
            scores = {k: float(v[0]) for k, v in self.scorer.score(row, channels(w), self.models).items()}
        found = evidence(row[0])
        agree = all(scores[m] > self.scorer.thresholds[m] for m in self.gate)
        cell, confirmed = int(suspect_cell(w)[0]), bool(found) and agree
        self.sm.window(confirmed, cell)
        self.last_window = {"t": t, "session": self.session, "scores": scores, "evidence": found,
                            "models_agree": agree, "confirmed": confirmed, "cell": cell + 1}
        self.on_window(self.last_window)
        top, count = self.sm.top_cell()
        detail = {"cause": "confirmed windows", "cell": top + 1, "count": count, "evidence": found,
                  "scores": {k: round(v, 3) for k, v in scores.items()}} if count else {"cause": "history cleared"}
        if self.sm.state == "Normal":
            detail = {"cause": "no confirmed windows", "windows": self.sm.quiet}
        self._sync(t, detail)

    def _sync(self, t, detail):
        new = self.sm.state
        if new != self._state:
            old, self._state = self._state, new
            self._emit(t, "state_change", {"from": old, "to": new, **detail})

    def _emit(self, t, kind, detail):
        self.on_event({"t": t, "session": self.session, "kind": kind, "state": self.sm.state, "detail": detail})


class CanListener:
    """Feeds an engine from a CAN bus. It only ever receives."""

    def __init__(self, bus, engine):
        self._recv, self.engine, self.asm = bus.recv, engine, codec.SnapshotAssembler()

    def drain(self, timeout=0.0) -> int:
        n = 0
        while (m := self._recv(timeout)) is not None:
            n += 1
            r = self.asm.push(m)
            if r is None:
                self.engine.tick(m.timestamp)
            elif r[0] == "sample":
                self.engine.sample(m.timestamp, r[1])
            elif r[2] == codec.SESSION_START:
                self.engine.session_start(m.timestamp, r[1])
            else:
                self.engine.session_end(m.timestamp)
        return n

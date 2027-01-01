"""Replay recorded telemetry onto a simulated CAN bus.

This is the only module that transmits, and it accepts only python-can's
in-process `virtual` interface. It publishes telemetry; the schema has no
command messages.
"""
import time

import can

from . import can_codec as codec
from .config import load


def open_bus(channel: str, **kwargs) -> can.BusABC:
    interface = load("schema")["can"]["interface"]
    if interface != "virtual":
        raise RuntimeError("VoltGuard only runs on python-can's virtual bus")
    return can.Bus(interface="virtual", channel=channel, **kwargs)


class Replayer:
    """Publishes a vehicle's sessions. Simulated time is carried in message timestamps.

    `fault(session, index, frames) -> frames` can drop or corrupt frames to
    exercise the data-quality path.
    """

    def __init__(self, channel: str, speedup: float | None = None, fault=None, session_gap_s=3600.0):
        self.bus = open_bus(channel, preserve_timestamps=True)
        self.speedup, self.fault, self.gap = speedup, fault, session_gap_s
        self.dt = load("dataset")["sample_period_s"]
        self.t, self.seq, self.frames = 0.0, 0, 0

    def _send(self, frames):
        for f in frames:
            self.bus.send(f)
            self.frames += 1

    def run(self, sessions, stop=lambda: False):
        """Yield after every snapshot so callers can drain the bus in step."""
        wall, start = time.perf_counter(), self.t
        for sid, (_, samples) in enumerate(sessions):
            self._send([codec.encode_session(sid, codec.SESSION_START, self.seq, self.t)])
            for i, x in enumerate(samples):
                if stop():
                    return
                frames = codec.encode_sample(x, self.seq, self.t)
                self._send(self.fault(sid, i, frames) if self.fault else frames)
                self.seq = (self.seq + 1) & 0xFF
                self.t += self.dt
                if self.speedup:
                    delay = wall + (self.t - start) / self.speedup - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                yield self.t
            self._send([codec.encode_session(sid, codec.SESSION_END, self.seq, self.t)])
            yield self.t
            self.t += self.gap
            start += self.gap       # key-off time is skipped, not slept

    def close(self):
        self.bus.shutdown()

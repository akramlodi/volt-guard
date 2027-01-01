"""VoltGuard's own CAN message layout (documented in docs/can_schema.md).

Every 8-byte frame ends with a rolling sequence byte and a CRC-8, so the
receiver can tell a dropped or corrupted frame from a real measurement.
"""
import struct
from functools import lru_cache

import can
import numpy as np

from .config import load
from .dataset import BASE_COLUMNS, N_BASE

SESSION_START, SESSION_END = 1, 2


def _crc_table():
    table = []
    for b in range(256):
        for _ in range(8):
            b = ((b << 1) ^ 0x1D) & 0xFF if b & 0x80 else b << 1
        table.append(b)
    return bytes(table)


_CRC = _crc_table()


def crc8(data: bytes) -> int:
    """CRC-8/SAE-J1850."""
    c = 0xFF
    for b in data:
        c = _CRC[c ^ b]
    return c ^ 0xFF


class FrameError(ValueError):
    """Frame failed its length or CRC check."""


@lru_cache(maxsize=1)
def layout():
    s, d = load("schema"), load("dataset")
    ids, per = s["can"]["ids"], s["can"]["cells_per_frame"]
    n_cell_frames = -(-d["n_cells"] // per)
    return {
        "ids": ids, "per": per, "n_cells": d["n_cells"],
        "scale": [s["signals"][c]["scale"] for c in BASE_COLUMNS],
        "offset": [s["signals"][c]["offset"] for c in BASE_COLUMNS],
        "cell_scale": s["signals"]["cell_voltage"]["scale"],
        "snapshot_ids": [ids["pack"], ids["thermal"]] + [ids["cells_base"] + k for k in range(n_cell_frames)],
    }


def _frame(arbitration_id: int, body: bytes, seq: int, ts: float) -> can.Message:
    data = body + bytes([seq & 0xFF])
    # The ID is covered by the CRC so a misrouted frame is rejected.
    return can.Message(arbitration_id=arbitration_id, is_extended_id=False, timestamp=ts,
                       data=data + bytes([crc8(struct.pack(">H", arbitration_id) + data)]))


def encode_session(session: int, state: int, seq: int, ts: float) -> can.Message:
    return _frame(layout()["ids"]["session"], struct.pack(">HB3x", session, state), seq, ts)


def encode_sample(x: np.ndarray, seq: int, ts: float) -> list:
    """Encode one sample (BASE_COLUMNS then cells) as one snapshot of frames."""
    L = layout()
    raw = [round((float(v) - o) / s) for v, s, o in zip(x[:N_BASE], L["scale"], L["offset"])]
    mv = [round(float(v) / L["cell_scale"]) for v in x[N_BASE:]]
    mv += [0xFFFF] * (-len(mv) % L["per"])
    bodies = [struct.pack(">HhBB", *raw[:4]), struct.pack(">BB4x", *raw[4:6])]
    bodies += [struct.pack(f">{L['per']}H", *mv[i:i + L["per"]]) for i in range(0, len(mv), L["per"])]
    return [_frame(i, b, seq, ts) for i, b in zip(L["snapshot_ids"], bodies)]


def check(msg: can.Message) -> int:
    """Validate a frame and return its sequence number."""
    d = bytes(msg.data)
    if len(d) != 8 or crc8(struct.pack(">H", msg.arbitration_id) + d[:-1]) != d[-1]:
        raise FrameError(f"bad frame 0x{msg.arbitration_id:x}")
    return d[6]


class SnapshotAssembler:
    """Rebuild samples from frames. Incomplete snapshots are discarded."""

    def __init__(self):
        self._seq, self._parts = None, {}
        self.bad_frames = self.incomplete = 0
        self._ids = set(layout()["snapshot_ids"])

    def push(self, msg: can.Message):
        """Return None, ('session', id, state) or ('sample', vector)."""
        L = layout()
        if msg.arbitration_id not in self._ids and msg.arbitration_id != L["ids"]["session"]:
            return None
        try:
            seq = check(msg)
        except FrameError:
            self.bad_frames += 1
            return None
        body = bytes(msg.data[:6])
        if msg.arbitration_id == L["ids"]["session"]:
            self._drop_partial()
            return ("session", *struct.unpack(">HB3x", body))
        if seq != self._seq:
            self._drop_partial()
            self._seq = seq
        self._parts[msg.arbitration_id] = body
        if len(self._parts) < len(self._ids):
            return None
        parts, self._parts, self._seq = self._parts, {}, None
        return "sample", self._decode(parts)

    def _drop_partial(self):
        if self._parts:
            self.incomplete += 1
        self._parts, self._seq = {}, None

    @staticmethod
    def _decode(parts: dict) -> np.ndarray:
        L = layout()
        raw = struct.unpack(">HhBB", parts[L["ids"]["pack"]]) + struct.unpack(">BB4x", parts[L["ids"]["thermal"]])
        mv = b"".join(parts[i] for i in L["snapshot_ids"][2:])
        cells = np.frombuffer(mv, ">u2")[:L["n_cells"]] * L["cell_scale"]
        base = [r * s + o for r, s, o in zip(raw, L["scale"], L["offset"])]
        return np.concatenate([base, cells]).astype(np.float32)

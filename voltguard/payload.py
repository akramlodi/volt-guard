"""Versioned MQTT event payload (documented in docs/mqtt.md)."""
import json
import math
import uuid
from datetime import datetime, timezone

from .config import load
from .rules import MONITOR, NORMAL, SERVICE, UNAVAILABLE

SCHEMA_VERSION = 1
EVENT_TYPES = ("state_change", "fault_seen_change")
STATES = (NORMAL, MONITOR, SERVICE, UNAVAILABLE)


class PayloadError(ValueError):
    """Payload does not match the schema."""


def _uuid(v):
    return isinstance(v, str) and str(uuid.UUID(v)) == v


def _utc(v):
    return isinstance(v, str) and v.endswith("Z") and datetime.fromisoformat(v).tzinfo is not None


def _number(v):
    return type(v) in (int, float) and math.isfinite(v)


def _count(v):
    return type(v) is int and v >= 1


def _vehicle(v):
    # Used in the topic, so MQTT separators and wildcards are not allowed.
    return isinstance(v, str) and 0 < len(v) <= 64 and not set(v) & set("/+#\0")


FIELDS = {
    "schema_version": lambda v: type(v) is int and v == SCHEMA_VERSION,
    "event_id": _uuid,
    "event_type": lambda v: v in EVENT_TYPES,
    "vehicle_id": _vehicle,
    "sequence": _count,
    "timestamp": _utc,
    "sim_time_s": lambda v: _number(v) and v >= 0,
    "state": lambda v: v in STATES,
    "anomaly_score": lambda v: v is None or _number(v) and 0 <= v <= 1,
    "fault_seen": lambda v: type(v) is bool,
    "suspected_cell": lambda v: v is None or _count(v),
}


def build(vehicle_id, sequence, event_type, *, state, sim_time_s, anomaly_score, fault_seen, suspected_cell) -> dict:
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return validate({
        "schema_version": SCHEMA_VERSION, "event_id": str(uuid.uuid4()), "event_type": event_type,
        "vehicle_id": vehicle_id, "sequence": sequence, "timestamp": now, "sim_time_s": sim_time_s, "state": state,
        "anomaly_score": None if anomaly_score is None else round(float(anomaly_score), 4),
        "fault_seen": fault_seen, "suspected_cell": suspected_cell})


def validate(p) -> dict:
    if not isinstance(p, dict):
        raise PayloadError("payload is not a JSON object")
    if p.get("schema_version") != SCHEMA_VERSION:
        raise PayloadError(f"unsupported schema_version {p.get('schema_version')!r}")
    if set(p) != set(FIELDS):
        raise PayloadError(f"missing or unknown fields: {sorted(set(p) ^ set(FIELDS))}")
    for name, ok in FIELDS.items():
        try:
            good = ok(p[name])
        except (ValueError, TypeError):
            good = False
        if not good:
            raise PayloadError(f"invalid {name}: {p[name]!r}")
    return p


def parse(raw: bytes) -> dict:
    try:
        p = json.loads(raw)
    except ValueError as e:
        raise PayloadError(f"not JSON: {e}") from None
    return validate(p)


def topic(vehicle_id: str) -> str:
    return f"{load('mqtt')['topic_prefix']}/vehicles/{vehicle_id}/events"

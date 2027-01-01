# MQTT event publishing

The edge publishes diagnostic events, not telemetry. Two things produce a message: a state change, and the fault-seen flag being set for the first time. Windows and raw samples are never sent.

```
engine -> event store + outbox -> publisher -> Mosquitto -> consumer -> cloud database
          (one SQLite transaction)  (QoS 1)     (Docker)     (dedupes on event_id)
```

The publisher only publishes and the edge never subscribes, so nothing on the broker can reach the edge.

## Running it

You need Docker with Compose. On this project's Mac that is a Colima profile of its own:

```sh
brew install colima docker docker-compose
colima start --profile voltguard --cpus 2 --memory 2 --disk 10 --activate=false
```

The code uses `DOCKER_HOST` or `DOCKER_CONTEXT` if set, then the `voltguard` Colima profile, then your current Docker context. It never changes your Docker settings. Run each of these in its own terminal:

```sh
.venv/bin/python -m voltguard broker up    # stop with: broker down
.venv/bin/python -m voltguard consume      # writes artifacts/cloud.db
.venv/bin/python -m voltguard publish      # reads the outbox in artifacts/voltguard.db
.venv/bin/python -m voltguard serve        # produces events
```

Start the consumer before the publisher the first time. See "What is not guaranteed". Settings are in `configs/mqtt.yaml`.

**Security:** the broker has no authentication, no authorisation and no TLS. That is acceptable only because its port is bound to 127.0.0.1. Any program on this computer can publish to it. Do not expose it to a network.

## Topic layout

`voltguard/v1/vehicles/<vehicle_id>/events`, QoS 1, not retained. The consumer subscribes to `voltguard/v1/vehicles/+/events`. The `v1` in the topic is the topic layout version.

## Payload

UTF-8 JSON, `schema_version` 1. All fields are always present and unknown fields are rejected. Any change to the fields needs a new schema version.

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | integer | Version of this payload |
| `event_id` | string | UUID, set once when the event is stored. Resends carry the same ID |
| `event_type` | string | `state_change` or `fault_seen_change` |
| `vehicle_id` | string | 1 to 64 characters, without `/`, `+` or `#` |
| `sequence` | integer | 1, 2, 3, ... per vehicle, without gaps. Shows order and loss |
| `timestamp` | string | UTC time the edge recorded the event, ISO 8601 with `Z` |
| `sim_time_s` | number | Replay time in seconds. Starts at 0 on every run |
| `state` | string | `Normal`, `Monitor`, `Service recommended` or `Data unavailable` |
| `anomaly_score` | number or null | 0 to 1. The lower of the XGBoost and CNN scores in the latest window, since both must be high to confirm a window. Null when data is unavailable or nothing has been scored yet |
| `fault_seen` | boolean | The permanent flag, after this event |
| `suspected_cell` | integer or null | 1-based cell number, when the event names one |

The score is for information. It does not explain a hard-limit alert, which ignores the models. A hard limit is not a message type of its own: it shows up as the state change, and flag change, that it causes.

Example:

```json
{"schema_version": 1, "event_id": "5f0c1f0e-0f0b-4a53-9d0a-0d8f6f1f2b11", "event_type": "state_change",
 "vehicle_id": "vin_43", "sequence": 2, "timestamp": "2027-01-01T06:30:00.000Z", "sim_time_s": 3890.0,
 "state": "Service recommended", "anomaly_score": 0.9512, "fault_seen": true, "suspected_cell": 6}
```

## Delivery guarantees

- **No event without its message.** The event, the flag and the outbox row are written in one transaction.
- **At least once on the wire.** A row is marked sent only after the broker's PUBACK. If the PUBACK is lost, the message is sent again.
- **Exactly-once effect at the consumer.** `event_id` is unique in the cloud database, so a repeat is counted and dropped. The consumer acknowledges a message only after its commit.
- **In order per vehicle.** One message is in flight at a time, oldest first, and a failed message blocks those behind it. A lock file prevents a second publisher on the same database.
- Messages that do not match the schema go to a `rejected` table with the reason. They are acknowledged, so that they do not block the queue.

### What is not guaranteed
- **The consumer must have connected once before the first event is published.** The broker acknowledges a message even when nobody has subscribed, and then drops it. After its first connection the consumer has a persistent session, and the broker queues up to 100,000 messages while it is away.
- **PUBACK does not mean the message is on the broker's disk.** The broker is set to save its queue after every change, but it does not wait for that save before acknowledging. A broker crash or power cut can therefore lose acknowledged messages that the consumer had not yet received. A normal stop saves everything.
- A power cut at the edge can lose the last events, because SQLite runs with `synchronous=NORMAL`. A process crash cannot.
- Alerts recorded before this feature existed are not sent. Later events still carry `fault_seen: true`.
- Sent rows are kept, so the outbox grows until the file is deleted. If the edge database is deleted, `sequence` starts again at 1.

## During an outage

1. Events keep being stored and queued. Diagnosis does not depend on the broker.
2. The publisher retries the oldest message after 1, 2, 4, 8, 16 and then every 30 seconds. Only an acknowledged message resets the delay.
3. Once the broker is back, the queue drains in order. That can start up to 30 seconds later, because the publisher may be waiting.
4. If the publisher is restarted during the outage, it continues from the outbox.

## Outage test

`.venv/bin/python -m voltguard outage` runs the real processes against a temporary broker with its own port and volume, and rewrites the block below. The same scenario is an integration test: `pytest -m docker`. Without Docker it is skipped.

<!-- generated:mqtt-outage -->
Result: **passed**. 363 events for 3 vehicles were sent and 363 stored: 0 missing, 0 stored more than once, 0 altered, 0 vehicles out of order.

| Step | Outcome |
| --- | --- |
| Broker up | 33 events stored |
| Broker stopped for 8.0 s, publisher killed and restarted | 300 events queued, 0 delivered, 6 attempts on the oldest |
| Broker started again | all stored 5.37 s after the broker was ready |
| Consumer killed | 30 events held by the broker, then stored |
| Acknowledgements lost | 20 messages sent twice, 20 duplicates ignored |

Synthetic events through the real event store, publisher, broker and consumer. Timings are indicative only: the broker runs in a local Linux VM. Broker: mosquitto version 2.1.4.
<!-- end:mqtt-outage -->

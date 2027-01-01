# MQTT event publishing

The edge publishes diagnostic events, not telemetry. Two things produce a message: a state change, and the fault-seen flag being set for the first time. Windows and raw samples are never sent.

```
engine -> event store + outbox -> publisher -> Mosquitto -> consumer -> cloud database
          (one SQLite transaction)  (QoS 1)     (Docker)     (dedupes on event_id)  (PostgreSQL)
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
.venv/bin/python -m voltguard postgres up  # stop with: postgres down
.venv/bin/python -m voltguard consume      # writes to PostgreSQL
.venv/bin/python -m voltguard publish      # reads the outbox in artifacts/voltguard.db
.venv/bin/python -m voltguard serve        # produces events
```

The consumer does not have to be running, or ever have run, when the first event is sent. `broker up` registers its session with the broker. Settings are in `configs/mqtt.yaml` and `configs/cloud.yaml`. The database is described in [cloud-db.md](cloud-db.md).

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
- **At least once on the wire.** Messages use QoS 1. A row is marked sent only after the broker's PUBACK and a second round trip, explained below. If either is lost, the message is sent again.
- **Acknowledged events survive a broker crash.** An event marked as sent is saved in the broker's Docker volume and is still there after a SIGKILL and restart.
- **The consumer can be away.** Its session is persistent, so the broker holds up to 100,000 messages for it. If PostgreSQL is down, the consumer disconnects without acknowledging and the broker keeps the messages.
- **Exactly-once effect at the consumer.** `event_id` is unique in the cloud database, so a repeat is counted and dropped. The consumer acknowledges a message only after its commit.
- **In order per vehicle.** One message is in flight at a time, oldest first, and a failed message blocks those behind it. A lock file prevents a second publisher on the same database.
- Messages that do not match the schema are written to the consumer's log with the reason and the full body. They are acknowledged, so that they do not block the queue.

### How broker persistence works

Mosquitto's SQLite persistence plugin writes to the `mosquitto-data` volume with `sync full` and `flush_period 0`. The plugin's documentation calls the period a positive number. Version 2.1.4 accepts 0, which means "commit on the next loop step". The image is pinned to that version for this reason.

That setting alone is not enough. Mosquitto sends PUBACK and commits the message a moment later, and our kill test lost an acknowledged event in that gap. The broker commits before it reads its next packet, so after each PUBACK the publisher sends one harmless request (an UNSUBSCRIBE for a topic it never subscribed to) and waits for the answer. Only then is the row marked sent. This relies on how Mosquitto 2.1.4 works, not on the MQTT standard. 

**Before any Mosquitto upgrade:** the image is pinned to an exact version and digest in `deploy/docker-compose.yml`. Change both together, then rerun `python -m voltguard broker-kill` several times. One passing run is not proof, because the gap is short. Do not upgrade if any acknowledged event is lost.

### What is not guaranteed
- **Loss of the volume or disk.** If `mosquitto-data` is deleted or damaged, acknowledged events that the consumer has not stored are gone. The edge does not send them again by itself.
- **Power loss is not tested.** The plugin asks for a full sync, but only process kills are tested, and the Docker VM sits between the broker and the real disk.
- **The session must exist.** `broker up` creates it. If you start the container with `docker compose` directly and publish before the consumer has ever connected, the broker acknowledges events and drops them.
- **More than 100,000 waiting messages.** The broker drops messages beyond that limit.
- A power cut at the edge can lose the last events, because SQLite runs there with `synchronous=NORMAL`. A process crash cannot.
- Alerts recorded before this feature existed are not sent. Later events still carry `fault_seen: true`.
- Sent rows are kept, so the outbox grows until the file is deleted. **If the edge database is deleted, `sequence` starts again at 1** and the cloud database refuses the new events. See [cloud-db.md](cloud-db.md#starting-again).

## During an outage

1. Events keep being stored and queued. Diagnosis does not depend on the broker.
2. The publisher retries the oldest message after 1, 2, 4, 8, 16 and then every 30 seconds. Only an acknowledged message resets the delay.
3. Once the broker is back, the queue drains in order. That can start up to 30 seconds later, because the publisher may be waiting.
4. If the publisher is restarted during the outage, it continues from the outbox.

## Failure tests

Both tests run the real processes against temporary containers with their own ports and volumes, and rewrite the blocks below. They are also integration tests (`pytest -m docker`), skipped without Docker. After each one the sequence report runs on the test's database.

### Outage: `python -m voltguard outage`

<!-- generated:mqtt-outage -->
Result: **passed**.

| Sent | Stored | Duplicates ignored | Missing | Stored twice | Altered | Sequence gaps | Out-of-order arrivals |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 393 | 393 | 20 | 0 | 0 | 0 | 0 | 0 |

| Step | Outcome |
| --- | --- |
| Broker up | 33 events stored |
| Broker stopped for 8.0 s, publisher killed and restarted | 300 events queued, 0 delivered, 6 attempts on the oldest |
| Broker started again | all stored 5.49 s after the broker was ready |
| Consumer killed | 30 events held by the broker, then stored |
| PostgreSQL stopped | 30 events held by the broker, then stored |
| Acknowledgements lost | 20 messages sent twice |

Synthetic events through the real edge store, publisher, broker, consumer and PostgreSQL. Timings are indicative only: the containers run in a local Linux VM. Measured 2027-01-01T06:39:08+00:00 with mosquitto version 2.1.4 and PostgreSQL 17.12. PostgreSQL was using 22.82MiB of memory (container limit 512MiB, Docker VM 1959 MiB).
<!-- end:mqtt-outage -->

### Broker kill: `python -m voltguard broker-kill`

<!-- generated:mqtt-kill -->
The broker was killed with SIGKILL 20 times, 10 of them in the middle of a burst and the rest right after the last acknowledgement. The consumer had never run, so the events existed only in the broker. Of 803 acknowledged events, **0 were lost**.

Result: **passed**.

| Sent | Stored | Duplicates ignored | Missing | Stored twice | Altered | Sequence gaps | Out-of-order arrivals |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 803 | 803 | 0 | 0 | 0 | 0 | 0 | 0 |

Synthetic events through the real edge store, publisher, broker, consumer and PostgreSQL. Timings are indicative only: the containers run in a local Linux VM. Measured 2027-01-01T06:40:14+00:00 with mosquitto version 2.1.4 and PostgreSQL 17.12. PostgreSQL was using 30.84MiB of memory (container limit 512MiB, Docker VM 1959 MiB).
<!-- end:mqtt-kill -->

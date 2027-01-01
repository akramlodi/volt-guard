# Cloud database

The consumer stores events in PostgreSQL 17, which runs in Docker Compose next to the broker. Data is kept in the `postgres-data` volume.

```sh
.venv/bin/python -m voltguard postgres up     # 127.0.0.1:5432
.venv/bin/python -m voltguard postgres down   # stops it, keeps the data
```

**Security:** the user, password and database are all `voltguard`. This fixed value is acceptable only because the port is bound to 127.0.0.1. `VOLTGUARD_PG_DSN` overrides the connection settings in `configs/cloud.yaml`.

## Schema

Table `events`, one row per event. The fields are explained in [mqtt.md](mqtt.md#payload).

| Column | Type | Payload field |
|---|---|---|
| `event_id` | uuid, primary key | `event_id` |
| `vehicle_id` | text | `vehicle_id` |
| `sequence` | bigint, from 1 | `sequence` |
| `event_time` | timestamptz | `timestamp` |
| `event_type` | text | `event_type` |
| `state` | text | `state` |
| `score` | double precision or null, 0 to 1 | `anomaly_score` |
| `fault_seen` | boolean | `fault_seen` |
| `suspected_cell` | integer or null, from 1 | `suspected_cell` |
| `schema_version` | integer | `schema_version` |
| `sim_time_s` | double precision or null, from 0 | `sim_time_s`. Replay time. Null only for events stored before migration 002 |
| `received_at` | timestamptz | none: set by the database when the row is stored |

Indexes: the primary key on `event_id`, and the unique index `events_vehicle_sequence` on `(vehicle_id, sequence)`, which also serves queries for one vehicle in order.

## Migrations

Plain SQL files in `migrations/`, named `001_...sql`, `002_...sql` and so on. The consumer applies new ones in order when it starts, each in its own transaction, and records them in a small `schema_migrations` table. Never edit a file that has been applied. Add a new one.

## Duplicates

The consumer runs `INSERT ... ON CONFLICT (event_id) DO NOTHING` and acknowledges the message after the commit. A message that arrives again changes nothing and is logged as `duplicate <event_id>`.

A *different* event with a sequence number that is already taken is not a duplicate. The unique index refuses it, and the consumer logs `conflict` with the full event and moves on. **That event is not stored.** In practice this happens only when the edge database was deleted.

### Starting again

If you delete the edge database (`artifacts/voltguard.db`), empty the cloud table as well, because sequence numbers start again at 1:

```sh
docker --context colima-voltguard exec voltguard-postgres-1 psql -U voltguard -c "TRUNCATE events"
```

## Queries

Open a prompt (leave out `--context` if you use another Docker setup):

```sh
docker --context colima-voltguard exec -it voltguard-postgres-1 psql -U voltguard
```

```sql
-- History of one vehicle
SELECT sequence, event_time, event_type, state, score, suspected_cell
FROM events WHERE vehicle_id = 'vin_43' ORDER BY sequence;

-- Latest state of every vehicle
SELECT DISTINCT ON (vehicle_id) vehicle_id, state, fault_seen, event_time
FROM events ORDER BY vehicle_id, sequence DESC;

-- When each fault was first seen
SELECT vehicle_id, event_time, state, suspected_cell
FROM events WHERE event_type = 'fault_seen_change' ORDER BY event_time;
```

## Sequence check

`queries/sequence_report.sql` lists, per vehicle, missing sequence numbers and events that arrived after a later one. `python -m voltguard sequences` runs it on this database. It also runs with every report and after every failure test. It cannot see events missing from the very end of a sequence, because nothing follows them. The failure tests cover that by comparing with the edge outbox.

Last run on the local database:

<!-- generated:cloud-sequences -->
PostgreSQL was not running at the last report, so its contents were not checked. Each failure test above checks its own database.
<!-- end:cloud-sequences -->

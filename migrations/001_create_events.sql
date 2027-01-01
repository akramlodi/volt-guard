-- One row per diagnostic event. See docs/cloud-db.md.
CREATE TABLE events (
    event_id       uuid             PRIMARY KEY,
    vehicle_id     text             NOT NULL,
    sequence       bigint           NOT NULL CHECK (sequence >= 1),
    event_time     timestamptz      NOT NULL,
    event_type     text             NOT NULL,
    state          text             NOT NULL,
    score          double precision CHECK (score BETWEEN 0 AND 1),
    fault_seen     boolean          NOT NULL,
    suspected_cell integer          CHECK (suspected_cell >= 1),
    schema_version integer          NOT NULL,
    received_at    timestamptz      NOT NULL DEFAULT clock_timestamp()
);

CREATE UNIQUE INDEX events_vehicle_sequence ON events (vehicle_id, sequence);

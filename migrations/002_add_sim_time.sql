-- Replay time in seconds. Null for events stored before this column existed.
ALTER TABLE events ADD COLUMN sim_time_s double precision CHECK (sim_time_s >= 0);

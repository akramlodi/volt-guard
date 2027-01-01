-- Per vehicle: missing sequence numbers and events that arrived after a later one.
-- Plain window functions, so the same text runs on PostgreSQL and, in tests, SQLite.
-- Loss at the very end of a sequence cannot be seen from here: nothing follows it.
WITH ordered AS (
    SELECT vehicle_id, sequence,
           sequence - COALESCE(LAG(sequence) OVER (PARTITION BY vehicle_id ORDER BY sequence), 0) - 1 AS skipped,
           MAX(sequence) OVER (PARTITION BY vehicle_id ORDER BY received_at, sequence
                               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS highest_before
    FROM events
)
SELECT vehicle_id,
       COUNT(*) AS events,
       MAX(sequence) AS last_sequence,
       SUM(CASE WHEN skipped > 0 THEN 1 ELSE 0 END) AS gaps,
       CAST(SUM(skipped) AS bigint) AS missing_events,
       SUM(CASE WHEN sequence < highest_before THEN 1 ELSE 0 END) AS out_of_order
FROM ordered
GROUP BY vehicle_id
ORDER BY vehicle_id

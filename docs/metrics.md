# Metrics

Three processes expose Prometheus metrics, each on its own `/metrics` endpoint bound to 127.0.0.1. Prometheus runs in Docker and scrapes them every 5 seconds.

| Process | Prometheus job | Endpoint |
|---|---|---|
| `serve` (diagnostics) | `edge` | `http://127.0.0.1:8000/metrics` |
| `publish` | `publisher` | `http://127.0.0.1:9101/metrics` |
| `consume` | `consumer` | `http://127.0.0.1:9102/metrics` |

## Running it

```sh
.venv/bin/python -m voltguard prometheus up    # UI at http://127.0.0.1:9090; stop with: prometheus down
```

Start the processes as described in [mqtt.md](mqtt.md#running-it), then check `http://127.0.0.1:9090/targets`. A process that is not running shows as down there, which is expected. Prometheus keeps at most 7 days or 512 MB of data in the `prometheus-data` volume.

Ports and histogram buckets are in `configs/metrics.yaml`. If you change a port there, with `--port` on `serve`, or with `--metrics-port` on `publish` or `consume`, change `deploy/prometheus.yml` too. Prometheus reaches the host as `host.docker.internal`, which works with Colima and Docker Desktop on a Mac. Plain Docker on Linux would need extra setup.

There is no authentication on the endpoints or the UI, so keep them on localhost.

## Metrics

| Name | Type | Process | Meaning | Example query |
|---|---|---|---|---|
| `voltguard_outbox_depth` | gauge | `publish` | Events stored at the edge and not yet confirmed by the broker. Read from the outbox on every scrape | `max_over_time(voltguard_outbox_depth[1h])` |
| `voltguard_publish_latency_seconds` | histogram | `publish` | Time to send one event and have the broker confirm that it is saved, including connecting if needed. Successful attempts only | `histogram_quantile(0.95, sum by (le) (rate(voltguard_publish_latency_seconds_bucket[5m])))` |
| `voltguard_publish_retries_total` | counter | `publish` | Attempts to send an event that had been tried before, whatever the outcome | `increase(voltguard_publish_retries_total[1h])` |
| `voltguard_publish_failures_total` | counter | `publish` | Attempts that the broker did not confirm | `rate(voltguard_publish_failures_total[5m]) > 0` |
| `voltguard_seconds_since_last_publish` | gauge | `publish` | Time since the last successful publish. Continues across restarts. NaN if nothing was ever sent | `voltguard_seconds_since_last_publish > 300 and voltguard_outbox_depth > 0` |
| `voltguard_events_stored_total` | counter | `consume` | Events committed to PostgreSQL | `rate(voltguard_events_stored_total[5m])` |
| `voltguard_duplicates_ignored_total` | counter | `consume` | Events received again and dropped | `increase(voltguard_duplicates_ignored_total[1h])` |
| `voltguard_inference_latency_seconds` | histogram | `serve` | Time to score one window with all three models. Excludes feature extraction. With `--runtime cpp` it is the two gate models, feature extraction and the pipe | `histogram_quantile(0.95, sum by (le) (rate(voltguard_inference_latency_seconds_bucket[5m])))` |
| `voltguard_missed_deadlines_total` | counter | `serve` | Telemetry snapshots still being processed when the next one was due | `rate(voltguard_missed_deadlines_total[5m])` |
| `voltguard_process_resident_memory_bytes` | gauge | all three | Resident memory, from psutil | `voltguard_process_resident_memory_bytes / 1e6` |

## Reading them correctly

- **Time since the last publish grows when there is nothing to send.** Events are rare, so this alone is not a fault. Combine it with the outbox depth, as in the example query.
<!-- generated:metrics-caveats -->
- **The missed-deadline counter only means something at real-time replay.** The outage test replays at 1,200 times real time, which leaves 8.33 ms per snapshot instead of 10 s. Its 275 missed deadlines are an artefact of the test speed, not a failure of the service.
- **Inference latency in the running service is not directly comparable with the benchmark.** The service's figure (about 7.5 ms at p50) includes overhead that the benchmark does not, because 5 vehicles are replayed and scored by threads of one Python process. The benchmark scores one window at a time with nothing else running.
<!-- end:metrics-caveats -->
- The deadline is the 10 s sample period divided by `speedup` in `configs/server.yaml`. Set `speedup: 1` before using the counter to judge the service.
- **Counters start at zero when a process starts.** `rate()` and `increase()` allow for that. Counts made after the last scrape before a crash are lost, so use the database, not Prometheus, to check for lost events.
- **No metric has a vehicle label.** Per-vehicle state is in the API and the databases.

## Recorded during the outage test

`python -m voltguard outage` runs Prometheus alongside the [outage test](mqtt.md#failure-tests), scraping every second, and compares what it recorded with the outbox, PostgreSQL and the logs. The test fails if they differ.

<!-- generated:metrics-outage -->
Result: **Prometheus matches**.

| Metric | Prometheus | Expected | Expected figure from |
| --- | --- | --- | --- |
| `voltguard_outbox_depth`, peak | 300 | 300 | outbox: events queued when the broker was down |
| `voltguard_outbox_depth`, after recovery | 0 | 0 | outbox: empty |
| `voltguard_publish_latency_seconds_count` | 413 | 413 | outbox: events sent, plus those sent twice |
| `voltguard_publish_retries_total` | 26 | 26 | outbox: attempts after the first |
| `voltguard_publish_failures_total` | 6 | 6 | publisher log |
| `voltguard_events_stored_total` | 393 | 393 | PostgreSQL: rows |
| `voltguard_duplicates_ignored_total` | 20 | 20 | consumer log |

Outbox depth at each scrape while the broker was down: 33, 70, 108, 145, 183, 220, 258, 295, 300. The publisher was killed and restarted halfway. By the end, the last successful publish was 12.3 s ago.

Publish latency was about 0.6 ms at p50 and 1.3 ms at p95.

The diagnostics service replayed 5 vehicles at 1200 times real time throughout, with a database of its own. It scored 465 windows, at about 7.48 ms at p50 and 22.82 ms at p95, and missed 275 deadlines of 8.33 ms.

Resident memory: edge 244 MB, publisher 78 MB, consumer 89 MB. Prometheus 3.17.0 was using 35.25MiB (container limit 512MiB, Docker VM 1959 MiB).

Measured 2027-01-01T06:55:47+00:00. Latencies are estimated from histogram buckets and are indicative only.
<!-- end:metrics-outage -->

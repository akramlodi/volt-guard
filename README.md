# VoltGuard

Read-only predictive battery diagnostics prototype for a high-voltage electric motorcycle, inspired by Raptee's T30. It replays recorded battery telemetry over a simulated CAN bus, scores it with three models, checks it against rules, and reports one of four states: Normal, Monitor, Service recommended or Data unavailable.

> **Disclaimers**
> - Prototype only. Not safety-critical. Not for use on real vehicles.
> - Not affiliated with Raptee. Vehicle specifications are unverified.
> - CH-BatteryGen is partly generated: its authors produced it with AI techniques from real vehicle data. Results here say nothing about performance on a real motorcycle.

## Run it

Requires macOS on Apple silicon and [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m voltguard report  # download (386 MB), check, train, evaluate, benchmark, rewrite results and docs
.venv/bin/python -m voltguard serve   # dashboard at http://127.0.0.1:8000
.venv/bin/python -m pytest
```

`python -m voltguard --help` lists the individual steps.

Events and fault-seen flags are kept in `artifacts/voltguard.db` between restarts. Nothing in the program clears a flag. To start again with no history, stop the server and delete that file, or use another one with `serve --db PATH`. If you also use PostgreSQL, [empty it too](docs/cloud-db.md#starting-again).

### Publish events over MQTT to PostgreSQL (optional, needs Docker)

Each command runs in its own terminal, alongside `serve`:

```sh
.venv/bin/python -m voltguard broker up   # Mosquitto on 127.0.0.1:1883, no authentication
.venv/bin/python -m voltguard postgres up # PostgreSQL on 127.0.0.1:5432, development password
.venv/bin/python -m voltguard consume     # cloud consumer, writes to PostgreSQL
.venv/bin/python -m voltguard publish     # edge publisher, sends the outbox
.venv/bin/python -m voltguard prometheus up   # optional: metrics UI at http://127.0.0.1:9090
```

State changes and fault-seen flags are queued on disk, survive broker and database outages, and are stored once each. `python -m voltguard outage` and `python -m voltguard broker-kill` test this and record the results. See [docs/mqtt.md](docs/mqtt.md) for Docker setup, the payload and the delivery guarantees, and [docs/cloud-db.md](docs/cloud-db.md) for the database. `serve`, `publish` and `consume` each expose Prometheus metrics, listed with example queries in [docs/metrics.md](docs/metrics.md). To stop the containers and keep their data, use `down` instead of `up`.

When reading the metrics:

<!-- generated:readme-metrics -->
- **The missed-deadline counter only means something at real-time replay.** The outage test replays at 1,200 times real time, which leaves 8.33 ms per snapshot instead of 10 s. Its 275 missed deadlines are an artefact of the test speed, not a failure of the service.
- **Inference latency in the running service is not directly comparable with the benchmark.** The service's figure (about 7.5 ms at p50) includes overhead that the benchmark does not, because 5 vehicles are replayed and scored by threads of one Python process. The benchmark scores one window at a time with nothing else running.
<!-- end:readme-metrics -->

### Run the models in C++ (optional)

A small C++ service can compute the two gate scores in place of Python. Everything else, including the rules, stays in Python.

```sh
brew install cmake
(cd cpp && cmake --workflow --preset release)        # configure, build and test
.venv/bin/python -m voltguard serve --runtime cpp    # dashboard, with the gate models in C++
```

`python -m voltguard cpp-parity` checks that both runtimes give the same scores and alerts, and `cpp-benchmark` times them. [docs/cpp-runtime.md](docs/cpp-runtime.md) has the design, the format and the results.

## Results

<!-- generated:readme-results -->
5-fold cross-validation over vehicle IDs: 88 normal vehicles (5,420.6 h) and 79 faulty. Each vehicle is tested once, by models that never saw it. Delay is counted from the start of a faulty vehicle's recording, because the dataset has no fault onset time.

**Service recommended**

| Measure | Mean over folds | Range over folds | All vehicles pooled | 95% CI, pooled |
| --- | --- | --- | --- | --- |
| Precision | 93.9% | 86.7% to 100.0% | 93.7% | 86.0% to 97.3% |
| Recall | 93.6% | 86.7% to 100.0% | 93.7% | 86.0% to 97.3% |
| False alarms per 100 h | 0.11 | 0.00 to 0.27 | 0.11 | 0.02 to 0.22 |
| Median delay (h) | 3.83 | 1.82 to 6.57 | 3.37 | 1.21 to 6.20 |

**Monitor or higher**

| Measure | Mean over folds | Range over folds | All vehicles pooled | 95% CI, pooled |
| --- | --- | --- | --- | --- |
| Precision | 91.1% | 80.0% to 100.0% | 90.5% | 82.3% to 95.1% |
| Recall | 96.2% | 93.3% to 100.0% | 96.2% | 89.4% to 98.7% |
| False alarms per 100 h | 0.28 | 0.00 to 0.56 | 0.28 | 0.10 to 0.50 |
| Median delay (h) | 2.54 | 1.31 to 4.00 | 1.96 | 0.71 to 3.22 |

Service recommended, by fault:

| Fault | Detected | Median delay | Worst delay |
| --- | --- | --- | --- |
| self discharge | 16/19 | 12.17 h | 49.71 h |
| high resistance | 30/30 | 1.08 h | 1.21 h |
| low capacity | 28/30 | 6.71 h | 77.18 h |

- Vehicle-ID split check: passed. No vehicle ID is shared between train, validation and test in the primary split or any fold, and none of the 3,340 recorded sessions appears on both sides under different IDs.
- Leakage probe: passed. A model given only current and pack voltage reaches a mean ROC AUC of 0.5649 over the folds (0.5454 to 0.593; primary test split 0.5621). 0.5 means no leakage and the limit is 0.65.
<!-- end:readme-results -->

Full results, including the original single split, each model alone and the benchmark, are in [docs/results/summary.md](docs/results/summary.md). Known weaknesses are in [docs/limitations.md](docs/limitations.md).

### INT8 model

<!-- generated:readme-int8 -->
INT8 quantization reduced the model file by 39.6%. On this machine it was also slightly faster (rounds won out of 8 test rounds: 8 at p50, 8 at p95, 8 at p99), but by only 3.1 us at p50. One window arrives every 5 minutes per vehicle, so the difference has no practical effect here.

| CNN, one window | Size | p50 (us) | p95 (us) | p99 (us) |
| --- | --- | --- | --- | --- |
| float32 | 27.0 KiB | 13.0 | 13.5 | 14.3 |
| INT8 | 16.3 KiB | 9.9 | 10.4 | 10.6 |

Indicative only: one laptop, with calls to the two models alternated.
<!-- end:readme-int8 -->

## How it works

```
dataset -> CAN replay -> snapshot checks -> hard limits ------------------+
           (virtual)     (CRC, range,    -> 10 min window -> rule evidence +-> state machine -> SQLite -> API, dashboard
                          timeout)                        -> model scores -+
```

- **Hard limits** act on raw samples and go straight to "Service recommended", whatever the models say.
- **Models never alert alone.** A window counts only if a rule finds an outlying cell and both XGBoost and the CNN agree. The Isolation Forest is shown for information only.
- **Repeated evidence on the same cell** is needed before the state changes.
- **Alerts clear, history does not.** The live state returns to Normal after 6 operating hours without confirmed evidence. Any Monitor or Service recommended event also sets a permanent fault-seen flag for that vehicle, shown as "Fault seen earlier" once the alert clears and listed at `/api/fault-seen`.
- **Missing or implausible data** gives "Data unavailable", not a fault.

| Path | Contents |
|---|---|
| `configs/` | Dataset subset, message schema, windows, models, rules, evaluation, server, MQTT, PostgreSQL, metrics, inference runtime |
| `voltguard/` | `dataset`, `can_codec`, `replay`, `features`, `models`, `rules`, `engine`, `store`, `service`, `api`, `payload`, `outbox`, `publisher`, `consumer`, `cloud`, `metrics`, `prometheus`, `stack`, `outage`, `cpp_runtime`, `cpp_compare`, `evaluate`, `crossval`, `benchmark`, `report` |
| `cpp/` | C++ inference service and its tests |
| `deploy/` | Docker Compose file, Mosquitto and Prometheus config |
| `migrations/`, `queries/` | PostgreSQL schema and report query |
| `docs/` | [MQTT](docs/mqtt.md), [cloud database](docs/cloud-db.md), [metrics](docs/metrics.md), [C++ runtime](docs/cpp-runtime.md), [CAN schema](docs/can_schema.md), [limitations](docs/limitations.md), [roadmap](docs/roadmap.md), results |

## Data licence

CH-BatteryGen is CC BY-NC-SA 4.0, for non-commercial research only, and must not be redistributed. It is downloaded from the authors' release and never committed.

> China Automotive Engineering Research Institute, Huawei. (2025). *CAERI-Huawei AI-generated power battery dataset for new energy vehicles (CH-BatteryGen)* (Version 1.0) [Data set]. https://github.com/CH-BatteryGen/dataset-warehouse

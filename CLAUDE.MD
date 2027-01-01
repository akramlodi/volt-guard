# VoltGuard

## What this is
VoltGuard is a read-only predictive diagnostics prototype for a high-voltage electric motorcycle, inspired by Raptee's T30. It is not affiliated with Raptee and uses only public specifications. It observes telemetry, scores anomalies with ML, and reports diagnostic states. It never controls any vehicle system.

## Scope
Build only the active scope. The items under "Deferred" are out of scope. Do not build, scaffold, or add dependencies for them until I explicitly ask.

**MVP (done):**
- Dataset: CH-BatteryGen, using a subset that fits comfortably on a laptop. Do not download the 38 GB Zenodo dataset.
- Telemetry replay from the dataset onto a simulated CAN bus.
- Feature windows, an XGBoost baseline, an Isolation Forest, and a compact 1D CNN exported to ONNX and quantized to INT8.
- A rule engine and diagnostic state machine.
- A local SQLite event store.
- A FastAPI backend serving one static HTML dashboard.
- Tests and a benchmark script.

**Phase 2 (active):**
- MQTT sync: publish diagnostic events through an offline outbox to a local broker (P2-M1, done).
- PostgreSQL as the cloud-side event store, with plain SQL migration files (P2-M2, done). Do not add Alembic or another migration tool without asking.
- Prometheus metrics for the edge service, publisher and consumer (P2-M3, done). No Grafana.
- C++ inference runtime: feature extraction and the two gate models in C++, compared with Python (P2-M4, active). Rules, state machine, outbox, MQTT and database stay in Python.

**Deferred (do not build):** the Next.js dashboard (will not be built), TimescaleDB, Raspberry Pi deployment, real CAN hardware or SocketCAN, authentication, and OTA updates.

**Removed from the project:** the RAG assistant. Do not create code, dependencies, or placeholder files for it.

## Hard rules
1. **Read-only.** Never write code that sends commands to a BMS, motor controller, brakes, or any other actuator.
2. **Rules override the model.** Never raise an alert from ML output alone. Hard limits always take precedence.
3. **Split by vehicle ID.** Train and test splits must never be random row splits.
4. **Reproducible numbers.** Every reported metric must come from a script in the repo. Never type numbers by hand.
5. **Report the right metrics.** Report false alarms per 100 operating hours and detection delay alongside precision, recall, and F1.
6. **Config, not code.** Put thresholds and window settings in `configs/`, not hardcoded.
7. **Tests gate progress.** A milestone is done only when its tests pass. If tests fail twice in a row, stop and report the failure.
8. **Ask first** before adding a dependency that is not in the approved stack or changing the data schema.

## Environment
- Machine: MacBook Air M4 (Apple silicon), 16 GB RAM, macOS.
- SocketCAN and `vcan` do not exist on macOS. Use python-can's `virtual` bus. Any Linux-only code must be optional and isolated.
- Docker Desktop's CPU and memory limits apply to the whole Linux VM, so benchmark numbers are indicative only. Label them that way in the docs.
- Python 3.11 or newer in a virtual environment, with dependencies pinned in `requirements.txt`.
- Use the ONNX Runtime CPU execution provider.

## Approved stack
Python, NumPy, Pandas or Polars, scikit-learn, XGBoost, PyTorch, ONNX, ONNX Runtime, python-can, FastAPI, SQLite, pytest, Hypothesis, psutil, paho-mqtt (phase 2), Mosquitto, PostgreSQL and Prometheus in Docker Compose (phase 2), psycopg 3 (phase 2), prometheus-client (phase 2), C++20 with CMake and the ONNX Runtime C++ API (phase 2). Dashboard: plain HTML with vanilla JavaScript, optionally Chart.js from a CDN.

## Data and schema
- Signal definitions live in `configs/schema.yaml`. Treat them as placeholders until confirmed.
- CH-BatteryGen is partly generated from real vehicle data. State this in the README.
- Raptee's CAN protocol is not public. Our message schema is our own and must be documented in `docs/`.

## Diagnostic states
Normal, Monitor, Service recommended, Data unavailable. Thresholds and window counts live in `configs/rules.yaml`.

## Definition of done (each milestone)
- The code runs on the Mac with one documented command.
- All tests pass.
- Results are written to `docs/results/` by a script.
- `README.md` and `docs/limitations.md` are updated.
- The work is committed with the milestone ID in the message.

## Required README disclaimers
Prototype only. Not safety-critical. Not for use on real vehicles. Not affiliated with Raptee. Vehicle specifications are unverified.

Maintain a project roadmap or progress document in the repository.

Work incrementally, verify implementations through tests and actual execution, and document results at each milestone.

Make meaningful Git commits at logical checkpoints without overwriting existing work.

You have autonomy over minor implementation details, architecture choices, hyperparameters, folder structures and phase breakdowns. Ask me only when a decision materially changes the project scope or requires external resources.
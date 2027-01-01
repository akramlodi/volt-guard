# Roadmap

| ID | Milestone | Status |
|---|---|---|
| M1 | Dataset subset, schema, split by vehicle | done |
| M2 | CAN codec and replay on a virtual bus | done |
| M3 | Feature windows, XGBoost, Isolation Forest, 1D CNN to ONNX INT8 | done |
| M4 | Rule engine, state machine, SQLite store, system evaluation | done |
| M5 | FastAPI backend and dashboard | done |
| M6 | Benchmark and final documentation | done |
| H1 | Hardening: fault-seen flag, INT8 wording, cross-validation, rerun checks | done |
| P2-M1 | MQTT event publishing with an offline outbox | done |
| P2-M2 | PostgreSQL as the cloud event store, broker durability | done |
| P2-M3 | Prometheus metrics for the edge service, publisher and consumer | done |
| P2-M4 | C++ inference service, compared with Python | done |

The Next.js dashboard will not be built. Other deferred items are listed in CLAUDE.md and are not started. The RAG assistant has been removed from the project.

## Possible next steps within the MVP
- Choose rule settings inside each fold, so cross-validation covers them too.
- Add the NCM half of the dataset as a second chemistry.
- Confirm the placeholder signal schema.

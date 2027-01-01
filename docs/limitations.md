# Limitations

## Data
- CH-BatteryGen is AI-generated from real vehicle data. It is car data from 28-cell LFP packs (about 90 V), not motorcycle data.
- Only 28-cell LFP vehicles are used. In the full LFP set no high-resistance or low-capacity vehicle has a 124-cell pack, so pack size would reveal the label.
- SOC is not a model input. High-resistance and self-discharge vehicles never report more than 95% SOC while the others reach 99%. This is an artefact of the dataset.
- Labels are per vehicle. There is no fault onset time.
- Session order is taken from the file index. Sessions are not continuous with each other.
- The data is CC BY-NC-SA 4.0, for non-commercial research only, and must not be redistributed. It is gitignored.

## Evaluation
<!-- generated:limitations-evaluation -->
- The sample is small. Over all 79 faulty vehicles, the 95% interval for recall is 86.0% to 97.3%. On the primary test split alone, with 16 faulty vehicles, it is 71.7% to 98.9%.
- The primary test split shows 0 Service recommended false alarms, but cross-validation shows 6 in 5,420.6 h: 0.11 per 100 h, 95% interval 0.02 to 0.22. Use the cross-validated figure.
- Results vary between folds: recall from 86.7% to 100.0%, median delay from 1.82 h to 6.57 h.
- Detection delay is measured from the start of a faulty vehicle's recording, not from fault onset, which the dataset does not give. The worst cross-validated delay is 77.18 h.
- The fault-seen flag is permanent, so a false alarm also leaves it set. In cross-validation 8 of 88 normal vehicles would end up flagged.
<!-- end:limitations-evaluation -->
- Rule and state machine settings were chosen once, on the primary train and validation vehicles, and are not re-chosen per fold. Cross-validation tests the models on unseen vehicles but not the choice of rules, so it may be slightly optimistic.
- Fold results are not independent, because their training sets overlap.
- False alarm rates assume the mix of driving and charging in this dataset.

## Detection
- Single windows rarely reveal self-discharge or low capacity. Detection depends on accumulating evidence, which can take many operating hours. Mild self-discharge can be missed.
- An alert clears after 6 operating hours without a confirmed window, even if the fault is still there. This happens often with intermittent evidence, so the live state can read Normal on a faulty vehicle. The permanent fault-seen flag records that an alert happened. It does not say whether the fault is still present.
- The state machine keeps one history per vehicle and names one suspect cell. Two weak cells at once are not handled specially.
- Evidence rules look for a single cell that stands out from the pack median. A fault that affects all cells equally would be missed.
- Hard limits are generic LFP values, not a manufacturer's. The overvoltage limit is above the usual 3.65 V charge cutoff because some normal vehicles in the dataset exceed it.

## Platform
- The CAN bus is python-can's in-process virtual bus. It has no arbitration, bus load or electrical errors.
- Simulated time travels in message timestamps, which a real bus would not carry.
- Benchmark figures are indicative only. They come from one laptop with no thermal control.
- The MQTT broker has no authentication or TLS, and PostgreSQL uses a fixed development password. Prometheus and the `/metrics` endpoints have no authentication either. All are bound to localhost. Delivery limits are listed in [mqtt.md](mqtt.md).
- Surviving a broker kill depends on how Mosquitto 2.1.4 orders its work, not on the MQTT standard. Power loss is not tested.
- Metrics counters reset when a process restarts, and counts since the last scrape are lost in a crash. The missed-deadline counter is only meaningful at real-time replay. See [metrics.md](metrics.md#reading-them-correctly).
- The C++ inference service builds only on macOS with Apple silicon. Feature parity relies on the order in which NumPy 2.6.0 adds numbers on that platform, so rerun `cpp-parity` after upgrading NumPy, XGBoost or ONNX Runtime.
- With the C++ service the features are computed twice, because the rules still need them in Python. Its benchmark covers the inference path, not the whole engine.
- There are no alerting rules and no Grafana.
- The API has no authentication and listens on localhost only.

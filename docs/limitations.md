# Limitations

## Data
- CH-BatteryGen is AI-generated from real vehicle data. It is car data from 28-cell LFP packs (about 90 V), not motorcycle data.
- Only 28-cell LFP vehicles are used. In the full LFP set no high-resistance or low-capacity vehicle has a 124-cell pack, so pack size would reveal the label.
- SOC is not a model input. High-resistance and self-discharge vehicles never report more than 95% SOC while the others reach 99%. This is an artefact of the dataset.
- Labels are per vehicle. There is no fault onset time.
- Session order is taken from the file index. Sessions are not continuous with each other.
- The data is CC BY-NC-SA 4.0, for non-commercial research only, and must not be redistributed. It is gitignored.

## Evaluation
- The test split is small: 34 vehicles, of which only 4 have self-discharge. Confidence intervals are wide.
- Rule and state machine settings were chosen on the validation split, so validation figures are optimistic. The test split was not used for tuning.
- Detection delay is measured from the start of a faulty vehicle's recording, not from fault onset, which the dataset does not give.
- Vehicle-level false alarm rates assume the mix of driving and charging in this dataset.

## Detection
- Single windows rarely reveal self-discharge or low capacity. Detection depends on accumulating evidence, which can take many operating hours. Mild self-discharge can be missed.
- An alert clears after 6 operating hours without a confirmed window, even if the fault is still there. This happens often with intermittent evidence, so the event history matters more than the current state. The results table shows how often.
- The state machine keeps one history per vehicle and names one suspect cell. Two weak cells at once are not handled specially.
- Evidence rules look for a single cell that stands out from the pack median. A fault that affects all cells equally would be missed.
- Hard limits are generic LFP values, not a manufacturer's. The overvoltage limit is above the usual 3.65 V charge cutoff because some normal vehicles in the dataset exceed it.

## Platform
- The CAN bus is python-can's in-process virtual bus. It has no arbitration, bus load or electrical errors.
- Simulated time travels in message timestamps, which a real bus would not carry.
- Benchmark figures are indicative only. They come from one laptop with no thermal control.
- The API has no authentication and listens on localhost only.

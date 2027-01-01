# Limitations

## Data
- CH-BatteryGen is AI-generated from real vehicle data. It is car data from 28-cell LFP packs (about 90 V), not motorcycle data.
- Only 28-cell LFP vehicles are used. In the full LFP set no high-resistance or low-capacity vehicle has a 124-cell pack, so pack size would reveal the label.
- SOC is not a model input. High-resistance and self-discharge vehicles never report more than 95% SOC while the others reach 99%. This is an artefact of the dataset.
- Labels are per vehicle. There is no fault onset time.
- Session order is taken from the file index. Sessions are not continuous with each other.
- The data is CC BY-NC-SA 4.0, for non-commercial research only, and must not be redistributed. It is gitignored.

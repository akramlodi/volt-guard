# VoltGuard

Read-only predictive battery diagnostics prototype for a high-voltage electric motorcycle, inspired by Raptee's T30.

> **Disclaimers**
> - Prototype only. Not safety-critical. Not for use on real vehicles.
> - Not affiliated with Raptee. Vehicle specifications are unverified.
> - CH-BatteryGen is partly generated: its authors produced it with AI techniques from real vehicle data. Results here say nothing about performance on a real motorcycle.

## Setup

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m voltguard prepare   # 386 MB download, about 1.6 GB on disk
.venv/bin/python -m pytest
```

Progress is tracked in [docs/roadmap.md](docs/roadmap.md).

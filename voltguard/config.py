"""Configuration loading. Thresholds and window settings live in configs/."""
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    """Load configs/<name>.yaml. Callers must treat the result as read-only."""
    with open(ROOT / "configs" / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    return ROOT / load("dataset")["paths"][key]

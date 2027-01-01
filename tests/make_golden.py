"""Writes cpp/tests/golden.bin: synthetic windows with the output of voltguard/features.py.

Rerun after changing the features: `.venv/bin/python tests/make_golden.py`. The windows are
synthetic because the dataset must not be redistributed. A test checks that the file is current.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
FILE = ROOT / "cpp" / "tests" / "golden.bin"


def windows() -> np.ndarray:
    from conftest import make_samples
    w = [make_samples(60, seed=1), make_samples(60, seed=2, current=-60, status=1),
         make_samples(60, seed=3, bad_cell=4, resistance=0.002), make_samples(60, seed=4, bad_cell=27, resistance=0.01)]
    still = make_samples(60, seed=5)
    still[:, 1] = 0                          # no current, so the slope has nothing to work with
    equal = make_samples(60, seed=6)
    equal[:, 6:] = np.float32(3.301)         # every cell the same
    clipped = make_samples(60, seed=7)
    clipped[10:20, 9] = 2.1                  # deviation beyond the clip limit
    return np.stack([*w, still, equal, clipped])


def content() -> bytes:
    from voltguard.features import channels, features
    w = windows()
    return np.uint32(len(w)).tobytes() + b"".join(
        a[None].tobytes() + features(a[None]).tobytes() + channels(a[None]).tobytes() for a in w)


if __name__ == "__main__":
    FILE.write_bytes(content())
    print(f"wrote {FILE}")

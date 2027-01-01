import numpy as np
import pytest

from voltguard.config import load, path


def make_samples(n=120, seed=0, current=3.0, status=3, bad_cell=None, resistance=0.0):
    """Synthetic healthy pack; optionally one cell with extra series resistance."""
    rng = np.random.default_rng(seed)
    cells = load("dataset")["n_cells"]
    i = np.round(current + rng.normal(0, 20, n), 1)
    v = 3.30 - 0.0002 * i[:, None] + rng.normal(0, 0.0008, (n, cells))
    if bad_cell is not None:
        v[:, bad_cell] -= resistance * i
    v = np.round(v, 3)
    base = np.column_stack([np.round(v.sum(1), 1), i, np.full(n, 70), np.full(n, status),
                            np.full(n, 26), np.full(n, 25)])
    return np.hstack([base, v]).astype(np.float32)


@pytest.fixture
def healthy():
    return make_samples()


needs_data = pytest.mark.skipif(not (path("processed_dir") / "vin_41.npz").exists(),
                                reason="run `python -m voltguard prepare` first")

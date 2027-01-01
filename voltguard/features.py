"""Feature windows. One code path serves both training and online use.

SOC is deliberately absent: in this dataset its maximum differs by class
(see docs/limitations.md).
"""
import numpy as np

from .config import load
from .dataset import IDX, N_BASE

CONTEXT = ("charging", "current_mean", "current_std", "current_absmax", "voltage_mean", "voltage_change")
HEALTH = (
    "dev_min", "dev_min2", "dev_max", "dev_max2", "dev_gap_low", "dev_gap_high", "dev_std",
    "res_min", "res_min2", "res_max", "res_max2", "res_gap_low", "res_gap_high",
    "drift_min", "drift_max", "spread_mean", "spread_max", "temp_spread_max",
)
FEATURES = CONTEXT + HEALTH
N_CHANNELS = 9


def window_ends(n: int, length: int, stride: int) -> np.ndarray:
    """Exclusive end index of every full window in a session of n samples."""
    return np.arange(length, n + 1, stride)


def make_windows(samples: np.ndarray) -> np.ndarray:
    """(n, signals) -> (windows, length, signals). Never spans sessions."""
    w = load("features")["window"]
    ends = window_ends(len(samples), w["length"], w["stride"])
    return samples[ends[:, None] + np.arange(-w["length"], 0)]


def _extremes(x):
    s = np.partition(x, (0, 1, -2, -1), axis=1)
    return s[:, 0], s[:, 1], s[:, -1], s[:, -2]


def features(w: np.ndarray) -> np.ndarray:
    """(windows, length, signals) -> (windows, len(FEATURES)).

    Voltages are in mV and resistances in mOhm. `dev` is a cell's mean
    deviation from the pack median. `res` is the slope of that deviation
    against current: a high-resistance cell sags under discharge, so its slope
    is negative.
    """
    w = w.astype(np.float64)
    cells, cur = w[:, :, N_BASE:] * 1000, w[:, :, IDX["sum_current"]]
    med = np.median(cells, axis=2)
    dev = cells - med[:, :, None]
    mean_dev = dev.mean(1)
    dmin, dmin2, dmax, dmax2 = _extremes(mean_dev)
    ci = cur - cur.mean(1, keepdims=True)
    # +1 A^2 keeps the slope near zero when current barely moves.
    res = np.einsum("nt,ntc->nc", ci, dev) / cur.shape[1] / (ci.var(1)[:, None] + 1.0)
    rmin, rmin2, rmax, rmax2 = _extremes(res)
    third = w.shape[1] // 3
    drift = dev[:, -third:].mean(1) - dev[:, :third].mean(1)
    spread = cells.max(2) - cells.min(2)
    return np.column_stack([
        w[:, -1, IDX["charge_status"]] == 1, cur.mean(1), cur.std(1), np.abs(cur).max(1),
        med.mean(1), med[:, -third:].mean(1) - med[:, :third].mean(1),
        dmin, dmin2, dmax, dmax2, dmin2 - dmin, dmax - dmax2, mean_dev.std(1),
        rmin, rmin2, rmax, rmax2, rmin2 - rmin, rmax - rmax2,
        drift.min(1), drift.max(1), spread.mean(1), spread.max(1),
        (w[:, :, IDX["max_temp"]] - w[:, :, IDX["min_temp"]]).max(1),
    ]).astype(np.float32)


def channels(w: np.ndarray) -> np.ndarray:
    """(windows, length, signals) -> CNN input (windows, N_CHANNELS, length)."""
    s = load("features")["cnn_scales"]
    cells = w[:, :, N_BASE:]
    med = np.median(cells, axis=2)
    dev = np.partition(cells - med[:, :, None], (0, 1, -2, -1), axis=2)
    clip = s["deviation_clip"]
    d = [np.clip(v / s["deviation"], -clip, clip)
         for v in (dev[:, :, 0], dev[:, :, 1], dev[:, :, -2], dev[:, :, -1], dev.std(2))]
    return np.stack([
        w[:, :, IDX["sum_current"]] / s["current"],
        (med - s["median_voltage_offset"]) / s["median_voltage"], *d,
        (w[:, :, IDX["max_temp"]] - w[:, :, IDX["min_temp"]]) / s["temp_spread"],
        (w[:, :, IDX["charge_status"]] == 1).astype(np.float32),
    ], axis=1).astype(np.float32)


def suspect_cell(w: np.ndarray) -> np.ndarray:
    """Zero-based index of the cell deviating most from the pack median."""
    cells = w[:, :, N_BASE:].astype(np.float64)
    dev = (cells - np.median(cells, axis=2, keepdims=True)).mean(1)
    return np.abs(dev).argmax(1)

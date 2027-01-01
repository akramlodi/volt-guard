import numpy as np
from conftest import make_samples
from hypothesis import given, settings, strategies as st

from voltguard import features as F
from voltguard.config import load

W = load("features")["window"]


@given(n=st.integers(0, 500))
def test_windows_stay_inside_the_session(n):
    ends = F.window_ends(n, W["length"], W["stride"])
    assert len(ends) == max(0, (n - W["length"]) // W["stride"] + 1)
    assert all(W["length"] <= e <= n for e in ends)


def test_shapes_and_soc_is_not_an_input(healthy):
    w = F.make_windows(healthy)
    X, C = F.features(w), F.channels(w)
    assert X.shape == (len(w), len(F.FEATURES)) and C.shape == (len(w), F.N_CHANNELS, W["length"])
    changed = w.copy()
    changed[:, :, 2] = 11
    np.testing.assert_array_equal(X, F.features(changed))
    np.testing.assert_array_equal(C, F.channels(changed))


@settings(max_examples=20, deadline=None)
@given(cell=st.integers(0, 27), mohm=st.floats(0.5, 3.0))
def test_resistance_feature_recovers_injected_fault(cell, mohm):
    w = F.make_windows(make_samples(60, bad_cell=cell, resistance=mohm / 1000, current=20))
    assert abs(-F.features(w)[0, F.FEATURES.index("res_min")] - mohm) < 0.1
    assert F.suspect_cell(w)[0] == cell


def test_batch_and_single_window_agree():
    w = F.make_windows(make_samples(300))
    np.testing.assert_allclose(F.features(w)[3], F.features(w[3:4])[0], rtol=1e-6)
    np.testing.assert_array_equal(F.channels(w)[3], F.channels(w[3:4])[0])

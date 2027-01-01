import numpy as np
import pytest

from voltguard import features as F, models as M
from voltguard.config import path
from conftest import make_samples

pytestmark = pytest.mark.skipif(not (path("artifacts_dir") / "thresholds.json").exists(),
                                reason="run `python -m voltguard train` first")


def test_all_models_rank_a_clear_fault_above_a_healthy_pack():
    s = M.Scorer()
    def score(x):
        w = F.make_windows(x)
        return s.score(F.features(w), F.channels(w))
    good, bad = score(make_samples()), score(make_samples(bad_cell=4, resistance=0.0015))
    for m in M.MODELS:
        assert bad[m].min() > good[m].max(), m


def test_int8_model_is_quantized_and_smaller():
    import onnx
    a = path("artifacts_dir")
    ops = {n.op_type for n in onnx.load(a / "cnn_int8.onnx").graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops
    assert (a / "cnn_int8.onnx").stat().st_size < (a / "cnn_fp32.onnx").stat().st_size


def test_vehicle_weights_are_balanced():
    d = {"vin": np.array(["a"] * 10 + ["b"] * 2 + ["c"] * 5), "cls": np.array([0] * 12 + [1] * 5)}
    w = M._weights(d)
    assert w[:10].sum() == pytest.approx(w[10:12].sum()) and w[:12].sum() == pytest.approx(w[12:].sum())

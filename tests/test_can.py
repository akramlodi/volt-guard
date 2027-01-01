import numpy as np
import pytest
from conftest import make_samples, needs_data
from hypothesis import given, settings, strategies as st

from voltguard import can_codec as codec, dataset as ds, replay
from voltguard.config import load

N = load("dataset")["n_cells"]


def assemble(frames, asm=None):
    asm = asm or codec.SnapshotAssembler()
    return [r for r in map(asm.push, frames) if r], asm


def test_crc8_reference_vector():
    assert codec.crc8(b"123456789") == 0x4B      # CRC-8/SAE-J1850 check value


@settings(max_examples=60)
@given(v=st.integers(400, 1300), i=st.integers(-6000, 6000), soc=st.integers(0, 100),
       status=st.sampled_from([1, 3]), t=st.integers(-40, 125),
       cells=st.lists(st.integers(1000, 5000), min_size=N, max_size=N), seq=st.integers(0, 255))
def test_round_trip_is_lossless(v, i, soc, status, t, cells, seq):
    x = np.array([v / 10, i / 10, soc, status, t, t] + [c / 1000 for c in cells], np.float32)
    frames = codec.encode_sample(x, seq, 0.0)
    assert all(len(f.data) == 8 for f in frames)
    (r,), _ = assemble(frames)
    np.testing.assert_allclose(r[1], x, atol=1e-4)


@given(frame=st.integers(0, 11), byte=st.integers(0, 7), bit=st.integers(0, 7))
def test_any_single_bit_flip_is_rejected(frame, byte, bit):
    frames = codec.encode_sample(make_samples(1)[0], 5, 0.0)
    frames[frame].data[byte] ^= 1 << bit
    out, asm = assemble(frames)
    assert out == [] and asm.bad_frames == 1


def test_lost_frame_discards_only_that_snapshot():
    x = make_samples(3)
    frames = [f for s in range(3) for f in codec.encode_sample(x[s], s, 0.0)]
    del frames[15]                                # one frame of snapshot 1
    out, asm = assemble(frames)
    assert len(out) == 2 and asm.incomplete == 1
    np.testing.assert_allclose(out[1][1], x[2], atol=1e-4)


def test_only_the_virtual_bus_is_allowed(monkeypatch):
    monkeypatch.setattr(replay, "load", lambda _: {"can": {"interface": "socketcan"}})
    with pytest.raises(RuntimeError):
        replay.open_bus("x")


@needs_data
def test_bus_replay_reproduces_recorded_telemetry():
    kind, x = ds.load_vehicle("vin_41").sessions[1]
    rx, rep = replay.open_bus("t-replay"), replay.Replayer("t-replay")
    asm, got, stamps = codec.SnapshotAssembler(), [], []
    try:
        for _ in rep.run([(kind, x)]):
            while (m := rx.recv(0)) is not None:
                r = asm.push(m)
                if r and r[0] == "sample":
                    got.append(r[1]); stamps.append(m.timestamp)
    finally:
        rep.close(); rx.shutdown()
    np.testing.assert_allclose(np.array(got), x, atol=1e-4)
    assert set(np.diff(stamps)) == {10.0}

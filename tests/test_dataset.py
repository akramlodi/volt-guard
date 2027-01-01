import numpy as np
import pytest
from conftest import needs_data
from hypothesis import given, strategies as st

from voltguard import dataset as ds
from voltguard.config import load


@given(seed=st.integers(0, 10_000))
def test_split_is_by_vehicle_and_complete(seed):
    labels = ds.vehicle_labels()
    s = ds.make_split(labels, {"train": .6, "val": .2, "test": .2}, seed)
    sets = [set(v) for v in s.values()]
    assert sum(map(len, sets)) == len(set().union(*sets)) == len(labels)
    for part in s.values():
        assert {labels[v] for v in part} == set(ds.CLASSES)


def test_split_is_reproducible():
    assert ds.split() == ds.split()


def test_session_kind_comes_from_file_name_not_class_directory():
    # 'self_discharge' contains 'discharge'
    assert ds.session_key("vin_3_charge_2.csv") == (2, "charge")
    names = ["vin_3_charge_10.csv", "vin_3_discharge_1.csv", "vin_3_charge_2.csv", "vin_3_charge_1.csv"]
    assert sorted(names, key=ds.session_key) == [names[3], names[1], names[2], names[0]]
    with pytest.raises(ValueError):
        ds.session_key("notes.csv")


@needs_data
def test_processed_vehicle_matches_raw_csv():
    v = ds.load_vehicle("vin_3")
    assert v.label == "self_discharge" and len(v.sessions) == 20
    kind, x = v.sessions[0]
    assert kind == "charge" and (x[:, ds.IDX["charge_status"]] == 1).all()
    raw = ds.path("extracted_dir") / "LFP/self_discharge/vin_3/vin_3_charge_1.csv"
    np.testing.assert_array_equal(x, ds.read_session(raw, load("dataset")["n_cells"]))


@needs_data
def test_fault_details_cover_all_faulty_vehicles():
    d = ds.fault_details()
    faulty = {v for v, c in ds.vehicle_labels().items() if c != "normal"}
    assert faulty <= set(d)
    assert {x["severity"] for x in d.values()} == {"Mild", "Moderate", "Severe"}

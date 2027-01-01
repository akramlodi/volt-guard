import re

import pytest
from hypothesis import given, strategies as st

from voltguard import crossval as cv, dataset as ds, report
from voltguard.config import ROOT, path


@given(seed=st.integers(0, 5000), k=st.integers(3, 8))
def test_folds_partition_vehicles_and_keep_every_class(seed, k):
    labels = ds.vehicle_labels()
    parts = ds.make_folds(labels, k, seed)
    assert sorted(v for p in parts for v in p) == sorted(labels)
    assert all({labels[v] for v in p} == set(ds.CLASSES) for p in parts)
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


def test_configured_splits_pass_the_check():
    labels = ds.vehicle_labels()
    assert cv.check_split(ds.split(), labels) == []
    assert all(cv.check_split(f, labels) == [] for f in cv.folds())


def test_split_check_catches_leaks():
    labels, s = ds.vehicle_labels(), ds.split()
    shared = {**s, "test": s["test"] + s["train"][:1]}
    assert any("share vehicles" in p for p in cv.check_split(shared, labels))
    assert any("cover" in p for p in cv.check_split({**s, "val": s["val"][1:]}, labels))
    copied = {s["train"][0]: ["same"], s["test"][0]: ["same"]}
    assert any("identical sessions" in p for p in cv.check_split(s, labels, copied))


def timing(int8, wins):
    row = lambda v, b: {"p50_us": v, "p95_us": v + 1, "p99_us": v + 2, "bytes": b}
    return {"rounds": 8, "fp32": row(13.0, 2000), "int8": row(int8, 1000), "rounds_int8_faster": dict.fromkeys(("p50", "p95", "p99"), wins)}


def test_int8_wording_follows_the_measurement():
    assert "did not consistently reduce latency" in report.int8_text(timing(14.0, 1))
    fast = report.int8_text(timing(10.0, 8))
    assert "no practical effect" in fast and "did not" not in fast


def test_inject_requires_its_marker():
    assert report.inject("a\n<!-- generated:x -->\nold\n<!-- end:x -->\nb", "x", "new") == "a\n<!-- generated:x -->\nnew\n<!-- end:x -->\nb"
    with pytest.raises(ValueError):
        report.inject("nothing", "x", "new")


def test_docs_match_the_result_files():
    """Fails if a generated number was edited by hand or the docs are stale."""
    b = report.blocks()
    assert (path("results_dir") / "summary.md").read_text() == b["summary"]
    for name, file in report.TARGETS.items():
        text = (ROOT / file).read_text()
        assert report.inject(text, name, b[name]) == text, name

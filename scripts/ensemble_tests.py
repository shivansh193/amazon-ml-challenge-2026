"""Lightweight tests for scripts/ensemble.py (pure-strategy logic, no data/download).

Run:
    python scripts/ensemble_tests.py
"""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # repo root (for `shared`)
sys.path.insert(0, str(HERE))          # scripts/ (for `ensemble`)

import ensemble  # noqa: E402
from shared.submission import write_matching_results  # noqa: E402


def test_union_is_superset():
    a = {"S1-1": {"M1"}, "S1-2": {"M5"}}
    b = {"S1-1": {"M2"}}
    out = ensemble.ensemble_union([a, b])
    assert out["S1-1"] == {"M1", "M2"}, out
    assert out["S1-2"] == {"M5"}, out  # missing in b -> empty set, key preserved


def test_intersection():
    a = {"S1-1": {"M1", "M2"}}
    b = {"S1-1": {"M1", "M3"}}
    out = ensemble.ensemble_intersection([a, b])
    assert out["S1-1"] == {"M1"}, out


def test_majority_default_threshold():
    # 3 inputs, ceil(3/2)=2 -> match kept only if >=2 agree
    a = {"S1-1": {"M1"}}
    b = {"S1-1": {"M1", "M2"}}
    c = {"S1-1": {"M2"}}
    out = ensemble.ensemble_majority([a, b, c])
    assert out["S1-1"] == {"M1", "M2"}, out  # both survive 2/3


def test_majority_single_disagreement():
    a = {"S1-1": {"M1"}}
    b = {"S1-1": {"M2"}}
    c = {"S1-1": {"M2"}}
    out = ensemble.ensemble_majority([a, b, c])
    assert out["S1-1"] == {"M2"}, out


def test_weighted_threshold():
    a = {"S1-1": {"M1", "M2"}, "S1-2": {"M4"}}
    b = {"S1-1": {"M1"}, "S1-2": {"M3"}}
    out = ensemble.ensemble_weighted([a, b], weights=[2, 1], vote_threshold=2)
    # S1-1: M1 -> 3 (kept), M2 -> 2 (kept); S1-2: M4 -> 2 (kept), M3 -> 1 (dropped)
    assert out["S1-1"] == {"M1", "M2"}, out
    assert out["S1-2"] == {"M4"}, out


def test_weighted_requires_matching_length():
    try:
        ensemble.ensemble_weighted([{"S1-1": {"M1"}}], weights=[1, 1], vote_threshold=1)
    except ValueError:
        return
    raise AssertionError("expected ValueError for weight/input length mismatch")


def test_read_write_round_trip():
    result = {"S1-1": {"M1"}, "S1-2": set()}
    ids = ["S1-1", "S1-2"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "matching_results.tsv"
        write_matching_results(path, result, ids)
        loaded = ensemble.read_tsv_matches(path)
    assert loaded["S1-1"] == {"M1"}, loaded
    assert loaded["S1-2"] == set(), loaded


def test_build_predictions_dispatch():
    inputs = [{"S1-1": {"M1"}}, {"S1-1": {"M1"}}]
    args = type("A", (), {})()
    args.weights = None
    args.vote_threshold = None
    args.majority_threshold = None
    assert ensemble.build_predictions(inputs, "union", args)["S1-1"] == {"M1"}
    assert ensemble.build_predictions(inputs, "intersection", args)["S1-1"] == {"M1"}
    out = ensemble.build_predictions(inputs, "majority", args)["S1-1"]
    assert out == {"M1"}, out


if __name__ == "__main__":
    test_union_is_superset()
    test_intersection()
    test_majority_default_threshold()
    test_majority_single_disagreement()
    test_weighted_threshold()
    test_weighted_requires_matching_length()
    test_read_write_round_trip()
    test_build_predictions_dispatch()
    print("all ensemble checks passed")

"""Dependency-free smoke tests for eval.py / submission.py, so the harness is
verified before the real dataset arrives. Run with:

    python -m shared.tests
"""
import tempfile
from pathlib import Path

from shared.eval import f_beta_for_entity, macro_f_beta
from shared.submission import write_matching_results
from shared.text_utils import soundex


def test_f_beta_for_entity():
    # perfect match
    assert f_beta_for_entity({"a", "b"}, {"a", "b"}) == 1.0
    # correct singleton
    assert f_beta_for_entity(set(), set()) == 1.0
    # false positive on a true singleton -> 0
    assert f_beta_for_entity({"a"}, set()) == 0.0
    # missed everything -> 0
    assert f_beta_for_entity(set(), {"a"}) == 0.0
    # partial: matches the worked example in the problem statement
    score = f_beta_for_entity({"S2-00047", "S2-00193", "S3-00812"}, {"S2-00047", "S3-00812"})
    assert abs(score - 0.714) < 0.001, score


def test_macro_f_beta():
    truth = {"s1": {"a"}, "s2": set()}
    predictions = {"s1": {"a"}, "s2": set()}
    assert macro_f_beta(predictions, truth) == 1.0

    predictions_bad = {"s1": set(), "s2": {"x"}}
    assert macro_f_beta(predictions_bad, truth) == 0.0


def test_write_matching_results_covers_all_ids_and_dedupes():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "matching_results.tsv"
        write_matching_results(
            path,
            matches={"S1-1": ["S2-1", "S2-1", "S3-1"]},  # dup on purpose
            all_source1_ids=["S1-1", "S1-2"],  # S1-2 has no predicted matches
        )
        text = path.read_text()
        lines = text.strip().split("\n")
        assert lines[0] == "source1_entity_id\tmatched_entity_ids"
        rows = dict(line.split("\t") if "\t" in line else (line, "") for line in lines[1:])
        assert rows["S1-2"] == ""
        assert set(rows["S1-1"].split(",")) == {"S2-1", "S3-1"}


def test_soundex():
    # classic Soundex reference values
    assert soundex("robert") == "r163"
    assert soundex("rupert") == "r163"
    # transliteration/typo variants collapse to the same key
    assert soundex("krishna") == soundex("krisna")
    assert soundex("smith") == soundex("smyth")
    # same code across h/w collapses, across vowels repeats
    assert soundex("ashcraft") == "a261"
    # no usable letters -> empty key, callers drop it
    assert soundex("78432") == ""
    assert soundex("") == ""
    # always 4 chars
    assert len(soundex("lee")) == 4


def test_read_id_map_and_merge_round_trip():
    """read_id_map + merge_candidates: base-first, dedupe, cap per entity."""
    from shared.blocking import merge_candidates
    from shared.submission import read_id_map, write_candidate_pairs

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate_pairs.tsv"
        write_candidate_pairs(
            path, {"S1-1": ["S2-1"], "S1-2": []}, ["S1-1", "S1-2"],
        )
        loaded = read_id_map(path)
        assert loaded == {"S1-1": ["S2-1"], "S1-2": []}, loaded

    # base ordering preserved, extras appended and deduped
    merged = merge_candidates({"S1-1": ["S2-9"], "S1-2": []}, loaded, max_candidates=20)
    assert merged["S1-1"] == ["S2-9", "S2-1"], merged
    assert merged["S1-2"] == [], merged
    assert set(merged.keys()) == {"S1-1", "S1-2"}, set(merged.keys())

    # hard cap is honored even when extras overflow
    big_extras = {f"S-{i}" for i in range(50)}
    capped = merge_candidates({"S1-1": []}, {"S1-1": list(big_extras)}, max_candidates=20)
    assert len(capped["S1-1"]) == 20, capped


def test_capped_join_chunking_matches_single_pass():
    import random
    import pandas as pd
    from shared.blocking import _capped_join

    rng = random.Random(0)
    toks = [f"t{i}" for i in range(15)]

    def frame(prefix, n):
        rows = [(f"{prefix}{i}", tok, rng.choice(["in", "us"]))
                for i in range(n) for tok in rng.sample(toks, 3)]
        return pd.DataFrame(rows, columns=["entity_id", "token", "country"])

    s1, other = frame("A", 40), frame("B", 200)
    args = (s1, other, 50, 5, 0.0)
    whole = _capped_join(*args, max_join_rows=10**12)
    chunked = _capped_join(*args, max_join_rows=1)
    assert len(whole) > 0
    as_set = lambda df: set(map(tuple, df.to_numpy()))
    assert as_set(chunked) == as_set(whole), (len(chunked), len(whole))


def test_exclusive_assignment_keeps_each_record_under_its_best_s1():
    from shared.submission import exclusive_assignment

    scored = {
        "A": [("x", 0.9), ("y", 0.4)],
        "B": [("x", 0.7), ("z", 0.8)],
        "C": [("y", 0.6)],
    }
    out = exclusive_assignment(scored)
    assert out == {"A": [("x", 0.9)], "B": [("z", 0.8)], "C": [("y", 0.6)]}, out
    assert exclusive_assignment({}) == {}


if __name__ == "__main__":
    test_f_beta_for_entity()
    test_macro_f_beta()
    test_write_matching_results_covers_all_ids_and_dedupes()
    test_soundex()
    test_read_id_map_and_merge_round_trip()
    test_capped_join_chunking_matches_single_pass()
    test_exclusive_assignment_keeps_each_record_under_its_best_s1()
    print("all shared/tests.py checks passed")

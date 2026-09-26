"""Dependency-free tests for shared/decoding.py. Run with:

    python -m shared.tests_decoding
"""
from shared.decoding import margin_gated_assignment
from shared.submission import exclusive_assignment


def test_multi_match_entity_keeps_all_its_confident_records():
    # An S1 entity with several near-identical high-scoring true matches must
    # keep all of them -- the margin is per record, not between an entity's
    # own candidates.
    scored = {"A": [("s2-x", 0.97), ("s3-y", 0.96), ("s3-z", 0.95)]}
    out = margin_gated_assignment(scored, min_margin=0.05)
    assert out == scored, out


def test_record_ambiguous_between_two_entities_is_dropped():
    # docs/DATA_PATTERNS_REPORT.md #3: record x fits two same-named S1
    # entities almost equally -> abstain rather than guess.
    scored = {"A": [("x", 0.90), ("y", 0.95)], "B": [("x", 0.89)]}
    out = margin_gated_assignment(scored, min_margin=0.05)
    assert out == {"A": [("y", 0.95)]}, out


def test_record_with_clear_winner_goes_to_winner_only():
    scored = {"A": [("x", 0.95)], "B": [("x", 0.60)]}
    out = margin_gated_assignment(scored, min_margin=0.05)
    assert out == {"A": [("x", 0.95)]}, out


def test_zero_margin_matches_exclusive_assignment():
    scored = {
        "A": [("x", 0.9), ("y", 0.4)],
        "B": [("x", 0.7), ("z", 0.8)],
        "C": [("y", 0.6)],
    }
    assert margin_gated_assignment(scored, min_margin=0.0) == exclusive_assignment(scored)


def test_singletons_and_empty_input():
    assert margin_gated_assignment({"A": []}) == {}
    assert margin_gated_assignment({}) == {}


if __name__ == "__main__":
    test_multi_match_entity_keeps_all_its_confident_records()
    test_record_ambiguous_between_two_entities_is_dropped()
    test_record_with_clear_winner_goes_to_winner_only()
    test_zero_margin_matches_exclusive_assignment()
    test_singletons_and_empty_input()
    print("all shared/tests_decoding.py checks passed")

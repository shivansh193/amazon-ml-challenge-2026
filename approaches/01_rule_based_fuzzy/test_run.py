"""Synthetic smoke tests for approach 1's blocking + scoring, so the logic is
verified before the real dataset arrives. Run with:

    python -m approaches.01_rule_based_fuzzy.test_run

(Can't literally import a dotted module starting with a digit, so this file
is run directly rather than imported -- see the __main__ block loading it
via importlib, or just run it as a script from the repo root.)
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

MODULE_PATH = Path(__file__).resolve().parent / "run.py"
spec = importlib.util.spec_from_file_location("approach01_run", MODULE_PATH)
run = importlib.util.module_from_spec(spec)
sys.modules["approach01_run"] = run
spec.loader.exec_module(run)


def make_df(rows):
    return pd.DataFrame(rows, columns=["entity_id", "business_name", "business_address", "country"])


def test_legal_suffix_and_word_order_match():
    s1 = make_df([
        ("S1-1", "Acme Corp", "12 Main Rd", "US"),
    ])
    s2 = make_df([
        ("S2-1", "Corporation Acme", "12 Main Road", "US"),  # suffix + word order + abbrev
        ("S2-2", "Totally Different Business", "99 Other St", "US"),
    ])
    s3 = make_df([])

    candidates = run.block(s1, s2, s3)
    assert "S2-1" in candidates["S1-1"], candidates

    matches = run.score_and_match(candidates, s1, s2, s3, threshold=0.7)
    assert matches.get("S1-1") == ["S2-1"], matches


def test_country_mismatch_is_rejected_even_if_name_identical():
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Rd", "US")])
    s2 = make_df([("S2-1", "Acme Corp", "12 Main Rd", "India")])
    s3 = make_df([])

    candidates = run.block(s1, s2, s3)
    matches = run.score_and_match(candidates, s1, s2, s3, threshold=0.5)
    assert matches.get("S1-1", []) == [], matches


def test_dba_name_but_matching_building_number_is_at_least_a_candidate():
    s1 = make_df([("S1-1", "Acme Corp", "Building 78432 Sector 5", "India")])
    s3 = make_df([("S3-1", "Totally Different Trade Name", "78432 Sector Five Complex", "India")])
    s2 = make_df([])

    candidates = run.block(s1, s2, s3)
    assert "S3-1" in candidates["S1-1"], candidates


def test_unrelated_business_is_not_a_false_positive():
    s1 = make_df([("S1-1", "Blue Ocean Traders Pvt Ltd", "45 Harbor Road", "India")])
    s2 = make_df([("S2-1", "Red Mountain Logistics Ltd", "12 Hilltop Avenue", "India")])
    s3 = make_df([])

    candidates = run.block(s1, s2, s3)
    matches = run.score_and_match(candidates, s1, s2, s3, threshold=0.82)
    assert matches.get("S1-1", []) == [], matches


def test_singleton_with_no_candidates_produces_no_matches():
    s1 = make_df([("S1-1", "Zephyr Analytics Inc", "1 Nowhere Lane", "France")])
    s2 = make_df([("S2-1", "Unrelated Bakery", "8 Baker Street", "France")])
    s3 = make_df([])

    candidates = run.block(s1, s2, s3)
    matches = run.score_and_match(candidates, s1, s2, s3, threshold=0.82)
    assert matches.get("S1-1", []) == [], matches


def test_transliterated_name_surfaces_via_phonetic_blocking():
    # "krishna"/"krisna" share no exact name or address token, so only the
    # Soundex pass can surface this pair (both map to k625).
    s1 = make_df([("S1-1", "Krishna Traders", "45 Harbor Road", "India")])
    s2 = make_df([("S2-1", "Krisna Trading Co", "9 Totally Different Lane", "India")])
    s3 = make_df([])

    candidates = run.block(s1, s2, s3)
    assert "S2-1" in candidates["S1-1"], candidates

    candidates_no_phonetic = run.block(s1, s2, s3, use_phonetic=False)
    assert candidates_no_phonetic.get("S1-1", []) == [], candidates_no_phonetic


if __name__ == "__main__":
    test_legal_suffix_and_word_order_match()
    test_country_mismatch_is_rejected_even_if_name_identical()
    test_dba_name_but_matching_building_number_is_at_least_a_candidate()
    test_unrelated_business_is_not_a_false_positive()
    test_singleton_with_no_candidates_produces_no_matches()
    test_transliterated_name_surfaces_via_phonetic_blocking()
    print("all approach-1 checks passed")

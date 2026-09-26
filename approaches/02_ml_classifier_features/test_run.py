"""Synthetic smoke tests for approach 2's blocking + featurizer + classifier
pipeline, so the logic is verified before the real dataset arrives. Run with:

    python approaches/02_ml_classifier_features/test_run.py

(Can't literally import a dotted module starting with a digit, so this file
is run directly rather than imported -- see the __main__ block loading it
via importlib, or just run it as a script from the repo root.)
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_PATH = Path(__file__).resolve().parent / "run.py"
spec = importlib.util.spec_from_file_location("approach02_run", MODULE_PATH)
run = importlib.util.module_from_spec(spec)
sys.modules["approach02_run"] = run
spec.loader.exec_module(run)


def make_df(rows):
    return pd.DataFrame(rows, columns=["entity_id", "business_name", "business_address", "country"])


def test_legal_suffix_and_word_order_match_is_a_candidate():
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


def test_country_mismatch_is_not_a_candidate_even_if_name_identical():
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Rd", "US")])
    s2 = make_df([("S2-1", "Acme Corp", "12 Main Rd", "India")])
    s3 = make_df([])

    candidates = run.block(s1, s2, s3)
    assert candidates.get("S1-1", []) == [], candidates


def test_dba_name_but_matching_building_number_is_at_least_a_candidate():
    s1 = make_df([("S1-1", "Acme Corp", "Building 78432 Sector 5", "India")])
    s3 = make_df([("S3-1", "Totally Different Trade Name", "78432 Sector Five Complex", "India")])
    s2 = make_df([])

    candidates = run.block(s1, s2, s3)
    assert "S3-1" in candidates["S1-1"], candidates


def test_unrelated_business_is_not_a_candidate():
    s1 = make_df([("S1-1", "Blue Ocean Traders Pvt Ltd", "45 Harbor Road", "India")])
    s2 = make_df([("S2-1", "Red Mountain Logistics Ltd", "12 Hilltop Avenue", "India")])
    s3 = make_df([])

    candidates = run.block(s1, s2, s3)
    assert candidates.get("S1-1", []) == [], candidates


def test_featurizer_scores_strong_match_higher_than_unrelated_pair():
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Rd", "US")])
    s2 = make_df([
        ("S2-1", "Corporation Acme", "12 Main Road", "US"),
        ("S2-2", "Zephyr Bakery", "900 Nowhere Ave", "US"),
    ])
    s3 = make_df([])

    s1_records = run._records_by_id(s1)
    s2_records = run._records_by_id(s2)

    featurizer = run.Featurizer()
    featurizer.fit(list(s1_records.values()) + list(s2_records.values()))

    assert len(featurizer.featurize_pair(s1_records["S1-1"], s2_records["S2-1"])) == len(run.FEATURE_NAMES)

    strong_features = featurizer.featurize_pair(s1_records["S1-1"], s2_records["S2-1"])
    weak_features = featurizer.featurize_pair(s1_records["S1-1"], s2_records["S2-2"])

    # name_token_sort_ratio (index 0) should be much higher for the true match
    assert strong_features[0] > weak_features[0], (strong_features, weak_features)
    # country_match (index 7) is true for both here, both same US country
    assert strong_features[7] == 1.0


def test_country_mismatch_feature_is_zero():
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Rd", "US")])
    s2 = make_df([("S2-1", "Acme Corp", "12 Main Rd", "India")])

    s1_records = run._records_by_id(s1)
    s2_records = run._records_by_id(s2)
    featurizer = run.Featurizer()
    featurizer.fit(list(s1_records.values()) + list(s2_records.values()))

    features = featurizer.featurize_pair(s1_records["S1-1"], s2_records["S2-1"])
    assert features[7] == 0.0, features


def test_build_pairs_labeled_includes_ground_truth_positive_even_if_unblocked():
    # S1-1's true match S2-1 has a totally different name/country so blocking
    # would miss it -- positives must come from ground truth, not blocking.
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Rd", "US")])
    s2 = make_df([
        ("S2-1", "Completely Unrelated Name", "999 Nowhere Blvd", "France"),
        ("S2-2", "Also Unrelated", "1 Other St", "US"),
    ])
    s3 = make_df([])

    s1_records = run._records_by_id(s1)
    other_records = run._records_by_id(s2)
    candidates = run.block(s1, s2, s3)
    truth = {"S1-1": {"S2-1"}}

    pairs, labels = run.build_pairs_labeled(
        candidates, truth, s1_records, other_records, max_negatives_per_entity=5, seed=1,
    )
    assert 1 in labels
    positive_pairs = [p for p, l in zip(pairs, labels) if l == 1]
    assert any(b["entity_id"] == "S2-1" for a, b in positive_pairs), pairs


def test_build_pairs_labeled_caps_negatives_per_entity():
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Rd", "US")])
    s2_rows = [("S2-1", "Acme Corp", "12 Main Rd", "US")]  # true positive
    for i in range(10):
        s2_rows.append((f"S2-neg-{i}", "Acme Corp", f"{i} Main Rd", "US"))  # share "acme" token -> blocked
    s2 = make_df(s2_rows)
    s3 = make_df([])

    s1_records = run._records_by_id(s1)
    other_records = run._records_by_id(s2)
    candidates = run.block(s1, s2, s3)
    truth = {"S1-1": {"S2-1"}}

    pairs, labels = run.build_pairs_labeled(
        candidates, truth, s1_records, other_records, max_negatives_per_entity=3, seed=1,
    )
    n_negatives = sum(1 for l in labels if l == 0)
    assert n_negatives == 3, n_negatives


def test_build_pairs_labeled_prefers_top_ranked_hard_negatives():
    """block_candidates() returns candidates pre-sorted by blocking relevance
    (highest IDF-weighted score first) -- negative sampling should keep most
    of its budget on those top-ranked non-matches (the hardest, most
    confusable ones), not a uniform random sample across the whole candidate
    list. A uniform shuffle would dilute training with mostly-easy negatives
    instead of the sharp precision boundary F_0.5 actually needs.
    """
    s1_records = {"S1-1": {"name": "acme corp", "address": "0 main rd", "country": "us"}}
    other_records = {
        f"S2-{i}": {"name": "other", "address": f"{i} elsewhere", "country": "us"}
        for i in range(20)
    }
    candidates = {"S1-1": [f"S2-{i}" for i in range(20)]}  # pre-sorted: S2-0 hardest ... S2-19 weakest
    truth = {"S1-1": set()}  # singleton -- every candidate is a negative

    pairs, labels = run.build_pairs_labeled(
        candidates, truth, s1_records, other_records, max_negatives_per_entity=5, seed=1,
    )
    assert all(l == 0 for l in labels)
    selected_indices = [int(rec_b["address"].split()[0]) for _, rec_b in pairs]
    hard_count = sum(1 for idx in selected_indices if idx < 5)
    assert hard_count >= 3, (selected_indices, hard_count)


def test_end_to_end_train_and_predict_round_trip():
    """Train a tiny classifier on synthetic ground truth end-to-end and
    confirm it doesn't crash and produces a sane output shape."""
    s1 = make_df([
        ("S1-1", "Acme Corporation", "12 Main Road", "US"),
        ("S1-2", "Blue Ocean Traders Pvt Ltd", "45 Harbor Road", "India"),
        ("S1-3", "Zephyr Analytics Inc", "1 Nowhere Lane", "France"),
    ])
    s2 = make_df([
        ("S2-1", "Acme Corp", "12 Main Rd", "US"),  # true match for S1-1
        ("S2-2", "Blue Ocean Traders Limited", "45 Harbor Rd", "India"),  # true match for S1-2
        ("S2-3", "Red Mountain Logistics Ltd", "12 Hilltop Avenue", "India"),  # unrelated
        ("S2-4", "Unrelated Bakery", "8 Baker Street", "France"),  # unrelated, S1-3 is a singleton
        ("S2-5", "Acme Traders", "900 Far Away Blvd", "US"),  # blocked (shares "acme"), NOT a true match
    ])
    s3 = make_df([
        ("S3-1", "Acme Corp International", "12 Main Road Suite 5", "US"),  # also a true match for S1-1
    ])
    gt = pd.DataFrame(
        [
            ("S1-1", "S2-1,S3-1"),
            ("S1-2", "S2-2"),
            ("S1-3", ""),
        ],
        columns=["source1_entity_id", "matched_entity_ids"],
    )

    clf, featurizer = run._train_classifier_on(
        s1, s2, s3, gt, max_negatives_per_entity=5, seed=42,
    )

    candidates = run.block(s1, s2, s3)
    matches = run.predict_matches(clf, featurizer, candidates, s1, s2, s3, threshold=0.5)

    assert isinstance(matches, dict)
    for s1_id, matched_ids in matches.items():
        assert s1_id in set(s1["entity_id"])
        assert isinstance(matched_ids, list)
        for mid in matched_ids:
            assert mid in set(s2["entity_id"]) | set(s3["entity_id"])

    # sanity: probability scores are in [0, 1]
    s1_records = run._records_by_id(s1)
    other_records = {**run._records_by_id(s2), **run._records_by_id(s3)}
    pairs = [(s1_records["S1-1"], other_records["S2-1"])]
    X = featurizer.build_features(pairs)
    probs = clf.predict_proba(X)[:, 1]
    assert np.all((probs >= 0) & (probs <= 1))


def test_save_load_model_round_trip_preserves_predictions():
    """Train on the tiny end-to-end data, save, reload, and confirm predicted
    matches are identical -- verifies save_model/load_model + featurizer
    persistence (including fitted TF-IDF vectorizers)."""
    import tempfile

    s1 = make_df([
        ("S1-1", "Acme Corporation", "12 Main Road", "US"),
        ("S1-2", "Blue Ocean Traders Pvt Ltd", "45 Harbor Road", "India"),
    ])
    s2 = make_df([
        ("S2-1", "Acme Corp", "12 Main Rd", "US"),            # true match S1-1
        ("S2-2", "Blue Ocean Traders Limited", "45 Harbor Rd", "India"),  # true match S1-2
        ("S2-3", "Acme Traders", "900 Far Away Blvd", "US"),   # blocked, not a match
    ])
    s3 = make_df([])
    gt = pd.DataFrame(
        [("S1-1", "S2-1"), ("S1-2", "S2-2")],
        columns=["source1_entity_id", "matched_entity_ids"],
    )

    clf, featurizer = run._train_classifier_on(
        s1, s2, s3, gt, max_negatives_per_entity=5, seed=42,
    )
    candidates = run.block(s1, s2, s3)
    before = run.predict_matches(clf, featurizer, candidates, s1, s2, s3, threshold=0.5)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.joblib"
        run.save_model(path, clf, featurizer)
        assert path.exists(), "save_model did not write a file"
        loaded_clf, loaded_featurizer = run.load_model(path)

    after = run.predict_matches(loaded_clf, loaded_featurizer, candidates, s1, s2, s3, threshold=0.5)
    assert before == after, (before, after)
    # true matches are retained (this is a tiny synthetic set with 1 negative, so we
    # only assert the round-trip is stable and positives survive, not classifier quality)
    assert "S2-1" in before["S1-1"] and "S2-2" in before["S1-2"], before


def test_batched_tfidf_cosine_matches_sklearn_and_probs_match_predictions():
    from sklearn.metrics.pairwise import cosine_similarity

    s1 = make_df([("S1-1", "Acme Corp", "12 Main Rd", "US"), ("S1-2", "Zephyr Bakery", "", "US")])
    s2 = make_df([("S2-1", "Corporation Acme", "12 Main Road", "US"), ("S2-2", "Zephyr Bakes", "9 Elm St", "US")])
    recs = {**run._records_by_id(s1), **run._records_by_id(s2)}
    featurizer = run.Featurizer().fit(list(recs.values()))
    pairs = [(recs["S1-1"], recs["S2-1"]), (recs["S1-2"], recs["S2-2"]), (recs["S1-2"], recs["S2-1"])]
    X = featurizer.build_features(pairs)
    for i, (a, b) in enumerate(pairs):
        v = featurizer.name_vectorizer.transform([a["name"], b["name"]])
        assert abs(X[i, run.FEATURE_NAMES.index("name_tfidf_cosine")] - cosine_similarity(v[0], v[1])[0, 0]) < 1e-9
        v = featurizer.address_vectorizer.transform([a["address"], b["address"]])
        assert abs(X[i, run.FEATURE_NAMES.index("address_tfidf_cosine")] - cosine_similarity(v[0], v[1])[0, 0]) < 1e-9
        assert X[i, run.FEATURE_NAMES.index("address_missing")] == float(not a["address"] or not b["address"])

    from rapidfuzz import fuzz
    for i, (a, b) in enumerate(pairs):
        expected = [
            fuzz.token_sort_ratio(a["name"], b["name"]) / 100,
            fuzz.token_set_ratio(a["name"], b["name"]) / 100,
            fuzz.ratio(a["name"], b["name"]) / 100,
        ]
        assert np.allclose(X[i, :3], expected), (X[i, :3], expected)
        assert abs(X[i, 5] - fuzz.token_set_ratio(a["address"], b["address"]) / 100) < 1e-9
        assert X[i, 7] == 1.0  # country_match, all US

    # ids= filter keeps only requested records
    assert set(run._records_by_id(s2, ids={"S2-2"})) == {"S2-2"}

    gt = pd.DataFrame({"source1_entity_id": ["S1-1", "S1-2"], "matched_entity_ids": ["S2-1", "S2-2"]})
    clf, featurizer = run._train_classifier_on(s1, s2, make_df([]), gt, max_negatives_per_entity=5, seed=42)
    candidates = run.block(s1, s2, make_df([]))
    probs = run.predict_probs(clf, featurizer, candidates, s1, s2, make_df([]))
    for t in (0.3, 0.5, 0.9):
        assert run.apply_threshold(probs, t) == run.predict_matches(clf, featurizer, candidates, s1, s2, make_df([]), t)


if __name__ == "__main__":
    test_legal_suffix_and_word_order_match_is_a_candidate()
    test_country_mismatch_is_not_a_candidate_even_if_name_identical()
    test_dba_name_but_matching_building_number_is_at_least_a_candidate()
    test_unrelated_business_is_not_a_candidate()
    test_featurizer_scores_strong_match_higher_than_unrelated_pair()
    test_country_mismatch_feature_is_zero()
    test_build_pairs_labeled_includes_ground_truth_positive_even_if_unblocked()
    test_build_pairs_labeled_caps_negatives_per_entity()
    test_build_pairs_labeled_prefers_top_ranked_hard_negatives()
    test_end_to_end_train_and_predict_round_trip()
    test_save_load_model_round_trip_preserves_predictions()
    test_batched_tfidf_cosine_matches_sklearn_and_probs_match_predictions()
    print("all approach-2 checks passed")

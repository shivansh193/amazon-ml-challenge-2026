"""Synthetic smoke tests for approach 4's blocking + pair-text + fine-tuning
pipeline, so the logic is verified before spending GPU time on a real,
larger-scale fine-tune. Run with:

    python approaches/04_finetuned_pair_classifier/test_run.py

(Can't literally import a dotted module starting with a digit, so this file
is run directly rather than imported -- see the __main__ block loading it
via importlib, or just run it as a script from the repo root.)

test_end_to_end_train_and_predict_round_trip does a REAL tiny fine-tune of
the real default model (distilbert-base-uncased downloads and trains
successfully in this sandbox, a few seconds for a couple of epochs on a
handful of pairs) -- not a stub. The other tests use plain dicts/fakes so the
pair-text/labeling/scoring-shape logic is checked without needing a model
load for every single case.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_PATH = Path(__file__).resolve().parent / "run.py"
spec = importlib.util.spec_from_file_location("approach04_run", MODULE_PATH)
run = importlib.util.module_from_spec(spec)
sys.modules["approach04_run"] = run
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


def test_dba_name_but_matching_building_number_is_at_least_a_candidate():
    s1 = make_df([("S1-1", "Acme Corp", "Building 78432 Sector 5", "India")])
    s3 = make_df([("S3-1", "Totally Different Trade Name", "78432 Sector Five Complex", "India")])
    s2 = make_df([])

    candidates = run.block(s1, s2, s3)
    assert "S3-1" in candidates["S1-1"], candidates


def test_unrelated_business_is_not_a_candidate():
    s1 = make_df([("S1-1", "Blue Ocean Traders Pvt Ltd", "45 Harbor Road", "India")])
    s2 = make_df([("S2-1", "Red Mountain Logistics Ltd", "12 Hilltop Avenue", "US")])
    s3 = make_df([])

    candidates = run.block(s1, s2, s3)
    assert candidates.get("S1-1", []) == [], candidates


def test_build_pair_text_serializes_name_address_country():
    record_a = {"entity_id": "S1-1", "name": "acme corp", "address": "12 main road", "country": "us"}
    record_b = {"entity_id": "S2-1", "name": "acme corporation", "address": "12 main rd", "country": "us"}

    text_a, text_b = run.build_pair_text(record_a, record_b)
    assert "acme corp" in text_a and "12 main road" in text_a and "us" in text_a
    assert "acme corporation" in text_b and "12 main rd" in text_b and "us" in text_b


def test_build_pairs_labeled_includes_ground_truth_positive_even_if_unblocked():
    # S1-1's true match S2-1 has a totally different name/country so blocking
    # would miss it -- positives must come from ground truth, not blocking.
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Rd", "US")])
    s2 = make_df([
        ("S2-1", "Completely Unrelated Name", "999 Nowhere Blvd", "France"),
        ("S2-2", "Also Unrelated", "1 Other St", "US"),
    ])
    s3 = make_df([])

    s1_records = run._records_for(s1)
    other_records = run._records_for(s2)
    candidates = run.block(s1, s2, s3)
    truth = {"S1-1": {"S2-1"}}

    pairs, labels = run.build_pairs_labeled(
        candidates, truth, s1_records, other_records, max_negatives_per_entity=5, seed=1,
    )
    assert 1 in labels
    positive_pairs = [p for p, l in zip(pairs, labels) if l == 1]
    assert any(b is other_records["S2-1"] for a, b in positive_pairs), pairs


def test_build_pairs_labeled_caps_negatives_per_entity():
    s1 = make_df([("S1-1", "Acme Corp", "12 Main Rd", "US")])
    s2_rows = [("S2-1", "Acme Corp", "12 Main Rd", "US")]  # true positive
    for i in range(10):
        s2_rows.append((f"S2-neg-{i}", "Acme Corp", f"{i} Main Rd", "US"))  # share "acme" token -> blocked
    s2 = make_df(s2_rows)
    s3 = make_df([])

    s1_records = run._records_for(s1)
    other_records = run._records_for(s2)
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
    # index encoded in the address so we can identify which candidates got
    # selected after build_pairs_labeled hands back (record_a, record_b) dicts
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


def test_constant_pair_classifier_fallback_predicts_observed_label():
    fallback = run._ConstantPairClassifier(constant_label=1)
    pairs = [({"name": "a", "address": "b", "country": "c"}, {"name": "d", "address": "e", "country": "f"})] * 4
    probs = run.score_pairs(fallback, None, pairs)
    assert probs.shape == (4,)
    assert np.all(probs == 1.0)


def test_predict_matches_shape_against_fake_model():
    """predict_matches against a hand-constructed fake model object (no real
    weights, no tokenizer download) -- verifies the batching/threshold
    plumbing produces a sane dict[s1_id, list[matched_id]] shape."""

    class FakeModel:
        """Deterministic fake standing in for a real trained model: prefers
        candidates whose normalized name matches record_a's name exactly."""

        def predict_proba(self, pairs):
            return np.array([1.0 if a["name"] == b["name"] else 0.0 for a, b in pairs], dtype=np.float32)

    s1 = make_df([("S1-1", "Acme Corp", "12 Main Rd", "US")])
    s2 = make_df([
        ("S2-1", "Acme Corp", "12 Main Rd", "US"),  # exact normalized name match
        ("S2-2", "Acme Corp Extra Words", "1 Other St", "US"),  # shares "acme" token -> blocked, wrong name
    ])
    s3 = make_df([])

    candidates = run.block(s1, s2, s3)
    matches = run.predict_matches(FakeModel(), None, candidates, s1, s2, s3, threshold=0.5)

    assert isinstance(matches, dict)
    assert matches.get("S1-1") == ["S2-1"], matches


def test_save_load_constant_fallback_preserves_predictions():
    """save_model/load_model round trip on the degenerate constant fallback
    (no tokenizer, so the joblib/constant path, not save_pretrained). Exercises
    load_model's dispatch on meta.json vs constant.joblib without a model
    download -- the transformer save_pretrained path is standard HF API and is
    exercised by real runs."""
    import tempfile

    fallback = run._ConstantPairClassifier(constant_label=1)
    pairs = [({"name": "a", "address": "b", "country": "c"}, {"name": "d", "address": "e", "country": "f"})] * 5
    before = run.score_pairs(fallback, None, pairs)

    with tempfile.TemporaryDirectory() as tmp:
        run.save_model(tmp, fallback, None)
        reloaded, tokenizer = run.load_model(tmp)
        assert tokenizer is None, "constant fallback should reload with no tokenizer"
        assert isinstance(reloaded, run._ConstantPairClassifier), type(reloaded)

    after = run.score_pairs(reloaded, None, pairs)
    assert np.allclose(before, after)
    assert np.all(after == 1.0)


def test_end_to_end_train_and_predict_round_trip():
    """Train a tiny REAL distilbert-base-uncased classifier on synthetic
    ground truth end-to-end (a couple of epochs, a handful of pairs -- this
    downloads/trains successfully in this sandbox) and confirm it doesn't
    crash and produces a sane output shape."""
    s1 = make_df([
        ("S1-1", "Acme Corporation", "12 Main Road", "US"),
        ("S1-2", "Blue Ocean Traders Pvt Ltd", "45 Harbor Road", "India"),
        ("S1-3", "Zephyr Analytics Inc", "1 Nowhere Lane", "France"),
    ])
    s2 = make_df([
        ("S2-1", "Acme Corp", "12 Main Rd", "US"),  # true match for S1-1
        ("S2-2", "Blue Ocean Traders Limited", "45 Harbor Rd", "India"),  # true match for S1-2
        ("S2-3", "Red Mountain Logistics Ltd", "12 Hilltop Avenue", "US"),  # unrelated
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

    model, tokenizer = run._train_model_on(
        s1, s2, s3, gt, run.DEFAULT_MODEL_NAME,
        max_negatives_per_entity=5, max_candidates=20, max_token_df=200,
        max_token_df_ratio=run.DEFAULT_MAX_TOKEN_DF_RATIO,
        epochs=2, batch_size=4, lr=5e-5, seed=42,
    )
    assert tokenizer is not None, "training set should have both classes present, not the constant fallback"

    candidates = run.block(s1, s2, s3)
    matches = run.predict_matches(model, tokenizer, candidates, s1, s2, s3, threshold=0.5)

    assert isinstance(matches, dict)
    for s1_id, matched_ids in matches.items():
        assert s1_id in set(s1["entity_id"])
        assert isinstance(matched_ids, list)
        for mid in matched_ids:
            assert mid in set(s2["entity_id"]) | set(s3["entity_id"])

    # sanity: probability scores are in [0, 1]
    s1_records = run._records_for(s1)
    other_records = {**run._records_for(s2), **run._records_for(s3)}
    pairs = [(s1_records["S1-1"], other_records["S2-1"])]
    probs = run.score_pairs(model, tokenizer, pairs)
    assert np.all((probs >= 0) & (probs <= 1))


def test_score_pairs_keeps_input_order_when_batching_by_length():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(run.DEFAULT_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(run.DEFAULT_MODEL_NAME, num_labels=2)
    rec = lambda name, addr: {"name": name, "address": addr, "country": "us"}
    pairs = [
        (rec("a", "1"), rec("b", "2")),
        (rec("acme corporation international holdings", "12 main road springfield"), rec("acme corp", "12 main rd")),
        (rec("zephyr", ""), rec("zephyr bakery and cafe on the corner", "900 nowhere avenue")),
    ]
    together = run.score_pairs(model, tokenizer, pairs, batch_size=2)
    one_by_one = np.concatenate([run.score_pairs(model, tokenizer, [p], batch_size=1) for p in pairs])
    assert np.allclose(together, one_by_one, atol=1e-4), (together, one_by_one)


if __name__ == "__main__":
    test_legal_suffix_and_word_order_match_is_a_candidate()
    test_dba_name_but_matching_building_number_is_at_least_a_candidate()
    test_unrelated_business_is_not_a_candidate()
    test_build_pair_text_serializes_name_address_country()
    test_build_pairs_labeled_includes_ground_truth_positive_even_if_unblocked()
    test_build_pairs_labeled_caps_negatives_per_entity()
    test_build_pairs_labeled_prefers_top_ranked_hard_negatives()
    test_constant_pair_classifier_fallback_predicts_observed_label()
    test_predict_matches_shape_against_fake_model()
    test_save_load_constant_fallback_preserves_predictions()
    test_end_to_end_train_and_predict_round_trip()
    test_score_pairs_keeps_input_order_when_batching_by_length()
    print("all approach-4 checks passed")

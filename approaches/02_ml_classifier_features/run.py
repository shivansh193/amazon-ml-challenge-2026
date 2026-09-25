"""Approach 2: Classical ML classifier on engineered similarity features.

Idea: blocking produces candidate pairs, then a binary classifier
(match / no-match) trained on hand-engineered similarity features decides
which candidates to keep. This is the "textbook" entity-resolution approach
and usually a strong, fast-to-iterate baseline.

Suggested pipeline:
  1. block(): same idea as approach 1 (token/n-gram overlap on normalized
     name + country), can start from a shared blocking util if one gets
     extracted later -- for now build your own, tuned for recall (this
     approach's blocking sets your own ceiling, keep it generous).
  2. Build training pairs from train_ground_truth.tsv:
       - positives: (s1_id, matched_id) from ground truth
       - negatives: sample non-matching candidates from your own blocking
         output for each s1_id (hard negatives: other same-country / same
         first-token candidates that aren't true matches)
  3. Feature engineering per pair (see FEATURES below).
  4. Train a gradient-boosted classifier (xgboost/lightgbm) or
     RandomForest/LogisticRegression on features -> match probability.
  5. Pick a probability threshold via your local F_0.5 val score (see
     shared/eval.py), then keep the highest-confidence match(es) per s1_id
     above threshold for matching_results.tsv.

FEATURES (starting set, extend freely):
  - name: Jaccard on token sets, Levenshtein ratio, token_sort_ratio,
    TF-IDF cosine similarity (fit a shared vectorizer over all names)
  - address: Jaccard on token sets, token_sort_ratio, shared postal/PIN
    code (exact bool), shared city/locality token overlap
  - country: exact match (bool)
  - length features: abs difference in name length, address length

Run:
    python approaches/02_ml_classifier_features/run.py \
        --dataset-root dataset --output-dir output/02_ml_classifier_features
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.data_loader import load_split  # noqa: E402
from shared.submission import write_candidate_pairs, write_matching_results  # noqa: E402


def block(s1, s2, s3):
    """TODO: return dict[s1_entity_id, list[candidate_entity_id]]."""
    raise NotImplementedError


def build_features(pairs, s1, s2, s3):
    """TODO: pairs -> feature matrix (numpy/pandas)."""
    raise NotImplementedError


def train_classifier(train_data_root: str):
    """TODO: build training pairs from train_ground_truth.tsv, engineer
    features, fit and return a trained classifier."""
    raise NotImplementedError


def predict_matches(clf, candidates, s1, s2, s3, threshold: float):
    """TODO: score candidates with clf, keep those above threshold.

    Return dict[s1_entity_id, list[matched_entity_id]].
    """
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/02_ml_classifier_features")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    clf = train_classifier(args.dataset_root)

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]
    all_s1_ids = list(s1["entity_id"])

    candidates = block(s1, s2, s3)
    matches = predict_matches(clf, candidates, s1, s2, s3, args.threshold)

    out_dir = Path(args.output_dir)
    write_candidate_pairs(out_dir / "candidate_pairs.tsv", candidates, all_s1_ids)
    write_matching_results(out_dir / "matching_results.tsv", matches, all_s1_ids)


if __name__ == "__main__":
    main()

"""Approach 1: Rule-based fuzzy matching (no trained model).

Idea: normalize name/address text, block on cheap keys (e.g. country +
first token of normalized name, or a name n-gram), then score every
candidate pair with a weighted combination of string-similarity rules and
accept above a hand-tuned threshold.

Suggested libraries: rapidfuzz (fast Levenshtein / token-sort / partial
ratio), no ML training needed. Good for a fast, defensible, precision-tunable
baseline that doesn't depend on training a model at all.

Suggested pipeline:
  1. normalize_name / normalize_address: strip legal suffixes, expand
     abbreviations (Rd -> Road, St -> Street, Pvt -> Private, Ltd -> Limited),
     lowercase, strip punctuation.
  2. block(): generate candidate (s1_id, s2_or_s3_id) pairs cheaply, e.g. by
     token overlap on normalized name (shingle/n-gram index) plus same
     country. This directly becomes candidate_pairs.tsv.
  3. score(pair) -> float: weighted sum of
       - rapidfuzz.fuzz.token_sort_ratio(name_a, name_b)
       - rapidfuzz.fuzz.token_set_ratio(addr_a, addr_b)
       - exact country match (hard filter or feature)
  4. threshold: pick per the F_0.5 metric on your local val split (see
     shared/eval.py) -- remember F_0.5 punishes false positives 2x harder
     than misses, so err toward a stricter threshold than "feels right".

Run:
    python approaches/01_rule_based_fuzzy/run.py \
        --dataset-root dataset --output-dir output/01_rule_based_fuzzy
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


def score_and_match(candidates, s1, s2, s3, threshold: float):
    """TODO: score each candidate pair, keep those above `threshold`.

    Return dict[s1_entity_id, list[matched_entity_id]].
    """
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/01_rule_based_fuzzy")
    ap.add_argument("--threshold", type=float, default=0.85)
    args = ap.parse_args()

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]
    all_s1_ids = list(s1["entity_id"])

    candidates = block(s1, s2, s3)
    matches = score_and_match(candidates, s1, s2, s3, args.threshold)

    out_dir = Path(args.output_dir)
    write_candidate_pairs(out_dir / "candidate_pairs.tsv", candidates, all_s1_ids)
    write_matching_results(out_dir / "matching_results.tsv", matches, all_s1_ids)


if __name__ == "__main__":
    main()

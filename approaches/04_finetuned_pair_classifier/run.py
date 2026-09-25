"""Approach 4: Fine-tuned pairwise classifier (small LM as cross-encoder).

Idea: instead of independent embeddings (approach 3), feed BOTH records'
text into one small model as a single sequence
("[S1] name | address | country [SEP] [S2] name | address | country") and
fine-tune it to output match / no-match. Cross-encoders are typically more
accurate than bi-encoders because the model can directly compare the two
records token-by-token, at the cost of being slower (must score every
candidate pair, not just embed once) -- so this depends on a blocking stage
upstream to keep the candidate set small enough to score.

Model constraint: MIT/Apache-2.0 license, <=8B params. Good candidates for a
cross-encoder classifier head:
  - a small encoder like bert-base / roberta-base / deberta-v3-small (check
    license per checkpoint) fine-tuned with a binary classification head
  - a small Apache/MIT-licensed causal LM (<=8B) prompted or lightly
    fine-tuned (e.g. LoRA) to output match/no-match -- heavier, only worth it
    if approach 3 embeddings + approach 2 features aren't separating hard
    cases (typos, transliteration, reordering) well enough
Verify the exact license + param count before picking a checkpoint.

Suggested pipeline:
  1. Reuse a blocking stage (own, or borrow approach 1/2's candidate
     generator) to get candidate_pairs.tsv -- this cross-encoder scores
     candidates, it does not replace blocking.
  2. Build training examples from train_ground_truth.tsv: positive pairs
     from ground truth, negative pairs sampled from candidates that aren't
     true matches (hard negatives ideally: same country / similar name
     prefix but different entity).
  3. Fine-tune the classifier on pair_text -> match/no-match.
  4. At inference, score every candidate pair, threshold by probability
     (tune on local val split via shared/eval.py, keep in mind F_0.5's 2x
     precision weighting -- prefer a stricter threshold).

Run:
    python approaches/04_finetuned_pair_classifier/run.py \
        --dataset-root dataset --output-dir output/04_finetuned_pair_classifier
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


def build_pair_text(record_a: dict, record_b: dict) -> str:
    """TODO: serialize two records into one input sequence for the model."""
    raise NotImplementedError


def train_model(train_data_root: str, model_name: str):
    """TODO: build training pairs, fine-tune, return the trained model + tokenizer."""
    raise NotImplementedError


def predict_matches(model, tokenizer, candidates, s1, s2, s3, threshold: float):
    """TODO: score each candidate pair, keep those above threshold.

    Return dict[s1_entity_id, list[matched_entity_id]].
    """
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/04_finetuned_pair_classifier")
    ap.add_argument("--model-name", default="microsoft/deberta-v3-small")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    model, tokenizer = train_model(args.dataset_root, args.model_name)

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]
    all_s1_ids = list(s1["entity_id"])

    candidates = block(s1, s2, s3)
    matches = predict_matches(model, tokenizer, candidates, s1, s2, s3, args.threshold)

    out_dir = Path(args.output_dir)
    write_candidate_pairs(out_dir / "candidate_pairs.tsv", candidates, all_s1_ids)
    write_matching_results(out_dir / "matching_results.tsv", matches, all_s1_ids)


if __name__ == "__main__":
    main()

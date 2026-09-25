"""Approach 3: Embedding / bi-encoder similarity matching.

Idea: embed "name + address" text for every record with a small pretrained
sentence embedding model, then use nearest-neighbor cosine similarity to do
blocking AND scoring in one step. Good at catching typos, transliteration,
and word-order changes that pure string metrics miss -- especially useful
for the India/France records with transliteration variants.

Model constraint: MIT/Apache-2.0 license, <=8B params. Good candidates:
  - sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0, tiny, fast, good
    default -- start here)
  - sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0,
    multilingual -- consider given India/France transliteration + accents)
  - a larger Apache-2.0 embedding model if latency allows (e.g. bge-small/base,
    MIT/Apache variants only)
Verify the exact license + param count of whatever checkpoint you pick before
using it -- the license/size constraint is a hard submission requirement.

Suggested pipeline:
  1. build_text(row) -> "{normalized_name} {normalized_address} {country}"
  2. Embed all of source1/2/3 with the chosen model (batch it).
  3. Build a FAISS (or simple brute-force cosine, dataset is likely small
     enough) index over source2+source3 embeddings.
  4. For each source1 entity, retrieve top-K nearest neighbors -> this *is*
     candidate_pairs.tsv (K controls your recall ceiling here).
  5. Threshold on cosine similarity to decide which of the top-K are real
     matches -> matching_results.tsv. Tune the threshold on your local val
     split against F_0.5 (shared/eval.py) -- push it high, F_0.5 punishes
     false positives 2x.

Run:
    python approaches/03_embedding_similarity/run.py \
        --dataset-root dataset --output-dir output/03_embedding_similarity
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shared.data_loader import load_split  # noqa: E402
from shared.submission import write_candidate_pairs, write_matching_results  # noqa: E402


def embed_all(s1, s2, s3, model_name: str):
    """TODO: return embeddings for s1/s2/s3 rows (e.g. dict of entity_id -> vector)."""
    raise NotImplementedError


def nearest_neighbor_candidates(s1_embeddings, s2_embeddings, s3_embeddings, top_k: int):
    """TODO: return dict[s1_entity_id, list[(candidate_id, cosine_sim)]]."""
    raise NotImplementedError


def apply_threshold(candidates_with_scores, threshold: float):
    """TODO: keep only (candidate_id, score) pairs above threshold.

    Return dict[s1_entity_id, list[matched_entity_id]].
    """
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default="dataset")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--output-dir", default="output/03_embedding_similarity")
    ap.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.8)
    args = ap.parse_args()

    data = load_split(args.dataset_root, args.split)
    s1, s2, s3 = data["source1"], data["source2"], data["source3"]
    all_s1_ids = list(s1["entity_id"])

    s1_emb = embed_all(s1, None, None, args.model_name)
    s2_emb = embed_all(None, s2, None, args.model_name)
    s3_emb = embed_all(None, None, s3, args.model_name)

    candidates_with_scores = nearest_neighbor_candidates(s1_emb, s2_emb, s3_emb, args.top_k)
    matches = apply_threshold(candidates_with_scores, args.threshold)
    candidates = {k: [c for c, _ in v] for k, v in candidates_with_scores.items()}

    out_dir = Path(args.output_dir)
    write_candidate_pairs(out_dir / "candidate_pairs.tsv", candidates, all_s1_ids)
    write_matching_results(out_dir / "matching_results.tsv", matches, all_s1_ids)


if __name__ == "__main__":
    main()
